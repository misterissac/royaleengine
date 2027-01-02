"""Pure PyTorch / PyTorch-XLA TPU v5e-8 worker for Multi-Deck BC & ExIt distillation.

CRITICAL: This module MUST NEVER import `jpype`, `crforge_env`, or `sim.crforge_env` so that
`torch_xla.distributed.xla_multiprocessing.spawn(..., nprocs=8)` forks cleanly without JVM locks.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import sys
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from features.mirror import mirror_actions_torch, mirror_dict_torch
from models import build_model_from_config
from models.action_heads import ActionDist
from sim.action_space import (
    ACTION_ABILITY_0,
    ACTION_ABILITY_1,
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)

_ACTOR_SHARD_KEYS: tuple[str, ...] = (
    "grid_base",
    "grid_friendly_ids",
    "grid_enemy_ids",
    "global_scalars",
    "hand_meta",
    "hand_ids",
    "next_id",
    "queue_ids",
    "ability_champ_ids",
    "enemy_seen_ids",
    "enemy_seen_meta",
    "self_cycle_ids",
    "self_cycle_meta",
    "type_mask",
    "slot_mask",
    "tile_mask",
    "tower_archetype_ids",
    "tower_spec_stats",
    "tower_princess_dyn",
    "tower_king_dyn",
    "tower_spatial",
    # v3.2 keys
    "grid_v32",
    "entity_ids",
    "entity_mask",
    "entity_pos",
    "entity_dir",
    "entity_feats",
    "entity_state_ids",
    "entity_buff_ids",
    "enemy_play_ids",
    "enemy_play_meta",
)

_PRIV_SHARD_KEYS: tuple[str, ...] = (
    "priv_scalars",
    "priv_hand_ids",
    "priv_next_id",
    "priv_queue_ids",
    "priv_deck_ids",
    "priv_ability_ids",
)

_INT64_ID_KEYS: frozenset[str] = frozenset(
    {
        "actions",
        "grid_friendly_ids",
        "grid_enemy_ids",
        "hand_ids",
        "next_id",
        "queue_ids",
        "ability_champ_ids",
        "enemy_seen_ids",
        "self_cycle_ids",
        "tower_archetype_ids",
        "entity_ids",
        "entity_state_ids",
        "entity_buff_ids",
        "enemy_play_ids",
        "priv_hand_ids",
        "priv_next_id",
        "priv_queue_ids",
        "priv_deck_ids",
        "priv_ability_ids",
    }
)


def _dist_fp32(dist: ActionDist) -> ActionDist:
    return ActionDist(
        type_logits=dist.type_logits.float(),
        slot_logits=dist.slot_logits.float(),
        tile_logits=dist.tile_logits.float(),
        type_mask=dist.type_mask,
        slot_mask=dist.slot_mask,
        tile_mask=dist.tile_mask,
    )


def _compute_supervised_batch_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device,
    use_bf16: bool,
    burn_in: int,
    type_loss_weight: float,
    slot_loss_weight: float,
    tile_loss_weight: float,
    value_coef: float,
    v_obs_coef: float,
    p_win_coef: float,
    type_play_pos_weight: float,
    type_ability_pos_weight: float = 3.5,
    slot_label_smoothing: float,
    spell_weight: float,
    eq_weight: float,
    wb_weight: float,
    ability_weight: float,
    mirror_augment: bool,
    alpha_stage: float = 0.0,
    beta_hp: float = 0.20,
    contrastive_eq_coef: float = 0.0,
    critic_only: bool = False,
    amp_dtype: torch.dtype | None = None,
    high_elixir_wait_weight: float = 0.0,
    high_elixir_play_min_elixir: float = 0.985,
    high_elixir_play_margin: float = 1.5,
    high_elixir_play_margin_coef: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Branchless static-shape sequence loss compatible with XLA / CUDA / MPS / CPU."""
    # Batch tensors are stored as (B, T, ...); transpose to (T, B, ...)
    bsz, t_len = batch["actions"].shape[:2]
    nb = device.type == "cuda"
    has_priv = "priv_scalars" in batch
    seq_obs: dict[str, torch.Tensor] = {}
    for k in _ACTOR_SHARD_KEYS + (_PRIV_SHARD_KEYS if has_priv else ()):
        if k in batch:
            t_v = batch[k]
            if k in _INT64_ID_KEYS and t_v.dtype != torch.int64:
                t_v = t_v.long()
            t_v = t_v.to(device, non_blocking=nb)
            if t_v.dtype == torch.float16:
                t_v = t_v.float()
            if t_v.ndim >= 2:
                t_v = t_v.transpose(0, 1).contiguous()
            seq_obs[k] = t_v

    acts = batch["actions"].long().to(device, non_blocking=nb).transpose(0, 1).contiguous()
    dones = batch["dones"].to(device, non_blocking=nb).transpose(0, 1).float().contiguous()
    valid = batch["valid"].to(device, non_blocking=nb).transpose(0, 1).bool().contiguous()
    rets = batch["returns"].to(device, non_blocking=nb).transpose(0, 1).float().contiguous()
    outcomes = batch["outcomes"].to(device, non_blocking=nb).transpose(0, 1).float().contiguous()
    sample_w = (
        batch["sample_weight"].to(device, non_blocking=nb).transpose(0, 1).float().contiguous()
    )
    is_spell = (
        batch["is_spell_play"].to(device, non_blocking=nb).transpose(0, 1).bool().contiguous()
    )
    is_eq = (
        batch["is_eq_play"].to(device, non_blocking=nb).transpose(0, 1).bool().contiguous()
        if "is_eq_play" in batch
        else torch.zeros_like(is_spell)
    )
    is_wb = (
        batch["is_wincon_bldg_play"]
        .to(device, non_blocking=nb)
        .transpose(0, 1)
        .bool()
        .contiguous()
    )
    is_ab = batch["is_ability_play"].to(device, non_blocking=nb).transpose(0, 1).bool().contiguous()

    if mirror_augment and not bool(getattr(model.config, "exact_z2_equivariant", False)):
        seq_obs = mirror_dict_torch(seq_obs)
        acts = mirror_actions_torch(acts)

    eff_burn = min(max(0, int(burn_in)), t_len // 2)
    if eff_burn > 0:
        valid = valid.clone()
        valid[:eff_burn] = False

    hx0 = model.init_hidden(bsz, device)
    eff_amp_dtype = amp_dtype if amp_dtype is not None else (torch.bfloat16 if use_bf16 else None)
    ac_enabled = eff_amp_dtype is not None
    ac_dtype = eff_amp_dtype if eff_amp_dtype is not None else torch.float32
    ac_dev_type = "xla" if device.type == "xla" else ("cuda" if device.type == "cuda" else "cpu")
    with torch.autocast(
        device_type=ac_dev_type,
        dtype=ac_dtype,
        enabled=ac_enabled,
    ):
        dist_raw, v_obs_t, v_full_t, _ = model.forward_sequence(
            seq_obs, hx0, dones, include_critic_full=has_priv
        )
        p_win_logit_t = model.last_p_win_logit()

    dist_f = _dist_fp32(dist_raw)
    n_flat = t_len * bsz
    acts_flat = acts.reshape(n_flat)
    valid_flat = valid.reshape(n_flat)
    valid_f = valid_flat.float()
    val_mask_f = (
        batch["value_mask"].to(device, non_blocking=nb).transpose(0, 1).float().reshape(n_flat)
        if "value_mask" in batch
        else torch.ones_like(valid_f)
    )
    vw_flat = valid_f * val_mask_f
    vw_sum = vw_flat.sum().clamp_min(1.0)
    rets_flat = rets.reshape(n_flat)
    out_flat = outcomes.reshape(n_flat)
    vo_flat = v_obs_t.reshape(n_flat).float()
    pw_flat = p_win_logit_t.reshape(n_flat).float()

    _, lp_t, lp_s, lp_tl, _, _, _ = model.action_head.evaluate_actions_parts(dist_f, acts_flat)

    is_play_raw = (acts_flat >= ACTION_PLAY_CARD) & (acts_flat < FIRST_ABILITY_ACTION)
    is_ab0 = acts_flat == FIRST_ABILITY_ACTION
    is_ab1 = acts_flat == (FIRST_ABILITY_ACTION + 1)
    a_type = torch.where(
        is_ab0,
        torch.full_like(acts_flat, ACTION_ABILITY_0),
        torch.where(
            is_ab1,
            torch.full_like(acts_flat, ACTION_ABILITY_1),
            torch.where(is_play_raw, torch.full_like(acts_flat, ACTION_PLAY_CARD), 0),
        ),
    )
    rel_idx = (acts_flat - ACTION_PLAY_CARD).clamp(min=0, max=HAND_SLOTS * NUM_TILES - 1)
    a_slot = rel_idx // NUM_TILES
    a_tile = rel_idx % NUM_TILES
    type_legal = dist_f.type_mask.gather(-1, a_type.unsqueeze(-1)).squeeze(-1)
    slot_legal = dist_f.slot_mask.gather(-1, a_slot.unsqueeze(-1)).squeeze(-1)
    slot_tile_mask = dist_f.tile_mask.gather(
        1, a_slot.view(-1, 1, 1).expand(-1, 1, NUM_TILES)
    ).squeeze(1)
    tile_legal = slot_tile_mask.gather(-1, a_tile.unsqueeze(-1)).squeeze(-1)

    is_play = valid_flat & is_play_raw & type_legal & slot_legal & tile_legal
    is_ab_act = valid_flat & (is_ab0 | is_ab1) & type_legal
    policy_valid = valid_flat & type_legal & (dist_f.type_mask.sum(dim=-1) > 1)
    has_ceq = "contrastive_eq_sign" in batch
    if has_ceq:
        eq_sign_tb = (
            batch["contrastive_eq_sign"].to(device, non_blocking=nb).transpose(0, 1).float()
        )
        eq_sign = eq_sign_tb.reshape(n_flat)
        is_ceq_neg = is_play & (eq_sign < -0.5)
        chunk_is_neg_lost = (
            (eq_sign_tb < -0.5).any(dim=0, keepdim=True)
            & (outcomes.amin(dim=0, keepdim=True) < 0.25)
            & (sample_w.amax(dim=0, keepdim=True) > 1.0)
        ).expand(t_len, bsz).reshape(n_flat)
        bc_keep_f = ((~is_ceq_neg) & (~chunk_is_neg_lost)).float()
    else:
        eq_sign = None
        bc_keep_f = torch.ones_like(valid_f)

    has_gs = "global_scalars" in seq_obs and seq_obs["global_scalars"].shape[-1] >= 49
    if has_gs:
        g_flat = seq_obs["global_scalars"].reshape(n_flat, -1)
        raw_elx = g_flat[:, 7]
        no_pending = g_flat[:, 33:49:4].sum(dim=-1) < 0.5
        hi_clean = (
            policy_valid
            & dist_f.type_mask[:, ACTION_WAIT]
            & dist_f.type_mask[:, ACTION_PLAY_CARD]
            & (raw_elx >= float(high_elixir_play_min_elixir))
            & no_pending
        )
    else:
        hi_clean = torch.zeros_like(policy_valid)
    pos_w = torch.where(
        is_ab_act,
        torch.full_like(valid_f, float(type_ability_pos_weight)),
        torch.where(
            is_play,
            torch.full_like(valid_f, float(type_play_pos_weight)),
            torch.ones_like(valid_f),
        ),
    )
    if float(high_elixir_wait_weight) != 1.0:
        pos_w = torch.where(
            hi_clean & (acts_flat == ACTION_WAIT),
            torch.full_like(valid_f, float(high_elixir_wait_weight)),
            pos_w,
        )
    w_type = policy_valid.float() * pos_w * sample_w.reshape(n_flat) * bc_keep_f
    type_nll = (-lp_t * w_type).sum() / w_type.sum().clamp_min(1.0)

    hi_margin_coef = float(high_elixir_play_margin_coef)
    if hi_margin_coef > 0.0 and has_gs:
        hi_clean_f = hi_clean.float()
        logit_gap = (
            dist_f.type_logits[:, ACTION_PLAY_CARD] - dist_f.type_logits[:, ACTION_WAIT]
        )
        hi_margin_loss = (
            fn.relu(float(high_elixir_play_margin) - logit_gap) * hi_clean_f
        ).sum() / hi_clean_f.sum().clamp_min(1.0)
    else:
        hi_margin_loss = torch.zeros((), device=device, dtype=torch.float32)

    # Stratified card-category weights on plays (Spell / Earthquake / Wincon-Bldg / Ability)
    sb_w = torch.ones_like(valid_f)
    sb_w = torch.where(is_ab.reshape(n_flat), torch.full_like(sb_w, float(ability_weight)), sb_w)
    sb_w = torch.where(is_wb.reshape(n_flat), torch.full_like(sb_w, float(wb_weight)), sb_w)
    sb_w = torch.where(is_spell.reshape(n_flat), torch.full_like(sb_w, float(spell_weight)), sb_w)
    sb_w = torch.where(is_eq.reshape(n_flat), torch.full_like(sb_w, float(eq_weight)), sb_w)

    slot_multi = is_play & (dist_f.slot_mask.sum(dim=-1) > 1)
    w_slot = slot_multi.float() * sb_w * sample_w.reshape(n_flat) * bc_keep_f
    eps_ls = float(slot_label_smoothing)
    if eps_ls > 0.0:
        _, lp_slot_all, _ = model.action_head._log_probs(dist_f)
        safe_lp_s = torch.where(dist_f.slot_mask, lp_slot_all, torch.zeros_like(lp_slot_all))
        mean_legal_lp = safe_lp_s.sum(dim=-1) / dist_f.slot_mask.float().sum(dim=-1).clamp_min(
            1.0
        )
        slot_loss_vec = -((1.0 - eps_ls) * lp_s + eps_ls * mean_legal_lp)
    else:
        slot_loss_vec = -lp_s
    slot_nll = (slot_loss_vec * w_slot).sum() / w_slot.sum().clamp_min(1.0)

    w_tile = is_play.float() * sb_w * sample_w.reshape(n_flat) * bc_keep_f
    tile_nll = (-lp_tl * w_tile).sum() / w_tile.sum().clamp_min(1.0)

    vo_loss = 0.5 * ((vo_flat - rets_flat.clamp(-1.0, 1.0)).pow(2) * vw_flat).sum() / vw_sum
    if has_priv and v_full_t is not None:
        priv_mask_f = (
            batch["priv_valid"].to(device, non_blocking=nb).transpose(0, 1).float().reshape(n_flat)
            if "priv_valid" in batch
            else torch.ones_like(valid_f)
        )
        pv_w = vw_flat * priv_mask_f
        vf_flat = v_full_t.reshape(n_flat).float()
        if float(alpha_stage) != 0.0 and "phi_hp" in batch and hasattr(
            model.critic_head, "combine_v_eff"
        ):
            phi_flat = (
                batch["phi_hp"]
                .to(device, non_blocking=nb)
                .transpose(0, 1)
                .float()
                .reshape(n_flat)
            )
            vf_flat = vf_flat + float(alpha_stage) * float(beta_hp) * phi_flat
        vf_loss = 0.5 * ((vf_flat - rets_flat).pow(2) * pv_w).sum() / pv_w.sum().clamp_min(1.0)
    else:
        vf_loss = torch.zeros((), device=device, dtype=torch.float32)

    pw_target = out_flat * 0.95 + 0.025
    pw_bce = fn.binary_cross_entropy_with_logits(pw_flat, pw_target, reduction="none")
    pw_loss = (pw_bce * vw_flat).sum() / vw_sum

    if float(contrastive_eq_coef) > 0.0 and eq_sign is not None:
        joint_lp = lp_t + lp_s + lp_tl
        ceq_pos_m = (is_play & (eq_sign > 0.5)).float()
        ceq_neg_m = (is_play & (eq_sign < -0.5)).float()
        ceq_pos = (-joint_lp * ceq_pos_m).sum() / ceq_pos_m.sum().clamp_min(1.0)
        p_eq = (lp_t + lp_s).exp().clamp(min=0.0, max=0.999)
        ceq_neg = (-torch.log1p(-p_eq) * ceq_neg_m).sum() / ceq_neg_m.sum().clamp_min(1.0)
        ceq_loss = ceq_pos + ceq_neg
    else:
        ceq_loss = torch.zeros((), device=device, dtype=torch.float32)

    value_total = (
        float(value_coef) * vf_loss
        + float(v_obs_coef) * vo_loss
        + float(p_win_coef) * pw_loss
    )
    if critic_only:
        total = value_total
    else:
        total = (
            float(type_loss_weight) * type_nll
            + float(slot_loss_weight) * slot_nll
            + float(tile_loss_weight) * tile_nll
            + float(contrastive_eq_coef) * ceq_loss
            + hi_margin_coef * hi_margin_loss
            + value_total
        )
    stats = {
        "loss": total.detach(),
        "type_nll": type_nll.detach(),
        "slot_nll": slot_nll.detach(),
        "tile_nll": tile_nll.detach(),
        "vo_loss": vo_loss.detach(),
        "pw_loss": pw_loss.detach(),
        "ceq_loss": ceq_loss.detach(),
        "hi_margin": hi_margin_loss.detach(),
    }
    return total, stats


def _load_shard_file(path: Path) -> dict[str, Any]:
    """Load a `.pt` or gzip-compressed `.pt.gz` shard without importing `crforge`/`jpype`."""
    with path.open("rb") as f:
        magic = f.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(path, "rb") as gz:
            return torch.load(gz, map_location="cpu", weights_only=False)
    return torch.load(path, map_location="cpu", weights_only=False)


def _is_shard_file(path: Path) -> bool:
    return path.is_file() and (path.name.endswith(".pt") or path.name.endswith(".pt.gz"))


def _resolve_shard_paths(spec: str) -> list[Path]:
    raw = str(spec).strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    paths: list[Path] = []
    for part in parts:
        p = Path(part).expanduser().resolve()
        if p.is_dir():
            paths.extend(sorted(x for x in p.iterdir() if _is_shard_file(x)))
        else:
            paths.append(p)
    if not paths or any(not p.is_file() for p in paths):
        raise FileNotFoundError(f"No valid shard files resolved from {spec!r}")
    return paths


def _non_stall_chunk_mask(data: Mapping[str, Any]) -> torch.Tensor:
    """Keep non-stall chunks; drop pure `@10`-elixir `ACTION_WAIT` draw chunks."""
    if "actions" not in data:
        return torch.ones(0, dtype=torch.bool)
    acts = torch.as_tensor(data["actions"]).long()
    n_chunks = int(acts.shape[0])
    if n_chunks == 0 or "valid" not in data or "outcomes" not in data:
        return torch.ones(n_chunks, dtype=torch.bool)
    valid_b = torch.as_tensor(data["valid"]).bool()
    n_plays = ((acts > 0) & valid_b).sum(dim=1)
    outs = torch.as_tensor(data["outcomes"])[:, 0].float()
    is_draw = (outs - 0.5).abs() < 0.05
    if "global_scalars" in data and torch.as_tensor(data["global_scalars"]).shape[-1] > 9:
        eff_elx = torch.as_tensor(data["global_scalars"])[..., 9].float()
        tm_play = (
            (torch.as_tensor(data["type_mask"])[..., 1].bool() & valid_b)
            if "type_mask" in data
            else valid_b
        )
        n_legal = tm_play.sum(dim=1).clamp_min(1)
        frac_at10 = ((eff_elx >= 0.98) & tm_play).sum(dim=1).float() / n_legal.float()
        is_stall = is_draw & (n_plays == 0) & (frac_at10 >= 0.50)
    else:
        is_stall = is_draw & (n_plays == 0)
    keep = ~is_stall
    if int(keep.sum().item()) == 0:
        return torch.ones(n_chunks, dtype=torch.bool)
    return keep


def _count_shard_chunks(sh: Mapping[str, Any], *, filter_stall_chunks: bool) -> int:
    if not filter_stall_chunks:
        return int(sh["actions"].shape[0])
    return int(_non_stall_chunk_mask(sh).sum().item())


class _ShardDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        shard_or_paths: dict[str, Any] | list[Path],
        target_len: int = 0,
        *,
        filter_stall_chunks: bool = False,
        zero_value_mask_paths: set[Path] | frozenset[Path] | None = None,
    ) -> None:
        self.metadata: dict[str, Any] = {}
        if isinstance(shard_or_paths, list):
            zero_set = set(zero_value_mask_paths or ())
            is_zero_val = [p in zero_set for p in shard_or_paths]
            loaded = [_load_shard_file(p) for p in shard_or_paths]
            if loaded and isinstance(loaded[0].get("metadata"), dict):
                self.metadata = dict(loaded[0]["metadata"])
            common_keys = sorted(
                set.intersection(
                    *(
                        {
                            k
                            for k, v in sh.items()
                            if isinstance(v, (np.ndarray, torch.Tensor))
                        }
                        for sh in loaded
                    )
                )
            )
            shard_shapes = [tuple(torch.as_tensor(sh["actions"]).shape) for sh in loaded]
            self.keys = list(common_keys)
            self.data: dict[str, torch.Tensor] = {}
            for k in self.keys:
                parts = []
                for idx_s, sh in enumerate(loaded):
                    arr = sh[k]
                    t = torch.from_numpy(np.asarray(arr)) if isinstance(arr, np.ndarray) else arr
                    if k in ("value_mask", "priv_valid") and is_zero_val[idx_s]:
                        t = torch.zeros_like(t)
                    parts.append(t)
                self.data[k] = torch.cat(parts, dim=0)
            if any(is_zero_val) and "value_mask" not in self.data:
                vm_parts = [
                    torch.zeros(shp, dtype=torch.float32)
                    if is_zero_val[idx_s]
                    else torch.ones(shp, dtype=torch.float32)
                    for idx_s, shp in enumerate(shard_shapes)
                ]
                self.data["value_mask"] = torch.cat(vm_parts, dim=0)
                self.keys = sorted(set(self.keys) | {"value_mask"})
            del loaded
        else:
            if isinstance(shard_or_paths.get("metadata"), dict):
                self.metadata = dict(shard_or_paths["metadata"])
            self.keys = [
                k
                for k, v in shard_or_paths.items()
                if isinstance(v, (np.ndarray, torch.Tensor))
            ]
            self.data = {}
            for k in self.keys:
                arr = shard_or_paths[k]
                t = torch.from_numpy(np.asarray(arr)) if isinstance(arr, np.ndarray) else arr
                self.data[k] = t
        if filter_stall_chunks and self.data:
            keep = _non_stall_chunk_mask(self.data)
            if not bool(keep.all()):
                keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
                self.data = {k: v.index_select(0, keep_idx) for k, v in self.data.items()}
        self.raw_len = int(self.data["actions"].shape[0])
        self.target_len = max(self.raw_len, int(target_len))

    def __len__(self) -> int:
        return self.target_len

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r_idx = int(idx) % self.raw_len
        out: dict[str, torch.Tensor] = {}
        for k, v in self.data.items():
            t = v[r_idx]
            if t.dtype == torch.float16:
                t = t.float()
            elif k in _INT64_ID_KEYS and t.dtype != torch.int64:
                t = t.long()
            out[k] = t
        return out


def _build_epoch_groups(
    shard_paths: list[Path],
    group_size: int,
    *,
    seed: int,
    epoch: int,
    anchor_paths: list[Path] | None = None,
    anchors_per_group: int = 0,
) -> list[list[Path]]:
    rng = np.random.default_rng(int(seed) + int(epoch) * 7919)
    perm = [shard_paths[int(i)] for i in rng.permutation(len(shard_paths))]
    if group_size <= 0 or group_size >= len(perm):
        groups = [perm]
    else:
        groups = [perm[i : i + group_size] for i in range(0, len(perm), group_size)]
    if anchor_paths and anchors_per_group > 0:
        a_perm = [anchor_paths[int(i)] for i in rng.permutation(len(anchor_paths))]
        k_anc = min(int(anchors_per_group), len(a_perm))
        offset = 0
        for g in groups:
            picked = [a_perm[(offset + j) % len(a_perm)] for j in range(k_anc)]
            offset += k_anc
            g.extend(picked)
    return groups


def _iter_compact_batches(
    dataset: _ShardDataset,
    batch_size: int,
    *,
    seed: int,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield shuffled batches in compact shard dtypes without per-item Python upcasting."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    total_len = len(dataset)
    perm = torch.randperm(total_len, generator=gen) % int(dataset.raw_len)
    bsz = max(1, int(batch_size))
    for start in range(0, total_len - bsz + 1, bsz):
        idx = perm[start : start + bsz]
        yield {k: v.index_select(0, idx) for k, v in dataset.data.items()}


def _save_checkpoint(
    *,
    out_path: Path,
    metrics_out: str,
    model: nn.Module,
    ema_state_cpu: dict[str, torch.Tensor],
    out_model_config: dict[str, Any],
    card_stats_matrix: np.ndarray,
    out_enc_ver: str,
    last_metrics: dict[str, float],
    history: list[dict[str, float]],
) -> None:
    cur_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    out_payload = {
        "model_state": cur_state,
        "ema_model_state": ema_state_cpu,
        "model_config": out_model_config,
        "card_stats_matrix": card_stats_matrix,
        "encoder_version": out_enc_ver,
        "metrics": last_metrics,
        "history": history,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    if metrics_out:
        mp = Path(metrics_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps({"history": history, "last": last_metrics}, indent=2))


def _train_worker_fn(rank: int, flags: dict[str, Any]) -> None:
    use_tpu = bool(flags["use_tpu"])
    xm = None
    pl = None
    if use_tpu:
        os.environ["ROYALE_STATIC_GRU_UNROLL"] = "1"
        import torch_xla  # type: ignore[import-not-found]
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
        import torch_xla.distributed.parallel_loader as pl  # type: ignore[import-not-found]

        try:
            import torch_xla.runtime as xr  # type: ignore[import-not-found]
        except ImportError:
            xr = None

        device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        world_size = xr.world_size() if xr is not None else xm.xrt_world_size()
        global_rank = xr.global_ordinal() if xr is not None else xm.get_ordinal()
        is_master = (
            (global_rank == 0)
            if xr is not None
            else xm.is_master_ordinal(local=False)
        )
        use_bf16 = True
        use_fp16 = False
        amp_dtype: torch.dtype | None = torch.bfloat16
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            major, minor = torch.cuda.get_device_capability(device)
            use_bf16 = (major >= 8) and bool(torch.cuda.is_bf16_supported())
            use_fp16 = not use_bf16
            amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
            torch.set_float32_matmul_precision("high")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
            use_bf16 = False
            use_fp16 = False
            amp_dtype = None
        else:
            device = torch.device("cpu")
            use_bf16 = False
            use_fp16 = False
            amp_dtype = None
        world_size = 1
        global_rank = rank
        is_master = True

    torch.manual_seed(int(flags["seed"]) + global_rank)
    shard_paths = _resolve_shard_paths(str(flags["shard"]))
    anchor_spec = str(flags.get("anchor_shard") or "").strip()
    anchor_paths = _resolve_shard_paths(anchor_spec) if anchor_spec else []
    anchors_per_group = max(0, int(flags.get("anchor_shards_per_group", 0)))
    shard_group_size = max(0, int(flags.get("shard_group_size", 8)))
    batch_seqs = max(1, int(flags["batch_seqs"]))
    grad_accum_steps = max(1, int(flags.get("grad_accum_steps", 1)))
    eff_batch = batch_seqs * world_size * grad_accum_steps
    filter_stall_chunks = bool(flags.get("filter_stall_chunks", True))

    # On TPU we scan all shards so 8 cores agree on exact LR steps; on GPU/CPU sample [0] and [1].
    shard_counts: dict[Path, int] = {}
    first_metadata: dict[str, Any] = {}
    if (not use_tpu) and len(shard_paths) > 1:
        sh0 = _load_shard_file(shard_paths[0])
        if isinstance(sh0.get("metadata"), dict):
            first_metadata = dict(sh0["metadata"])
        shard_counts[shard_paths[0]] = _count_shard_chunks(
            sh0, filter_stall_chunks=filter_stall_chunks
        )
        del sh0
        sh1 = _load_shard_file(shard_paths[1])
        est_n = _count_shard_chunks(sh1, filter_stall_chunks=filter_stall_chunks)
        del sh1
        for p in shard_paths[1:]:
            shard_counts[p] = est_n
        if anchor_paths:
            anc0 = _load_shard_file(anchor_paths[0])
            shard_counts[anchor_paths[0]] = _count_shard_chunks(
                anc0, filter_stall_chunks=filter_stall_chunks
            )
            del anc0
            if len(anchor_paths) > 2:
                anc1 = _load_shard_file(anchor_paths[1])
                anc_n = _count_shard_chunks(anc1, filter_stall_chunks=filter_stall_chunks)
                del anc1
                for p in anchor_paths[1:]:
                    shard_counts[p] = anc_n
            else:
                for p in anchor_paths[1:]:
                    anc = _load_shard_file(p)
                    shard_counts[p] = _count_shard_chunks(
                        anc, filter_stall_chunks=filter_stall_chunks
                    )
                    del anc
    else:
        for p in shard_paths + anchor_paths:
            if p in shard_counts:
                continue
            sh = _load_shard_file(p)
            if not first_metadata and isinstance(sh.get("metadata"), dict):
                first_metadata = dict(sh["metadata"])
            shard_counts[p] = _count_shard_chunks(sh, filter_stall_chunks=filter_stall_chunks)
            del sh
    gc.collect()

    ckpt_in_arg = str(flags.get("ckpt_in") or "").strip()
    init_ckpt_arg = str(flags.get("init_ckpt") or "").strip()
    ckpt_in: dict[str, Any] | None = None
    init_ckpt: dict[str, Any] | None = None
    if ckpt_in_arg and ckpt_in_arg.lower() != "none":
        ckpt_in = torch.load(ckpt_in_arg, map_location="cpu", weights_only=False)
    elif init_ckpt_arg and init_ckpt_arg.lower() != "none":
        init_ckpt = torch.load(init_ckpt_arg, map_location="cpu", weights_only=False)

    src_ckpt = ckpt_in if ckpt_in is not None else init_ckpt
    prev_history = (
        [dict(h) for h in ckpt_in.get("history", []) if isinstance(h, dict)]
        if ckpt_in is not None
        else []
    )
    actor_from_scratch = (src_ckpt is None) or (
        bool(prev_history)
        and all(float(h.get("critic_only", 0.0)) >= 0.5 for h in prev_history)
    )
    if src_ckpt is not None:
        raw_mcfg = src_ckpt["model_config"]
        if ckpt_in is not None:
            state_in = ckpt_in["model_state"]
        else:
            state_in = (
                init_ckpt["ema_model_state"]
                if isinstance(init_ckpt.get("ema_model_state"), dict)
                else init_ckpt["model_state"]
            )
        card_stats_matrix = np.asarray(src_ckpt["card_stats_matrix"], dtype=np.float32)
        model = build_model_from_config(card_stats_matrix, raw_mcfg, state_in).to(device)
        model.load_state_dict_compat(state_in, zero_init_new_branches=False)
        if ckpt_in is not None and isinstance(ckpt_in.get("ema_model_state"), dict):
            ema_state = {k: v.clone().float() for k, v in ckpt_in["ema_model_state"].items()}
        else:
            ema_state = {k: v.detach().cpu().clone().float() for k, v in model.state_dict().items()}
        out_model_config = raw_mcfg
    else:
        cfg_json_arg = str(flags.get("model_config_json") or "").strip()
        if not cfg_json_arg:
            raise ValueError("--model-config-json is required when --ckpt-in is 'none'")
        cfg_p = Path(cfg_json_arg)
        raw_mcfg = (
            json.loads(cfg_p.read_text(encoding="utf-8"))
            if cfg_p.is_file()
            else json.loads(cfg_json_arg)
        )
        csm = first_metadata.get("card_stats_matrix")
        if csm is None:
            raise ValueError("Shard metadata must include card_stats_matrix when --ckpt-in=none")
        card_stats_matrix = np.asarray(csm, dtype=np.float32)
        model = build_model_from_config(card_stats_matrix, raw_mcfg).to(device)
        ema_state = {k: v.detach().cpu().clone().float() for k, v in model.state_dict().items()}
        out_model_config = (
            model.config.to_dict() if hasattr(model.config, "to_dict") else dict(raw_mcfg)
        )

    if (
        bool(flags.get("grad_checkpoint", False))
        and hasattr(model, "config")
        and hasattr(model.config, "grad_checkpoint_blocks")
    ):
        model.config.grad_checkpoint_blocks = True

    epochs = max(1, int(flags["epochs"]))
    epoch_groups_list: list[list[list[Path]]] = [
        _build_epoch_groups(
            shard_paths,
            shard_group_size,
            seed=int(flags["seed"]),
            epoch=ep,
            anchor_paths=anchor_paths,
            anchors_per_group=anchors_per_group,
        )
        for ep in range(1, epochs + 1)
    ]
    total_steps = 0
    for groups in epoch_groups_list:
        for grp in groups:
            grp_raw = sum(shard_counts[p] for p in grp)
            grp_pad = max(
                eff_batch, ((grp_raw + eff_batch - 1) // eff_batch) * eff_batch
            )
            total_steps += grp_pad // eff_batch

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(flags["lr"]),
        weight_decay=float(flags["weight_decay"]),
    )
    lr_min = float(flags["lr_end"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=lr_min
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    anchor_only_value_loss = bool(flags.get("anchor_only_value_loss", False))
    zero_val_paths = (
        (set(shard_paths) - set(anchor_paths))
        if (anchor_only_value_loss and anchor_paths)
        else set()
    )
    if (not use_tpu) and device.type == "cuda" and is_master:
        major, minor = torch.cuda.get_device_capability(device)
        print(
            f"[GPU-Worker] device={torch.cuda.get_device_name(device)} cap={major}.{minor} "
            f"amp={amp_dtype} batch={batch_seqs} accum={grad_accum_steps} "
            f"grad_ckpt={bool(flags.get('grad_checkpoint', False))} "
            f"filter_stall={filter_stall_chunks} anchor_only_val={bool(zero_val_paths)} "
            f"est_chunks={sum(shard_counts.values())}",
            flush=True,
        )

    ema_decay = float(flags["ema_decay"])
    param_names = {n for n, _ in model.named_parameters()}
    ema_params: dict[str, torch.Tensor] = {}
    ema_step = 0
    if not use_tpu:
        ema_params = {
            n: ema_state[n].to(device=device, dtype=torch.float32)
            for n, p in model.named_parameters()
            if p.is_floating_point() and n in ema_state
        }

    default_enc_ver = (
        "v3.2"
        if bool(getattr(model.config, "use_v32_obs", False))
        else (
            "v3.1" if bool(getattr(model.config, "use_tower_troop_obs", False)) else "v3.0"
        )
    )
    out_enc_ver = (
        src_ckpt.get("encoder_version", default_enc_ver)
        if src_ckpt is not None
        else first_metadata.get("encoder_version", default_enc_ver)
    )
    out_p = Path(flags["ckpt_out"])
    metrics_out = str(flags.get("metrics_out") or "").strip()

    warmup_eps = max(0, int(flags.get("critic_warmup_epochs", 0)))
    orig_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    last_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = list(prev_history)
    single_group_cache: _ShardDataset | None = None
    is_single_static_group = (
        shard_group_size <= 0 or shard_group_size >= len(shard_paths)
    ) and not (anchor_paths and anchors_per_group > 0)

    def _collect_ema_cpu() -> dict[str, torch.Tensor]:
        if not use_tpu:
            return {
                k: (
                    ema_params[k].detach().cpu().float()
                    if k in ema_params
                    else v.detach().cpu().clone()
                )
                for k, v in model.state_dict().items()
            }
        cur_s = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
        return {
            k: (ema_state[k].clone() if k in ema_state else v.clone())
            for k, v in cur_s.items()
        }

    def _load_group_dataset(grp: list[Path]) -> _ShardDataset:
        ds = _ShardDataset(
            grp,
            target_len=0,
            filter_stall_chunks=filter_stall_chunks,
            zero_value_mask_paths=zero_val_paths,
        )
        ds.target_len = max(
            eff_batch, ((ds.raw_len + eff_batch - 1) // eff_batch) * eff_batch
        )
        return ds

    for ep in range(1, epochs + 1):
        ep_t0 = time.monotonic()
        critic_only = ep <= warmup_eps
        for p_name, p_param in model.named_parameters():
            if critic_only:
                p_param.requires_grad_(p_name.startswith("critic_head."))
            else:
                p_param.requires_grad_(orig_req_grad[p_name])

        model.train()
        ep_loss = torch.zeros((), device=device)
        ep_type = torch.zeros((), device=device)
        ep_slot = torch.zeros((), device=device)
        ep_tile = torch.zeros((), device=device)
        ep_vo = torch.zeros((), device=device)
        ep_pw = torch.zeros((), device=device)
        ep_ceq = torch.zeros((), device=device)
        ep_hi_margin = torch.zeros((), device=device)
        n_batches = 0
        epoch_opt_steps = 0

        groups = epoch_groups_list[ep - 1]
        use_prefetch = (
            (not use_tpu)
            and (not is_single_static_group)
            and len(groups) > 1
            and shard_group_size >= 3
        )
        pool = ThreadPoolExecutor(max_workers=1) if use_prefetch else None
        try:
            next_fut = pool.submit(_load_group_dataset, groups[0]) if pool is not None else None
            for grp_idx, grp in enumerate(groups):
                if is_single_static_group and single_group_cache is not None:
                    dataset = single_group_cache
                elif next_fut is not None:
                    dataset = next_fut.result()
                    if grp_idx + 1 < len(groups):
                        next_fut = pool.submit(_load_group_dataset, groups[grp_idx + 1])
                    else:
                        next_fut = None
                else:
                    dataset = _load_group_dataset(grp)
                    if is_single_static_group:
                        single_group_cache = dataset

                sampler = None
                loader = None
                if use_tpu:
                    if world_size > 1:
                        sampler = torch.utils.data.distributed.DistributedSampler(
                            dataset,
                            num_replicas=world_size,
                            rank=global_rank,
                            shuffle=True,
                            drop_last=True,
                        )
                        sampler.set_epoch(ep * 100 + grp_idx)
                    loader = torch.utils.data.DataLoader(
                        dataset,
                        batch_size=batch_seqs,
                        sampler=sampler,
                        shuffle=(sampler is None),
                        drop_last=True,
                    )
                    it: Any = pl.MpDeviceLoader(loader, device)
                else:
                    it = _iter_compact_batches(
                        dataset,
                        batch_seqs,
                        seed=int(flags["seed"]) + ep * 1000 + grp_idx,
                    )

                for b_idx, batch in enumerate(it):
                    if (b_idx % grad_accum_steps) == 0:
                        optimizer.zero_grad(set_to_none=True)
                    mir_aug = bool(flags["mirror_augment"]) and (((ep + b_idx) % 2) == 1)
                    loss, st = _compute_supervised_batch_loss(
                        model,
                        batch,
                        device=device,
                        use_bf16=use_bf16,
                        burn_in=int(flags["burn_in"]),
                        type_loss_weight=float(flags["type_loss_weight"]),
                        slot_loss_weight=float(flags["slot_loss_weight"]),
                        tile_loss_weight=float(flags["tile_loss_weight"]),
                        value_coef=float(flags["value_coef"]),
                        v_obs_coef=float(flags["v_obs_coef"]),
                        p_win_coef=float(flags["p_win_coef"]),
                        type_play_pos_weight=float(flags["type_play_pos_weight"]),
                        type_ability_pos_weight=float(
                            flags.get("type_ability_pos_weight", 3.5)
                        ),
                        slot_label_smoothing=float(flags["slot_label_smoothing"]),
                        spell_weight=float(flags["spell_weight"]),
                        eq_weight=float(flags["eq_weight"]),
                        wb_weight=float(flags["wb_weight"]),
                        ability_weight=float(flags["ability_weight"]),
                        mirror_augment=mir_aug,
                        alpha_stage=float(flags.get("alpha_stage", 0.0)),
                        beta_hp=float(flags.get("beta_hp", 0.20)),
                        contrastive_eq_coef=float(flags.get("contrastive_eq_coef", 0.0)),
                        critic_only=critic_only,
                        amp_dtype=amp_dtype,
                        high_elixir_wait_weight=float(flags.get("high_elixir_wait_weight", 0.0)),
                        high_elixir_play_min_elixir=float(
                            flags.get("high_elixir_play_min_elixir", 0.985)
                        ),
                        high_elixir_play_margin=float(flags.get("high_elixir_play_margin", 1.5)),
                        high_elixir_play_margin_coef=float(
                            flags.get("high_elixir_play_margin_coef", 0.5)
                        ),
                    )
                    scaled_loss = loss / float(grad_accum_steps)
                    if use_fp16:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    if ((b_idx + 1) % grad_accum_steps) == 0:
                        if use_fp16:
                            scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            float(flags["max_grad_norm"]),
                        )
                        step_applied = True
                        if use_tpu:
                            xm.optimizer_step(optimizer)
                        elif use_fp16:
                            prev_scale = scaler.get_scale()
                            scaler.step(optimizer)
                            scaler.update()
                            step_applied = scaler.get_scale() >= prev_scale
                        else:
                            optimizer.step()
                        if step_applied and (use_tpu or scheduler.last_epoch < total_steps):
                            scheduler.step()
                        epoch_opt_steps += 1
                        if not use_tpu and not critic_only and step_applied:
                            eff_decay = (
                                min(ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                                if actor_from_scratch
                                else ema_decay
                            )
                            with torch.no_grad():
                                for p_name, p_param in model.named_parameters():
                                    if p_param.is_floating_point() and p_name in ema_params:
                                        ema_params[p_name].mul_(eff_decay).add_(
                                            p_param.detach().float(), alpha=1.0 - eff_decay
                                        )
                            ema_step += 1

                    ep_loss = ep_loss + st["loss"]
                    ep_type = ep_type + st["type_nll"]
                    ep_slot = ep_slot + st["slot_nll"]
                    ep_tile = ep_tile + st["tile_nll"]
                    ep_vo = ep_vo + st["vo_loss"]
                    ep_pw = ep_pw + st["pw_loss"]
                    ep_ceq = ep_ceq + st["ceq_loss"]
                    ep_hi_margin = ep_hi_margin + st["hi_margin"]
                    n_batches += 1

                if not use_tpu and is_master:
                    inv_cur = 1.0 / float(max(1, n_batches))
                    print(
                        f"[GPU-Worker] ep={ep}/{epochs} grp={grp_idx + 1}/{len(groups)} "
                        f"loss={float(ep_loss.cpu().item()) * inv_cur:.4f} "
                        f"type={float(ep_type.cpu().item()) * inv_cur:.4f} "
                        f"slot={float(ep_slot.cpu().item()) * inv_cur:.4f} "
                        f"tile={float(ep_tile.cpu().item()) * inv_cur:.4f} "
                        f"vo={float(ep_vo.cpu().item()) * inv_cur:.4f} "
                        f"pw={float(ep_pw.cpu().item()) * inv_cur:.4f} "
                        f"hi={float(ep_hi_margin.cpu().item()) * inv_cur:.4f} "
                        f"elapsed={time.monotonic() - ep_t0:.1f}s",
                        flush=True,
                    )

                del loader, sampler, it
                if not is_single_static_group:
                    del dataset
                    gc.collect()
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        if use_tpu:
            xm.mark_step()
        if not use_tpu and critic_only:
            with torch.no_grad():
                for p_name, p_param in model.named_parameters():
                    if (
                        p_name.startswith("critic_head.")
                        and p_param.is_floating_point()
                        and p_name in ema_params
                    ):
                        ema_params[p_name].copy_(p_param.detach().float())
        elif use_tpu and is_master:
            ep_cur = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
            if critic_only:
                for k, v in ep_cur.items():
                    if k.startswith("critic_head."):
                        ema_state[k] = v.clone()
            elif actor_from_scratch and ep == warmup_eps + 1:
                ema_state = {k: v.clone() for k, v in ep_cur.items()}
            else:
                eff_ep_decay = ema_decay ** max(1, epoch_opt_steps)
                for k, v in ep_cur.items():
                    if k in param_names and v.is_floating_point() and k in ema_state:
                        ema_state[k] = eff_ep_decay * ema_state[k] + (1.0 - eff_ep_decay) * v
                    else:
                        ema_state[k] = v.clone()

        inv_n = 1.0 / float(max(1, n_batches))
        last_metrics = {
            "epoch": float(ep),
            "critic_only": 1.0 if critic_only else 0.0,
            "loss": float(ep_loss.cpu().item()) * inv_n,
            "type_nll": float(ep_type.cpu().item()) * inv_n,
            "slot_nll": float(ep_slot.cpu().item()) * inv_n,
            "tile_nll": float(ep_tile.cpu().item()) * inv_n,
            "vo_loss": float(ep_vo.cpu().item()) * inv_n,
            "pw_loss": float(ep_pw.cpu().item()) * inv_n,
            "ceq_loss": float(ep_ceq.cpu().item()) * inv_n,
            "hi_margin": float(ep_hi_margin.cpu().item()) * inv_n,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(dict(last_metrics))
        if is_master:
            tag = "TPU-Worker" if use_tpu else "GPU-Worker"
            print(
                f"[{tag}] ep={ep}/{epochs} loss={last_metrics['loss']:.4f} "
                f"type={last_metrics['type_nll']:.4f} slot={last_metrics['slot_nll']:.4f} "
                f"tile={last_metrics['tile_nll']:.4f} vo={last_metrics['vo_loss']:.4f} "
                f"pw={last_metrics['pw_loss']:.4f} ceq={last_metrics['ceq_loss']:.4f} "
                f"hi={last_metrics['hi_margin']:.4f} lr={last_metrics['lr']:.2e}",
                flush=True,
            )
            if not use_tpu:
                _save_checkpoint(
                    out_path=out_p,
                    metrics_out=metrics_out,
                    model=model,
                    ema_state_cpu=_collect_ema_cpu(),
                    out_model_config=out_model_config,
                    card_stats_matrix=card_stats_matrix,
                    out_enc_ver=out_enc_ver,
                    last_metrics=last_metrics,
                    history=history,
                )
                hf_repo = str(flags.get("hf_upload_repo") or "").strip()
                hf_prefix = str(flags.get("hf_upload_prefix") or "").strip("/")
                hf_tok = os.environ.get("HF_TOKEN", "").strip()
                if hf_repo and hf_tok:
                    try:
                        from huggingface_hub import HfApi

                        hf_api = HfApi(token=hf_tok)
                        m_path = Path(metrics_out) if metrics_out else None
                        for src_p, dst_name in ((out_p, "latest.pt"), (m_path, "metrics.json")):
                            if src_p is not None and src_p.is_file():
                                remote_p = f"{hf_prefix}/{dst_name}" if hf_prefix else dst_name
                                hf_api.upload_file(
                                    path_or_fileobj=str(src_p),
                                    path_in_repo=remote_p,
                                    repo_id=hf_repo,
                                    repo_type="model",
                                    commit_message=f"Phase B2 ep {ep}/{epochs} upload {dst_name}",
                                )
                        print(
                            f"[GPU-Worker] Uploaded epoch {ep}/{epochs} to "
                            f"hf://{hf_repo}/{hf_prefix}/",
                            flush=True,
                        )
                    except Exception as exc:
                        print(
                            f"[GPU-Worker] Warning: per-epoch HF upload failed: {exc}",
                            flush=True,
                        )

    for p_name, p_param in model.named_parameters():
        p_param.requires_grad_(orig_req_grad[p_name])

    if use_tpu:
        assert xm is not None
        xm.mark_step()
        xm.rendezvous("before_save")
    if is_master:
        _save_checkpoint(
            out_path=out_p,
            metrics_out=metrics_out,
            model=model,
            ema_state_cpu=_collect_ema_cpu(),
            out_model_config=out_model_config,
            card_stats_matrix=card_stats_matrix,
            out_enc_ver=out_enc_ver,
            last_metrics=last_metrics,
            history=history,
        )
    if use_tpu:
        assert xm is not None
        xm.rendezvous("after_save")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PyTorch-XLA / CPU ExIt training worker")
    parser.add_argument("--shard", required=True)
    parser.add_argument("--ckpt-in", required=True)
    parser.add_argument("--init-ckpt", default="")
    parser.add_argument("--ckpt-out", required=True)
    parser.add_argument("--anchor-shard", default="")
    parser.add_argument("--anchor-shards-per-group", type=int, default=0)
    parser.add_argument("--shard-group-size", type=int, default=8)
    parser.add_argument("--model-config-json", default="")
    parser.add_argument("--metrics-out", default="")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-seqs", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--lr-end", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--burn-in", type=int, default=8)
    parser.add_argument("--type-loss-weight", type=float, default=2.0)
    parser.add_argument("--slot-loss-weight", type=float, default=1.5)
    parser.add_argument("--tile-loss-weight", type=float, default=0.35)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--v-obs-coef", type=float, default=0.5)
    parser.add_argument("--p-win-coef", type=float, default=0.5)
    parser.add_argument("--type-play-pos-weight", type=float, default=1.5)
    parser.add_argument("--type-ability-pos-weight", type=float, default=3.5)
    parser.add_argument("--slot-label-smoothing", type=float, default=0.05)
    parser.add_argument("--spell-weight", type=float, default=2.0)
    parser.add_argument("--eq-weight", type=float, default=2.5)
    parser.add_argument("--wb-weight", type=float, default=1.5)
    parser.add_argument("--ability-weight", type=float, default=1.5)
    parser.add_argument("--alpha-stage", type=float, default=0.0)
    parser.add_argument("--beta-hp", type=float, default=0.20)
    parser.add_argument("--contrastive-eq-coef", type=float, default=0.0)
    parser.add_argument("--critic-warmup-epochs", type=int, default=0)
    parser.add_argument("--max-grad-norm", type=float, default=2.0)
    parser.add_argument("--mirror-augment", type=int, default=1)
    parser.add_argument("--use-tpu", type=int, default=1)
    parser.add_argument("--grad-checkpoint", type=int, default=0)
    parser.add_argument("--filter-stall-chunks", type=int, default=1)
    parser.add_argument("--anchor-only-value-loss", type=int, default=0)
    parser.add_argument("--high-elixir-wait-weight", type=float, default=0.0)
    parser.add_argument("--high-elixir-play-min-elixir", type=float, default=0.985)
    parser.add_argument("--high-elixir-play-margin", type=float, default=1.5)
    parser.add_argument("--high-elixir-play-margin-coef", type=float, default=0.5)
    parser.add_argument("--hf-upload-repo", default="")
    parser.add_argument("--hf-upload-prefix", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    use_tpu = bool(args.use_tpu)
    if use_tpu:
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        try:
            import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore[import-not-found]
        except ImportError:
            print("[TPU-Worker] torch_xla unavailable; falling back to local device.", flush=True)
            use_tpu = False

    flags = {
        "shard": str(args.shard),
        "ckpt_in": str(args.ckpt_in),
        "init_ckpt": str(args.init_ckpt),
        "ckpt_out": str(args.ckpt_out),
        "anchor_shard": str(args.anchor_shard),
        "anchor_shards_per_group": int(args.anchor_shards_per_group),
        "shard_group_size": int(args.shard_group_size),
        "model_config_json": str(args.model_config_json),
        "metrics_out": str(args.metrics_out),
        "epochs": int(args.epochs),
        "batch_seqs": int(args.batch_seqs),
        "grad_accum_steps": int(args.grad_accum_steps),
        "lr": float(args.lr),
        "lr_end": float(args.lr_end),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "burn_in": int(args.burn_in),
        "type_loss_weight": float(args.type_loss_weight),
        "slot_loss_weight": float(args.slot_loss_weight),
        "tile_loss_weight": float(args.tile_loss_weight),
        "value_coef": float(args.value_coef),
        "v_obs_coef": float(args.v_obs_coef),
        "p_win_coef": float(args.p_win_coef),
        "type_play_pos_weight": float(args.type_play_pos_weight),
        "type_ability_pos_weight": float(args.type_ability_pos_weight),
        "slot_label_smoothing": float(args.slot_label_smoothing),
        "spell_weight": float(args.spell_weight),
        "eq_weight": float(args.eq_weight),
        "wb_weight": float(args.wb_weight),
        "ability_weight": float(args.ability_weight),
        "alpha_stage": float(args.alpha_stage),
        "beta_hp": float(args.beta_hp),
        "contrastive_eq_coef": float(args.contrastive_eq_coef),
        "critic_warmup_epochs": int(args.critic_warmup_epochs),
        "max_grad_norm": float(args.max_grad_norm),
        "mirror_augment": bool(args.mirror_augment),
        "use_tpu": use_tpu,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "filter_stall_chunks": bool(args.filter_stall_chunks),
        "anchor_only_value_loss": bool(args.anchor_only_value_loss),
        "high_elixir_wait_weight": float(args.high_elixir_wait_weight),
        "high_elixir_play_min_elixir": float(args.high_elixir_play_min_elixir),
        "high_elixir_play_margin": float(args.high_elixir_play_margin),
        "high_elixir_play_margin_coef": float(args.high_elixir_play_margin_coef),
        "hf_upload_repo": str(args.hf_upload_repo),
        "hf_upload_prefix": str(args.hf_upload_prefix),
        "seed": int(args.seed),
    }

    if use_tpu:
        import torch_xla  # type: ignore[import-not-found]

        if hasattr(torch_xla, "launch"):
            torch_xla.launch(_train_worker_fn, args=(flags,))
        else:
            xmp.spawn(_train_worker_fn, args=(flags,), nprocs=None)
    else:
        _train_worker_fn(0, flags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
