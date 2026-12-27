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
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Branchless static-shape sequence loss compatible with XLA / CUDA / MPS / CPU."""
    # Batch tensors are stored as (B, T, ...); transpose to (T, B, ...)
    bsz, t_len = batch["actions"].shape[:2]
    has_priv = "priv_scalars" in batch
    seq_obs: dict[str, torch.Tensor] = {}
    for k in _ACTOR_SHARD_KEYS + (_PRIV_SHARD_KEYS if has_priv else ()):
        if k in batch:
            t_v = batch[k]
            if k in _INT64_ID_KEYS and t_v.dtype != torch.int64:
                t_v = t_v.long()
            t_v = t_v.to(device)
            if t_v.dtype == torch.float16:
                t_v = t_v.float()
            if t_v.ndim >= 2:
                t_v = t_v.transpose(0, 1).contiguous()
            seq_obs[k] = t_v

    acts = batch["actions"].long().to(device).transpose(0, 1).contiguous()
    dones = batch["dones"].to(device).transpose(0, 1).float().contiguous()
    valid = batch["valid"].to(device).transpose(0, 1).bool().contiguous()
    rets = batch["returns"].to(device).transpose(0, 1).float().contiguous()
    outcomes = batch["outcomes"].to(device).transpose(0, 1).float().contiguous()
    sample_w = batch["sample_weight"].to(device).transpose(0, 1).float().contiguous()
    is_spell = batch["is_spell_play"].to(device).transpose(0, 1).bool().contiguous()
    is_eq = (
        batch["is_eq_play"].to(device).transpose(0, 1).bool().contiguous()
        if "is_eq_play" in batch
        else torch.zeros_like(is_spell)
    )
    is_wb = batch["is_wincon_bldg_play"].to(device).transpose(0, 1).bool().contiguous()
    is_ab = batch["is_ability_play"].to(device).transpose(0, 1).bool().contiguous()

    if mirror_augment and not bool(getattr(model.config, "exact_z2_equivariant", False)):
        seq_obs = mirror_dict_torch(seq_obs)
        acts = mirror_actions_torch(acts)

    eff_burn = min(max(0, int(burn_in)), t_len // 2)
    if eff_burn > 0:
        valid = valid.clone()
        valid[:eff_burn] = False

    hx0 = model.init_hidden(bsz, device)
    ac_dtype = torch.bfloat16 if use_bf16 else torch.float32
    ac_dev_type = "xla" if device.type == "xla" else ("cuda" if device.type == "cuda" else "cpu")
    with torch.autocast(
        device_type=ac_dev_type,
        dtype=ac_dtype,
        enabled=use_bf16,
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
    sw_flat = sample_w.reshape(n_flat) * valid_f
    val_mask_f = (
        batch["value_mask"].to(device).transpose(0, 1).float().reshape(n_flat)
        if "value_mask" in batch
        else torch.ones_like(valid_f)
    )
    vw_flat = sw_flat * val_mask_f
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
    policy_valid = valid_flat & type_legal & (dist_f.type_mask.sum(dim=-1) > 1)
    pos_w = torch.where(
        is_play,
        torch.full_like(valid_f, float(type_play_pos_weight)),
        torch.ones_like(valid_f),
    )
    w_type = policy_valid.float() * pos_w * sample_w.reshape(n_flat)
    type_nll = (-lp_t * w_type).sum() / w_type.sum().clamp_min(1.0)

    # Stratified card-category weights on plays (Spell / Earthquake / Wincon-Bldg / Ability)
    sb_w = torch.ones_like(valid_f)
    sb_w = torch.where(is_ab.reshape(n_flat), torch.full_like(sb_w, float(ability_weight)), sb_w)
    sb_w = torch.where(is_wb.reshape(n_flat), torch.full_like(sb_w, float(wb_weight)), sb_w)
    sb_w = torch.where(is_spell.reshape(n_flat), torch.full_like(sb_w, float(spell_weight)), sb_w)
    sb_w = torch.where(is_eq.reshape(n_flat), torch.full_like(sb_w, float(eq_weight)), sb_w)

    slot_multi = is_play & (dist_f.slot_mask.sum(dim=-1) > 1)
    w_slot = slot_multi.float() * sb_w * sample_w.reshape(n_flat)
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

    w_tile = is_play.float() * sb_w * sample_w.reshape(n_flat)
    tile_nll = (-lp_tl * w_tile).sum() / w_tile.sum().clamp_min(1.0)

    vo_loss = 0.5 * ((vo_flat - rets_flat.clamp(-1.0, 1.0)).pow(2) * vw_flat).sum() / vw_sum
    if has_priv and v_full_t is not None:
        priv_mask_f = (
            batch["priv_valid"].to(device).transpose(0, 1).float().reshape(n_flat)
            if "priv_valid" in batch
            else torch.ones_like(valid_f)
        )
        pv_w = vw_flat * priv_mask_f
        vf_flat = v_full_t.reshape(n_flat).float()
        if float(alpha_stage) != 0.0 and "phi_hp" in batch and hasattr(
            model.critic_head, "combine_v_eff"
        ):
            phi_flat = batch["phi_hp"].to(device).transpose(0, 1).float().reshape(n_flat)
            vf_flat = vf_flat + float(alpha_stage) * float(beta_hp) * phi_flat
        vf_loss = 0.5 * ((vf_flat - rets_flat).pow(2) * pv_w).sum() / pv_w.sum().clamp_min(1.0)
    else:
        vf_loss = torch.zeros((), device=device, dtype=torch.float32)

    pw_target = out_flat * 0.95 + 0.025
    pw_bce = fn.binary_cross_entropy_with_logits(pw_flat, pw_target, reduction="none")
    pw_loss = (pw_bce * vw_flat).sum() / vw_sum

    if float(contrastive_eq_coef) > 0.0 and "contrastive_eq_sign" in batch:
        eq_sign = batch["contrastive_eq_sign"].to(device).transpose(0, 1).float().reshape(n_flat)
        joint_lp = lp_t + lp_s + lp_tl
        ceq_pos_m = (is_play & (eq_sign > 0.5)).float()
        ceq_neg_m = (is_play & (eq_sign < -0.5)).float()
        ceq_pos = (-joint_lp * ceq_pos_m).sum() / ceq_pos_m.sum().clamp_min(1.0)
        p_joint = joint_lp.exp().clamp(max=0.999)
        ceq_neg = (-torch.log1p(-p_joint) * ceq_neg_m).sum() / ceq_neg_m.sum().clamp_min(1.0)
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


class _ShardDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        shard_or_paths: dict[str, Any] | list[Path],
        target_len: int = 0,
    ) -> None:
        self.metadata: dict[str, Any] = {}
        if isinstance(shard_or_paths, list):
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
            self.keys = common_keys
            self.data: dict[str, torch.Tensor] = {}
            for k in self.keys:
                parts = []
                for sh in loaded:
                    arr = sh[k]
                    t = torch.from_numpy(np.asarray(arr)) if isinstance(arr, np.ndarray) else arr
                    parts.append(t)
                self.data[k] = torch.cat(parts, dim=0)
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


def _train_worker_fn(rank: int, flags: dict[str, Any]) -> None:
    os.environ["ROYALE_STATIC_GRU_UNROLL"] = "1"
    use_tpu = bool(flags["use_tpu"])
    xm = None
    pl = None
    if use_tpu:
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
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        world_size = 1
        global_rank = rank
        is_master = True
        use_bf16 = False

    torch.manual_seed(int(flags["seed"]) + global_rank)
    shard_paths = _resolve_shard_paths(str(flags["shard"]))
    anchor_spec = str(flags.get("anchor_shard") or "").strip()
    anchor_paths = _resolve_shard_paths(anchor_spec) if anchor_spec else []
    anchors_per_group = max(0, int(flags.get("anchor_shards_per_group", 0)))
    shard_group_size = max(0, int(flags.get("shard_group_size", 8)))
    batch_seqs = max(1, int(flags["batch_seqs"]))
    global_batch = batch_seqs * world_size

    # Inspect shard chunk counts once (low RAM) to determine metadata & exact total LR steps
    shard_counts: dict[Path, int] = {}
    first_metadata: dict[str, Any] = {}
    for p in shard_paths + anchor_paths:
        if p in shard_counts:
            continue
        sh = _load_shard_file(p)
        if not first_metadata and isinstance(sh.get("metadata"), dict):
            first_metadata = dict(sh["metadata"])
        shard_counts[p] = int(sh["actions"].shape[0])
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
                global_batch, ((grp_raw + global_batch - 1) // global_batch) * global_batch
            )
            total_steps += grp_pad // global_batch

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(flags["lr"]),
        weight_decay=float(flags["weight_decay"]),
    )
    lr_min = float(flags["lr_end"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=lr_min
    )

    warmup_eps = max(0, int(flags.get("critic_warmup_epochs", 0)))
    orig_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    last_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    single_group_cache: _ShardDataset | None = None
    is_single_static_group = (
        shard_group_size <= 0 or shard_group_size >= len(shard_paths)
    ) and not (anchor_paths and anchors_per_group > 0)

    for ep in range(1, epochs + 1):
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
        ep_ceq = torch.zeros((), device=device)
        n_batches = 0

        groups = epoch_groups_list[ep - 1]
        for grp_idx, grp in enumerate(groups):
            if is_single_static_group and single_group_cache is not None:
                dataset = single_group_cache
            else:
                grp_raw = sum(shard_counts[p] for p in grp)
                grp_pad = max(
                    global_batch, ((grp_raw + global_batch - 1) // global_batch) * global_batch
                )
                dataset = _ShardDataset(grp, target_len=grp_pad)
                if is_single_static_group:
                    single_group_cache = dataset

            if world_size > 1:
                sampler = torch.utils.data.distributed.DistributedSampler(
                    dataset,
                    num_replicas=world_size,
                    rank=global_rank,
                    shuffle=True,
                    drop_last=True,
                )
                sampler.set_epoch(ep * 100 + grp_idx)
            else:
                sampler = None

            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_seqs,
                sampler=sampler,
                shuffle=(sampler is None),
                drop_last=True,
            )

            it = pl.MpDeviceLoader(loader, device) if use_tpu else loader
            for b_idx, batch in enumerate(it):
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
                )
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    float(flags["max_grad_norm"]),
                )
                if use_tpu:
                    xm.optimizer_step(optimizer)
                else:
                    optimizer.step()
                scheduler.step()
                ep_loss = ep_loss + st["loss"]
                ep_type = ep_type + st["type_nll"]
                ep_slot = ep_slot + st["slot_nll"]
                ep_tile = ep_tile + st["tile_nll"]
                ep_ceq = ep_ceq + st["ceq_loss"]
                n_batches += 1

            del loader, sampler, it
            if not is_single_static_group:
                del dataset
                gc.collect()

        if use_tpu:
            xm.mark_step()
        inv_n = 1.0 / float(max(1, n_batches))
        last_metrics = {
            "epoch": float(ep),
            "critic_only": 1.0 if critic_only else 0.0,
            "loss": float(ep_loss.cpu().item()) * inv_n,
            "type_nll": float(ep_type.cpu().item()) * inv_n,
            "slot_nll": float(ep_slot.cpu().item()) * inv_n,
            "tile_nll": float(ep_tile.cpu().item()) * inv_n,
            "ceq_loss": float(ep_ceq.cpu().item()) * inv_n,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(dict(last_metrics))
        if is_master:
            print(
                f"[TPU-Worker] ep={ep}/{epochs} loss={last_metrics['loss']:.4f} "
                f"type={last_metrics['type_nll']:.4f} slot={last_metrics['slot_nll']:.4f} "
                f"tile={last_metrics['tile_nll']:.4f} ceq={last_metrics['ceq_loss']:.4f} "
                f"lr={last_metrics['lr']:.2e}",
                flush=True,
            )

    for p_name, p_param in model.named_parameters():
        p_param.requires_grad_(orig_req_grad[p_name])

    if use_tpu:
        assert xm is not None
        xm.mark_step()
        xm.rendezvous("before_save")
    if is_master:
        cur_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
        ema_decay = float(flags["ema_decay"])
        new_ema: dict[str, torch.Tensor] = {}
        for k, v_cur in cur_state.items():
            if k in ema_state and v_cur.is_floating_point():
                new_ema[k] = ema_decay * ema_state[k] + (1.0 - ema_decay) * v_cur
            else:
                new_ema[k] = v_cur.clone()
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
        out_payload = {
            "model_state": cur_state,
            "ema_model_state": new_ema,
            "model_config": out_model_config,
            "card_stats_matrix": card_stats_matrix,
            "encoder_version": out_enc_ver,
            "metrics": last_metrics,
            "history": history,
        }
        out_p = Path(flags["ckpt_out"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_payload, out_p)
        metrics_out = str(flags.get("metrics_out") or "").strip()
        if metrics_out:
            mp = Path(metrics_out)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(json.dumps({"history": history, "last": last_metrics}, indent=2))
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
