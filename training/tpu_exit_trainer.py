"""TPU v5e-8 ExIt orchestrator: multi-deck/tower BC + iterative SearchTeacher(d=1) distillation.

Host CPU runs crforge rollouts, Everlight v15 / SearchTeacher(d=1) relabeling, evaluation,
and HF checkpoint syncing; each training round invokes `training.tpu_xla_worker` in a clean
subprocess with zero JVM / JPype imports so PyTorch-XLA forks cleanly across 8 TPU cores.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from features.card_stats import STAT_NAMES, CardStatsTable, hero_or_evo_base_name
from features.encoder import ENCODER_VERSION_V31, ObsEncoder, encode_opp_tier
from infra.checkpoint_sync import CheckpointSyncer, build_backend
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.action_space import (
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.deck_pool import (
    HOG_26_EQ,
    META_OPPONENT_DECKS,
    SUPPORTED_TOWER_TROOPS,
    DeckSpec,
    sample_meta_deck,
)
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from training.bc_warmstart import actions_legal_mask
from training.reward import RewardConfig, RewardShaper, tower_hp_potential


def _resolve_tables_path(explicit_tables: str | Path | None) -> Path:
    if explicit_tables:
        p = Path(explicit_tables).expanduser().resolve()
        if p.is_dir():
            return p
    env_tbl = os.environ.get("CRFORGE_TABLES", "").strip()
    if env_tbl:
        p = Path(env_tbl).expanduser().resolve()
        if p.is_dir():
            return p
    cand_261210 = Path("~/.crforge/tables/17.456.261210").expanduser()
    if cand_261210.is_dir():
        return cand_261210.resolve()
    _, tbl = resolve_crforge_paths(tables=None)
    return tbl


@dataclass
class TPUExitConfig:
    """Configuration for Round-0 Multi-Deck/Tower-Troop BC + ExIt TPU training."""

    # Environment
    num_envs: int = 16
    threads: int = 4
    decision_ticks: int = 10
    fast_chain_ticks: int = 1
    max_fast_chain: int = 3
    hand_pending_wakeup: bool = False
    level: int = 11
    tower_level: int = 11
    max_ticks: int | None = None
    ability_retrigger_min_ticks: int = 40
    jvm_heap: str = "4g"
    seed: int = 42
    install: str | None = None
    tables: str | None = None

    # Observation & Model
    enable_tower_troop_obs: bool = True
    exact_gauge_dropout_p: float = 0.25
    gauge_mask_dropout_p: float = 0.10
    model: DilatedResNetGRUConfig = field(default_factory=DilatedResNetGRUConfig.scaled_tpu_v31)
    reward: RewardConfig = field(default_factory=RewardConfig)

    # Round-0 Multi-Deck + Multi-Tower-Troop BC
    bc_episodes: int = 96
    bc_search_depth: int = 0
    bc_d1_prob: float = 0.25
    bc_horizon_ticks: int = 25
    bc_epochs: int = 8
    bc_micro_drill_categories: list[str] = field(
        default_factory=lambda: [
            "A_anti_eq_cannon",
            "B_barb_barrel",
            "D_evo_king_discipline",
            "F_hog_eq_offense",
            "G_mighty_miner_post2025",
        ]
    )
    bc_targeted_micro_drill_ids: list[str] = field(default_factory=list)
    bc_targeted_micro_drill_repeats: int = 1
    bc_anchor_frac: float = 0.25

    # ExIt Loop
    total_rounds: int = 24
    exit_episodes_per_round: int = 48
    exit_epochs: int = 4
    seq_len: int = 64
    burn_in: int = 8
    max_buffer_chunks: int = 2048
    relabel_max_per_episode: int = 8
    relabel_horizon_ticks: int = 40
    relabel_max_candidates: int = 8
    relabel_mode: str = "neural_lookahead"
    relabel_opp_d0_reply: bool = True
    relabel_min_margin: float = 0.02
    everlight_winner_distill_weight: float = 1.0
    everlight_winner_max_per_round: int = 8
    meta_deck_pfsp_enabled: bool = True
    meta_deck_sampling_mode: str = "pfsp"
    meta_deck_pfsp_power: float = 2.0
    meta_deck_pfsp_ema_alpha: float = 0.15
    meta_deck_pfsp_floor: float = 0.05
    meta_deck_focus_weights: dict[str, float] = field(default_factory=dict)
    eq_buffer_quota: float = 0.15
    spell_buffer_quota: float = 0.30
    win_sample_weight: float = 1.5
    relabel_sample_weight: float = 2.0
    anchor_sample_weight: float = 1.0
    max_wall_minutes: float = 510.0

    # Deck, Tower-Troop, & Opponent sampling
    use_everlight: bool = True
    exit_opp_mix: dict[str, float] = field(
        default_factory=lambda: {"everlight": 0.65, "search_d1": 0.20, "self_snapshot": 0.15}
    )
    hog26_prob: float = 0.30
    tower_troop_probs: dict[str, float] = field(
        default_factory=lambda: {
            "King_PrincessTowers": 0.60,
            "King_CannonTowers": 0.15,
            "King_KnifeTowers": 0.15,
            "King_ChefTowers": 0.10,
        }
    )

    # Worker Optimization (PyTorch-XLA / CPU fallback)
    use_tpu: bool = True
    batch_seqs: int = 16
    lr: float = 4e-4
    lr_end: float = 5e-5
    weight_decay: float = 1e-4
    ema_decay: float = 0.75
    type_loss_weight: float = 2.0
    slot_loss_weight: float = 1.5
    tile_loss_weight: float = 0.35
    value_coef: float = 0.5
    v_obs_coef: float = 0.5
    p_win_coef: float = 0.5
    type_play_pos_weight: float = 1.5
    slot_label_smoothing: float = 0.05
    spell_weight: float = 2.0
    eq_weight: float = 2.5
    wb_weight: float = 1.5
    ability_weight: float = 1.5
    max_grad_norm: float = 2.0
    mirror_augment: bool = True
    gamma: float = 0.998

    # Evaluation & Sync
    eval_interval: int = 1
    eval_episodes_per_opponent: int = 8
    eval_d1_episodes: int = 4
    eval_everlight_episodes: int = 8
    eval_micro_tests: bool = True
    det_eval_wait10_threshold: float = 0.02
    det_eval_wait10_penalty: float = 0.15
    det_eval_wait10_min_clean_samples: int = 20
    det_eval_wait10_uncond_threshold: float = 0.005
    det_eval_wait10_hard_gate: bool = True
    det_eval_everlight_temp: float = 0.0
    sync_backend: str = "local"
    sync_local_dir: str = "runs/local_remote"
    sync_hf_repo_id: str = ""
    sync_r2_bucket: str = ""
    sync_prefix: str = "royaleengine/phase3_tpu_v31_exit_v1"
    sync_interval_minutes: float = 10.0
    keep_top_k: int = 3
    milestone_interval: int = 5

    @classmethod
    def from_yaml(cls, path: str | Path) -> TPUExitConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        flat: dict[str, Any] = {}
        valid = {f.name for f in dataclasses.fields(cls)}
        for k, v in raw.items():
            if k == "model" and isinstance(v, dict):
                flat["model"] = DilatedResNetGRUConfig.from_dict(v)
            elif k == "reward" and isinstance(v, dict):
                flat["reward"] = RewardConfig(**v)
            elif isinstance(v, dict) and k in (
                "env",
                "bc",
                "exit",
                "worker",
                "eval",
                "checkpoint_sync",
            ):
                for sk, sv in v.items():
                    if sk in valid:
                        flat[sk] = sv
            elif k in valid:
                flat[k] = v
        return cls(**flat)


def _sample_deck_and_tower(
    cfg: TPUExitConfig,
    rng: np.random.Generator,
    *,
    deck_ema_wr: dict[str, float] | None = None,
    use_pfsp: bool = False,
    force_meta_only: bool = False,
) -> DeckSpec:
    if (not force_meta_only) and float(rng.random()) < float(cfg.hog26_prob):
        base = HOG_26_EQ
    else:
        mode = (
            str(cfg.meta_deck_sampling_mode)
            if (use_pfsp and bool(cfg.meta_deck_pfsp_enabled))
            else "uniform"
        )
        base = sample_meta_deck(
            rng,
            deck_ema_wr,
            mode=mode,
            pfsp_power=float(cfg.meta_deck_pfsp_power),
            pfsp_floor=float(cfg.meta_deck_pfsp_floor),
            deck_weight_multipliers=cfg.meta_deck_focus_weights or None,
        )
    probs = np.asarray(
        [max(0.0, float(cfg.tower_troop_probs.get(t, 0.0))) for t in SUPPORTED_TOWER_TROOPS],
        dtype=np.float64,
    )
    probs = probs / probs.sum() if probs.sum() > 0 else np.full(len(SUPPORTED_TOWER_TROOPS), 0.25)
    tt = str(rng.choice(SUPPORTED_TOWER_TROOPS, p=probs))
    return dataclasses.replace(base, tower_troop=tt)


def _filter_compatible_exit_chunks(
    chunks: list[Any],
    require_tower_obs: bool,
) -> tuple[list[dict[str, np.ndarray]], int]:
    """Filter legacy ExIt chunks lacking self_cycle_* or v3.1 tower_archetype_ids."""
    req = ["self_cycle_ids", "self_cycle_meta", "actions", "dones", "valid"]
    if require_tower_obs:
        req.append("tower_archetype_ids")
    kept: list[dict[str, np.ndarray]] = []
    dropped = 0
    for ch in chunks:
        if isinstance(ch, dict) and all(k in ch for k in req):
            kept.append(ch)
        else:
            dropped += 1
    return kept, dropped


def _trim_replay_buffer_stratified(
    buf: list[dict[str, np.ndarray]],
    max_chunks: int,
    eq_quota: float,
    spell_quota: float,
    burn_in: int,
) -> list[dict[str, np.ndarray]]:
    """Trim replay buffer while preserving Earthquake and spell chunk quotas."""
    if max_chunks <= 0 or len(buf) <= max_chunks:
        return buf
    n_eq_req = min(max_chunks, int(math.ceil(float(np.clip(eq_quota, 0.0, 1.0)) * max_chunks)))
    n_sp_req = max(
        n_eq_req,
        min(max_chunks, int(math.ceil(float(np.clip(spell_quota, 0.0, 1.0)) * max_chunks))),
    )
    b = max(0, int(burn_in))
    eq_idxs: list[int] = []
    sp_idxs: list[int] = []
    other_idxs: list[int] = []
    for idx, ch in enumerate(buf):
        b_ch = min(b, max(0, len(ch.get("actions", ())) // 2))
        has_eq = "is_eq_play" in ch and bool(ch["is_eq_play"][b_ch:].any())
        has_sp = "is_spell_play" in ch and bool(ch["is_spell_play"][b_ch:].any())
        if has_eq:
            eq_idxs.append(idx)
        elif has_sp:
            sp_idxs.append(idx)
        else:
            other_idxs.append(idx)
    chosen: list[int] = []
    if n_eq_req > 0 and eq_idxs:
        chosen.extend(eq_idxs[-n_eq_req:])
    need_sp = max(0, n_sp_req - len(chosen))
    if need_sp > 0 and sp_idxs:
        chosen.extend(sp_idxs[-need_sp:])
    if len(chosen) < n_sp_req and len(eq_idxs) > n_eq_req:
        rem_eq = [i for i in eq_idxs if i not in set(chosen)]
        chosen.extend(rem_eq[-(n_sp_req - len(chosen)) :])
    chosen_set = set(chosen)
    if len(chosen) < max_chunks:
        rem_all = [i for i in range(len(buf)) if i not in chosen_set]
        chosen.extend(rem_all[-(max_chunks - len(chosen)) :])
    chosen.sort()
    return [buf[i] for i in chosen[-max_chunks:]]


def _has_non_pending_fast_chain(
    obs: np.ndarray, mask: np.ndarray, ab_cmd_idx: np.ndarray, ab_slots: int
) -> bool:
    if bool(mask[1:FIRST_ABILITY_ACTION].any()):
        return True
    for k in range(ab_slots):
        if bool(mask[FIRST_ABILITY_ACTION + k]) and int(obs[ab_cmd_idx[k]]) <= 0:
            return True
    return False


def _batch_greedy_actions(
    model: DilatedResNetGRU,
    enc: Any,
    hx: torch.Tensor,
    rng: np.random.Generator,
    sample_eps: float = 0.05,
) -> tuple[np.ndarray, torch.Tensor]:
    with torch.no_grad():
        dist, _, _, next_hx = model.forward_step(
            enc.to_torch(torch.device("cpu")), hx, include_critic_full=False
        )
        greedy_acts = model.action_head.greedy(dist)
        if sample_eps > 0.0:
            sampled_acts, _, _ = model.action_head.sample(dist)
            use_samp = torch.from_numpy(rng.random(greedy_acts.shape[0]) < sample_eps)
            acts = torch.where(use_samp, sampled_acts, greedy_acts)
        else:
            acts = greedy_acts
    return acts.cpu().numpy().astype(np.int32), next_hx.float()


def _episode_to_chunks(
    ep: dict[str, Any],
    card_stats_matrix: np.ndarray,
    *,
    seq_len: int,
    burn_in: int,
    gamma: float,
    decision_ticks: int,
    has_priv: bool = True,
    vocab_names: Sequence[str] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Slice a full episode into fixed `(seq_len, ...)` training chunks with targets & flags."""
    t_len = len(ep["actions"])
    if t_len == 0:
        return []
    sl = max(1, int(seq_len))
    eff_burn = min(max(0, int(burn_in)), sl // 2)

    i_bldg = STAT_NAMES.index("is_building")
    i_spell = STAT_NAMES.index("is_spell")
    i_wincon = STAT_NAMES.index("targets_buildings_only")
    i_ability = STAT_NAMES.index("has_ability")
    is_bldg_lut = np.asarray(card_stats_matrix[:, i_bldg], dtype=np.float32) > 0.5
    is_spell_lut = np.asarray(card_stats_matrix[:, i_spell], dtype=np.float32) > 0.5
    is_wincon_lut = np.asarray(card_stats_matrix[:, i_wincon], dtype=np.float32) > 0.5
    is_ability_lut = np.asarray(card_stats_matrix[:, i_ability], dtype=np.float32) > 0.5
    n_vocab = max(1, len(is_spell_lut))
    if vocab_names is not None:
        is_eq_lut = np.asarray(
            [hero_or_evo_base_name(str(n)) == "Earthquake" for n in vocab_names], dtype=bool
        )
        if len(is_eq_lut) < n_vocab:
            is_eq_lut = np.pad(is_eq_lut, (0, n_vocab - len(is_eq_lut)), constant_values=False)
    else:
        is_eq_lut = np.zeros(n_vocab, dtype=bool)

    rew_arr = np.asarray(ep["rewards"], dtype=np.float32)
    dt_arr = np.asarray(ep["dt_ticks"], dtype=np.int32)
    done_arr = np.asarray(ep["dones"], dtype=np.float32)
    returns = np.zeros(t_len, dtype=np.float32)
    base_ticks = float(max(1, int(decision_ticks)))
    g = 0.0
    for t in range(t_len - 1, -1, -1):
        g_t = float(gamma) ** (float(max(1, int(dt_arr[t]))) / base_ticks)
        g = float(rew_arr[t]) + g_t * (0.0 if done_arr[t] > 0.5 else g)
        returns[t] = g

    acts_ep = np.asarray(ep["actions"], dtype=np.int64)
    valid_ep = np.asarray(ep["valid"], dtype=bool)
    sw_ep = np.asarray(ep["sample_weight"], dtype=np.float32)
    val_mask_ep = np.asarray(ep.get("value_mask", valid_ep.astype(np.float32)), dtype=np.float32)
    outcomes_ep = np.full(t_len, float(ep["outcome_target"]), dtype=np.float32)

    obs_keys = list(ep["obs_keys"])
    chunks: list[dict[str, np.ndarray]] = []
    for t0 in range(0, t_len, sl):
        t1 = min(t_len, t0 + sl)
        cur_len = t1 - t0
        sw_sl = sw_ep[t0:t1]
        val_sl = valid_ep[t0:t1]
        if (not np.any(val_sl[eff_burn:])) or float(sw_sl[eff_burn:].sum()) <= 0.0:
            continue

        chunk: dict[str, np.ndarray] = {}
        for k in obs_keys:
            src = ep[k][t0:t1]
            dt = (
                np.float16
                if k == "grid_base"
                else (np.int16 if k in ("grid_friendly_ids", "grid_enemy_ids") else src.dtype)
            )
            arr = np.zeros((sl, *src.shape[1:]), dtype=dt)
            arr[:cur_len] = src
            if cur_len < sl and k in ("type_mask", "slot_mask", "tile_mask"):
                arr[cur_len:, ..., 0] = True
            chunk[k] = arr

        def _pad1d(
            src_a: np.ndarray, pad_val: Any, dtype: Any, _cur_len: int = cur_len
        ) -> np.ndarray:
            out = np.full(sl, pad_val, dtype=dtype)
            out[:_cur_len] = src_a
            return out

        acts_sl = _pad1d(acts_ep[t0:t1], 0, np.int64)
        valid_sl = _pad1d(val_sl, False, bool)
        if "type_mask" in chunk and "slot_mask" in chunk and "tile_mask" in chunk:
            legal_sl = actions_legal_mask(
                acts_sl,
                chunk["type_mask"],
                chunk["slot_mask"],
                chunk["tile_mask"],
            )
            valid_sl = valid_sl & legal_sl
            acts_sl = np.where(legal_sl, acts_sl, ACTION_WAIT)
        dones_sl = _pad1d(done_arr[t0:t1], 1.0, np.float32)
        rets_sl = _pad1d(returns[t0:t1], 0.0, np.float32)
        out_sl = _pad1d(outcomes_ep[t0:t1], 0.5, np.float32)
        w_sl = _pad1d(sw_sl, 0.0, np.float32)
        vm_sl = _pad1d(val_mask_ep[t0:t1], 0.0, np.float32)
        pv_sl = _pad1d(
            val_mask_ep[t0:t1] if has_priv else np.zeros(cur_len, dtype=np.float32),
            0.0,
            np.float32,
        )

        is_play = valid_sl & (acts_sl >= ACTION_PLAY_CARD) & (acts_sl < FIRST_ABILITY_ACTION)
        is_spell = np.zeros(sl, dtype=bool)
        is_eq = np.zeros(sl, dtype=bool)
        is_wb = np.zeros(sl, dtype=bool)
        is_ab = np.zeros(sl, dtype=bool)
        if np.any(is_play):
            p_idx = np.flatnonzero(is_play)
            slots = np.clip((acts_sl[p_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1)
            cids = np.clip(chunk["hand_ids"][p_idx, slots], 0, n_vocab - 1)
            is_spell[p_idx] = is_spell_lut[cids]
            is_eq[p_idx] = is_eq_lut[cids]
            is_wb[p_idx] = is_bldg_lut[cids] | is_wincon_lut[cids]
            is_ab[p_idx] = is_ability_lut[cids]
        # Champion/Hero ability activations (actions 2305, 2306) also tag as ability plays
        is_ab |= valid_sl & (acts_sl >= FIRST_ABILITY_ACTION)

        chunk["actions"] = acts_sl
        chunk["dones"] = dones_sl
        chunk["valid"] = valid_sl
        chunk["returns"] = rets_sl
        chunk["outcomes"] = out_sl
        chunk["sample_weight"] = w_sl
        chunk["value_mask"] = vm_sl
        chunk["priv_valid"] = pv_sl
        chunk["is_spell_play"] = is_spell
        chunk["is_eq_play"] = is_eq
        chunk["is_wincon_bldg_play"] = is_wb
        chunk["is_ability_play"] = is_ab
        chunks.append(chunk)
    return chunks


def _pack_shard(chunks: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    if not chunks:
        raise ValueError("Cannot pack empty chunk list into shard")
    all_keys = sorted({k for ch in chunks for k in ch.keys()})
    # Determine template shapes/dtypes from chunks containing each key
    templates: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    for k in all_keys:
        for ch in chunks:
            if k in ch:
                arr = np.asarray(ch[k])
                templates[k] = (arr.shape, arr.dtype)
                break
    shard: dict[str, torch.Tensor] = {}
    n_c = len(chunks)
    for k in all_keys:
        shp, dt = templates[k]
        stacked = np.zeros((n_c, *shp), dtype=dt)
        for i, ch in enumerate(chunks):
            if k in ch:
                stacked[i] = ch[k]
        shard[k] = torch.from_numpy(stacked)
    return shard


def _convert_micro_drills(
    raw_drills: list[dict[str, np.ndarray]],
    sample_weight: float,
    template_priv: dict[str, tuple[tuple[int, ...], np.dtype]],
) -> list[dict[str, np.ndarray]]:
    out: list[dict[str, np.ndarray]] = []
    for ch in raw_drills:
        sl = int(ch["actions"].shape[0])
        c = dict(ch)
        c["returns"] = np.zeros(sl, dtype=np.float32)
        c["outcomes"] = np.full(sl, 0.5, dtype=np.float32)
        c["sample_weight"] = np.where(c["valid"], np.float32(sample_weight), np.float32(0.0))
        c["value_mask"] = np.zeros(sl, dtype=np.float32)
        c["priv_valid"] = np.zeros(sl, dtype=np.float32)
        for pk, (pshp, pdt) in template_priv.items():
            if pk not in c:
                c[pk] = np.zeros(pshp, dtype=pdt)
        out.append(c)
    return out


def _neural_lookahead_candidates(
    student_model: DilatedResNetGRU,
    obs_s: np.ndarray,
    mask_s: np.ndarray,
    hx_step: torch.Tensor,
    la_encoder: ObsEncoder,
    teacher_d0: Any,
    rng: np.random.Generator,
    *,
    orig_act: int,
    max_candidates: int,
    ab_cmd_idx: np.ndarray,
    ab_slots: int,
    ab_cooldown_flags: tuple[bool, bool],
) -> list[int]:
    """Propose deduplicated legal candidates including orig, WAIT, per-slot best tiles, and d0."""
    cands: list[int] = []
    seen: set[int] = set()

    def _push(act: int, *, allow_ab_on_cd: bool = False) -> None:
        a = int(act)
        if a in seen or a < 0 or a >= len(mask_s) or not bool(mask_s[a]):
            return
        if a >= FIRST_ABILITY_ACTION:
            ab_k = a - FIRST_ABILITY_ACTION
            if ab_k < ab_slots and int(obs_s[ab_cmd_idx[ab_k]]) > 0:
                return
            if (not allow_ab_on_cd) and ab_k < len(ab_cooldown_flags) and ab_cooldown_flags[ab_k]:
                return
        seen.add(a)
        cands.append(a)

    # Candidate 0 MUST be the original action (if legal) so we can measure improvement margin
    _push(orig_act, allow_ab_on_cd=True)
    _push(ACTION_WAIT)

    la_encoder.reset_trackers()
    enc_1 = la_encoder.encode_batch(obs_s, mask_s, stream_ids=np.asarray([0], dtype=np.int64))
    with torch.no_grad():
        dist, _, _, _ = student_model.forward_step(
            enc_1.to_torch(torch.device("cpu")), hx_step, include_critic_full=False
        )
        greedy_a = int(student_model.action_head.greedy(dist)[0].item())
        _push(greedy_a)
        tl_logits = dist.tile_logits[0]  # (4, NUM_TILES)
        tl_mask = dist.tile_mask[0]
        sl_mask = dist.slot_mask[0]
        for sl in range(HAND_SLOTS):
            if len(cands) >= max_candidates:
                break
            if bool(sl_mask[sl]) and bool(tl_mask[sl].any()):
                masked_tl = tl_logits[sl].masked_fill(~tl_mask[sl], -1e9)
                best_tl = int(torch.argmax(masked_tl).item())
                _push(ACTION_PLAY_CARD + sl * NUM_TILES + best_tl)

    for k in range(ab_slots):
        if len(cands) >= max_candidates:
            break
        _push(FIRST_ABILITY_ACTION + k)

    if len(cands) < max_candidates and teacher_d0 is not None:
        for d0_act, _ in teacher_d0.propose_candidates(obs_s, mask_s, rng):
            if len(cands) >= max_candidates:
                break
            _push(int(d0_act))

    return cands[:max_candidates]


def _neural_lookahead_relabel(
    cfg: TPUExitConfig,
    vb: Any,
    scratch_vb: Any,
    la_encoder: ObsEncoder,
    student_model: DilatedResNetGRU,
    teacher_d0: Any,
    wave_eps: list[dict[str, Any]],
    relabel_reqs: list[tuple[int, str, int, int, int, str, np.ndarray, tuple[bool, bool]]],
    rng: np.random.Generator,
) -> int:
    """Relabel losing-episode pivotal steps via neural `v_full + p_win` 1-ply/d0-reply lookahead."""
    from sim.crforge_snapshot import SnapshotManager

    if not relabel_reqs:
        return 0
    s = vb.schema
    batch_envs = int(vb.observations.shape[0])
    scratch_cap = int(scratch_vb.count)
    winner_idx = int(s.info["winner"])
    fault_idx = int(s.info["fault"])
    ab_cmd_idx = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)
    ab_slots = min(s.ability_slots, len(ab_cmd_idx))
    n_steps = max(1, int(cfg.relabel_horizon_ticks) // max(1, int(cfg.decision_ticks)))
    max_cands = max(2, min(int(cfg.relabel_max_candidates), scratch_cap))
    relabeled = 0

    for rs in range(0, len(relabel_reqs), batch_envs):
        sub_reqs = relabel_reqs[rs : rs + batch_envs]
        n_sub = len(sub_reqs)
        slots_arr = list(range(n_sub))
        SnapshotManager.resync_batch_from_replays(
            vb,
            slots_arr,
            [r[1] for r in sub_reqs],
            [r[2] for r in sub_reqs],
        )

        # Build candidates per request & evaluate in batches fitting `scratch_vb.count`
        pending_items: list[
            tuple[int, int, int, int, np.ndarray, str, list[int], float]
        ] = []  # (slot_i, ep_i, step_i, seat, hx_np, opp_k, cands, phi_before)
        for slot_i, (ep_i, _, _, seat, step_i, opp_k, hx_np, ab_cd) in enumerate(sub_reqs):
            obs_s = vb.observations[slot_i, seat]
            mask_s = vb.masks[slot_i, seat]
            hx_t = torch.from_numpy(hx_np.astype(np.float32)).view(1, 1, -1)
            orig_act = int(wave_eps[ep_i]["actions"][step_i])
            cands = _neural_lookahead_candidates(
                student_model,
                obs_s,
                mask_s,
                hx_t,
                la_encoder,
                teacher_d0,
                rng,
                orig_act=orig_act,
                max_candidates=max_cands,
                ab_cmd_idx=ab_cmd_idx,
                ab_slots=ab_slots,
                ab_cooldown_flags=ab_cd,
            )
            if len(cands) < 2:
                continue
            phi_b = float(tower_hp_potential(s, obs_s))
            pending_items.append((slot_i, ep_i, step_i, seat, hx_np, opp_k, cands, phi_b))

        # Pack pending items into `scratch_vb` waves up to `scratch_cap`
        idx_p = 0
        while idx_p < len(pending_items):
            batch_items: list[
                tuple[int, int, int, int, np.ndarray, str, list[int], float, int]
            ] = []
            used_slots = 0
            while idx_p < len(pending_items):
                item = pending_items[idx_p]
                c_len = len(item[6])
                if used_slots > 0 and used_slots + c_len > scratch_cap:
                    break
                start_sl = used_slots
                SnapshotManager.fork_exact(
                    vb, item[0], scratch_vb, list(range(start_sl, start_sl + c_len))
                )
                batch_items.append((*item, start_sl))
                used_slots += c_len
                idx_p += 1

            if used_slots == 0:
                break

            # Step scratch_vb for `n_steps` (capture early-done states before autoreset)
            slot_seat_map = np.zeros(used_slots, dtype=np.int32)
            for _, _, _, seat, _, _, cands, _, start_sl in batch_items:
                for c_off in range(len(cands)):
                    slot_seat_map[start_sl + c_off] = int(seat)
            slot_done = np.zeros(used_slots, dtype=bool)
            slot_fault = np.zeros(used_slots, dtype=np.int32)
            slot_winner = np.full(used_slots, -1, dtype=np.int32)
            slot_phi_done = np.zeros(used_slots, dtype=np.float32)

            for st_k in range(n_steps):
                scratch_vb.actions[:] = ACTION_WAIT
                if st_k == 0:
                    for _, _, _, seat, _, _, cands, _, start_sl in batch_items:
                        for c_off, cand_a in enumerate(cands):
                            scratch_vb.actions[start_sl + c_off, seat] = int(cand_a)
                elif st_k == 1 and bool(cfg.relabel_opp_d0_reply) and teacher_d0 is not None:
                    for _, _, _, seat, _, _, cands, _, start_sl in batch_items:
                        o_seat = 1 - int(seat)
                        for c_off in range(len(cands)):
                            sc_i = start_sl + c_off
                            if (not slot_done[sc_i]) and (not bool(scratch_vb.dones[sc_i])):
                                scratch_vb.actions[sc_i, o_seat] = int(
                                    teacher_d0(
                                        scratch_vb.observations[sc_i, o_seat],
                                        scratch_vb.masks[sc_i, o_seat],
                                        rng,
                                    )
                                )
                scratch_vb.step()
                for sc_i in range(used_slots):
                    if (not slot_done[sc_i]) and bool(scratch_vb.dones[sc_i]):
                        slot_done[sc_i] = True
                        slot_fault[sc_i] = int(scratch_vb.infos[sc_i, fault_idx])
                        slot_winner[sc_i] = int(scratch_vb.infos[sc_i, winner_idx])
                        slot_phi_done[sc_i] = float(
                            tower_hp_potential(
                                s, scratch_vb.observations[sc_i, int(slot_seat_map[sc_i])]
                            )
                        )

            # Collect non-faulted terminal/lookahead states; score early-done slots directly
            scores_by_item: dict[int, dict[int, float]] = {}
            eval_slots: list[int] = []
            eval_seats: list[int] = []
            eval_tiers: list[int] = []
            eval_hx: list[np.ndarray] = []
            eval_meta: list[tuple[int, int, float]] = []  # (item_idx, c_off, phi_before)
            for item_idx, (_, _, _, seat, hx_np, opp_k, cands, phi_b, start_sl) in enumerate(
                batch_items
            ):
                for c_off in range(len(cands)):
                    sc_i = start_sl + c_off
                    if slot_done[sc_i]:
                        if int(slot_fault[sc_i]) != 0:
                            continue
                        w = int(slot_winner[sc_i])
                        sc_val = (
                            2.0
                            if w == int(seat)
                            else (-2.0 if w == (1 - int(seat)) else 0.25 * float(slot_phi_done[sc_i]))
                        )
                        scores_by_item.setdefault(item_idx, {})[c_off] = float(sc_val)
                        continue
                    if int(scratch_vb.infos[sc_i, fault_idx]) != 0:
                        continue
                    eval_slots.append(sc_i)
                    eval_seats.append(int(seat))
                    eval_tiers.append(encode_opp_tier(opp_k))
                    eval_hx.append(hx_np.astype(np.float32))
                    eval_meta.append((item_idx, c_off, phi_b))

            if eval_slots:
                sl_np = np.asarray(eval_slots, dtype=np.int64)
                st_np = np.asarray(eval_seats, dtype=np.int64)
                tr_np = np.asarray(eval_tiers, dtype=np.int64)
                la_encoder.reset_trackers()
                enc_la = la_encoder.encode_batch(
                    scratch_vb.observations[sl_np, st_np],
                    scratch_vb.masks[sl_np, st_np],
                    opp_obs=scratch_vb.observations[sl_np, 1 - st_np],
                    opp_tier=tr_np,
                    stream_ids=np.arange(len(eval_slots), dtype=np.int64),
                )
                hx_la = torch.from_numpy(np.stack(eval_hx, axis=0)).unsqueeze(0)
                with torch.no_grad():
                    _, vo_la, vf_la, _ = student_model.forward_step(
                        enc_la.to_torch(torch.device("cpu")), hx_la, include_critic_full=True
                    )
                    p_win_np = student_model.last_p_win().detach().cpu().numpy()
                    v_np = (vf_la if vf_la is not None else vo_la).detach().cpu().numpy()

                for r_i, (item_idx, c_off, phi_b) in enumerate(eval_meta):
                    sc_i = eval_slots[r_i]
                    seat = eval_seats[r_i]
                    phi_a = float(tower_hp_potential(s, scratch_vb.observations[sc_i, seat]))
                    if bool(scratch_vb.dones[sc_i]):
                        w = int(scratch_vb.infos[sc_i, winner_idx])
                        sc_val = (
                            2.0 if w == seat else (-2.0 if w == (1 - seat) else 0.25 * phi_a)
                        )
                    else:
                        sc_val = (
                            0.5 * float(v_np[r_i])
                            + 0.5 * (2.0 * float(p_win_np[r_i]) - 1.0)
                            + 0.15 * (phi_a - phi_b)
                        )
                    scores_by_item.setdefault(item_idx, {})[c_off] = float(sc_val)

            margin = float(cfg.relabel_min_margin)
            for item_idx, (_, ep_i, step_i, _, _, _, cands, _, _) in enumerate(batch_items):
                cand_scores = scores_by_item.get(item_idx)
                if not cand_scores:
                    continue
                best_off = max(cand_scores.keys(), key=lambda off: cand_scores[off])
                orig_off = 0 if int(cands[0]) == int(wave_eps[ep_i]["actions"][step_i]) else -1
                if orig_off >= 0 and orig_off in cand_scores:
                    if cand_scores[best_off] < cand_scores[orig_off] + margin:
                        continue
                best_act = int(cands[best_off])
                if best_act != int(wave_eps[ep_i]["actions"][step_i]):
                    wave_eps[ep_i]["actions"][step_i] = best_act
                    wave_eps[ep_i]["sample_weight"][step_i] = float(cfg.relabel_sample_weight)
                    relabeled += 1

    return relabeled


def _collect_and_relabel_episodes(
    cfg: TPUExitConfig,
    vb: Any,
    encoder: ObsEncoder,
    card_stats: CardStatsTable,
    *,
    num_episodes: int,
    opp_mix: dict[str, float],
    student_model: DilatedResNetGRU | None,
    snap_states: list[dict[str, torch.Tensor]],
    fl_opp: Any | None,
    fl_cat: Any | None,
    teacher_d0: Any,
    teacher_d1: Any | None,
    scripted_bot: Any,
    seed: int,
    is_bc_round: bool,
    scratch_vb: Any | None = None,
    la_encoder: ObsEncoder | None = None,
    deck_ema_wr: dict[str, float] | None = None,
) -> tuple[list[dict[str, np.ndarray]], dict[str, float]]:
    """Collect multi-deck + multi-tower-troop episodes & ExIt relabel losing Everlight states."""
    from crforge_env import SideSetup

    from eval.gauntlet import has_hand_pending_wakeup
    from sim.crforge_snapshot import SnapshotManager

    rng = np.random.default_rng(int(seed))
    s = vb.schema
    vocab = vb.vocabulary
    batch_envs = int(vb.observations.shape[0])
    use_chain = 0 < int(cfg.fast_chain_ticks) < int(cfg.decision_ticks)
    sub_steps = max(
        1,
        int(cfg.decision_ticks)
        // max(1, int(cfg.fast_chain_ticks if use_chain else cfg.decision_ticks)),
    )
    max_ch = min(max(1, int(cfg.max_fast_chain)), sub_steps)
    ab_unit_idx = np.asarray(s.header["ability_unit"], dtype=np.int64)
    ab_cmd_idx = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)
    ab_slots = min(s.ability_slots, len(ab_cmd_idx))
    hand_pending_idx = np.asarray(s.header["hand_pending"], dtype=np.int64)
    elixir_idx = int(s.header["elixir"][0])
    elixir_scale = float(s.scales.get("elixir_scale", 10_000))
    full_bar_ms_idx = int(s.header["full_bar_ms"][0])
    play_open_idx = int(s.header["play_open_in_ticks"][0])
    own_l_idx, own_r_idx = int(s.header["own_left_hp"][0]), int(s.header["own_right_hp"][0])
    tick_idx = int(s.header["tick"][0])
    winner_idx = int(s.info["winner"])
    fault_idx = int(s.info["fault"])
    trunc_idx = int(s.info["truncated"])
    dt_ticks = int(cfg.fast_chain_ticks) if use_chain else int(cfg.decision_ticks)
    dt_ms_step = float(dt_ticks * s.scales.get("ms_per_tick", 50))

    names = [k for k, v in opp_mix.items() if float(v) > 0.0]
    probs = np.asarray([float(opp_mix[k]) for k in names], dtype=np.float64)
    probs /= probs.sum()

    snap_model: DilatedResNetGRU | None = None
    if snap_states and student_model is not None:
        snap_model = DilatedResNetGRU(encoder.card_stats_matrix, student_model.config)
        snap_model.eval()

    shaper = RewardShaper(s, batch_envs, cfg.reward)
    ab_min_ticks = int(cfg.ability_retrigger_min_ticks)
    gru_dim = int(student_model.config.gru_dim) if student_model is not None else int(
        cfg.model.gru_dim
    )

    all_chunks: list[dict[str, np.ndarray]] = []
    wins = 0
    total_eps = 0
    relabel_picks_total = 0
    el_distilled_eps = 0
    distill_el_winners = (
        (not is_bc_round)
        and fl_opp is not None
        and float(cfg.everlight_winner_distill_weight) > 0.0
        and int(cfg.everlight_winner_max_per_round) > 0
    )

    for wave_start in range(0, int(num_episodes), batch_envs):
        n_wave = min(batch_envs, int(num_episodes) - wave_start)
        wave_rngs = [
            np.random.default_rng(int(seed) + wave_start * 31 + i) for i in range(batch_envs)
        ]
        seeds_l: list[int] = []
        d0_l, d1_l, sl0_l, sl1_l, st0_l, st1_l = [], [], [], [], [], []
        own_seats = np.zeros(batch_envs, dtype=np.int32)
        own_kinds: list[str] = []
        opp_kinds: list[str] = []
        opp_deck_names: list[str] = []

        for i in range(batch_envs):
            ep_id = wave_start + (i if i < n_wave else 0)
            c_seat = ep_id % 2
            own_seats[i] = c_seat
            seeds_l.append(int(seed) + ep_id * 17 + 1)
            ok = str(rng.choice(names, p=probs))
            if ok == "everlight" and (fl_opp is None or fl_cat is None):
                ok = "search_d1" if teacher_d1 is not None else "scripted"
            if ok == "self_snapshot" and (snap_model is None or not snap_states):
                ok = "search_d1" if teacher_d1 is not None else "scripted"
            opp_kinds.append(ok)
            own_kinds.append(
                "teacher_d1"
                if (
                    is_bc_round
                    and float(rng.random()) < float(cfg.bc_d1_prob)
                    and teacher_d1 is not None
                )
                else ("teacher_d0" if is_bc_round else "student")
            )

            own_deck = _sample_deck_and_tower(cfg, rng)
            opp_deck = _sample_deck_and_tower(
                cfg,
                rng,
                deck_ema_wr=deck_ema_wr,
                use_pfsp=(not is_bc_round) and bool(cfg.meta_deck_pfsp_enabled),
            )
            opp_deck_names.append(opp_deck.name if opp_deck.name != HOG_26_EQ.name else "")
            if c_seat == 0:
                d0_l.append(list(own_deck.cards))
                sl0_l.append(list(own_deck.slots))
                st0_l.append(SideSetup(towers=own_deck.tower_troop))
                d1_l.append(list(opp_deck.cards))
                sl1_l.append(list(opp_deck.slots))
                st1_l.append(SideSetup(towers=opp_deck.tower_troop))
            else:
                d0_l.append(list(opp_deck.cards))
                sl0_l.append(list(opp_deck.slots))
                st0_l.append(SideSetup(towers=opp_deck.tower_troop))
                d1_l.append(list(own_deck.cards))
                sl1_l.append(list(own_deck.slots))
                st1_l.append(SideSetup(towers=own_deck.tower_troop))

        encoder.reset_trackers()
        vb.reset(seeds_l, d0_l, d1_l, slots0=sl0_l, slots1=sl1_l, setup0=st0_l, setup1=st1_l)
        shaper.reset(vb.observations)
        if snap_model is not None and snap_states:
            st_pick = snap_states[int(rng.integers(len(snap_states)))]
            snap_model.load_state_dict_compat(st_pick, zero_init_new_branches=True)
            snap_model.eval()

        hx_stud = (
            student_model.init_hidden(batch_envs, torch.device("cpu"))
            if student_model is not None
            else None
        )
        hx_snap = (
            snap_model.init_hidden(batch_envs, torch.device("cpu"))
            if snap_model is not None
            else None
        )

        done_ep = np.zeros(batch_envs, dtype=bool)
        done_ep[n_wave:] = True
        fl_adapters: dict[int, Any] = {}
        if fl_opp is not None and fl_cat is not None:
            from teachers.fl_royale_adapter import CrforgeToFirstLightAdapter

            for i in range(n_wave):
                if opp_kinds[i] != "everlight":
                    continue
                o_seat = 1 - int(own_seats[i])
                ad = CrforgeToFirstLightAdapter(
                    fl_cat,
                    s,
                    vocab,
                    seat=o_seat,
                    own_deck=d0_l[i] if o_seat == 0 else d1_l[i],
                    own_slots=sl0_l[i] if o_seat == 0 else sl1_l[i],
                    enemy_deck=d1_l[i] if o_seat == 0 else d0_l[i],
                    enemy_slots=sl1_l[i] if o_seat == 0 else sl0_l[i],
                    own_tower_troop=st0_l[i].towers if o_seat == 0 else st1_l[i].towers,
                    enemy_tower_troop=st1_l[i].towers if o_seat == 0 else st0_l[i].towers,
                    episode_id=f"exit_{seed}_{wave_start + i}",
                    seed=int(seed) + wave_start + i,
                )
                fl_adapters[i] = ad
                fl_opp.start_session(
                    f"exit_{i}", ad, vb.observations[i, o_seat], vb.masks[i, o_seat]
                )

        # Per-env buffers
        obs_bufs: list[dict[str, list[np.ndarray]]] = [{} for _ in range(batch_envs)]
        ep_ticks: list[list[int]] = [[] for _ in range(batch_envs)]
        ep_acts: list[list[int]] = [[] for _ in range(batch_envs)]
        ep_valid: list[list[bool]] = [[] for _ in range(batch_envs)]
        ep_rew: list[list[float]] = [[] for _ in range(batch_envs)]
        ep_dt: list[list[int]] = [[] for _ in range(batch_envs)]
        ep_dones: list[list[float]] = [[] for _ in range(batch_envs)]
        ep_scores: list[list[float]] = [[] for _ in range(batch_envs)]
        ep_hx: list[list[np.ndarray]] = [[] for _ in range(batch_envs)]
        ep_ab_cd: list[list[tuple[bool, bool]]] = [[] for _ in range(batch_envs)]
        open_step = [-1 for _ in range(batch_envs)]
        obs_keys_recorded: list[str] = []

        opp_obs_bufs: list[dict[str, list[np.ndarray]]] = [{} for _ in range(batch_envs)]
        opp_ep_acts: list[list[int]] = [[] for _ in range(batch_envs)]
        opp_ep_valid: list[list[bool]] = [[] for _ in range(batch_envs)]
        opp_ep_rew: list[list[float]] = [[] for _ in range(batch_envs)]
        opp_ep_dt: list[list[int]] = [[] for _ in range(batch_envs)]
        opp_ep_dones: list[list[float]] = [[] for _ in range(batch_envs)]
        opp_open_step = [-1 for _ in range(batch_envs)]

        last_ab_tick = np.full((batch_envs, 2, 2), -10_000, dtype=np.int32)
        last_ab_unit = np.full((batch_envs, 2, 2), -1, dtype=np.int32)
        prev_elixir = vb.observations[:, :, elixir_idx].astype(np.float32) / elixir_scale
        prev_full_bar_ms = np.maximum(
            1.0, vb.observations[:, :, full_bar_ms_idx].astype(np.float32)
        )
        prev_play_open = vb.observations[:, :, play_open_idx].astype(np.int32)

        last_nw = np.zeros(batch_envs, dtype=bool)
        chain_cnt = np.zeros(batch_envs, dtype=np.int32)
        prev_hand_pending = np.zeros((batch_envs, HAND_SLOTS), dtype=bool)
        prev_towers = [
            float(
                vb.observations[i, int(own_seats[i]), own_l_idx]
                + vb.observations[i, int(own_seats[i]), own_r_idx]
            )
            for i in range(batch_envs)
        ]
        use_neural_la = (
            str(cfg.relabel_mode).strip().lower() == "neural_lookahead"
            and student_model is not None
            and scratch_vb is not None
            and la_encoder is not None
        )
        ep_fault = [0 for _ in range(batch_envs)]
        ep_winner = [-1 for _ in range(batch_envs)]
        ep_replay = ["" for _ in range(batch_envs)]

        try:
            max_outer = 900
            for _step in range(max_outer):
                if bool(done_ep[:n_wave].all()):
                    break
                for sub in range(sub_steps):
                    if bool(done_ep[:n_wave].all()):
                        break
                    active = np.flatnonzero(~done_ep)
                    full_a = np.zeros((batch_envs, 2), dtype=np.int32)

                    wake_by_pending: set[int] = set()
                    if sub == 0:
                        chain_cnt[active] = 0
                        last_nw[active] = False
                        for i in active:
                            prev_hand_pending[i] = (
                                vb.observations[i, int(own_seats[i]), hand_pending_idx] > 0
                            )
                        act_mask = np.ones(len(active), dtype=bool)
                    elif use_chain:
                        keep: list[bool] = []
                        for i in active:
                            c_seat = int(own_seats[i])
                            cur_hp = vb.observations[i, c_seat, hand_pending_idx] > 0
                            pending_wake = (
                                bool(cfg.hand_pending_wakeup)
                                and chain_cnt[i] < max_ch
                                and has_hand_pending_wakeup(
                                    prev_hand_pending[i], cur_hp, vb.masks[i, c_seat]
                                )
                            )
                            chain_wake = (
                                last_nw[i]
                                and chain_cnt[i] < max_ch
                                and _has_non_pending_fast_chain(
                                    vb.observations[i, c_seat],
                                    vb.masks[i, c_seat],
                                    ab_cmd_idx,
                                    ab_slots,
                                )
                            )
                            prev_hand_pending[i] = cur_hp
                            if pending_wake or chain_wake:
                                keep.append(True)
                                if pending_wake:
                                    wake_by_pending.add(int(i))
                            else:
                                keep.append(False)
                                last_nw[i] = False
                        act_mask = np.asarray(keep, dtype=bool)
                    else:
                        act_mask = np.zeros(len(active), dtype=bool)

                    deciders = active[act_mask]
                    # Encode full batch_envs so TowerResourceTracker stays aligned per slot
                    all_idx = np.arange(batch_envs, dtype=np.int64)
                    all_tiers = np.asarray(
                        [encode_opp_tier(ok) for ok in opp_kinds], dtype=np.int64
                    )
                    enc_all = encoder.encode_batch(
                        vb.observations[all_idx, own_seats],
                        vb.masks[all_idx, own_seats],
                        opp_obs=vb.observations[all_idx, 1 - own_seats],
                        opp_tier=all_tiers,
                        stream_ids=all_idx * 2 + own_seats,
                    )
                    if not obs_keys_recorded:
                        obs_keys_recorded = [
                            k for k in vars(enc_all).keys() if getattr(enc_all, k) is not None
                        ]
                        for b in range(batch_envs):
                            obs_bufs[b] = {k: [] for k in obs_keys_recorded}
                            opp_obs_bufs[b] = {k: [] for k in obs_keys_recorded}

                    # Opponent actions on sub == 0
                    if sub == 0:
                        enc_el_opp = None
                        if distill_el_winners and any(
                            opp_kinds[int(i)] == "everlight" for i in active
                        ):
                            opp_seats_all = 1 - own_seats
                            enc_el_opp = encoder.encode_batch(
                                vb.observations[all_idx, opp_seats_all],
                                vb.masks[all_idx, opp_seats_all],
                                opp_obs=vb.observations[all_idx, own_seats],
                                opp_tier=np.zeros(batch_envs, dtype=np.int64),
                                stream_ids=all_idx * 2 + opp_seats_all,
                            )

                        fl_batch_items = [
                            (
                                f"exit_{int(i)}",
                                fl_adapters[int(i)],
                                vb.observations[int(i), 1 - int(own_seats[int(i)])],
                                vb.masks[int(i), 1 - int(own_seats[int(i)])],
                            )
                            for i in active
                            if opp_kinds[int(i)] == "everlight"
                        ]
                        if fl_batch_items and fl_opp is not None:
                            fl_acts = fl_opp.step_batch(fl_batch_items, sample=False)
                            for (sid, _, _, _), av in zip(fl_batch_items, fl_acts, strict=True):
                                ei = int(sid.split("_")[1])
                                full_a[ei, 1 - int(own_seats[ei])] = int(av)
                                if enc_el_opp is not None:
                                    for k in obs_keys_recorded:
                                        opp_obs_bufs[ei][k].append(
                                            np.asarray(getattr(enc_el_opp, k)[ei])
                                        )
                                    opp_ep_acts[ei].append(int(av))
                                    opp_ep_valid[ei].append(True)
                                    opp_ep_rew[ei].append(0.0)
                                    opp_ep_dt[ei].append(0)
                                    opp_ep_dones[ei].append(0.0)
                                    opp_open_step[ei] = len(opp_ep_acts[ei]) - 1

                        d1_opp_envs = [
                            int(i)
                            for i in active
                            if opp_kinds[int(i)] == "search_d1" and teacher_d1 is not None
                        ]
                        if d1_opp_envs and teacher_d1 is not None:
                            d1_arr = np.asarray(d1_opp_envs, dtype=np.int64)
                            d1_seats = 1 - own_seats[d1_arr]
                            d1_a = teacher_d1.act_batch(vb, d1_arr, d1_seats, rng)
                            for ei, av in zip(d1_opp_envs, d1_a, strict=True):
                                full_a[ei, 1 - int(own_seats[ei])] = int(av)

                        snap_opp_envs = [
                            int(i)
                            for i in active
                            if opp_kinds[int(i)] == "self_snapshot" and snap_model is not None
                        ]
                        if snap_opp_envs and snap_model is not None and hx_snap is not None:
                            opp_seats_all = 1 - own_seats
                            enc_opp = encoder.encode_batch(
                                vb.observations[all_idx, opp_seats_all],
                                vb.masks[all_idx, opp_seats_all],
                                stream_ids=all_idx * 2 + opp_seats_all,
                            )
                            s_acts, next_hx_snap = _batch_greedy_actions(
                                snap_model, enc_opp, hx_snap, rng, sample_eps=0.10
                            )
                            hx_snap = next_hx_snap
                            for ei in snap_opp_envs:
                                full_a[ei, 1 - int(own_seats[ei])] = int(s_acts[ei])

                        for ei in active:
                            ok = opp_kinds[int(ei)]
                            o_seat = 1 - int(own_seats[ei])
                            if ok == "scripted":
                                full_a[ei, o_seat] = int(
                                    scripted_bot(
                                        vb.observations[ei, o_seat],
                                        vb.masks[ei, o_seat],
                                        wave_rngs[ei],
                                    )
                                )
                            elif ok == "search_d0":
                                full_a[ei, o_seat] = int(
                                    teacher_d0(
                                        vb.observations[ei, o_seat],
                                        vb.masks[ei, o_seat],
                                        wave_rngs[ei],
                                    )
                                )

                    # Own actions
                    if len(deciders) > 0:
                        hx_before_step = (
                            hx_stud.squeeze(0).detach().cpu().numpy().astype(np.float16)
                            if hx_stud is not None
                            else np.zeros((batch_envs, gru_dim), dtype=np.float16)
                        )
                        stud_acts: np.ndarray | None = None
                        if (
                            student_model is not None
                            and hx_stud is not None
                            and any(own_kinds[int(i)] == "student" for i in deciders)
                        ):
                            stud_acts, next_hx_stud = _batch_greedy_actions(
                                student_model, enc_all, hx_stud, rng, sample_eps=0.05
                            )
                            hx_stud = next_hx_stud

                        d1_own_envs = [
                            int(i)
                            for i in deciders
                            if own_kinds[int(i)] == "teacher_d1" and teacher_d1 is not None
                        ]
                        d1_own_map: dict[int, int] = {}
                        if d1_own_envs and teacher_d1 is not None:
                            d1_arr = np.asarray(d1_own_envs, dtype=np.int64)
                            d1_acts = teacher_d1.act_batch(vb, d1_arr, own_seats[d1_arr], rng)
                            d1_own_map = {
                                ei: int(av) for ei, av in zip(d1_own_envs, d1_acts, strict=True)
                            }

                        for i in deciders:
                            ei = int(i)
                            c_seat = int(own_seats[ei])
                            if ei in d1_own_map:
                                act_i = d1_own_map[ei]
                            elif own_kinds[ei] == "teacher_d0":
                                act_i = int(
                                    teacher_d0(
                                        vb.observations[ei, c_seat],
                                        vb.masks[ei, c_seat],
                                        wave_rngs[ei],
                                    )
                                )
                            else:
                                assert stud_acts is not None
                                act_i = int(stud_acts[ei])

                            full_a[ei, c_seat] = act_i
                            for k in obs_keys_recorded:
                                obs_bufs[ei][k].append(np.asarray(getattr(enc_all, k)[ei]))
                            cur_t = int(vb.observations[ei, c_seat, tick_idx])
                            ab_cd_pair = []
                            for ab_k in range(2):
                                if ab_k < ab_slots:
                                    cu = int(vb.observations[ei, c_seat, ab_unit_idx[ab_k]])
                                    dt_ab = cur_t - int(last_ab_tick[ei, c_seat, ab_k])
                                    on_cd = dt_ab <= ab_min_ticks and (
                                        cu <= 0 or cu == int(last_ab_unit[ei, c_seat, ab_k])
                                    )
                                    ab_cd_pair.append(bool(on_cd))
                                else:
                                    ab_cd_pair.append(False)
                            elx = float(vb.observations[ei, c_seat, elixir_idx]) / elixir_scale
                            cur_tw = float(
                                vb.observations[ei, c_seat, own_l_idx]
                                + vb.observations[ei, c_seat, own_r_idx]
                            )
                            tw_drop = max(0.0, prev_towers[ei] - cur_tw)
                            prev_towers[ei] = cur_tw
                            # Pivotal heuristic for ExIt relabeling
                            piv_score = (
                                (2.0 if elx >= 6.0 else 0.0)
                                + (2.5 if tw_drop > 0.0 else 0.0)
                                + (
                                    1.0
                                    if bool(vb.masks[ei, c_seat, 1:FIRST_ABILITY_ACTION].any())
                                    else -5.0
                                )
                                + (0.002 * min(cur_t, 2400))
                            )
                            ep_ticks[ei].append(cur_t)
                            ep_acts[ei].append(act_i)
                            ep_valid[ei].append(True)
                            ep_rew[ei].append(0.0)
                            ep_dt[ei].append(0)
                            ep_dones[ei].append(0.0)
                            ep_scores[ei].append(piv_score)
                            ep_hx[ei].append(hx_before_step[ei])
                            ep_ab_cd[ei].append((ab_cd_pair[0], ab_cd_pair[1]))
                            open_step[ei] = len(ep_acts[ei]) - 1
                            if act_i != ACTION_WAIT:
                                last_nw[ei] = True
                                chain_cnt[ei] += 1
                            else:
                                last_nw[ei] = False
                                if ei in wake_by_pending:
                                    chain_cnt[ei] += 1

                    ab_ret_arr = np.zeros((batch_envs, 2), dtype=np.float32)
                    for ei in active:
                        ei_i = int(ei)
                        for s_i in (0, 1):
                            a_si = int(full_a[ei_i, s_i])
                            if a_si >= FIRST_ABILITY_ACTION:
                                ab_k = a_si - FIRST_ABILITY_ACTION
                                if 0 <= ab_k < ab_slots:
                                    ct = int(vb.observations[ei_i, s_i, tick_idx])
                                    cu = int(vb.observations[ei_i, s_i, ab_unit_idx[ab_k]])
                                    cmd_t = int(vb.observations[ei_i, s_i, ab_cmd_idx[ab_k]])
                                    if cmd_t > 0 or (
                                        (ct - int(last_ab_tick[ei_i, s_i, ab_k])) <= ab_min_ticks
                                        and (cu <= 0 or cu == int(last_ab_unit[ei_i, s_i, ab_k]))
                                    ):
                                        ab_ret_arr[ei_i, s_i] = 1.0
                                    last_ab_tick[ei_i, s_i, ab_k] = ct
                                    last_ab_unit[ei_i, s_i, ab_k] = cu

                    vb.actions[:] = full_a
                    vb.step()
                    cur_elixir = (
                        vb.observations[:, :, elixir_idx].astype(np.float32) / elixir_scale
                    )
                    expected_regen = (10.0 * dt_ms_step) / np.maximum(1.0, prev_full_bar_ms)
                    valid_step_2 = (~done_ep)[:, None] & (~vb.dones[:, None])
                    can_leak = (
                        valid_step_2
                        & (prev_play_open == 0)
                        & (prev_elixir >= 9.95)
                        & (cur_elixir >= 9.99)
                        & (cur_elixir >= prev_elixir)
                    )
                    elix_leaked = np.where(
                        can_leak,
                        np.minimum(
                            expected_regen,
                            np.maximum(0.0, prev_elixir + expected_regen - 10.0),
                        ),
                        0.0,
                    ).astype(np.float32)
                    unilat_leaked = np.where(
                        can_leak & (~can_leak[:, ::-1]),
                        elix_leaked,
                        0.0,
                    ).astype(np.float32)
                    prev_elixir = cur_elixir
                    prev_full_bar_ms = np.maximum(
                        1.0, vb.observations[:, :, full_bar_ms_idx].astype(np.float32)
                    )
                    prev_play_open = vb.observations[:, :, play_open_idx].astype(np.int32)
                    shaped, _ = shaper.step(
                        vb.observations,
                        vb.rewards,
                        vb.dones,
                        vb.infos[:, trunc_idx].astype(bool),
                        vb.infos[:, fault_idx].astype(np.int32),
                        np.zeros(batch_envs, dtype=bool),
                        elix_leaked,
                        np.zeros((batch_envs, 2), dtype=bool),
                        ab_retrigger=ab_ret_arr,
                        unilateral_elixir_leaked=unilat_leaked,
                    )
                    for i in active:
                        ei = int(i)
                        idx = open_step[ei]
                        c_seat = int(own_seats[ei])
                        o_seat = 1 - c_seat
                        if idx >= 0:
                            ep_rew[ei][idx] += float(shaped[ei, c_seat])
                            ep_dt[ei][idx] += dt_ticks
                        o_idx = opp_open_step[ei]
                        if o_idx >= 0:
                            opp_ep_rew[ei][o_idx] += float(shaped[ei, o_seat])
                            opp_ep_dt[ei][o_idx] += dt_ticks
                        if bool(vb.dones[ei]):
                            ep_fault[ei] = int(vb.infos[ei, fault_idx])
                            ep_winner[ei] = int(vb.infos[ei, winner_idx])
                            if (
                                (not is_bc_round)
                                and ep_fault[ei] == 0
                                and ep_winner[ei] != c_seat
                                and opp_kinds[ei] in ("everlight", "search_d1")
                                and (use_neural_la or teacher_d1 is not None)
                            ):
                                try:
                                    ep_replay[ei] = SnapshotManager.export_replay(vb, ei)
                                except Exception:
                                    ep_replay[ei] = ""
                            if idx >= 0:
                                ep_dones[ei][idx] = 1.0
                            if o_idx >= 0:
                                opp_ep_dones[ei][o_idx] = 1.0
                            done_ep[ei] = True
                            last_nw[ei] = False
                            chain_cnt[ei] = 0
                            prev_hand_pending[ei] = False
                            if fl_opp is not None and opp_kinds[ei] == "everlight":
                                fl_opp.end_session(f"exit_{ei}")
        finally:
            if fl_opp is not None:
                for i in range(n_wave):
                    if opp_kinds[i] == "everlight":
                        fl_opp.end_session(f"exit_{i}")

        # Package episodes & collect pivotal states from losing Everlight games for relabeling
        wave_eps: list[dict[str, Any]] = []
        relabel_reqs: list[
            tuple[int, str, int, int, int, str, np.ndarray, tuple[bool, bool]]
        ] = []
        for i in range(n_wave):
            c_seat = int(own_seats[i])
            if not done_ep[i]:
                ep_fault[i] = int(vb.infos[i, fault_idx])
                ep_winner[i] = int(vb.infos[i, winner_idx])
                if (
                    (not is_bc_round)
                    and ep_fault[i] == 0
                    and ep_winner[i] != c_seat
                    and opp_kinds[i] in ("everlight", "search_d1")
                    and (use_neural_la or teacher_d1 is not None)
                ):
                    try:
                        ep_replay[i] = SnapshotManager.export_replay(vb, i)
                    except Exception:
                        ep_replay[i] = ""
            if ep_fault[i] != 0 or len(ep_acts[i]) == 0:
                continue
            winner = int(ep_winner[i])
            won = winner == c_seat
            if won:
                wins += 1
            total_eps += 1
            if (
                (not is_bc_round)
                and deck_ema_wr is not None
                and opp_deck_names[i] in deck_ema_wr
            ):
                alpha_m = float(np.clip(cfg.meta_deck_pfsp_ema_alpha, 0.0, 1.0))
                out_w = 1.0 if won else 0.0
                dname = opp_deck_names[i]
                deck_ema_wr[dname] = (1.0 - alpha_m) * deck_ema_wr[dname] + alpha_m * out_w
            outcome_target = 1.0 if won else (0.0 if winner == (1 - c_seat) else 0.5)
            n_t = len(ep_acts[i])
            sw = np.full(
                n_t,
                float(
                    cfg.anchor_sample_weight
                    if is_bc_round
                    else (cfg.win_sample_weight if won else 0.0)
                ),
                dtype=np.float32,
            )
            ep_doc: dict[str, Any] = {
                k: np.stack(obs_bufs[i][k], axis=0) for k in obs_keys_recorded
            }
            ep_doc["obs_keys"] = obs_keys_recorded
            ep_doc["actions"] = np.asarray(ep_acts[i], dtype=np.int64)
            ep_doc["valid"] = np.asarray(ep_valid[i], dtype=bool)
            ep_doc["rewards"] = np.asarray(ep_rew[i], dtype=np.float32)
            ep_doc["dt_ticks"] = np.asarray(ep_dt[i], dtype=np.int32)
            ep_doc["dones"] = np.asarray(ep_dones[i], dtype=np.float32)
            ep_doc["sample_weight"] = sw
            ep_doc["outcome_target"] = outcome_target
            ep_list_idx = len(wave_eps)
            wave_eps.append(ep_doc)

            if (
                distill_el_winners
                and opp_kinds[i] == "everlight"
                and winner == (1 - c_seat)
                and el_distilled_eps < int(cfg.everlight_winner_max_per_round)
                and len(opp_ep_acts[i]) > 0
            ):
                n_ot = len(opp_ep_acts[i])
                opp_doc: dict[str, Any] = {
                    k: np.stack(opp_obs_bufs[i][k], axis=0) for k in obs_keys_recorded
                }
                opp_doc["obs_keys"] = obs_keys_recorded
                opp_doc["actions"] = np.asarray(opp_ep_acts[i], dtype=np.int64)
                opp_doc["valid"] = np.asarray(opp_ep_valid[i], dtype=bool)
                opp_doc["rewards"] = np.asarray(opp_ep_rew[i], dtype=np.float32)
                opp_doc["dt_ticks"] = np.asarray(opp_ep_dt[i], dtype=np.int32)
                opp_doc["dones"] = np.asarray(opp_ep_dones[i], dtype=np.float32)
                opp_doc["sample_weight"] = np.full(
                    n_ot, float(cfg.everlight_winner_distill_weight), dtype=np.float32
                )
                opp_doc["outcome_target"] = 1.0
                wave_eps.append(opp_doc)
                el_distilled_eps += 1

            # Queue pivotal decision steps from losing Everlight / search_d1 episodes
            if (
                (not is_bc_round)
                and (not won)
                and opp_kinds[i] in ("everlight", "search_d1")
                and (use_neural_la or teacher_d1 is not None)
            ):
                replay_str = ep_replay[i]
                if replay_str:
                    k_picks = min(int(cfg.relabel_max_per_episode), n_t)
                    ranked = sorted(
                        (st for st in range(n_t) if ep_valid[i][st] and ep_ticks[i][st] > 0),
                        key=lambda st: ep_scores[i][st],
                        reverse=True,
                    )[:k_picks]
                    for st in ranked:
                        relabel_reqs.append(
                            (
                                ep_list_idx,
                                replay_str,
                                int(ep_ticks[i][st]),
                                c_seat,
                                int(st),
                                opp_kinds[i],
                                ep_hx[i][st],
                                ep_ab_cd[i][st],
                            )
                        )

        if relabel_reqs:
            if use_neural_la:
                assert (
                    student_model is not None
                    and scratch_vb is not None
                    and la_encoder is not None
                )
                relabel_picks_total += _neural_lookahead_relabel(
                    cfg,
                    vb,
                    scratch_vb,
                    la_encoder,
                    student_model,
                    teacher_d0,
                    wave_eps,
                    relabel_reqs,
                    rng,
                )
            elif teacher_d1 is not None:
                old_h, old_c = teacher_d1.horizon_ticks, teacher_d1.max_candidates
                teacher_d1.horizon_ticks = int(cfg.relabel_horizon_ticks)
                teacher_d1.max_candidates = int(cfg.relabel_max_candidates)
                try:
                    for rs in range(0, len(relabel_reqs), batch_envs):
                        sub_reqs = relabel_reqs[rs : rs + batch_envs]
                        n_sub = len(sub_reqs)
                        slots_arr = list(range(n_sub))
                        SnapshotManager.resync_batch_from_replays(
                            vb,
                            slots_arr,
                            [r[1] for r in sub_reqs],
                            [r[2] for r in sub_reqs],
                        )
                        seats_arr = np.asarray([r[3] for r in sub_reqs], dtype=np.int32)
                        t_acts = teacher_d1.act_batch(
                            vb, np.asarray(slots_arr, dtype=np.int64), seats_arr, rng
                        )
                        for (ep_i, _, _, _, step_i, _, _, _), new_act in zip(
                            sub_reqs, t_acts, strict=True
                        ):
                            wave_eps[ep_i]["actions"][step_i] = int(new_act)
                            wave_eps[ep_i]["sample_weight"][step_i] = float(
                                cfg.relabel_sample_weight
                            )
                            relabel_picks_total += 1
                finally:
                    teacher_d1.horizon_ticks, teacher_d1.max_candidates = old_h, old_c

        for ep_doc in wave_eps:
            all_chunks.extend(
                _episode_to_chunks(
                    ep_doc,
                    encoder.card_stats_matrix,
                    seq_len=cfg.seq_len,
                    burn_in=cfg.burn_in,
                    gamma=cfg.gamma,
                    decision_ticks=cfg.decision_ticks,
                    has_priv=True,
                    vocab_names=vocab,
                )
            )

    stats = {
        "episodes": float(total_eps),
        "win_rate": float(wins / max(1, total_eps)),
        "chunks": float(len(all_chunks)),
        "relabeled_steps": float(relabel_picks_total),
        "el_distilled_eps": float(el_distilled_eps),
    }
    return all_chunks, stats


def _sync_artifacts_hf(
    syncer: CheckpointSyncer | None,
    step_num: int,
    out_dir: Path,
    metrics: dict[str, float],
) -> None:
    if syncer is None:
        return
    latest_pt = out_dir / "latest.pt"
    if latest_pt.is_file():
        syncer.save_checkpoint(step=step_num, source_path=latest_pt, metrics=metrics)
    for fname in ("best_det.pt", "best_el.pt", "metrics.jsonl"):
        p = out_dir / fname
        if p.is_file():
            try:
                syncer.backend.upload_file(p, fname)
            except Exception as exc:
                print(f"[TPU-ExIt] sync warning ({fname}): {exc}", flush=True)


def run_tpu_exit_training(
    cfg: TPUExitConfig,
    out_dir: str | Path,
    *,
    resume: bool = False,
) -> Path:
    """Execute Round-0 Multi-Deck/Tower-Troop BC + iterative ExIt on TPU/CPU."""
    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.time()

    # 1. Pre-start FirstLight Everlight opponent BEFORE JPype JVM init!
    fl_opp = None
    fl_cat = None
    vb = None
    teacher_d0 = None
    teacher_d1 = None
    scratch_vb = None
    if cfg.use_everlight:
        from teachers.fl_royale_adapter import (
            FirstLightBatchedPolicyOpponent,
            FirstLightCatalogIndex,
            resolve_firstlight_paths,
        )

        fl_dir, fl_ckpt = resolve_firstlight_paths()
        fl_cat = FirstLightCatalogIndex(fl_dir)
        fl_opp = FirstLightBatchedPolicyOpponent(
            checkpoint=fl_ckpt,
            firstlight_dir=fl_dir,
            device="cpu",
            sample=False,
        )
        fl_opp.start_process(wait_ready=True)
        print(
            f"[TPU-ExIt] pre-started Everlight batch server "
            f"(device=cpu, ckpt={fl_ckpt.name}, dir={fl_dir}) before JVM init",
            flush=True,
        )

    try:
        # 2. Initialize JVM / tables AFTER Everlight worker spawn
        ensure_java_home()
        inst, _ = resolve_crforge_paths(cfg.install, None)
        tbl = _resolve_tables_path(cfg.tables)

        syncer: CheckpointSyncer | None = None
        if cfg.sync_interval_minutes > 0 and (
            cfg.sync_backend == "local" or cfg.sync_hf_repo_id or cfg.sync_r2_bucket
        ):
            backend = build_backend(
                cfg.sync_backend,
                local_dir=cfg.sync_local_dir,
                hf_repo_id=cfg.sync_hf_repo_id or None,
                r2_bucket=cfg.sync_r2_bucket or None,
                prefix=cfg.sync_prefix,
            )
            syncer = CheckpointSyncer(
                backend,
                keep_top_k=cfg.keep_top_k,
                milestone_interval=cfg.milestone_interval,
                primary_metric="det_wr_everlight",
            )

        from crforge_env import LadderConfig, ScriptedBot, VectorBattle

        from eval.gauntlet import run_fast_det_eval
        from sim.crforge_snapshot import default_arena
        from teachers.search_teacher import SearchTeacher
        from training.bc_warmstart import collect_spell_micro_drill_aux_chunks

        stats_tbl = CardStatsTable(tbl)
        arena_name = default_arena(tbl)
        vb_ticks = (
            int(cfg.fast_chain_ticks)
            if 0 < int(cfg.fast_chain_ticks) < int(cfg.decision_ticks)
            else int(cfg.decision_ticks)
        )
        vb = VectorBattle(
            int(cfg.num_envs),
            int(cfg.threads),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=vb_ticks,
                level=int(cfg.level),
                tower_level=int(cfg.tower_level),
                max_ticks=0 if cfg.max_ticks is None else int(cfg.max_ticks),
                arena=arena_name,
            ),
            jvm_args=default_jvm_args(cfg.jvm_heap),
        )
        vb.set_autoreset(True)

        teacher_d0 = SearchTeacher(
            depth=0, card_stats=stats_tbl, install=inst, tables=tbl
        ).bind(vb)
        teacher_d1 = SearchTeacher(
            depth=1,
            horizon_ticks=int(cfg.bc_horizon_ticks),
            max_candidates=6,
            card_stats=stats_tbl,
            install=inst,
            tables=tbl,
        ).bind(vb)
        scripted_bot = ScriptedBot().bind(vb)
        if str(cfg.relabel_mode).strip().lower() == "neural_lookahead":
            scratch_cap = min(64, max(int(cfg.num_envs), int(cfg.relabel_max_candidates) * 4))
            scratch_vb = VectorBattle(
                scratch_cap,
                min(4, int(cfg.threads)),
                install=inst,
                tables=tbl,
                config=LadderConfig(
                    decision_ticks=int(cfg.decision_ticks),
                    level=int(cfg.level),
                    tower_level=int(cfg.tower_level),
                    max_ticks=0 if cfg.max_ticks is None else int(cfg.max_ticks),
                    arena=arena_name,
                ),
                jvm_args=default_jvm_args(cfg.jvm_heap),
            )
            scratch_vb.set_autoreset(True)
            scratch_vb.reset(
                list(range(1, scratch_cap + 1)),
                list(HOG_26_EQ.cards),
                list(HOG_26_EQ.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(HOG_26_EQ.slots),
            )
        encoder = ObsEncoder(
            vb.schema,
            vb.vocabulary,
            stats_tbl,
            enable_tower_troop_obs=bool(cfg.enable_tower_troop_obs),
            exact_gauge_dropout_p=float(cfg.exact_gauge_dropout_p),
            gauge_mask_dropout_p=float(cfg.gauge_mask_dropout_p),
            seed=int(cfg.seed),
        )
        eval_encoder = ObsEncoder(
            vb.schema,
            vb.vocabulary,
            stats_tbl,
            enable_tower_troop_obs=bool(cfg.enable_tower_troop_obs),
            exact_gauge_dropout_p=0.0,
            gauge_mask_dropout_p=0.0,
            seed=int(cfg.seed) + 1,
        )
        la_encoder = ObsEncoder(
            vb.schema,
            vb.vocabulary,
            stats_tbl,
            enable_tower_troop_obs=bool(cfg.enable_tower_troop_obs),
            exact_gauge_dropout_p=0.0,
            gauge_mask_dropout_p=0.0,
            seed=int(cfg.seed) + 2,
        )

        student = DilatedResNetGRU(encoder.card_stats_matrix, cfg.model)
        latest_pt = out_path / "latest.pt"
        metrics_jsonl = out_path / "metrics.jsonl"
        anchor_cache_pt = out_path / "round_000_anchors.pt"

        start_round = 0
        best_det_score = -1e9
        best_el_wr = -1.0
        snap_states: list[dict[str, torch.Tensor]] = []
        replay_buffer: list[dict[str, np.ndarray]] = []
        anchor_chunks: list[dict[str, np.ndarray]] = []
        deck_ema_wr: dict[str, float] = {d.name: 0.5 for d in META_OPPONENT_DECKS}

        if resume and not latest_pt.is_file() and syncer is not None:
            try:
                _, downloaded = syncer.load_latest(out_path / "_resumed")
                src_pt = downloaded / "latest.pt" if downloaded.is_dir() else downloaded
                if src_pt.is_file():
                    torch.save(
                        torch.load(src_pt, map_location="cpu", weights_only=False), latest_pt
                    )
            except Exception:
                pass

        if resume and latest_pt.is_file():
            ck = torch.load(latest_pt, map_location="cpu", weights_only=False)
            ema_or_raw = (
                ck["ema_model_state"]
                if isinstance(ck.get("ema_model_state"), dict)
                else ck["model_state"]
            )
            student.load_state_dict_compat(ema_or_raw, zero_init_new_branches=True)
            start_round = int(ck.get("round", 0)) + 1
            best_det_score = float(ck.get("best_det_score", -1e9))
            best_el_wr = float(ck.get("best_el_wr", -1.0))
            if isinstance(ck.get("meta_deck_ema_wr"), dict):
                for dk, dv in ck["meta_deck_ema_wr"].items():
                    if str(dk) in deck_ema_wr:
                        deck_ema_wr[str(dk)] = float(dv)
            if anchor_cache_pt.is_file():
                raw_anc = list(
                    torch.load(anchor_cache_pt, map_location="cpu", weights_only=False)
                )
                anchor_chunks, dropped_anc = _filter_compatible_exit_chunks(
                    raw_anc, bool(cfg.enable_tower_troop_obs)
                )
                if dropped_anc > 0:
                    print(
                        f"[TPU-ExIt] discarded {dropped_anc} incompatible legacy anchor chunks "
                        f"(remaining={len(anchor_chunks)})",
                        flush=True,
                    )
            print(f"[TPU-ExIt] Resuming from round {start_round} ({latest_pt})", flush=True)
        else:
            init_payload = {
                "model_state": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                "ema_model_state": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                "model_config": cfg.model.to_dict(),
                "card_stats_matrix": encoder.card_stats_matrix,
                "encoder_version": ENCODER_VERSION_V31 if cfg.enable_tower_troop_obs else "v3.0",
                "round": -1,
                "best_det_score": best_det_score,
                "best_el_wr": best_el_wr,
                "metrics": {},
            }
            torch.save(init_payload, latest_pt)

        def _invoke_worker(
            shard_chunks: list[dict[str, np.ndarray]], r_idx: int, epochs: int, ema_decay: float
        ) -> dict[str, float]:
            shard_path = out_path / f"round_{r_idx:03d}_shard.pt"
            ckpt_out = out_path / f"round_{r_idx:03d}_out.pt"
            torch.save(_pack_shard(shard_chunks), shard_path)
            cmd = [
                os.path.abspath(sys.executable),
                "-u",
                "-m",
                "training.tpu_xla_worker",
                "--shard",
                str(shard_path),
                "--ckpt-in",
                str(latest_pt),
                "--ckpt-out",
                str(ckpt_out),
                "--epochs",
                str(int(epochs)),
                "--batch-seqs",
                str(int(cfg.batch_seqs)),
                "--lr",
                str(float(cfg.lr)),
                "--lr-end",
                str(float(cfg.lr_end)),
                "--weight-decay",
                str(float(cfg.weight_decay)),
                "--ema-decay",
                str(float(ema_decay)),
                "--burn-in",
                str(int(cfg.burn_in)),
                "--type-loss-weight",
                str(float(cfg.type_loss_weight)),
                "--slot-loss-weight",
                str(float(cfg.slot_loss_weight)),
                "--tile-loss-weight",
                str(float(cfg.tile_loss_weight)),
                "--value-coef",
                str(float(cfg.value_coef)),
                "--v-obs-coef",
                str(float(cfg.v_obs_coef)),
                "--p-win-coef",
                str(float(cfg.p_win_coef)),
                "--type-play-pos-weight",
                str(float(cfg.type_play_pos_weight)),
                "--slot-label-smoothing",
                str(float(cfg.slot_label_smoothing)),
                "--spell-weight",
                str(float(cfg.spell_weight)),
                "--eq-weight",
                str(float(cfg.eq_weight)),
                "--wb-weight",
                str(float(cfg.wb_weight)),
                "--ability-weight",
                str(float(cfg.ability_weight)),
                "--max-grad-norm",
                str(float(cfg.max_grad_norm)),
                "--mirror-augment",
                "1" if cfg.mirror_augment else "0",
                "--use-tpu",
                "1" if cfg.use_tpu else "0",
                "--seed",
                str(int(cfg.seed) + r_idx * 97),
            ]
            worker_env = os.environ.copy()
            if cfg.use_tpu:
                worker_env.setdefault("PJRT_DEVICE", "TPU")
            # close_fds=False keeps CPython 3.12 on posix_spawn (no os.fork inside live JVM).
            subprocess.run(cmd, env=worker_env, close_fds=False, check=True)
            out_ck = torch.load(ckpt_out, map_location="cpu", weights_only=False)
            out_ck["round"] = int(r_idx)
            out_ck["best_det_score"] = best_det_score
            out_ck["best_el_wr"] = best_el_wr
            out_ck["meta_deck_ema_wr"] = dict(deck_ema_wr)
            torch.save(out_ck, latest_pt)
            student.load_state_dict(out_ck["ema_model_state"])
            student.eval()
            try:
                shard_path.unlink(missing_ok=True)
                ckpt_out.unlink(missing_ok=True)
            except Exception:
                pass
            return {k: float(v) for k, v in (out_ck.get("metrics") or {}).items()}

        repo_rng = np.random.default_rng(int(cfg.seed) + 555)
        for r_idx in range(start_round, int(cfg.total_rounds) + 1):
            elapsed_min = (time.time() - t_wall0) / 60.0
            if cfg.max_wall_minutes > 0 and elapsed_min >= float(cfg.max_wall_minutes):
                print(
                    f"[TPU-ExIt] Reached max_wall_minutes={cfg.max_wall_minutes:.1f} "
                    f"before round {r_idx}; stopping cleanly.",
                    flush=True,
                )
                break

            r_t0 = time.time()
            if r_idx == 0:
                bc_chunks, col_stats = _collect_and_relabel_episodes(
                    cfg,
                    vb,
                    encoder,
                    stats_tbl,
                    num_episodes=cfg.bc_episodes,
                    opp_mix={"scripted": 0.45, "search_d0": 0.35, "search_d1": 0.20},
                    student_model=None,
                    snap_states=[],
                    fl_opp=None,
                    fl_cat=None,
                    teacher_d0=teacher_d0,
                    teacher_d1=teacher_d1,
                    scripted_bot=scripted_bot,
                    seed=int(cfg.seed) + 1000,
                    is_bc_round=True,
                )
                tmpl_priv = (
                    {
                        k: (np.asarray(bc_chunks[0][k]).shape, np.asarray(bc_chunks[0][k]).dtype)
                        for k in bc_chunks[0]
                        if k.startswith("priv_")
                    }
                    if bc_chunks
                    else {}
                )
                if cfg.bc_micro_drill_categories or cfg.bc_targeted_micro_drill_ids:
                    drills = collect_spell_micro_drill_aux_chunks(
                        encoder,
                        seq_len=cfg.seq_len,
                        burn_in=cfg.burn_in,
                        drill_categories=cfg.bc_micro_drill_categories,
                        targeted_drill_ids=cfg.bc_targeted_micro_drill_ids,
                        targeted_drill_repeats=cfg.bc_targeted_micro_drill_repeats,
                        install=inst,
                        tables=tbl,
                        seed=int(cfg.seed) + 2025,
                    )
                    bc_chunks.extend(
                        _convert_micro_drills(drills, cfg.anchor_sample_weight, tmpl_priv)
                    )
                anchor_chunks = list(bc_chunks)
                torch.save(anchor_chunks, anchor_cache_pt)
                train_metrics = _invoke_worker(
                    bc_chunks, r_idx=0, epochs=cfg.bc_epochs, ema_decay=0.0
                )
            else:
                if not anchor_chunks and anchor_cache_pt.is_file():
                    raw_anc = list(
                        torch.load(anchor_cache_pt, map_location="cpu", weights_only=False)
                    )
                    anchor_chunks, _ = _filter_compatible_exit_chunks(
                        raw_anc, bool(cfg.enable_tower_troop_obs)
                    )
                student.eval()
                new_chunks, col_stats = _collect_and_relabel_episodes(
                    cfg,
                    vb,
                    encoder,
                    stats_tbl,
                    num_episodes=cfg.exit_episodes_per_round,
                    opp_mix=cfg.exit_opp_mix,
                    student_model=student,
                    snap_states=snap_states,
                    fl_opp=fl_opp,
                    fl_cat=fl_cat,
                    teacher_d0=teacher_d0,
                    teacher_d1=teacher_d1,
                    scripted_bot=scripted_bot,
                    seed=int(cfg.seed) + 10_000 + r_idx * 1000,
                    is_bc_round=False,
                    scratch_vb=scratch_vb,
                    la_encoder=la_encoder,
                    deck_ema_wr=deck_ema_wr,
                )
                replay_buffer.extend(new_chunks)
                replay_buffer = _trim_replay_buffer_stratified(
                    replay_buffer,
                    int(cfg.max_buffer_chunks),
                    float(cfg.eq_buffer_quota),
                    float(cfg.spell_buffer_quota),
                    int(cfg.burn_in),
                )
                n_anc = (
                    min(
                        len(anchor_chunks),
                        max(1, math.ceil(float(cfg.bc_anchor_frac) * max(1, len(replay_buffer)))),
                    )
                    if anchor_chunks
                    else 0
                )
                anc_sample: list[dict[str, np.ndarray]] = []
                if n_anc > 0:
                    drill_anc = [
                        ch
                        for ch in anchor_chunks
                        if bool(ch.get("is_micro_drill", np.zeros(1, dtype=bool)).any())
                    ]
                    other_anc = [
                        ch
                        for ch in anchor_chunks
                        if not bool(ch.get("is_micro_drill", np.zeros(1, dtype=bool)).any())
                    ]
                    take_d = min(len(drill_anc), max(1, n_anc // 2)) if drill_anc else 0
                    d_idxs_set: set[int] = set()
                    if take_d > 0:
                        d_idxs = repo_rng.choice(len(drill_anc), size=take_d, replace=False)
                        d_idxs_set = {int(k) for k in d_idxs}
                        anc_sample.extend(drill_anc[int(k)] for k in d_idxs)
                    need_o = n_anc - len(anc_sample)
                    if need_o > 0 and other_anc:
                        take_o = min(len(other_anc), need_o)
                        o_idxs = repo_rng.choice(len(other_anc), size=take_o, replace=False)
                        anc_sample.extend(other_anc[int(k)] for k in o_idxs)
                    if len(anc_sample) < n_anc and len(drill_anc) > len(d_idxs_set):
                        rem_d = [
                            drill_anc[k]
                            for k in range(len(drill_anc))
                            if k not in d_idxs_set
                        ]
                        take_d2 = min(len(rem_d), n_anc - len(anc_sample))
                        if take_d2 > 0:
                            d2_idxs = repo_rng.choice(len(rem_d), size=take_d2, replace=False)
                            anc_sample.extend(rem_d[int(k)] for k in d2_idxs)
                round_chunks = list(replay_buffer) + anc_sample
                if not round_chunks:
                    round_chunks = list(anchor_chunks)
                train_metrics = _invoke_worker(
                    round_chunks,
                    r_idx=r_idx,
                    epochs=cfg.exit_epochs,
                    ema_decay=float(cfg.ema_decay),
                )

            eval_stats: dict[str, float] = {}
            wait10_ok = True
            if (r_idx % max(1, int(cfg.eval_interval)) == 0) or (r_idx == int(cfg.total_rounds)):
                eval_stats = run_fast_det_eval(
                    student,
                    eval_encoder,
                    stats_tbl,
                    torch.device("cpu"),
                    episodes_per_opponent=int(cfg.eval_episodes_per_opponent),
                    decision_ticks=int(cfg.decision_ticks),
                    fast_chain_ticks=int(cfg.fast_chain_ticks),
                    max_fast_chain=int(cfg.max_fast_chain),
                    hand_pending_wakeup=bool(cfg.hand_pending_wakeup),
                    level=int(cfg.level),
                    tower_level=int(cfg.tower_level),
                    seed=int(cfg.seed) + 50_000 + r_idx,
                    use_amp=False,
                    threads=min(4, int(cfg.threads)),
                    mirror_average=True,
                    d1_episodes=int(cfg.eval_d1_episodes),
                    everlight_episodes=int(cfg.eval_everlight_episodes)
                    if fl_opp is not None
                    else 0,
                    everlight_opponent=fl_opp,
                    everlight_catalog=fl_cat,
                    eval_micro_tests=bool(cfg.eval_micro_tests),
                    wait10_penalty_threshold=float(cfg.det_eval_wait10_threshold),
                    wait10_penalty=float(cfg.det_eval_wait10_penalty),
                    wait10_min_clean_samples=int(cfg.det_eval_wait10_min_clean_samples),
                    wait10_unconditional_threshold=float(cfg.det_eval_wait10_uncond_threshold),
                    everlight_temp_eval=float(cfg.det_eval_everlight_temp),
                    install=inst,
                    tables=tbl,
                )
                wait10_ok = (not bool(cfg.det_eval_wait10_hard_gate)) or (
                    not bool(eval_stats.get("det_wait10_triggered", 0.0) > 0.5)
                )
                if (
                    wait10_ok
                    and float(eval_stats.get("det_composite_score", -1e9)) > best_det_score
                ):
                    best_det_score = float(eval_stats["det_composite_score"])
                    ck = torch.load(latest_pt, map_location="cpu", weights_only=False)
                    ck["best_det_score"] = best_det_score
                    torch.save(ck, out_path / "best_det.pt")
                    torch.save(ck, latest_pt)
                if (
                    wait10_ok
                    and fl_opp is not None
                    and float(eval_stats.get("det_wr_everlight", -1.0)) > best_el_wr
                ):
                    best_el_wr = float(eval_stats["det_wr_everlight"])
                    ck = torch.load(latest_pt, map_location="cpu", weights_only=False)
                    ck["best_el_wr"] = best_el_wr
                    torch.save(ck, out_path / "best_el.pt")
                    torch.save(ck, latest_pt)

            if wait10_ok or not snap_states:
                snap_states.append(
                    {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                )
                if len(snap_states) > 6:
                    snap_states = snap_states[-6:]

            row = {
                "round": r_idx,
                "elapsed_min": round((time.time() - t_wall0) / 60.0, 2),
                "round_s": round(time.time() - r_t0, 1),
                **{f"col_{k}": float(v) for k, v in col_stats.items()},
                **{f"train_{k}": float(v) for k, v in train_metrics.items()},
                **{k: float(v) for k, v in eval_stats.items()},
            }
            with metrics_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            el_t05_str = (
                f" EL_T0.5={eval_stats.get('det_wr_everlight_t05', 0.0):.3f}"
                if float(cfg.det_eval_everlight_temp) > 0.0 and fl_opp is not None
                else ""
            )
            print(
                f"[TPU-ExIt r={r_idx}/{cfg.total_rounds}] "
                f"loss={train_metrics.get('loss', 0.0):.4f} "
                f"col_wr={col_stats.get('win_rate', 0.0):.3f} "
                f"relab={int(col_stats.get('relabeled_steps', 0))} "
                f"S={eval_stats.get('det_wr_scripted', 0.0):.3f} "
                f"D0={eval_stats.get('det_wr_search_d0', 0.0):.3f} "
                f"EL={eval_stats.get('det_wr_everlight', 0.0):.3f}{el_t05_str} "
                f"w10={eval_stats.get('det_wait10_rate', 0.0):.3f}"
                f"(cln={eval_stats.get('det_wait10_clean_rate', 0.0):.3f}="
                f"{int(eval_stats.get('det_wait10_clean_count', 0))}/"
                f"{int(eval_stats.get('det_wait10_clean_total', 0))}) "
                f"mic={eval_stats.get('det_micro_pass_rate', 0.0):.3f} ({row['round_s']:.1f}s)",
                flush=True,
            )
            _sync_artifacts_hf(syncer, r_idx, out_path, row)
            gc.collect()
    finally:
        if teacher_d0 is not None:
            teacher_d0.close()
        if teacher_d1 is not None:
            teacher_d1.close()
        if scratch_vb is not None:
            scratch_vb.close()
        if vb is not None:
            vb.close()
        if fl_opp is not None:
            fl_opp.close()

    return latest_pt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoyaleEngine TPU v3.1 ExIt Trainer")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rounds", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = TPUExitConfig.from_yaml(args.config)
    if args.rounds is not None:
        cfg.total_rounds = int(args.rounds)
    run_tpu_exit_training(cfg, args.out_dir, resume=bool(args.resume))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
