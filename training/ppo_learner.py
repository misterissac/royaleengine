"""Recurrent PPO trainer with CTDE dual critics, GAE, CUDA-graph/AMP hooks, and sync."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as torch_dist
import torch.nn.functional as fn
import yaml
from crforge_env import ScriptedBot, random_opponent, wait_opponent
from torch import nn

from eval.gauntlet import has_hand_pending_wakeup
from features.card_stats import STAT_NAMES, CardStatsTable, build_is_eq_lut
from features.encoder import (
    ENCODER_VERSION,
    OPP_TIER_DIM,
    EncoderBatch,
    ObsEncoder,
    encode_opp_tier,
)
from features.mirror import (
    mirror_actions_np,
    mirror_dict_np,
    mirror_dict_torch,
    mirror_encoder_batch_np,
)
from infra.checkpoint_sync import CheckpointSyncer, build_backend
from models.action_heads import ActionDist
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.action_space import (
    ACTION_ABILITY_0,
    ACTION_ABILITY_1,
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    ARENA_COLS,
    ARENA_ROWS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.crforge_env import CrforgeVecEnv, EnvConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, DeckSpec, sample_meta_deck
from sim.delay_wrapper import DelayWrapperConfig

from .bc_warmstart import (
    _ACTOR_OBS_KEYS,
    _COMPACT_DTYPES,
    _RUNTIME_DTYPES,
    BCWarmstartConfig,
    collect_onpolicy_el_loss_d1_aux_chunks,
    collect_spell_micro_drill_aux_chunks,
    collect_targeted_d1_aux_chunks,
    collect_win_filtered_everlight_bc_aux_chunks,
    train_bc_warmstart,
)
from .bc_warmstart import (
    masked_centered_logit_mse as _masked_centered_logit_mse,
)
from .reward import RewardConfig, RewardShaper

_ENCODER_KEYS: tuple[str, ...] = (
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
    "priv_scalars",
    "priv_hand_ids",
    "priv_next_id",
    "priv_queue_ids",
    "priv_deck_ids",
    "priv_ability_ids",
)


def _filter_compatible_aux_chunks(
    chunks: list[Any],
    required_keys: tuple[str, ...] = _ACTOR_OBS_KEYS,
) -> tuple[list[dict[str, np.ndarray]], int]:
    """Filter out legacy aux/SIL chunks missing required keys (e.g. self_cycle_ids/meta)."""
    req = tuple(required_keys) + ("actions", "dones", "valid")
    kept: list[dict[str, np.ndarray]] = []
    dropped = 0
    for ch in chunks:
        if isinstance(ch, dict) and all(k in ch for k in req):
            kept.append(ch)
        else:
            dropped += 1
    return kept, dropped


@dataclass
class PPOConfig:
    """Full training configuration loadable from YAML."""

    # Output & device
    out_dir: str = "runs/phase1"
    device: str = "auto"
    seed: int = 42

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
    inactivity_limit_seconds: float = 15.0
    inactivity_mode: str = "penalty"
    force_opening_play: bool = False
    force_opening_play_until_update: int = 0
    opening_trigger_elixir: float = 9.5
    opening_cycle_max_cost: int = 3
    high_elixir_wait_min_elixir: float = 9.7
    high_elixir_wait_empty_board_min_elixir: float = 9.7
    ability_retrigger_min_ticks: int = 40
    early_heavy_open_max_elixir: float = 9.5
    extra_delay_enabled: bool = False
    extra_delay_min_ticks: int = 3
    extra_delay_max_ticks: int = 7
    jvm_heap: str = "2g"

    # Matchups & opponent
    opponent: str = "random"  # "random" | "wait" | "scripted" | "search_d0" | "mixed" | "self"
    opponent_mix: dict[str, float] = field(
        default_factory=lambda: {"random": 0.70, "scripted": 0.20, "wait": 0.10}
    )
    opponent_curriculum: list[dict[str, Any]] = field(default_factory=list)
    random_cap_wr_threshold: float = 0.95
    random_cap_prob: float = 0.10
    snapshot_interval_updates: int = 25
    max_snapshots: int = 8
    mirror_prob: float = 0.0
    mirror_augment: bool = True
    mirror_kl_coef: float = 0.0
    mirror_kl_tile_weight: float = 0.35
    mirror_kl_tile_mode: str = "logit_mse"
    mirror_kl_epochs: int = 0
    mirror_kl_mb_stride: int = 1
    mirror_kl_tile_peak_weight: float = 0.15
    use_meta_pool: bool = True
    meta_deck_pfsp_enabled: bool = False
    meta_deck_sampling_mode: str = "pfsp"
    meta_deck_pfsp_power: float = 2.0
    meta_deck_pfsp_ema_alpha: float = 0.15
    meta_deck_pfsp_floor: float = 0.05
    meta_deck_pfsp_everlight_only: bool = False
    meta_deck_focus_weights: dict[str, float] = field(default_factory=dict)
    meta_deck_focus_min_wr: float = 0.0
    search_d1_max_candidates: int = 4
    search_d1_horizon_ticks: int = 10
    everlight_device: str = "auto"
    everlight_sample: bool = True
    everlight_sample_prob: float = -1.0
    everlight_checkpoint: str = ""
    everlight_dir: str = ""

    # Model & initialization
    model: DilatedResNetGRUConfig = field(default_factory=DilatedResNetGRUConfig)
    init_checkpoint: str = ""
    init_use_ema: bool = True
    frozen_bc_checkpoint: str = ""
    snapshot_seed_checkpoints: list[str] = field(default_factory=list)
    bc_warmstart: BCWarmstartConfig = field(default_factory=BCWarmstartConfig)
    bc_kl_coef_start: float = 0.05
    bc_kl_coef_end: float = 0.015
    bc_kl_anneal_updates: int = 400
    adaptive_bc_kl_target: float = 0.0
    adaptive_bc_kl_band: float = 0.04
    adaptive_bc_kl_min_mult: float = 0.5
    adaptive_bc_kl_max_mult: float = 4.0
    adaptive_bc_kl_step: float = 1.15
    frozen_bc_kl_coef: float = 0.0
    frozen_bc_kl_coef_end: float | None = None
    frozen_bc_kl_anneal_updates: int = 400
    anchor_kl_slot_weight: float = 1.5
    anchor_refresh_interval: int = 0
    anchor_refresh_ema: float = 0.90
    anchor_refresh_min_wr: float = 0.55
    anchor_refresh_max_wait10_rate: float = 0.02
    anchor_refresh_pin_slot: bool = True
    bc_aux_coef: float = 0.0
    bc_aux_coef_end: float | None = None
    bc_aux_anneal_updates: int = 250
    bc_aux_interval: int = 1
    bc_aux_all_epochs: bool = True
    bc_aux_max_chunks: int = 128
    bc_aux_batch_chunks: int = 8
    bc_aux_sb_weight: float = 1.75
    bc_aux_sb_cap: float = 0.65
    bc_aux_spell_quota: float = 0.40
    bc_aux_wb_quota: float = 0.20
    bc_aux_spell_weight: float = 3.0
    bc_aux_eq_weight: float = 0.0
    bc_aux_wb_weight: float = 1.5
    bc_aux_type_weight: float = 0.0
    bc_aux_type_high_elixir_only: bool = False
    bc_aux_type_min_elixir: float = 0.90
    bc_aux_tile_weight: float = 0.2
    bc_aux_burn_in: int = 8
    bc_aux_drill_min_frac: float = 0.0
    bc_aux_separate_drill_norm: bool = True
    bc_aux_drill_ab_type_weight: float = 2.0
    bc_aux_drill_tile_weight: float | None = None
    bc_aux_drill_paired_mirror: bool = False
    bc_aux_drill_mirror_kl_weight: float = 1.0
    bc_aux_chunks_path: str = ""
    bc_aux_targeted_d0_episodes: int = 0
    bc_aux_targeted_d0_chunks: int = 0
    bc_aux_targeted_d1_episodes: int = 0
    bc_aux_targeted_d1_chunks: int = 0
    bc_aux_targeted_d1_horizon_ticks: int = 25
    bc_aux_include_spell_micro_drills: bool = False
    bc_aux_micro_drill_categories: list[str] = field(
        default_factory=lambda: ["B_barb_barrel", "F_hog_eq_offense"]
    )
    bc_aux_targeted_micro_drill_ids: list[str] = field(default_factory=list)
    bc_aux_targeted_micro_drill_repeats: int = 1
    bc_aux_el_win_episodes: int = 0
    bc_aux_el_win_chunks: int = 0
    bc_aux_el_relabel_interval: int = 0
    bc_aux_el_relabel_episodes: int = 8
    bc_aux_el_relabel_chunks: int = 24
    bc_aux_el_relabel_horizon_ticks: int = 60
    bc_aux_el_relabel_stride: int = 2
    bc_aux_el_relabel_max_candidates: int = 4
    bc_aux_d0_spell_quota: float = 0.50
    bc_aux_d0_wb_quota: float = 0.25
    bc_aux_d0_ability_quota: float = 0.25
    bc_aux_d1_spell_quota: float = 0.45
    bc_aux_d1_wb_quota: float = 0.30
    bc_aux_d1_ability_quota: float = 0.25
    bc_aux_sil_enabled: bool = False
    bc_aux_sil_sample_frac: float = 0.65
    bc_aux_sil_everlight_max_chunks: int = 80
    bc_aux_sil_mirror_max_chunks: int = 48
    bc_aux_sil_everlight_frac: float = 0.70
    bc_aux_sil_max_add_everlight: int = 8
    bc_aux_sil_max_add_mirror: int = 4
    bc_aux_sil_min_adv: float = 0.0
    bc_aux_sil_min_slot_prob: float = 0.15
    bc_aux_sil_min_tile_prob: float = 0.03
    bc_aux_sil_awr_beta: float = 1.0
    bc_aux_sil_awr_max_weight: float = 5.0
    bc_aux_sil_awr_unit_mean: bool = True
    bc_aux_sil_eq_quota: float = 0.0
    bc_aux_sil_spell_quota: float = 0.0
    bc_aux_sil_spell_wb_quota: float = 0.0
    mask_critic_opp_tier: bool = False

    # Reward
    reward: RewardConfig = field(default_factory=RewardConfig)

    # PPO hyperparameters
    steps_per_rollout: int = 128
    seq_len: int = 32
    total_updates: int = 200
    critic_warmup_updates: int = 0
    gamma: float = 0.998
    gae_lambda: float = 0.97
    lr: float = 3e-4
    lr_end: float = 3e-5
    lr_schedule: str = "cosine"
    ema_decay: float = 0.990
    tile_prior_lr_scale: float = 0.50
    clip_coef: float = 0.2
    value_clip_coef: float = 0.0
    vf_coef: float = 0.5
    v_obs_coef: float = 0.50
    p_win_coef: float = 0.50
    p_win_label_smoothing: float = 0.05
    entropy_coef_start: float = 0.005
    entropy_coef_end: float = 0.001
    ent_slot_weight: float = 0.15
    ent_tile_weight: float = 0.005
    slot_uniform_kl_coef: float = 0.0
    slot_logit_l2_coef: float = 0.0
    slot_logit_mean_l2_coef: float = 0.0
    adv_norm_min_tier_samples: int = 64
    adv_norm_min_tier_win_frames: int = 32
    adv_stage_center: bool = True
    adv_stage_scale_std: bool = True
    adv_stage_min_tier_samples: int = 16
    adv_stage_loss_only_scale: float = 0.35
    pg_type_weight: float = 1.0
    pg_slot_weight: float = 1.2
    pg_tile_weight: float = 0.60
    high_elixir_play_margin_coef: float = 0.0
    high_elixir_play_min_elixir: float = 0.985
    high_elixir_empty_board_min_elixir: float = 0.990
    high_elixir_play_margin: float = 0.85
    target_kl: float = 0.02
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    update_epochs: int = 3
    num_minibatches: int = 2
    max_frames_per_microbatch: int = 0
    use_amp: bool = False
    use_cuda_graphs: bool = False

    # Checkpoint sync
    sync_backend: str = "local"
    sync_interval_minutes: float = 20.0
    sync_local_dir: str = "runs/local_remote"
    sync_hf_repo_id: str = ""
    sync_r2_bucket: str = ""
    sync_prefix: str = "royaleengine/checkpoints"
    sync_primary_metric: str = "auto"
    keep_top_k: int = 3
    milestone_interval: int = 1000
    save_every_updates: int = 20
    det_eval_interval: int = 0
    det_eval_episodes: int = 8
    det_eval_mirror_average: bool = True
    det_eval_d1_episodes: int = 0
    det_eval_everlight_episodes: int = 0
    det_eval_everlight_mirror_frac: float = 0.0
    det_eval_seed: int = 20_000
    det_eval_micro_tests: bool = False
    det_eval_micro_penalty_threshold: float = 0.75
    det_eval_micro_penalty: float = 0.0
    det_eval_wait10_penalty_threshold: float = 0.02
    det_eval_wait10_penalty: float = 0.0
    det_eval_wait10_min_clean_samples: int = 20
    det_eval_wait10_uncond_threshold: float = 0.005
    det_eval_wait10_hard_gate: bool = False
    det_eval_log_raw_everlight: bool = False
    det_eval_everlight_temp: float = 0.0
    det_eval_on_wall_stop: bool = True
    det_eval_keep_top_k: int = 0
    best_det_min_update: int = 0
    best_det_min_micro_rate: float = 0.0
    best_el_min_update: int = -1
    max_wall_minutes: float = 0.0
    bc_cache_init_name: str = "bc_init.pt"
    bc_cache_aux_name: str = "bc_aux_chunks.pt"
    milestone_updates: list[int] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PPOConfig:
        """Load configuration from a structured or flat YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        flat: dict[str, Any] = {}
        for k, v in raw.items():
            if k == "model" and isinstance(v, dict):
                flat["model"] = DilatedResNetGRUConfig.from_dict(v)
            elif k == "reward" and isinstance(v, dict):
                flat["reward"] = RewardConfig(**v)
            elif k == "bc_warmstart" and isinstance(v, dict):
                flat["bc_warmstart"] = BCWarmstartConfig.from_dict(v)
            elif k in ("env", "ppo", "checkpoint_sync") and isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        return cls(**flat)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model"] = self.model.to_dict()
        d["reward"] = asdict(self.reward)
        return d


def resolve_device(requested: str) -> torch.device:
    """Resolve `auto` -> CUDA -> MPS -> CPU cleanly."""
    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def _config_uses_opponent(config: PPOConfig, name: str) -> bool:
    """Return True if `name` is active in `config.opponent`, `opponent_mix`, or curriculum."""
    if config.opponent == name:
        return True
    if config.opponent != "mixed":
        return False
    if float((config.opponent_mix or {}).get(name, 0.0)) > 0.0:
        return True
    for stage in config.opponent_curriculum:
        mix = stage.get("mix") or {}
        if float(mix.get(name, 0.0)) > 0.0:
            return True
    return False


def _resolve_everlight_device(config: PPOConfig) -> str:
    """Resolve Everlight batch server device safely before torch.distributed/JVM init."""
    req = str(config.everlight_device).strip()
    if req.lower() != "auto":
        return req
    base_dev = resolve_device(config.device)
    if base_dev.type == "cuda":
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        return f"cuda:{local_rank}" if world_size > 1 else "cuda"
    return "cpu"


def _init_distributed_if_needed(requested_device: str) -> tuple[int, int, int, torch.device]:
    """Initialize torch.distributed if launched under `torchrun` (`WORLD_SIZE > 1`)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    base_dev = resolve_device(requested_device)
    if world_size <= 1:
        return 0, 1, 0, base_dev

    backend = "nccl" if base_dev.type == "cuda" else "gloo"
    if base_dev.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = base_dev
    if not torch_dist.is_initialized():
        if base_dev.type == "cuda":
            try:
                torch_dist.init_process_group(
                    backend=backend,
                    timeout=timedelta(minutes=30),
                    device_id=device,
                )
            except TypeError:
                torch_dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
        else:
            torch_dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    return torch_dist.get_rank(), torch_dist.get_world_size(), local_rank, device


def _broadcast_model(model: nn.Module, src: int = 0) -> None:
    if not (
        torch_dist.is_available()
        and torch_dist.is_initialized()
        and torch_dist.get_world_size() > 1
    ):
        return
    for p in model.parameters():
        torch_dist.broadcast(p.data, src=src)


def _sync_model_grads(model: nn.Module, world_size: int) -> None:
    if world_size <= 1 or not (torch_dist.is_available() and torch_dist.is_initialized()):
        return
    inv = 1.0 / float(world_size)
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        else:
            p.grad.mul_(inv)
        torch_dist.all_reduce(p.grad, op=torch_dist.ReduceOp.SUM)


def _distributed_amp_finish_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_scaler: torch.amp.GradScaler,
    *,
    device: torch.device,
    max_grad_norm: float,
    use_amp: bool,
    world_size: int,
    aux_loss_fn: Any | None = None,
) -> bool:
    """Optionally accumulate aux grad, sync across ranks BEFORE unscaling, and step."""
    if aux_loss_fn is not None:
        aux_loss = aux_loss_fn()
        if aux_loss is not None and aux_loss.requires_grad:
            if use_amp:
                grad_scaler.scale(aux_loss).backward()
            else:
                aux_loss.backward()

    is_dist = (
        world_size > 1
        and torch_dist.is_available()
        and torch_dist.is_initialized()
    )
    if is_dist:
        _sync_model_grads(model, world_size)
    if use_amp:
        grad_scaler.unscale_(optimizer)

    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    nonfinite = (~torch.isfinite(grad_norm)).to(device=device, dtype=torch.int32)
    if is_dist:
        torch_dist.all_reduce(nonfinite, op=torch_dist.ReduceOp.MAX)

    if int(nonfinite.item()) > 0:
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            next_scale = max(
                1.0,
                float(grad_scaler.get_scale()) * float(grad_scaler.get_backoff_factor()),
            )
            grad_scaler.update(new_scale=next_scale)
        return False

    if use_amp:
        grad_scaler.step(optimizer)
        grad_scaler.update()
    else:
        optimizer.step()
    return True


def _distributed_amp_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_scaler: torch.amp.GradScaler,
    loss: torch.Tensor,
    *,
    max_grad_norm: float,
    use_amp: bool,
    world_size: int,
    aux_loss_fn: Any | None = None,
) -> bool:
    """Backward, optionally accumulate aux grad, sync across ranks BEFORE unscaling, and step."""
    optimizer.zero_grad(set_to_none=True)
    if use_amp:
        grad_scaler.scale(loss).backward()
    else:
        loss.backward()
    return _distributed_amp_finish_step(
        model,
        optimizer,
        grad_scaler,
        device=loss.device,
        max_grad_norm=max_grad_norm,
        use_amp=use_amp,
        world_size=world_size,
        aux_loss_fn=aux_loss_fn,
    )


def _masked_norm(
    adv: torch.Tensor,
    mask: torch.Tensor,
    tier_ids: torch.Tensor | None = None,
    *,
    min_tier_samples: int = 8,
) -> torch.Tensor:
    """Center and std-normalize `adv` over `mask > 0.5` (per opponent tier when >= 8 samples)."""
    denom = mask.sum()
    denom_safe = denom.clamp(min=1.0)
    mean = (adv * mask).sum() / denom_safe
    diff = (adv - mean) * mask
    var = (diff.pow(2) * mask).sum() / denom_safe
    global_normed = torch.where(denom >= 2.0, diff / (var.sqrt() + 1e-8), adv * mask)
    if tier_ids is None:
        return global_normed

    out = global_normed
    for tid in range(OPP_TIER_DIM):
        t_mask = mask * (tier_ids == tid).to(mask.dtype)
        t_denom = t_mask.sum()
        t_denom_safe = t_denom.clamp(min=1.0)
        t_mean = (adv * t_mask).sum() / t_denom_safe
        t_diff = (adv - t_mean) * t_mask
        t_var = (t_diff.pow(2) * t_mask).sum() / t_denom_safe
        t_normed = t_diff / (t_var.sqrt() + 1e-8)
        use_tier = (t_mask > 0.5) & (t_denom >= float(min_tier_samples))
        out = torch.where(use_tier, t_normed, out)
    return out


def normalize_rollout_advantages(
    adv: torch.Tensor,
    valid: torch.Tensor,
    opp_tier: torch.Tensor,
    outcome_target: torch.Tensor | None = None,
    outcome_mask: torch.Tensor | None = None,
    *,
    is_distributed: bool = False,
    min_tier_samples: int = 64,
    min_tier_win_frames: int = 32,
) -> torch.Tensor:
    """Globally (DDP-synced) normalize rollout advantages with sparse/all-loss tier guard."""
    dev = adv.device
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    m = (valid > 0.5).to(dtype=acc_dtype)
    a = adv.to(dtype=acc_dtype)
    t_ids = opp_tier.to(dtype=torch.long)

    # Pass 1: global & per-tier counts, sums, and won-episode frame counts
    stats1 = torch.zeros(2 + 3 * OPP_TIER_DIM, dtype=acc_dtype, device=dev)
    stats1[0] = m.sum()
    stats1[1] = (a * m).sum()
    has_out = outcome_target is not None and outcome_mask is not None
    if has_out:
        assert outcome_target is not None and outcome_mask is not None
        win_mask = (outcome_mask > 0.5) & (outcome_target > 0.5)
    else:
        win_mask = None
    for tid in range(OPP_TIER_DIM):
        tm = m * (t_ids == tid).to(dtype=acc_dtype)
        stats1[2 + 3 * tid] = tm.sum()
        stats1[2 + 3 * tid + 1] = (a * tm).sum()
        if win_mask is not None:
            stats1[2 + 3 * tid + 2] = (tm * win_mask.to(dtype=acc_dtype)).sum()

    if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
        torch_dist.all_reduce(stats1, op=torch_dist.ReduceOp.SUM)

    g_count = stats1[0]
    g_mean = stats1[1] / g_count.clamp(min=1.0)
    t_counts = [stats1[2 + 3 * tid] for tid in range(OPP_TIER_DIM)]
    t_means = [
        stats1[2 + 3 * tid + 1] / t_counts[tid].clamp(min=1.0)
        for tid in range(OPP_TIER_DIM)
    ]
    t_win_frames = [stats1[2 + 3 * tid + 2] for tid in range(OPP_TIER_DIM)]

    # Pass 2: exact centered sum-of-squares across ranks
    stats2 = torch.zeros(1 + OPP_TIER_DIM, dtype=acc_dtype, device=dev)
    stats2[0] = ((a - g_mean).pow(2) * m).sum()
    for tid in range(OPP_TIER_DIM):
        tm = m * (t_ids == tid).to(dtype=acc_dtype)
        stats2[1 + tid] = ((a - t_means[tid]).pow(2) * tm).sum()

    if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
        torch_dist.all_reduce(stats2, op=torch_dist.ReduceOp.SUM)

    g_std = (stats2[0] / g_count.clamp(min=1.0)).sqrt()
    if float(g_count.item()) >= 2.0 and float(g_std.item()) > 1e-8:
        out = ((a - g_mean) / (g_std + 1e-8)) * m
    else:
        out = a * m

    for tid in range(OPP_TIER_DIM):
        t_cnt_f = float(t_counts[tid].item())
        t_win_f = float(t_win_frames[tid].item())
        t_std = (stats2[1 + tid] / t_counts[tid].clamp(min=1.0)).sqrt()
        if (
            t_cnt_f >= float(min_tier_samples)
            and t_win_f >= float(min_tier_win_frames)
            and float(t_std.item()) > 1e-8
        ):
            tm_bool = (valid > 0.5) & (t_ids == tid)
            t_normed = (a - t_means[tid]) / (t_std + 1e-8)
            out = torch.where(tm_bool, t_normed, out)

    return out.to(dtype=adv.dtype)


def center_stage_advantages(
    adv: torch.Tensor,
    mask: torch.Tensor,
    *,
    opp_tier: torch.Tensor | None = None,
    outcome_target: torch.Tensor | None = None,
    outcome_mask: torch.Tensor | None = None,
    win_ref_mask: torch.Tensor | None = None,
    is_distributed: bool = False,
    scale_std: bool = False,
    min_tier_samples: int = 16,
    min_tier_win_frames: int = 32,
    loss_only_pg_scale: float = 0.35,
) -> torch.Tensor:
    """Center (and optionally std-normalize) advantages within one stage (per `opp_tier`)."""
    dev = adv.device
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    m = (mask > 0.5).to(dtype=acc_dtype)
    a = adv.to(dtype=acc_dtype)

    if opp_tier is None:
        stats1 = torch.zeros(2, dtype=acc_dtype, device=dev)
        stats1[0] = m.sum()
        stats1[1] = (a * m).sum()
        if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
            torch_dist.all_reduce(stats1, op=torch_dist.ReduceOp.SUM)

        count = stats1[0]
        if float(count.item()) < 2.0:
            return torch.zeros_like(adv)

        mean = stats1[1] / count.clamp(min=1.0)
        centered = (a - mean) * m
        if scale_std:
            var_sum = (centered.pow(2) * m).sum()
            if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
                torch_dist.all_reduce(var_sum, op=torch_dist.ReduceOp.SUM)
            std = (var_sum / count.clamp(min=1.0)).sqrt()
            if float(std.item()) > 1e-8:
                centered = (centered / (std + 1e-8)) * m
        return centered.to(dtype=adv.dtype)

    t_ids = opp_tier.to(dtype=torch.long)
    has_out = outcome_target is not None and outcome_mask is not None
    stats1 = torch.zeros(2 + 4 * OPP_TIER_DIM, dtype=acc_dtype, device=dev)
    stats1[0] = m.sum()
    stats1[1] = (a * m).sum()
    if has_out:
        assert outcome_target is not None and outcome_mask is not None
        out_b = (outcome_mask > 0.5).to(dtype=acc_dtype)
        win_b = out_b * (outcome_target > 0.5).to(dtype=acc_dtype)
        ref_m = (win_ref_mask > 0.5).to(dtype=acc_dtype) if win_ref_mask is not None else m
    else:
        out_b = None
        win_b = None
        ref_m = None

    for tid in range(OPP_TIER_DIM):
        t_sel = (t_ids == tid).to(dtype=acc_dtype)
        tm = m * t_sel
        stats1[2 + 4 * tid] = tm.sum()
        stats1[2 + 4 * tid + 1] = (a * tm).sum()
        if has_out:
            assert ref_m is not None and win_b is not None and out_b is not None
            ref_t = ref_m * t_sel
            stats1[2 + 4 * tid + 2] = (ref_t * win_b).sum()
            stats1[2 + 4 * tid + 3] = (ref_t * out_b).sum()

    if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
        torch_dist.all_reduce(stats1, op=torch_dist.ReduceOp.SUM)

    g_count = stats1[0]
    g_mean = stats1[1] / g_count.clamp(min=1.0)
    t_counts = [stats1[2 + 4 * tid] for tid in range(OPP_TIER_DIM)]
    t_means = [
        stats1[2 + 4 * tid + 1] / t_counts[tid].clamp(min=1.0) for tid in range(OPP_TIER_DIM)
    ]
    t_win_frames = [stats1[2 + 4 * tid + 2] for tid in range(OPP_TIER_DIM)]
    t_out_frames = [stats1[2 + 4 * tid + 3] for tid in range(OPP_TIER_DIM)]

    if scale_std:
        stats2 = torch.zeros(1 + OPP_TIER_DIM, dtype=acc_dtype, device=dev)
        stats2[0] = ((a - g_mean).pow(2) * m).sum()
        for tid in range(OPP_TIER_DIM):
            tm = m * (t_ids == tid).to(dtype=acc_dtype)
            stats2[1 + tid] = ((a - t_means[tid]).pow(2) * tm).sum()
        if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
            torch_dist.all_reduce(stats2, op=torch_dist.ReduceOp.SUM)
        g_std = (stats2[0] / g_count.clamp(min=1.0)).sqrt()
        if float(g_count.item()) >= 2.0 and float(g_std.item()) > 1e-8:
            out = ((a - g_mean) / (g_std + 1e-8)) * m
        else:
            out = ((a - g_mean) * m) if float(g_count.item()) >= 2.0 else torch.zeros_like(a)
    else:
        stats2 = None
        g_std = torch.zeros((), dtype=acc_dtype, device=dev)
        out = ((a - g_mean) * m) if float(g_count.item()) >= 2.0 else torch.zeros_like(a)

    m_bool = mask > 0.5
    low_sample_tids: list[int] = []
    low_sample_win_ok: list[bool] = []
    for tid in range(OPP_TIER_DIM):
        t_cnt_f = float(t_counts[tid].item())
        if t_cnt_f <= 0.0:
            continue
        win_ok = (
            (not has_out)
            or (float(t_out_frames[tid].item()) < 0.5)
            or (float(t_win_frames[tid].item()) >= float(min_tier_win_frames))
        )
        if t_cnt_f < max(2.0, float(min_tier_samples)):
            low_sample_tids.append(tid)
            low_sample_win_ok.append(win_ok)
            continue
        tm_bool = m_bool & (t_ids == tid)
        t_centered = a - t_means[tid]
        if scale_std:
            assert stats2 is not None
            t_std = (stats2[1 + tid] / t_counts[tid].clamp(min=1.0)).sqrt()
            if float(t_std.item()) <= 1e-8:
                low_sample_tids.append(tid)
                low_sample_win_ok.append(win_ok)
                continue
            t_centered = t_centered / (t_std + 1e-8)
        if not win_ok:
            t_centered = t_centered * float(loss_only_pg_scale)
        out = torch.where(tm_bool, t_centered, out)

    if low_sample_tids:
        rem_count = sum(t_counts[tid] for tid in low_sample_tids)
        rem_sum = sum(stats1[2 + 4 * tid + 1] for tid in low_sample_tids)
        rem_mask = torch.zeros_like(m_bool)
        for tid in low_sample_tids:
            rem_mask = rem_mask | (m_bool & (t_ids == tid))
        if float(rem_count.item()) >= 2.0:
            rem_mean = rem_sum / rem_count.clamp(min=1.0)
            rem_centered = a - rem_mean
            if scale_std and float(g_count.item()) >= 2.0 and float(g_std.item()) > 1e-8:
                rem_centered = rem_centered / (g_std + 1e-8)
            if not any(low_sample_win_ok):
                rem_centered = rem_centered * float(loss_only_pg_scale)
            out = torch.where(rem_mask, rem_centered, out)
        else:
            out = torch.where(rem_mask, torch.zeros_like(out), out)

    out = out * m
    stats_final = torch.zeros(2, dtype=acc_dtype, device=dev)
    stats_final[0] = m.sum()
    stats_final[1] = (out * m).sum()
    if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
        torch_dist.all_reduce(stats_final, op=torch_dist.ReduceOp.SUM)
    if float(stats_final[0].item()) >= 2.0:
        final_mean = stats_final[1] / stats_final[0].clamp(min=1.0)
        if abs(float(final_mean.item())) > 1e-6:
            out = (out - final_mean) * m
            stats_post = torch.zeros(2, dtype=acc_dtype, device=dev)
            stats_post[0] = m.sum()
            stats_post[1] = (out * m).sum()
            if is_distributed and torch_dist.is_available() and torch_dist.is_initialized():
                torch_dist.all_reduce(stats_post, op=torch_dist.ReduceOp.SUM)
            post_mean = float((stats_post[1] / stats_post[0].clamp(min=1.0)).item())
        else:
            post_mean = float(final_mean.item())
        if abs(post_mean) >= 1e-5:
            raise RuntimeError(
                "center_stage_advantages failed global zero-mean invariant: "
                f"|mean|={abs(post_mean):.3e}"
            )

    return out.to(dtype=adv.dtype)


def _masked_clipped_pg(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    clip_coef: float,
    *,
    tier_ids: torch.Tensor | None = None,
    min_samples_scale: float = 8.0,
    normalize_adv: bool = True,
    denom_override: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked clipped PPO surrogate, approx KL, and clip fraction for one stage."""
    denom = mask.sum()
    if denom_override is not None:
        total_d = float(denom_override)
        active = torch.tensor(
            1.0 if (total_d >= 1.0 and float(denom.item()) >= 1.0) else 0.0,
            dtype=new_lp.dtype,
            device=new_lp.device,
        )
        sample_scale = torch.tensor(
            min(1.0, total_d / max(1.0, float(min_samples_scale))),
            dtype=new_lp.dtype,
            device=new_lp.device,
        )
        denom_safe = torch.tensor(max(1.0, total_d), dtype=new_lp.dtype, device=new_lp.device)
    else:
        active = (denom >= 1.0).to(new_lp.dtype)
        sample_scale = (denom / max(1.0, min_samples_scale)).clamp(max=1.0)
        denom_safe = denom.clamp(min=1.0)
    dlp = new_lp - old_lp
    ratio = torch.exp(dlp.clamp(-20.0, 20.0))
    adv_n = _masked_norm(adv, mask, tier_ids=tier_ids) if normalize_adv else (adv * mask)
    pg1 = -adv_n * ratio
    pg2 = -adv_n * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    pg = active * sample_scale * ((torch.maximum(pg1, pg2) * mask).sum() / denom_safe)
    with torch.no_grad():
        kl = active * ((((ratio - 1.0) - dlp) * mask).sum() / denom_safe)
        clip_f = active * ((((ratio - 1.0).abs() > clip_coef).float() * mask).sum() / denom_safe)
    return pg, kl, clip_f


def _categorical_forward_kl(
    anc_lp: torch.Tensor,
    cur_lp: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-row masked `KL(anc || cur)` without `0 * (-inf)` NaNs."""
    p_anc = torch.where(mask, anc_lp.exp(), torch.zeros_like(anc_lp))
    diff = torch.where(mask, anc_lp - cur_lp, torch.zeros_like(anc_lp))
    return (p_anc * diff).sum(dim=-1)


def _categorical_js_div(
    anc_lp: torch.Tensor,
    cur_lp: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-row masked Jensen-Shannon divergence `0.5 * (KL(anc||m) + KL(cur||m))`."""
    p_anc = torch.where(mask, anc_lp.exp(), torch.zeros_like(anc_lp))
    p_cur = torch.where(mask, cur_lp.exp(), torch.zeros_like(cur_lp))
    log_mid = torch.log((0.5 * (p_anc + p_cur)).clamp_min(1e-12))
    kl_a = (p_anc * torch.where(mask, anc_lp - log_mid, torch.zeros_like(anc_lp))).sum(dim=-1)
    kl_c = (p_cur * torch.where(mask, cur_lp - log_mid, torch.zeros_like(cur_lp))).sum(dim=-1)
    return (0.5 * (kl_a + kl_c)).clamp_min(0.0)


def _masked_centered_slot_l2(
    slot_logits: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute centered L2 variance over legal hand slots when `>= 2` slots are legal."""
    sl_f = slot_logits.float()
    m_f = mask.to(dtype=torch.float32)
    n_legal = m_f.sum(dim=-1, keepdim=True)
    denom = n_legal.clamp_min(1.0)
    sl_mean = (sl_f * m_f).sum(dim=-1, keepdim=True) / denom
    centered = torch.where(mask, sl_f - sl_mean, torch.zeros_like(sl_f))
    l2 = (centered * centered).sum(dim=-1) / denom.squeeze(-1)
    return torch.where(n_legal.squeeze(-1) >= 2.0, l2, torch.zeros_like(l2))


def _masked_slot_mean_l2(
    slot_logits: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute squared mean of legal hand slot logits to bound uncentered drift."""
    sl_f = slot_logits.float()
    m_f = mask.to(dtype=torch.float32)
    n_legal = m_f.sum(dim=-1)
    denom = n_legal.clamp_min(1.0)
    sl_mean = (sl_f * m_f).sum(dim=-1) / denom
    return torch.where(n_legal >= 1.0, sl_mean * sl_mean, torch.zeros_like(sl_mean))


def _extract_checkpoint_model_state(
    ckpt: dict[str, Any],
    *,
    prefer_ema: bool = True,
) -> dict[str, Any]:
    """Return `ema_model_state` when requested and present, otherwise `model_state`."""
    if prefer_ema and isinstance(ckpt.get("ema_model_state"), dict):
        return ckpt["ema_model_state"]
    return ckpt["model_state"]


def _dist_to_fp32(dist: ActionDist) -> ActionDist:
    return ActionDist(
        type_logits=dist.type_logits.float(),
        slot_logits=dist.slot_logits.float(),
        tile_logits=dist.tile_logits.float(),
        type_mask=dist.type_mask,
        slot_mask=dist.slot_mask,
        tile_mask=dist.tile_mask,
    )


class _RolloutStorage:
    """Variable-length per-seat rollout buffer supporting fast-chain SMDP transitions."""

    def __init__(self, num_seats: int, seq_len: int, gru_dim: int) -> None:
        self.num_seats = int(num_seats)
        self.seq_len = int(seq_len)
        self.gru_dim = int(gru_dim)
        self.clear()

    def clear(self) -> None:
        """Reset all per-seat trajectories for the next rollout."""
        self._obs: list[dict[str, list[np.ndarray]]] = [
            {k: [] for k in _ENCODER_KEYS} for _ in range(self.num_seats)
        ]
        self._hx_init: list[list[np.ndarray]] = [[] for _ in range(self.num_seats)]
        self._anc_hx_init: list[list[np.ndarray]] = [[] for _ in range(self.num_seats)]
        self._fbc_hx_init: list[list[np.ndarray]] = [[] for _ in range(self.num_seats)]
        self._mir_hx_init: list[list[np.ndarray]] = [[] for _ in range(self.num_seats)]
        self._actions: list[list[int]] = [[] for _ in range(self.num_seats)]
        self._log_probs: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._lp_type: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._lp_slot: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._lp_tile: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._values_full: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._values_obs: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._rewards: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._dones: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._truncated: list[list[bool]] = [[] for _ in range(self.num_seats)]
        self._valid: list[list[bool]] = [[] for _ in range(self.num_seats)]
        self._dt_ticks: list[list[int]] = [[] for _ in range(self.num_seats)]
        self._opp_tier: list[list[int]] = [[] for _ in range(self.num_seats)]
        self._outcome_target: list[list[float]] = [[] for _ in range(self.num_seats)]
        self._outcome_mask: list[list[bool]] = [[] for _ in range(self.num_seats)]
        self._ep_start_idx: list[int] = [0 for _ in range(self.num_seats)]

    def add_seat_step(
        self,
        seat_idx: int,
        enc_batch: EncoderBatch,
        batch_row: int,
        hx_before: np.ndarray,
        action: int,
        log_prob: float,
        v_full: float,
        v_obs: float,
        *,
        valid: bool = True,
        lp_type: float = 0.0,
        lp_slot: float = 0.0,
        lp_tile: float = 0.0,
        opp_tier: int = 0,
        anc_hx_before: np.ndarray | None = None,
        fbc_hx_before: np.ndarray | None = None,
        mir_hx_before: np.ndarray | None = None,
    ) -> int:
        """Append one decision transition for `seat_idx` and return its transition index."""
        obs_lists = self._obs[seat_idx]
        for k in _ENCODER_KEYS:
            val = getattr(enc_batch, k)
            obs_lists[k].append(val[batch_row])
        self._hx_init[seat_idx].append(hx_before)
        if anc_hx_before is not None:
            self._anc_hx_init[seat_idx].append(anc_hx_before)
        if fbc_hx_before is not None:
            self._fbc_hx_init[seat_idx].append(fbc_hx_before)
        if mir_hx_before is not None:
            self._mir_hx_init[seat_idx].append(mir_hx_before)
        self._actions[seat_idx].append(int(action))
        self._log_probs[seat_idx].append(float(log_prob))
        self._lp_type[seat_idx].append(float(lp_type))
        self._lp_slot[seat_idx].append(float(lp_slot))
        self._lp_tile[seat_idx].append(float(lp_tile))
        self._values_full[seat_idx].append(float(v_full))
        self._values_obs[seat_idx].append(float(v_obs))
        self._rewards[seat_idx].append(0.0)
        self._dones[seat_idx].append(0.0)
        self._truncated[seat_idx].append(False)
        self._valid[seat_idx].append(bool(valid))
        self._dt_ticks[seat_idx].append(0)
        self._opp_tier[seat_idx].append(int(opp_tier))
        self._outcome_target[seat_idx].append(0.0)
        self._outcome_mask[seat_idx].append(False)
        return len(self._actions[seat_idx]) - 1

    def accumulate_outcome(
        self,
        seat_idx: int,
        trans_idx: int,
        reward_delta: float,
        dt_delta: int,
        done: bool,
        truncated: bool,
        forced: bool,
    ) -> None:
        """Accumulate rewards and duration over simulation sub-ticks onto `trans_idx`."""
        self._rewards[seat_idx][trans_idx] += float(reward_delta)
        self._dt_ticks[seat_idx][trans_idx] += int(dt_delta)
        if done:
            self._dones[seat_idx][trans_idx] = 1.0
        if truncated:
            self._truncated[seat_idx][trans_idx] = True
        if forced:
            self._valid[seat_idx][trans_idx] = False

    def mark_episode_outcome(
        self,
        seat_idx: int,
        end_trans_idx: int,
        outcome: float,
        truncated: bool,
    ) -> None:
        """Backfill undiscounted match outcome `{0.0, 0.5, 1.0}` for the finished episode."""
        start = self._ep_start_idx[seat_idx]
        end = min(int(end_trans_idx) + 1, len(self._outcome_target[seat_idx]))
        if (not truncated) and end > start:
            val = float(outcome)
            for idx in range(start, end):
                self._outcome_target[seat_idx][idx] = val
                self._outcome_mask[seat_idx][idx] = True
        self._ep_start_idx[seat_idx] = end

    def compute_gae_and_pack(
        self,
        next_v_full: np.ndarray,
        gamma: float,
        gae_lambda: float,
        decision_ticks: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Compute semi-MDP GAE per seat and pack padded `(N_chunks, seq_len, ...)` batches."""
        chunk_obs: dict[str, list[np.ndarray]] = {k: [] for k in _ENCODER_KEYS}
        chunk_actions: list[np.ndarray] = []
        chunk_old_lp: list[np.ndarray] = []
        chunk_old_lpt: list[np.ndarray] = []
        chunk_old_lps: list[np.ndarray] = []
        chunk_old_lptl: list[np.ndarray] = []
        chunk_old_vf: list[np.ndarray] = []
        chunk_adv: list[np.ndarray] = []
        chunk_ret: list[np.ndarray] = []
        chunk_dones_gru: list[np.ndarray] = []
        chunk_valid: list[np.ndarray] = []
        chunk_opp_tier: list[np.ndarray] = []
        chunk_outcome_target: list[np.ndarray] = []
        chunk_outcome_mask: list[np.ndarray] = []
        chunk_hx0: list[np.ndarray] = []
        chunk_anc_hx0: list[np.ndarray] = []
        chunk_fbc_hx0: list[np.ndarray] = []
        chunk_mir_hx0: list[np.ndarray] = []

        all_ret_valid: list[np.ndarray] = []
        all_vf_valid: list[np.ndarray] = []
        sl = self.seq_len
        base_ticks = float(max(1, decision_ticks))

        for s in range(self.num_seats):
            l_len = len(self._actions[s])
            if l_len == 0:
                continue

            vf_arr = np.asarray(self._values_full[s], dtype=np.float32)
            rew_arr = np.asarray(self._rewards[s], dtype=np.float32)
            dones_arr = np.asarray(self._dones[s], dtype=np.float32)
            trunc_arr = np.asarray(self._truncated[s], dtype=bool)
            valid_arr = np.asarray(self._valid[s], dtype=bool)
            dt_arr = np.asarray(self._dt_ticks[s], dtype=np.int32)

            adv_arr = np.zeros(l_len, dtype=np.float32)
            last = 0.0
            for t in reversed(range(l_len)):
                is_valid = bool(valid_arr[t])
                is_done = float(dones_arr[t]) > 0.5
                is_trunc = bool(trunc_arr[t])
                dt_ratio = float(max(1, int(dt_arr[t]))) / base_ticks
                g_t = gamma**dt_ratio
                l_t = gae_lambda**dt_ratio

                running = 0.0 if is_done else 1.0
                next_v = float(next_v_full[s]) if t == l_len - 1 else float(vf_arr[t + 1])
                bootstrap = float(vf_arr[t]) if is_trunc else next_v * running
                delta = float(rew_arr[t]) + g_t * bootstrap - float(vf_arr[t])
                cur_adv = delta + g_t * l_t * running * last
                adv_arr[t] = cur_adv if is_valid else 0.0
                last = adv_arr[t]

            ret_arr = adv_arr + vf_arr
            if np.any(valid_arr):
                all_ret_valid.append(ret_arr[valid_arr])
                all_vf_valid.append(vf_arr[valid_arr])

            act_arr = np.asarray(self._actions[s], dtype=np.int64)
            lp_arr = np.asarray(self._log_probs[s], dtype=np.float32)
            lpt_arr = np.asarray(self._lp_type[s], dtype=np.float32)
            lps_arr = np.asarray(self._lp_slot[s], dtype=np.float32)
            lptl_arr = np.asarray(self._lp_tile[s], dtype=np.float32)
            d_gru_arr = ((dones_arr > 0.5) | (~valid_arr)).astype(np.float32)
            v_f_arr = valid_arr.astype(np.float32)

            n_chunks_s = (l_len + sl - 1) // sl
            pad = n_chunks_s * sl - l_len

            def _pad_and_chunk(
                arr: np.ndarray,
                pad_val: float = 0.0,
                _pad: int = pad,
                _nc: int = n_chunks_s,
            ) -> np.ndarray:
                if _pad > 0:
                    pad_shape = (_pad, *arr.shape[1:])
                    arr = np.concatenate(
                        [arr, np.full(pad_shape, pad_val, dtype=arr.dtype)], axis=0
                    )
                return arr.reshape(_nc, sl, *arr.shape[1:])

            obs_s = self._obs[s]
            for k in _ENCODER_KEYS:
                stacked = np.stack(obs_s[k], axis=0)
                chunked = _pad_and_chunk(stacked)
                if k == "type_mask" and pad > 0:
                    chunked[-1, sl - pad :, 0] = True
                chunk_obs[k].append(chunked)

            chunk_actions.append(_pad_and_chunk(act_arr, 0))
            chunk_old_lp.append(_pad_and_chunk(lp_arr, 0.0))
            chunk_old_lpt.append(_pad_and_chunk(lpt_arr, 0.0))
            chunk_old_lps.append(_pad_and_chunk(lps_arr, 0.0))
            chunk_old_lptl.append(_pad_and_chunk(lptl_arr, 0.0))
            chunk_old_vf.append(_pad_and_chunk(vf_arr, 0.0))
            chunk_adv.append(_pad_and_chunk(adv_arr, 0.0))
            chunk_ret.append(_pad_and_chunk(ret_arr, 0.0))
            chunk_dones_gru.append(_pad_and_chunk(d_gru_arr, 1.0))
            chunk_valid.append(_pad_and_chunk(v_f_arr, 0.0))
            tier_arr = np.asarray(self._opp_tier[s], dtype=np.int64)
            chunk_opp_tier.append(_pad_and_chunk(tier_arr, 0))
            out_t_arr = np.asarray(self._outcome_target[s], dtype=np.float32)
            out_m_arr = np.asarray(self._outcome_mask[s], dtype=bool).astype(np.float32)
            chunk_outcome_target.append(_pad_and_chunk(out_t_arr, 0.0))
            chunk_outcome_mask.append(_pad_and_chunk(out_m_arr, 0.0))
            hx_indices = [c * sl for c in range(n_chunks_s)]
            chunk_hx0.append(
                np.stack([self._hx_init[s][idx] for idx in hx_indices], axis=0).astype(np.float32)
            )
            if len(self._anc_hx_init[s]) == l_len:
                chunk_anc_hx0.append(
                    np.stack([self._anc_hx_init[s][idx] for idx in hx_indices], axis=0).astype(
                        np.float32
                    )
                )
            if len(self._fbc_hx_init[s]) == l_len:
                chunk_fbc_hx0.append(
                    np.stack([self._fbc_hx_init[s][idx] for idx in hx_indices], axis=0).astype(
                        np.float32
                    )
                )
            if len(self._mir_hx_init[s]) == l_len:
                chunk_mir_hx0.append(
                    np.stack([self._mir_hx_init[s][idx] for idx in hx_indices], axis=0).astype(
                        np.float32
                    )
                )

        out: dict[str, np.ndarray] = {
            k: np.concatenate(v_list, axis=0) for k, v_list in chunk_obs.items()
        }
        out["actions"] = np.concatenate(chunk_actions, axis=0)
        out["old_log_probs"] = np.concatenate(chunk_old_lp, axis=0)
        out["old_lp_type"] = np.concatenate(chunk_old_lpt, axis=0)
        out["old_lp_slot"] = np.concatenate(chunk_old_lps, axis=0)
        out["old_lp_tile"] = np.concatenate(chunk_old_lptl, axis=0)
        out["old_values_full"] = np.concatenate(chunk_old_vf, axis=0)
        out["advantages"] = np.concatenate(chunk_adv, axis=0)
        out["returns"] = np.concatenate(chunk_ret, axis=0)
        out["dones_gru"] = np.concatenate(chunk_dones_gru, axis=0)
        out["valid"] = np.concatenate(chunk_valid, axis=0)
        out["opp_tier"] = np.concatenate(chunk_opp_tier, axis=0)
        out["outcome_target"] = np.concatenate(chunk_outcome_target, axis=0)
        out["outcome_mask"] = np.concatenate(chunk_outcome_mask, axis=0)
        out["hx0"] = np.concatenate(chunk_hx0, axis=0)
        if len(chunk_anc_hx0) == len(chunk_hx0):
            out["anc_hx0"] = np.concatenate(chunk_anc_hx0, axis=0)
        if len(chunk_fbc_hx0) == len(chunk_hx0):
            out["fbc_hx0"] = np.concatenate(chunk_fbc_hx0, axis=0)
        if len(chunk_mir_hx0) == len(chunk_hx0):
            out["mir_hx0"] = np.concatenate(chunk_mir_hx0, axis=0)

        ev = 0.0
        if all_ret_valid:
            y = np.concatenate(all_ret_valid, axis=0)
            y_pred = np.concatenate(all_vf_valid, axis=0)
            y_var = float(np.var(y))
            ev = float(1.0 - np.var(y - y_pred) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

        self.clear()
        return out, {"explained_variance": ev}


class RecurrentPPOLearner:
    """Recurrent CTDE PPO trainer built on `CrforgeVecEnv` and `DilatedResNetGRU`."""

    def __init__(self, config: PPOConfig) -> None:
        self.config = config
        self._prestarted_everlight: Any | None = None
        self._fl_catalog: Any | None = None
        if (
            _config_uses_opponent(config, "everlight")
            or int(config.det_eval_everlight_episodes) > 0
        ):
            from teachers.fl_royale_adapter import (
                FirstLightBatchedPolicyOpponent,
                FirstLightCatalogIndex,
                resolve_firstlight_paths,
            )

            fl_dir, fl_ckpt = resolve_firstlight_paths(
                config.everlight_dir or None,
                config.everlight_checkpoint or None,
            )
            self._fl_catalog = FirstLightCatalogIndex(fl_dir)
            ev_dev = _resolve_everlight_device(config)
            fl_opp = FirstLightBatchedPolicyOpponent(
                checkpoint=fl_ckpt,
                firstlight_dir=fl_dir,
                device=ev_dev,
                sample=bool(config.everlight_sample),
            )
            fl_opp.start_process(wait_ready=True)
            self._prestarted_everlight = fl_opp
            if int(os.environ.get("RANK", "0")) == 0:
                print(
                    f"[PPO] pre-started Everlight batch server "
                    f"(device={ev_dev}, ckpt={fl_ckpt.name}) before JVM/DDP init",
                    flush=True,
                )

        try:
            self._init_after_prestart(config)
        except Exception:
            if self._prestarted_everlight is not None:
                try:
                    self._prestarted_everlight.close()
                except Exception:
                    pass
                self._prestarted_everlight = None
            raise

    def _init_after_prestart(self, config: PPOConfig) -> None:
        self.rank, self.world_size, self.local_rank, self.device = _init_distributed_if_needed(
            config.device
        )
        self.is_distributed = self.world_size > 1
        self.is_main_process = self.rank == 0
        torch.manual_seed(config.seed)
        self.rank_seed = int(config.seed) + 100_000 * self.rank
        self.rng = np.random.default_rng(self.rank_seed)

        self.out_dir = Path(config.out_dir).expanduser().resolve()
        if self.is_main_process:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.is_distributed:
            torch_dist.barrier()

        local_num_envs = (
            max(1, int(config.num_envs) // self.world_size)
            if self.is_distributed
            else int(config.num_envs)
        )
        local_threads = (
            max(1, int(config.threads) // self.world_size)
            if self.is_distributed
            else int(config.threads)
        )

        env_cfg = EnvConfig(
            num_envs=local_num_envs,
            threads=local_threads,
            decision_ticks=config.decision_ticks,
            fast_chain_ticks=config.fast_chain_ticks,
            max_fast_chain=config.max_fast_chain,
            level=config.level,
            tower_level=config.tower_level,
            max_ticks=config.max_ticks,
            inactivity_limit_seconds=config.inactivity_limit_seconds,
            inactivity_mode=config.inactivity_mode,
            force_opening_play=config.force_opening_play,
            opening_trigger_elixir=config.opening_trigger_elixir,
            opening_cycle_max_cost=config.opening_cycle_max_cost,
            high_elixir_wait_min_elixir=config.high_elixir_wait_min_elixir,
            high_elixir_wait_empty_board_min_elixir=(
                config.high_elixir_wait_empty_board_min_elixir
            ),
            ability_retrigger_min_ticks=config.ability_retrigger_min_ticks,
            early_heavy_open_max_elixir=config.early_heavy_open_max_elixir,
            delay=DelayWrapperConfig(
                enabled=config.extra_delay_enabled,
                min_ticks=config.extra_delay_min_ticks,
                max_ticks=config.extra_delay_max_ticks,
                decision_ticks=config.decision_ticks,
            ),
            jvm_heap=config.jvm_heap,
            seed=self.rank_seed,
        )
        self.env = CrforgeVecEnv(env_cfg)
        self.card_stats = CardStatsTable(self.env.tables_dir)
        self.encoder = ObsEncoder(self.env.schema, self.env.vocab_names, self.card_stats)
        self.model = DilatedResNetGRU(self.encoder.card_stats_matrix, config.model).to(self.device)
        if self.is_distributed:
            _broadcast_model(self.model, src=0)
        self.optimizer = self._build_optimizer()
        self.use_amp = bool(config.use_amp and self.device.type == "cuda")
        self.grad_scaler = torch.amp.GradScaler(
            "cuda", init_scale=16384.0, enabled=self.use_amp
        )
        self.reward_shaper = RewardShaper(self.env.schema, self.env.num_envs, config.reward)

        n_envs = self.env.num_envs
        self.self_play = config.opponent == "self"
        if self.self_play:
            self.env_indices = np.repeat(np.arange(n_envs), 2)
            self.seat_indices = np.tile(np.array([0, 1], dtype=np.int32), n_envs)
        else:
            self.env_indices = np.arange(n_envs, dtype=np.int32)
            self.seat_indices = (np.arange(n_envs, dtype=np.int32)) % 2

        self._fl_adapters: dict[int, Any] = {}
        self._fl_session_started = np.zeros(n_envs, dtype=bool)
        self._fl_env_sample = np.zeros(n_envs, dtype=bool)
        self._fl_ep_seq: int = 0
        self._opp_callables: dict[str, Any] = {}
        self._opp_mix_names, self._opp_mix_probs = self._parse_opponent_mix()
        self.opponent_policy = self._build_opponent(config.opponent)
        self._env_opp_kind: list[str] = [config.opponent] * n_envs
        self._meta_deck_ema_wr: dict[str, float] = {d.name: 0.5 for d in META_OPPONENT_DECKS}
        self._env_opp_deck_name: list[str] = [""] * n_envs
        self._meta_cards_to_name: dict[tuple[str, ...], str] = {
            tuple(d.cards): d.name for d in META_OPPONENT_DECKS
        }
        self.opp_rngs = [
            np.random.default_rng(self.rank_seed + 1000 + i) for i in range(n_envs)
        ]

        self.num_seats = len(self.env_indices)
        self._seat_mirrored = np.zeros(self.num_seats, dtype=bool)
        self.storage = _RolloutStorage(
            self.num_seats,
            config.seq_len,
            config.model.gru_dim,
        )
        self.update_step = 0
        self.env_steps = 0
        self.hx = self.model.init_hidden(self.num_seats, self.device)
        self.anchor_model: DilatedResNetGRU | None = None
        self.anchor_hx: torch.Tensor | None = None
        self.frozen_bc_model: DilatedResNetGRU | None = None
        self.frozen_bc_hx: torch.Tensor | None = None
        self.ema_model: DilatedResNetGRU | None = None
        self.mir_hx: torch.Tensor | None = None
        self._anchor_source: Path | None = None
        self._restored_ema_state: dict[str, Any] | None = None
        self._restored_anchor_state: dict[str, Any] | None = None
        self._restored_frozen_bc_state: dict[str, Any] | None = None
        self._snapshot_pool: dict[int, dict[str, Any]] = {}
        self._next_snap_id: int = 0
        self._opp_models: dict[int, DilatedResNetGRU] = {}
        self._opp_hx: torch.Tensor | None = None
        self._env_snap_id = np.full(n_envs, -1, dtype=np.int64)
        self._best_det_key: tuple[float, float] = (-1.0, -1.0)
        self._best_el_key: tuple[float, float] = (-1.0, -1.0)
        self._top_det_ckpts: list[tuple[float, float, int, str]] = []
        self._last_det_wr_scripted: float = 0.0
        self._last_det_wr_search_d0: float = 0.0
        self._last_det_wr_search_d1: float = 0.0
        self._last_det_wr_everlight: float = 0.0
        self._last_det_wr_everlight_meta: float = 0.0
        self._last_det_wr_everlight_mirror: float = 0.0
        self._last_det_wr_everlight_raw: float = 0.0
        self._last_det_wr_everlight_t05: float = 0.0
        self._last_det_wait10_rate: float = 0.0
        self._last_det_wait10_count: int = 0
        self._last_det_wait10_total: int = 0
        self._last_det_wait10_clean_rate: float = 0.0
        self._last_det_wait10_clean_count: int = 0
        self._last_det_wait10_clean_total: int = -1
        self._last_det_wait10_uncond_rate: float = 0.0
        self._last_det_wait10_triggered: bool = False
        self._last_det_min_wr: float = 0.0
        self._last_det_mean_wr: float = 0.0
        self._last_det_micro_pass_rate: float = 0.0
        self._last_det_active_cards: float = 0.0
        self._last_det_composite_score: float = 0.0
        self._adaptive_bc_kl_mult: float = 1.0
        self._bc_aux_chunks: list[dict[str, np.ndarray]] = []
        self._sil_everlight_chunks: deque[dict[str, np.ndarray]] = deque(
            maxlen=max(1, int(config.bc_aux_sil_everlight_max_chunks))
        )
        self._sil_mirror_chunks: deque[dict[str, np.ndarray]] = deque(
            maxlen=max(1, int(config.bc_aux_sil_mirror_max_chunks))
        )
        self._sil_is_spell_lut = (
            np.asarray(
                self.encoder.card_stats_matrix[:, STAT_NAMES.index("is_spell")],
                dtype=np.float32,
            )
            > 0.5
        )
        self._sil_is_bldg_lut = (
            np.asarray(
                self.encoder.card_stats_matrix[:, STAT_NAMES.index("is_building")],
                dtype=np.float32,
            )
            > 0.5
        )
        self._sil_is_wincon_lut = (
            np.asarray(
                self.encoder.card_stats_matrix[:, STAT_NAMES.index("targets_buildings_only")],
                dtype=np.float32,
            )
            > 0.5
        )
        self._sil_is_ability_lut = (
            np.asarray(
                self.encoder.card_stats_matrix[:, STAT_NAMES.index("has_ability")],
                dtype=np.float32,
            )
            > 0.5
        )
        self._sil_is_eq_lut = build_is_eq_lut(
            self.env.vocab_names, len(self.encoder.card_stats_matrix)
        )
        self._has_bc_aux: bool = False
        self._initialized = False
        self.syncer = self._build_syncer() if self.is_main_process else None
        if self.is_distributed and self.is_main_process:
            print(
                f"[PPO] distributed world_size={self.world_size} device={self.device} "
                f"local_envs={n_envs} local_threads={local_threads}",
                flush=True,
            )

    def _build_optimizer(self) -> torch.optim.AdamW:
        # Throttle ONLY tile_prior_basis so tile_conv / spatial_proj / slot_film co-adapt at 1.0x LR
        prior_params: list[nn.Parameter] = []
        base_params: list[nn.Parameter] = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "tile_prior_basis" in name:
                prior_params.append(param)
            else:
                base_params.append(param)
        groups: list[dict[str, Any]] = [
            {"params": base_params, "lr": self.config.lr, "lr_scale": 1.0}
        ]
        if prior_params:
            scale = float(self.config.tile_prior_lr_scale)
            groups.append(
                {"params": prior_params, "lr": self.config.lr * scale, "lr_scale": scale}
            )
        return torch.optim.AdamW(
            groups,
            eps=1e-5,
            weight_decay=self.config.weight_decay,
        )

    def _parse_opponent_mix(self) -> tuple[list[str], np.ndarray]:
        items = [
            (str(k), max(0.0, float(v)))
            for k, v in self.config.opponent_mix.items()
            if float(v) > 0.0
        ]
        if not items:
            return ["random"], np.asarray([1.0], dtype=np.float64)
        names = [k for k, _ in items]
        probs = np.asarray([v for _, v in items], dtype=np.float64)
        probs /= probs.sum()
        return names, probs

    def _all_configured_opponents(self) -> set[str]:
        opps = set(self._opp_mix_names)
        for stage in self.config.opponent_curriculum:
            mix = stage.get("mix") or {}
            for k, v in mix.items():
                if float(v) > 0.0:
                    opps.add(str(k))
        return opps

    def _build_single_opponent(self, name: str):
        if name == "random":
            return random_opponent
        if name == "wait":
            return wait_opponent
        if name == "scripted":
            bot = ScriptedBot()
            bot.bind(self.env.vb)
            return bot
        if name == "search_d0":
            from teachers.search_teacher import SearchTeacher

            teacher = SearchTeacher(depth=0, card_stats=self.card_stats)
            teacher.bind(self.env.vb)
            return teacher
        if name == "search_d1":
            from teachers.search_teacher import SearchTeacher

            teacher = SearchTeacher(
                depth=1,
                max_candidates=int(self.config.search_d1_max_candidates),
                horizon_ticks=int(self.config.search_d1_horizon_ticks),
                card_stats=self.card_stats,
            )
            teacher.bind(self.env.vb)
            return teacher
        if name == "everlight":
            if self._prestarted_everlight is not None:
                return self._prestarted_everlight
            from teachers.fl_royale_adapter import (
                FirstLightBatchedPolicyOpponent,
                FirstLightCatalogIndex,
                resolve_firstlight_paths,
            )

            fl_dir, fl_ckpt = resolve_firstlight_paths(
                self.config.everlight_dir or None,
                self.config.everlight_checkpoint or None,
            )
            if self._fl_catalog is None:
                self._fl_catalog = FirstLightCatalogIndex(fl_dir)
            ev_dev = _resolve_everlight_device(self.config)
            return FirstLightBatchedPolicyOpponent(
                checkpoint=fl_ckpt,
                firstlight_dir=fl_dir,
                device=ev_dev,
                sample=bool(self.config.everlight_sample),
            )
        if name == "self_snapshot":
            return None
        raise ValueError(f"Unsupported training opponent: {name!r}")

    def _build_opponent(self, name: str):
        if name == "self":
            return None
        if name == "mixed":
            for k in sorted(self._all_configured_opponents()):
                if k != "self_snapshot":
                    self._opp_callables[k] = self._build_single_opponent(k)
            first_callable = next(
                (k for k in self._opp_mix_names if k in self._opp_callables), None
            )
            return self._opp_callables[first_callable] if first_callable else None
        opp = self._build_single_opponent(name)
        if opp is not None:
            self._opp_callables[name] = opp
        return opp

    def _build_syncer(self) -> CheckpointSyncer | None:
        if self.config.sync_interval_minutes <= 0:
            return None
        backend = build_backend(
            self.config.sync_backend,
            local_dir=self.config.sync_local_dir,
            hf_repo_id=self.config.sync_hf_repo_id or None,
            r2_bucket=self.config.sync_r2_bucket or None,
            prefix=self.config.sync_prefix,
        )
        pm = self.config.sync_primary_metric
        if pm == "auto":
            if self.config.opponent == "mixed" and "scripted" in self._all_configured_opponents():
                pm = "wr100_scripted"
            else:
                pm = "win_rate"
        return CheckpointSyncer(
            backend,
            keep_top_k=self.config.keep_top_k,
            milestone_interval=self.config.milestone_interval,
            primary_metric=pm,
        )

    def prepare_initialization(self) -> None:
        """Apply `init_checkpoint` or BC warm-start (with HF cache) and build KL/EMA models."""
        if self._initialized:
            return
        bc_aux_enabled = float(self.config.bc_aux_coef) > 0.0 or (
            self.config.bc_aux_coef_end is not None
            and float(self.config.bc_aux_coef_end) > 0.0
        )
        bc_cache_name = str(self.config.bc_cache_init_name or "bc_init.pt")
        aux_cache_name = str(self.config.bc_cache_aux_name or "bc_aux_chunks.pt")
        bc_path = self.out_dir / bc_cache_name
        aux_cache_path = self.out_dir / aux_cache_name

        if self.update_step == 0:
            if self.config.init_checkpoint:
                ckpt_path = Path(self.config.init_checkpoint).expanduser().resolve()
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                init_state = _extract_checkpoint_model_state(
                    ckpt, prefer_ema=bool(self.config.init_use_ema)
                )
                self.model.load_state_dict_compat(init_state, zero_init_new_branches=True)
                self.optimizer = self._build_optimizer()
                self.update_step = 0
                self.env_steps = 0
                self._anchor_source = ckpt_path
                if self.is_main_process:
                    used_ema = bool(
                        self.config.init_use_ema and isinstance(ckpt.get("ema_model_state"), dict)
                    )
                    print(
                        f"[PPO] loaded init_checkpoint={ckpt_path} (ema={used_ema})",
                        flush=True,
                    )
                if bc_aux_enabled:
                    if (
                        self.is_main_process
                        and self.syncer is not None
                        and not aux_cache_path.is_file()
                    ):
                        self.syncer.download_auxiliary_file(aux_cache_name, aux_cache_path)
                    if self.is_distributed:
                        torch_dist.barrier()
                    if not aux_cache_path.is_file():
                        base_chunks: list[dict[str, np.ndarray]] = []
                        if str(self.config.bc_aux_chunks_path).strip():
                            base_p = Path(self.config.bc_aux_chunks_path).expanduser().resolve()
                            if base_p.is_file():
                                raw_base = list(
                                    torch.load(base_p, map_location="cpu", weights_only=False)
                                )
                                base_chunks, dropped_base = _filter_compatible_aux_chunks(raw_base)
                                if dropped_base > 0 and self.is_main_process:
                                    print(
                                        f"[PPO] discarded {dropped_base} incompatible legacy "
                                        f"aux chunks from {base_p.name}",
                                        flush=True,
                                    )
                        d0_ep_n = int(self.config.bc_aux_targeted_d0_episodes)
                        d0_ch_n = int(self.config.bc_aux_targeted_d0_chunks)
                        d1_ep_n = int(self.config.bc_aux_targeted_d1_episodes)
                        d1_ch_n = int(self.config.bc_aux_targeted_d1_chunks)
                        use_spell_drills = bool(self.config.bc_aux_include_spell_micro_drills)
                        if self.is_main_process:
                            targeted_chunks: list[dict[str, np.ndarray]] = []
                            if use_spell_drills:
                                targeted_chunks.extend(
                                    collect_spell_micro_drill_aux_chunks(
                                        self.encoder,
                                        seq_len=int(self.config.seq_len),
                                        burn_in=int(self.config.bc_aux_burn_in),
                                        drill_categories=tuple(
                                            self.config.bc_aux_micro_drill_categories
                                        ),
                                        targeted_drill_ids=tuple(
                                            self.config.bc_aux_targeted_micro_drill_ids
                                        ),
                                        targeted_drill_repeats=int(
                                            self.config.bc_aux_targeted_micro_drill_repeats
                                        ),
                                        install=self.env.install_dir,
                                        tables=self.env.tables_dir,
                                        seed=self.rank_seed + 9101,
                                    )
                                )
                            if d0_ep_n > 0 and d0_ch_n > 0:
                                targeted_chunks.extend(
                                    collect_targeted_d1_aux_chunks(
                                        self.env,
                                        self.encoder,
                                        num_episodes=d0_ep_n,
                                        max_chunks=d0_ch_n,
                                        seq_len=int(self.config.seq_len),
                                        burn_in=int(self.config.bc_aux_burn_in),
                                        seed=self.rank_seed + 9051,
                                        decision_ticks=int(self.config.decision_ticks),
                                        fast_chain_ticks=int(self.config.fast_chain_ticks),
                                        max_fast_chain=int(self.config.max_fast_chain),
                                        gamma=float(self.config.gamma),
                                        reward_cfg=self.config.reward,
                                        teacher_depth=0,
                                        spell_quota_frac=float(self.config.bc_aux_d0_spell_quota),
                                        wincon_bldg_quota_frac=float(
                                            self.config.bc_aux_d0_wb_quota
                                        ),
                                        ability_quota_frac=float(
                                            self.config.bc_aux_d0_ability_quota
                                        ),
                                    )
                                )
                            if d1_ep_n > 0 and d1_ch_n > 0:
                                targeted_chunks.extend(
                                    collect_targeted_d1_aux_chunks(
                                        self.env,
                                        self.encoder,
                                        num_episodes=d1_ep_n,
                                        max_chunks=d1_ch_n,
                                        seq_len=int(self.config.seq_len),
                                        burn_in=int(self.config.bc_aux_burn_in),
                                        seed=self.rank_seed + 9001,
                                        decision_ticks=int(self.config.decision_ticks),
                                        fast_chain_ticks=int(self.config.fast_chain_ticks),
                                        max_fast_chain=int(self.config.max_fast_chain),
                                        gamma=float(self.config.gamma),
                                        reward_cfg=self.config.reward,
                                        teacher_depth=1,
                                        horizon_ticks=int(
                                            self.config.bc_aux_targeted_d1_horizon_ticks
                                        ),
                                        spell_quota_frac=float(self.config.bc_aux_d1_spell_quota),
                                        wincon_bldg_quota_frac=float(
                                            self.config.bc_aux_d1_wb_quota
                                        ),
                                        ability_quota_frac=float(
                                            self.config.bc_aux_d1_ability_quota
                                        ),
                                    )
                                )
                            el_win_ep_n = int(self.config.bc_aux_el_win_episodes)
                            el_win_ch_n = int(self.config.bc_aux_el_win_chunks)
                            el_win_opp = self._prestarted_everlight or self._opp_callables.get(
                                "everlight"
                            )
                            if el_win_ep_n > 0 and el_win_ch_n > 0 and el_win_opp is not None:
                                el_win_chunks, el_win_stats = (
                                    collect_win_filtered_everlight_bc_aux_chunks(
                                        self.encoder,
                                        el_win_opp,
                                        self._fl_catalog,
                                        num_episodes=el_win_ep_n,
                                        max_chunks=el_win_ch_n,
                                        seq_len=int(self.config.seq_len),
                                        burn_in=int(self.config.bc_aux_burn_in),
                                        decision_ticks=int(self.config.decision_ticks),
                                        fast_chain_ticks=int(self.config.fast_chain_ticks),
                                        max_fast_chain=int(self.config.max_fast_chain),
                                        level=int(self.config.level),
                                        tower_level=int(self.config.tower_level),
                                        threads=max(1, min(4, int(self.config.threads))),
                                        seed=self.rank_seed + 9201,
                                        install=self.env.install_dir,
                                        tables=self.env.tables_dir,
                                    )
                                )
                                print(
                                    f"[PPO] collected win-filtered Everlight bc_aux: "
                                    f"wins={el_win_stats['wins']}/{el_win_stats['episodes']} "
                                    f"chunks={el_win_stats['chunks']}",
                                    flush=True,
                                )
                                targeted_chunks.extend(el_win_chunks)
                            max_ch_cap = int(self.config.bc_aux_max_chunks)
                            if max_ch_cap > 0:
                                keep_base = max(0, max_ch_cap - len(targeted_chunks))
                                merged_chunks = (base_chunks[:keep_base] + targeted_chunks)[
                                    :max_ch_cap
                                ]
                            else:
                                merged_chunks = base_chunks + targeted_chunks
                            if merged_chunks:
                                eff_b = min(
                                    max(0, int(self.config.bc_aux_burn_in)),
                                    int(self.config.seq_len) // 2,
                                )
                                play_n = 0
                                spell_n = 0
                                ab_n = 0
                                ab_lut = self._sil_is_ability_lut
                                n_v = max(1, len(ab_lut))
                                for ch in merged_chunks:
                                    v_sl = ch["valid"][eff_b:]
                                    a_sl = ch["actions"][eff_b:]
                                    p_sl = (
                                        v_sl
                                        & (a_sl >= ACTION_PLAY_CARD)
                                        & (a_sl < FIRST_ABILITY_ACTION)
                                    )
                                    play_n += int(p_sl.sum())
                                    if "is_spell_play" in ch:
                                        spell_n += int((ch["is_spell_play"][eff_b:] & p_sl).sum())
                                    if "is_ability_play" in ch:
                                        ab_n += int((ch["is_ability_play"][eff_b:] & p_sl).sum())
                                    elif bool(p_sl.any()):
                                        p_idx = np.flatnonzero(p_sl)
                                        sl_i = np.clip(
                                            (a_sl[p_idx] - ACTION_PLAY_CARD) // NUM_TILES,
                                            0,
                                            HAND_SLOTS - 1,
                                        )
                                        c_i = np.clip(
                                            ch["hand_ids"][eff_b:][p_idx, sl_i], 0, n_v - 1
                                        )
                                        ab_n += int(ab_lut[c_i].sum())
                                sp_pct = 100.0 * float(spell_n) / float(max(1, play_n))
                                print(
                                    f"[PPO] built {aux_cache_name}: chunks={len(merged_chunks)} "
                                    f"play_frames={play_n} spell_frames={spell_n} ({sp_pct:.1f}%) "
                                    f"ab_frames={ab_n}",
                                    flush=True,
                                )
                                torch.save(merged_chunks, aux_cache_path)
                                if self.syncer is not None:
                                    self.syncer.sync_auxiliary_file(
                                        aux_cache_path, aux_cache_name
                                    )
                        if self.is_distributed:
                            torch_dist.barrier()
                    if aux_cache_path.is_file():
                        try:
                            raw_aux = list(
                                torch.load(aux_cache_path, map_location="cpu", weights_only=False)
                            )
                            self._bc_aux_chunks, dropped_aux = _filter_compatible_aux_chunks(
                                raw_aux
                            )
                            if dropped_aux > 0 and self.is_main_process:
                                print(
                                    f"[PPO] discarded {dropped_aux} incompatible legacy aux "
                                    f"chunks from {aux_cache_path.name}",
                                    flush=True,
                                )
                        except Exception:
                            self._bc_aux_chunks = []
            elif self.config.bc_warmstart.enabled:
                if self.is_main_process and self.syncer is not None:
                    if not bc_path.is_file():
                        self.syncer.download_auxiliary_file(bc_cache_name, bc_path)
                    if bc_aux_enabled and not aux_cache_path.is_file():
                        self.syncer.download_auxiliary_file(aux_cache_name, aux_cache_path)
                if self.is_distributed:
                    torch_dist.barrier()

                cache_ok = False
                if bc_path.is_file() and (not bc_aux_enabled or aux_cache_path.is_file()):
                    try:
                        cached_bc = torch.load(
                            bc_path, map_location=self.device, weights_only=False
                        )
                        if (
                            cached_bc.get("model_config") == self.config.model.to_dict()
                            and cached_bc.get("encoder_version") == ENCODER_VERSION
                        ):
                            aux_valid = True
                            if bc_aux_enabled and aux_cache_path.is_file():
                                raw_aux = list(
                                    torch.load(
                                        aux_cache_path, map_location="cpu", weights_only=False
                                    )
                                )
                                filtered_aux, dropped_aux = _filter_compatible_aux_chunks(raw_aux)
                                if dropped_aux > 0 and not filtered_aux:
                                    aux_valid = False
                                    if self.is_main_process:
                                        print(
                                            f"[PPO] discarding {dropped_aux} incompatible legacy "
                                            "aux chunks (missing required keys); regenerating.",
                                            flush=True,
                                        )
                                else:
                                    self._bc_aux_chunks = filtered_aux
                            if aux_valid:
                                self.model.load_state_dict_compat(
                                    cached_bc["model_state"], zero_init_new_branches=True
                                )
                                self.optimizer = self._build_optimizer()
                                self.update_step = 0
                                self.env_steps = 0
                                self._anchor_source = bc_path
                                cache_ok = True
                                if self.is_main_process:
                                    print(
                                        f"[PPO] loaded cached Stage-0 BC from {bc_path.name} "
                                        f"(aux_chunks={len(self._bc_aux_chunks)})",
                                        flush=True,
                                    )
                    except Exception as exc:
                        if self.is_main_process:
                            print(
                                f"[PPO] Stage-0 cache unusable ({exc}); regenerating BC.",
                                flush=True,
                            )
                        cache_ok = False

                if not cache_ok:
                    bc_cfg = BCWarmstartConfig(
                        **{
                            **asdict(self.config.bc_warmstart),
                            "num_envs": self.env.num_envs,
                            "threads": max(1, int(self.config.threads) // self.world_size),
                            "decision_ticks": self.config.decision_ticks,
                            "fast_chain_ticks": self.config.fast_chain_ticks,
                            "max_fast_chain": self.config.max_fast_chain,
                            "level": self.config.level,
                            "tower_level": self.config.tower_level,
                            "max_ticks": self.config.max_ticks,
                            "inactivity_limit_seconds": self.config.inactivity_limit_seconds,
                            "inactivity_mode": self.config.inactivity_mode,
                            "force_opening_play": self.config.force_opening_play,
                            "opening_trigger_elixir": self.config.opening_trigger_elixir,
                            "opening_cycle_max_cost": self.config.opening_cycle_max_cost,
                            "extra_delay_enabled": self.config.extra_delay_enabled,
                            "extra_delay_min_ticks": self.config.extra_delay_min_ticks,
                            "extra_delay_max_ticks": self.config.extra_delay_max_ticks,
                            "use_meta_pool": self.config.use_meta_pool,
                            "gamma": self.config.gamma,
                        }
                    )
                    bc_res = train_bc_warmstart(
                        bc_cfg,
                        model=self.model,
                        model_config=self.config.model,
                        env=self.env,
                        encoder=self.encoder,
                        reward_cfg=self.config.reward,
                        out_path=bc_path,
                        device=self.device,
                        aux_max_chunks=(
                            int(self.config.bc_aux_max_chunks) if bc_aux_enabled else 0
                        ),
                        aux_seq_len=int(self.config.seq_len),
                        aux_sb_cap_frac=float(self.config.bc_aux_sb_cap),
                        aux_spell_quota_frac=float(self.config.bc_aux_spell_quota),
                        aux_wincon_bldg_quota_frac=float(self.config.bc_aux_wb_quota),
                        aux_burn_in=int(self.config.bc_aux_burn_in),
                    )
                    self._bc_aux_chunks = list(bc_res.get("aux_chunks") or [])
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    self.optimizer = self._build_optimizer()
                    self.update_step = 0
                    self.env_steps = 0
                    self._anchor_source = bc_path
                    if self.is_main_process:
                        if self._bc_aux_chunks:
                            torch.save(self._bc_aux_chunks, aux_cache_path)
                        if self.syncer is not None:
                            self.syncer.sync_auxiliary_file(bc_path, bc_cache_name)
                            if bc_cache_name != "bc_init.pt":
                                self.syncer.sync_auxiliary_file(bc_path, "bc_init.pt")
                            if self._bc_aux_chunks and aux_cache_path.is_file():
                                self.syncer.sync_auxiliary_file(aux_cache_path, aux_cache_name)
        else:
            if self.is_main_process and self.syncer is not None:
                if not bc_path.is_file() and not (self.out_dir / "bc_init.pt").is_file():
                    self.syncer.download_auxiliary_file(bc_cache_name, bc_path)
                if bc_aux_enabled and not aux_cache_path.is_file():
                    self.syncer.download_auxiliary_file(aux_cache_name, aux_cache_path)
            if self.is_distributed:
                torch_dist.barrier()
            if self.config.init_checkpoint:
                p = Path(self.config.init_checkpoint).expanduser().resolve()
                if p.is_file():
                    self._anchor_source = p
            elif bc_path.is_file():
                self._anchor_source = bc_path
            elif (self.out_dir / "bc_init.pt").is_file():
                self._anchor_source = self.out_dir / "bc_init.pt"
            if bc_aux_enabled and not self._bc_aux_chunks:
                if aux_cache_path.is_file():
                    try:
                        raw_aux = list(
                            torch.load(aux_cache_path, map_location="cpu", weights_only=False)
                        )
                        self._bc_aux_chunks, dropped_aux = _filter_compatible_aux_chunks(raw_aux)
                        if dropped_aux > 0 and self.is_main_process:
                            print(
                                f"[PPO] discarded {dropped_aux} incompatible legacy aux "
                                f"chunks from {aux_cache_path.name}",
                                flush=True,
                            )
                    except Exception:
                        self._bc_aux_chunks = []
                elif str(self.config.bc_aux_chunks_path).strip():
                    base_p = Path(self.config.bc_aux_chunks_path).expanduser().resolve()
                    if base_p.is_file():
                        try:
                            raw_aux = list(
                                torch.load(base_p, map_location="cpu", weights_only=False)
                            )
                            self._bc_aux_chunks, dropped_aux = _filter_compatible_aux_chunks(
                                raw_aux
                            )
                            if dropped_aux > 0 and self.is_main_process:
                                print(
                                    f"[PPO] discarded {dropped_aux} incompatible legacy aux "
                                    f"chunks from {base_p.name}",
                                    flush=True,
                                )
                        except Exception:
                            self._bc_aux_chunks = []

        if (
            self.update_step == 0
            and not self._snapshot_pool
            and self.config.snapshot_seed_checkpoints
        ):
            max_snaps = max(1, int(self.config.max_snapshots))
            for snap_str in self.config.snapshot_seed_checkpoints:
                sp = Path(snap_str).expanduser().resolve()
                if not sp.is_file():
                    raise FileNotFoundError(f"Snapshot seed checkpoint not found: {sp}")
                s_ckpt = torch.load(sp, map_location="cpu", weights_only=False)
                s_state = _extract_checkpoint_model_state(
                    s_ckpt, prefer_ema=bool(self.config.init_use_ema)
                )
                state_cpu = {
                    k: (
                        v.detach().cpu().half()
                        if v.is_floating_point()
                        else v.detach().cpu().clone()
                    )
                    for k, v in s_state.items()
                }
                sid = self._next_snap_id
                self._next_snap_id += 1
                self._snapshot_pool[sid] = {"state": state_cpu, "games": 0.0, "wins": 0.0}
            while len(self._snapshot_pool) > max_snaps:
                oldest_sid = min(self._snapshot_pool.keys())
                del self._snapshot_pool[oldest_sid]
            if self.is_main_process:
                print(
                    f"[PPO] pre-seeded snapshot_pool with {len(self._snapshot_pool)} checkpoints",
                    flush=True,
                )

        if self.is_distributed:
            torch_dist.barrier()
            _broadcast_model(self.model, src=0)
        if (
            self.update_step > 0
            and bool(self.config.bc_aux_sil_enabled)
            and not self._sil_everlight_chunks
            and not self._sil_mirror_chunks
        ):
            sil_cache_path = self.out_dir / "sil_chunks.pt"
            if self.is_main_process and self.syncer is not None and not sil_cache_path.is_file():
                self.syncer.download_auxiliary_file("sil_chunks.pt", sil_cache_path)
            if self.is_distributed:
                torch_dist.barrier()
            if sil_cache_path.is_file():
                try:
                    sil_data = torch.load(sil_cache_path, map_location="cpu", weights_only=False)
                    if isinstance(sil_data, dict):
                        el_ok, el_drop = _filter_compatible_aux_chunks(
                            list(sil_data.get("everlight", []) or [])
                        )
                        mir_ok, mir_drop = _filter_compatible_aux_chunks(
                            list(sil_data.get("mirror", []) or [])
                        )
                        for ch in el_ok:
                            self._sil_everlight_chunks.append(ch)
                        for ch in mir_ok:
                            self._sil_mirror_chunks.append(ch)
                        if (el_drop + mir_drop) > 0 and self.is_main_process:
                            print(
                                f"[PPO] discarded {el_drop + mir_drop} incompatible legacy SIL "
                                "chunks (missing required keys)",
                                flush=True,
                            )
                except Exception:
                    self._sil_everlight_chunks.clear()
                    self._sil_mirror_chunks.clear()
        has_aux_local = int(
            bc_aux_enabled
            and (
                len(self._bc_aux_chunks) > 0
                or (
                    bool(self.config.bc_aux_sil_enabled)
                    and (
                        len(self._sil_everlight_chunks) > 0
                        or len(self._sil_mirror_chunks) > 0
                    )
                )
            )
        )
        if self.is_distributed:
            aux_flag_t = torch.tensor([has_aux_local], dtype=torch.int32, device=self.device)
            op = (
                torch_dist.ReduceOp.MAX
                if bool(self.config.bc_aux_sil_enabled)
                else torch_dist.ReduceOp.MIN
            )
            torch_dist.all_reduce(aux_flag_t, op=op)
            has_aux_local = int(aux_flag_t.item())
        self._has_bc_aux = has_aux_local > 0
        if self._has_bc_aux and self.is_main_process:
            aux_end = (
                float(self.config.bc_aux_coef)
                if self.config.bc_aux_coef_end is None
                else float(self.config.bc_aux_coef_end)
            )
            print(
                f"[PPO] cached {len(self._bc_aux_chunks)} BC aux replay chunks "
                f"(sil_el={len(self._sil_everlight_chunks)}, "
                f"sil_mir={len(self._sil_mirror_chunks)}, "
                f"coef={float(self.config.bc_aux_coef):.3f}->{aux_end:.3f}, "
                f"int={int(self.config.bc_aux_interval)}, "
                f"all_ep={bool(self.config.bc_aux_all_epochs)}, "
                f"sp={float(self.config.bc_aux_spell_quota):.2f}"
                f"@{float(self.config.bc_aux_spell_weight):.1f}x, "
                f"wb={float(self.config.bc_aux_wb_quota):.2f}"
                f"@{float(self.config.bc_aux_wb_weight):.1f}x, "
                f"burn_in={int(self.config.bc_aux_burn_in)})",
                flush=True,
            )

        need_anchor = (
            self._anchor_source is not None or self._restored_anchor_state is not None
        ) and (
            self.config.bc_kl_coef_end > 0.0
            or (
                self.config.bc_kl_coef_start > 0.0
                and self.update_step < max(1, int(self.config.bc_kl_anneal_updates))
            )
        )
        if need_anchor:
            anc = DilatedResNetGRU(self.encoder.card_stats_matrix, self.config.model).to(
                self.device
            )
            if self._restored_anchor_state is not None:
                anc.load_state_dict_compat(
                    self._restored_anchor_state, zero_init_new_branches=True
                )
            else:
                assert self._anchor_source is not None
                anc_ckpt = torch.load(
                    self._anchor_source, map_location=self.device, weights_only=False
                )
                anc.load_state_dict_compat(
                    _extract_checkpoint_model_state(
                        anc_ckpt, prefer_ema=bool(self.config.init_use_ema)
                    ),
                    zero_init_new_branches=True,
                )
            if self.is_distributed:
                _broadcast_model(anc, src=0)
            anc.eval()
            for p in anc.parameters():
                p.requires_grad_(False)
            self.anchor_model = anc
            self.anchor_hx = anc.init_hidden(self.num_seats, self.device)
            if self.is_main_process:
                src_label = (
                    self._anchor_source.name if self._anchor_source is not None else "resumed_state"
                )
                print(f"[PPO] initialized BC KL anchor from {src_label}")
        fbc_source = (
            Path(self.config.frozen_bc_checkpoint).expanduser().resolve()
            if str(self.config.frozen_bc_checkpoint).strip()
            else self._anchor_source
        )
        need_frozen_bc = (
            fbc_source is not None or self._restored_frozen_bc_state is not None
        ) and (
            float(self.config.frozen_bc_kl_coef) > 0.0
            or (
                self.config.frozen_bc_kl_coef_end is not None
                and float(self.config.frozen_bc_kl_coef_end) > 0.0
            )
        )
        if need_frozen_bc:
            fbc = DilatedResNetGRU(self.encoder.card_stats_matrix, self.config.model).to(
                self.device
            )
            if self._restored_frozen_bc_state is not None:
                fbc.load_state_dict_compat(
                    self._restored_frozen_bc_state, zero_init_new_branches=True
                )
            else:
                assert fbc_source is not None
                fbc_ckpt = torch.load(
                    fbc_source, map_location=self.device, weights_only=False
                )
                fbc.load_state_dict_compat(
                    _extract_checkpoint_model_state(
                        fbc_ckpt, prefer_ema=bool(self.config.init_use_ema)
                    ),
                    zero_init_new_branches=True,
                )
            if self.is_distributed:
                _broadcast_model(fbc, src=0)
            fbc.eval()
            for p in fbc.parameters():
                p.requires_grad_(False)
            self.frozen_bc_model = fbc
            self.frozen_bc_hx = fbc.init_hidden(self.num_seats, self.device)
            if self.is_main_process:
                src_label = fbc_source.name if fbc_source is not None else "resumed_state"
                fbc_end_val = (
                    float(self.config.frozen_bc_kl_coef)
                    if self.config.frozen_bc_kl_coef_end is None
                    else float(self.config.frozen_bc_kl_coef_end)
                )
                print(
                    f"[PPO] initialized permanent frozen BC KL floor from "
                    f"{src_label} (coef={float(self.config.frozen_bc_kl_coef):.4f}"
                    f"->{fbc_end_val:.4f})"
                )
        if float(self.config.ema_decay) > 0.0:
            ema_m = DilatedResNetGRU(self.encoder.card_stats_matrix, self.config.model).to(
                self.device
            )
            if self._restored_ema_state is not None:
                ema_m.load_state_dict_compat(
                    self._restored_ema_state, zero_init_new_branches=True
                )
            else:
                ema_m.load_state_dict(self.model.state_dict())
            if self.is_distributed:
                _broadcast_model(ema_m, src=0)
            ema_m.eval()
            for p in ema_m.parameters():
                p.requires_grad_(False)
            self.ema_model = ema_m
        self._restored_ema_state = None
        self._restored_anchor_state = None
        self._restored_frozen_bc_state = None
        if self.config.mirror_kl_coef > 0.0:
            self.mir_hx = self.model.init_hidden(self.num_seats, self.device)
        if (
            self.update_step == 0
            and bc_aux_enabled
            and int(self.config.bc_aux_el_relabel_interval) > 0
            and not any(
                bool(ch.get("is_el_relabel", np.zeros(1, dtype=bool)).any())
                for ch in self._bc_aux_chunks
            )
        ):
            self._refresh_el_relabel_bc_aux(save_and_sync=True)
        self._initialized = True

    def _update_ema(self) -> None:
        if self.ema_model is None:
            return
        target_decay = float(np.clip(self.config.ema_decay, 0.0, 1.0))
        step = max(0, int(self.update_step))
        warmup_decay = float(1 + step) / float(10 + step)
        decay = min(target_decay, warmup_decay)
        with torch.no_grad():
            for p_ema, p_cur in zip(
                self.ema_model.parameters(), self.model.parameters(), strict=True
            ):
                p_ema.data.mul_(decay).add_((1.0 - decay) * p_cur.data)
            for b_ema, b_cur in zip(
                self.ema_model.buffers(), self.model.buffers(), strict=True
            ):
                b_ema.data.copy_(b_cur.data)

    def _current_opponent_mix(
        self, recent_wins_by_opp: dict[str, deque[float]]
    ) -> tuple[list[str], np.ndarray]:
        mix = dict(self.config.opponent_mix)
        best_min_u = -1
        for stage in self.config.opponent_curriculum:
            min_u = int(stage.get("min_update", 0))
            if (
                self.update_step >= min_u
                and min_u >= best_min_u
                and isinstance(stage.get("mix"), dict)
            ):
                best_min_u = min_u
                mix = {str(k): float(v) for k, v in stage["mix"].items()}

        items = {str(k): max(0.0, float(v)) for k, v in mix.items() if float(v) > 0.0}
        if not self._snapshot_pool:
            items.pop("self_snapshot", None)
        if not items:
            return ["random"], np.asarray([1.0], dtype=np.float64)

        total = sum(items.values())
        probs_map = {k: v / total for k, v in items.items()}
        r_hist = recent_wins_by_opp.get("random")
        if (
            "random" in probs_map
            and len(probs_map) > 1
            and r_hist is not None
            and len(r_hist) >= 20
            and (sum(r_hist) / len(r_hist)) > float(self.config.random_cap_wr_threshold)
        ):
            cap = min(probs_map["random"], float(self.config.random_cap_prob))
            if probs_map["random"] > cap:
                probs_map["random"] = cap
                rem_sum = sum(v for k, v in probs_map.items() if k != "random")
                if rem_sum > 0.0:
                    scale = (1.0 - cap) / rem_sum
                    for k in list(probs_map):
                        if k != "random":
                            probs_map[k] *= scale

        names = list(probs_map.keys())
        probs = np.asarray([probs_map[k] for k in names], dtype=np.float64)
        probs /= probs.sum()
        return names, probs

    def _gc_opp_models(self) -> None:
        active_sids = {int(s) for s in self._env_snap_id if int(s) >= 0}
        keep_sids = set(self._snapshot_pool.keys()) | active_sids
        for sid in list(self._opp_models.keys()):
            if sid not in keep_sids:
                del self._opp_models[sid]

    def _maybe_push_snapshot(self) -> None:
        if "self_snapshot" not in self._all_configured_opponents():
            return
        interval = max(1, int(self.config.snapshot_interval_updates))
        if (self.update_step != 1 or len(self._snapshot_pool) > 0) and (
            self.update_step % interval
        ) != 0:
            return
        state_cpu = {
            k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in self.model.state_dict().items()
        }
        sid = self._next_snap_id
        self._next_snap_id += 1
        self._snapshot_pool[sid] = {"state": state_cpu, "games": 0.0, "wins": 0.0}
        max_snaps = max(1, int(self.config.max_snapshots))
        while len(self._snapshot_pool) > max_snaps:
            oldest_sid = min(self._snapshot_pool.keys())
            del self._snapshot_pool[oldest_sid]
        self._gc_opp_models()

    def _sample_meta_opponent_deck(self) -> DeckSpec:
        """Sample a Meta opponent deck uniformly, via PFSP, or via 30/40/30 buckets."""
        if not bool(self.config.meta_deck_pfsp_enabled):
            return sample_meta_deck(self.rng, None, mode="uniform")
        return sample_meta_deck(
            self.rng,
            self._meta_deck_ema_wr,
            mode=str(self.config.meta_deck_sampling_mode),
            pfsp_power=float(self.config.meta_deck_pfsp_power),
            pfsp_floor=float(self.config.meta_deck_pfsp_floor),
            deck_weight_multipliers=self.config.meta_deck_focus_weights or None,
            focus_min_wr=float(self.config.meta_deck_focus_min_wr),
        )

    def _sample_pfsp_snap_id(self) -> int:
        if not self._snapshot_pool:
            return -1
        snap_ids = sorted(self._snapshot_pool.keys())
        weights = np.empty(len(snap_ids), dtype=np.float64)
        for idx, sid in enumerate(snap_ids):
            rec = self._snapshot_pool[sid]
            snap_wr = (rec["wins"] + 0.5) / (rec["games"] + 1.0)
            weights[idx] = (1.0 - snap_wr) ** 2 + 0.15
        weights /= weights.sum()
        return int(self.rng.choice(snap_ids, p=weights))

    def _get_or_load_opp_model(self, snap_id: int) -> DilatedResNetGRU | None:
        if snap_id < 0:
            return None
        if self._opp_hx is None:
            self._opp_hx = torch.zeros(
                1,
                self.env.num_envs,
                self.config.model.gru_dim,
                dtype=torch.float32,
                device=self.device,
            )
        cached = self._opp_models.get(snap_id)
        if cached is not None:
            return cached
        rec = self._snapshot_pool.get(snap_id)
        if rec is None:
            return None
        opp_m = DilatedResNetGRU(self.encoder.card_stats_matrix, self.config.model).to(self.device)
        state_fp32 = {
            k: (v.float() if v.is_floating_point() else v) for k, v in rec["state"].items()
        }
        opp_m.load_state_dict_compat(state_fp32, zero_init_new_branches=True)
        opp_m.eval()
        for p in opp_m.parameters():
            p.requires_grad_(False)
        self._opp_models[snap_id] = opp_m
        return opp_m

    _ANCHOR_PINNED_SLOT_PREFIXES: tuple[str, ...] = (
        "action_head.slot_enc.",
        "action_head.slot_head.",
    )

    def _maybe_refresh_anchor(self, wr100_scripted: float) -> None:
        interval = int(self.config.anchor_refresh_interval)
        if interval <= 0 or self.anchor_model is None or (self.update_step % interval) != 0:
            return
        if int(self.config.det_eval_interval) > 0:
            if self._last_det_mean_wr < float(self.config.anchor_refresh_min_wr):
                return
            max_w10 = float(self.config.anchor_refresh_max_wait10_rate)
            if max_w10 >= 0.0:
                if self._last_det_wait10_clean_total < 0:
                    w10_fail = self._last_det_wait10_clean_rate > max_w10
                else:
                    min_n = max(1, int(self.config.det_eval_wait10_min_clean_samples))
                    unc_thr = float(self.config.det_eval_wait10_uncond_threshold)
                    w10_fail = (
                        self._last_det_wait10_clean_total >= min_n
                        and self._last_det_wait10_clean_rate > max_w10
                    ) or (
                        unc_thr > 0.0 and self._last_det_wait10_uncond_rate > unc_thr
                    )
                if w10_fail:
                    if self.is_main_process:
                        print(
                            f"[ANCHOR_REFRESH_SKIP] upd={self.update_step} "
                            f"w10_cln={self._last_det_wait10_clean_rate:.3f}"
                            f"({self._last_det_wait10_clean_count}/"
                            f"{max(0, self._last_det_wait10_clean_total)}) "
                            f"unc={self._last_det_wait10_uncond_rate:.4f} > max={max_w10:.3f}",
                            flush=True,
                        )
                    return
        elif wr100_scripted < float(self.config.anchor_refresh_min_wr):
            return
        ema = float(np.clip(self.config.anchor_refresh_ema, 0.0, 1.0))
        pin_slot = bool(self.config.anchor_refresh_pin_slot)
        with torch.no_grad():
            for (name, p_anc), (_, p_cur) in zip(
                self.anchor_model.named_parameters(),
                self.model.named_parameters(),
                strict=True,
            ):
                if pin_slot and name.startswith(self._ANCHOR_PINNED_SLOT_PREFIXES):
                    continue
                p_anc.data.mul_(ema).add_((1.0 - ema) * p_cur.data)
        if self.is_main_process:
            print(
                f"[ANCHOR_REFRESH] upd={self.update_step} ema={ema:.2f} "
                f"pin_slot={pin_slot} detMean={self._last_det_mean_wr:.2f} "
                f"w10_cln={self._last_det_wait10_clean_rate:.3f}",
                flush=True,
            )

    def _compute_anchor_kl(
        self,
        anc_model: DilatedResNetGRU,
        mb_batch: dict[str, torch.Tensor],
        mb_anc_hx0: torch.Tensor,
        mb_dones_gru: torch.Tensor,
        dist: ActionDist,
        lp_type_cur: torch.Tensor,
        lp_slot_cur: torch.Tensor,
        lp_tile_cur: torch.Tensor,
        policy_mask: torch.Tensor,
        policy_denom: torch.Tensor,
        slot_multi_mask: torch.Tensor,
        slot_multi_denom: torch.Tensor,
        play_legal_mask: torch.Tensor,
        play_legal_denom: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                anc_raw, _, _, _ = anc_model.forward_sequence(
                    mb_batch, mb_anc_hx0, mb_dones_gru, include_critic_full=False
                )
            anc_dist = _dist_to_fp32(anc_raw)
            anc_t, anc_s, anc_tl = anc_model.action_head._log_probs(anc_dist)
        kl_type = (
            (_categorical_forward_kl(anc_t, lp_type_cur, dist.type_mask) * policy_mask).sum()
            / policy_denom
        )
        sm_active = (slot_multi_mask.sum() >= 1.0).to(kl_type.dtype)
        kl_slot = (
            sm_active
            * (_categorical_forward_kl(anc_s, lp_slot_cur, dist.slot_mask) * slot_multi_mask).sum()
            / slot_multi_denom
        )
        p_anc_slot = torch.where(dist.slot_mask, anc_s.exp(), torch.zeros_like(anc_s))
        kl_tile_row = (
            p_anc_slot * _categorical_forward_kl(anc_tl, lp_tile_cur, dist.tile_mask)
        ).sum(dim=-1)
        pl_active = (play_legal_mask.sum() >= 1.0).to(kl_type.dtype)
        kl_tile = pl_active * (kl_tile_row * play_legal_mask).sum() / play_legal_denom
        return kl_type + float(self.config.anchor_kl_slot_weight) * kl_slot + 0.25 * kl_tile

    def _current_frozen_bc_kl_coef(self) -> float:
        start = float(self.config.frozen_bc_kl_coef)
        end = (
            start
            if self.config.frozen_bc_kl_coef_end is None
            else float(self.config.frozen_bc_kl_coef_end)
        )
        if self.frozen_bc_model is None or (start <= 0.0 and end <= 0.0):
            return 0.0
        anneal = int(self.config.frozen_bc_kl_anneal_updates)
        if anneal <= 1:
            return end
        frac = min(1.0, float(max(0, self.update_step - 1)) / float(anneal - 1))
        return float(start + frac * (end - start))

    def _current_bc_aux_coef(self) -> float:
        start = float(self.config.bc_aux_coef)
        end = start if self.config.bc_aux_coef_end is None else float(self.config.bc_aux_coef_end)
        if not self._has_bc_aux or (start <= 0.0 and end <= 0.0):
            return 0.0
        anneal = int(self.config.bc_aux_anneal_updates)
        if anneal <= 1:
            return end
        frac = min(1.0, float(max(0, self.update_step - 1)) / float(anneal - 1))
        return float(start + frac * (end - start))

    def _harvest_sil_chunks(
        self, seq_data: dict[str, np.ndarray], adv_base: np.ndarray | None = None
    ) -> tuple[int, int]:
        """Harvest advantage- and probability-gated winning Everlight/mirror chunks for AWR-SIL."""
        if not bool(self.config.bc_aux_sil_enabled):
            return 0, 0
        actions_all = seq_data["actions"]
        n_seq, sl = actions_all.shape
        if n_seq == 0 or sl == 0:
            return 0, 0
        eff_burn_in = min(max(0, int(self.config.bc_aux_burn_in)), sl // 2)
        valid_all = seq_data["valid"] > 0.5
        out_ok_all = (seq_data["outcome_mask"] > 0.5) & (seq_data["outcome_target"] > 0.5)
        tier_all = seq_data["opp_tier"]
        hand_ids_all = seq_data["hand_ids"]
        dones_all = seq_data["dones_gru"]
        adv_all = adv_base if adv_base is not None else seq_data.get("advantages")
        old_lp_slot_all = seq_data.get("old_lp_slot")
        old_lp_tile_all = seq_data.get("old_lp_tile")
        slot_mask_all = seq_data.get("slot_mask")
        min_adv = float(self.config.bc_aux_sil_min_adv)
        min_slot_p = float(self.config.bc_aux_sil_min_slot_prob)
        min_tile_p = float(self.config.bc_aux_sil_min_tile_prob)
        awr_beta = float(self.config.bc_aux_sil_awr_beta)
        awr_max = max(1.0, float(self.config.bc_aux_sil_awr_max_weight))
        n_vocab = max(1, len(self._sil_is_spell_lut))

        added_counts: list[int] = []
        tier_specs = (
            (3, self._sil_everlight_chunks, max(0, int(self.config.bc_aux_sil_max_add_everlight))),
            (4, self._sil_mirror_chunks, max(0, int(self.config.bc_aux_sil_max_add_mirror))),
        )
        for tid, pool_dq, max_add in tier_specs:
            if max_add <= 0:
                added_counts.append(0)
                continue
            cands: list[
                tuple[
                    int,
                    int,
                    int,
                    int,
                    float,
                    float,
                    int,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                ]
            ] = []
            for c in range(n_seq):
                win_valid = valid_all[c] & out_ok_all[c] & (tier_all[c] == tid)
                if not np.any(win_valid[eff_burn_in:]):
                    continue
                acts_sl = actions_all[c]
                is_play_sl = (
                    win_valid & (acts_sl >= ACTION_PLAY_CARD) & (acts_sl < FIRST_ABILITY_ACTION)
                )
                if not np.any(is_play_sl[eff_burn_in:]):
                    continue
                if adv_all is not None:
                    adv_c = np.asarray(adv_all[c], dtype=np.float32)
                    adv_ok = adv_c > min_adv
                else:
                    adv_c = None
                    adv_ok = np.ones(sl, dtype=bool)
                if old_lp_slot_all is not None:
                    slot_multi_sl = (
                        (slot_mask_all[c].sum(axis=-1) > 1)
                        if slot_mask_all is not None
                        else np.ones(sl, dtype=bool)
                    )
                    p_slot = np.exp(np.clip(old_lp_slot_all[c], -20.0, 0.0))
                    p_slot_ok = (~slot_multi_sl) | (p_slot >= min_slot_p)
                else:
                    p_slot_ok = np.ones(sl, dtype=bool)
                if old_lp_tile_all is not None:
                    p_tile = np.exp(np.clip(old_lp_tile_all[c], -20.0, 0.0))
                    p_tile_ok = p_tile >= min_tile_p
                else:
                    p_tile_ok = np.ones(sl, dtype=bool)

                good_play_sl = is_play_sl & adv_ok & p_slot_ok & p_tile_ok
                play_cnt = int(good_play_sl[eff_burn_in:].sum())
                if play_cnt <= 0:
                    continue

                awr_w = np.ones(sl, dtype=np.float32)
                awr_w[is_play_sl & (~good_play_sl)] = 0.0
                if adv_c is not None:
                    good_adv = np.maximum(0.0, adv_c[good_play_sl])
                    awr_w[good_play_sl] = np.minimum(
                        awr_max, np.exp(np.clip(awr_beta * good_adv, 0.0, 10.0))
                    ).astype(np.float32)
                    mean_adv = float(np.mean(adv_c[good_play_sl & (np.arange(sl) >= eff_burn_in)]))
                else:
                    mean_adv = 0.0
                gated_valid = win_valid & ((~is_play_sl) | good_play_sl)

                is_spell_play = np.zeros(sl, dtype=bool)
                is_eq_play = np.zeros(sl, dtype=bool)
                is_bldg_play = np.zeros(sl, dtype=bool)
                is_wincon_play = np.zeros(sl, dtype=bool)
                is_ability_play = np.zeros(sl, dtype=bool)
                play_idx = np.flatnonzero(good_play_sl)
                slots = np.clip(
                    (acts_sl[play_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1
                )
                cids = np.clip(hand_ids_all[c, play_idx, slots], 0, n_vocab - 1)
                is_spell_play[play_idx] = self._sil_is_spell_lut[cids]
                is_eq_play[play_idx] = self._sil_is_eq_lut[cids]
                is_bldg_play[play_idx] = self._sil_is_bldg_lut[cids]
                is_wincon_play[play_idx] = self._sil_is_wincon_lut[cids]
                is_ability_play[play_idx] = self._sil_is_ability_lut[cids]
                is_wb_play = is_wincon_play | is_bldg_play
                is_sb_play = is_spell_play | is_wb_play
                eq_cnt = int(is_eq_play[eff_burn_in:].sum())
                spell_cnt = int(is_spell_play[eff_burn_in:].sum())
                wb_cnt = int(is_wb_play[eff_burn_in:].sum())
                cands.append(
                    (
                        eq_cnt,
                        spell_cnt,
                        wb_cnt,
                        play_cnt,
                        mean_adv,
                        float(self.rng.random()),
                        c,
                        gated_valid,
                        is_spell_play,
                        is_eq_play,
                        is_wb_play,
                        is_sb_play,
                        is_ability_play,
                        awr_w,
                    )
                )
            cands.sort(
                key=lambda item: (item[0], item[1], item[2], item[3], item[4], item[5]),
                reverse=True,
            )
            added = 0
            for (
                _,
                _,
                _,
                _,
                _,
                _,
                c,
                gated_valid,
                is_spell_sl,
                is_eq_sl,
                is_wb_sl,
                is_sb_sl,
                is_ab_sl,
                awr_w,
            ) in cands[:max_add]:
                chunk: dict[str, np.ndarray] = {}
                for k in _ACTOR_OBS_KEYS:
                    arr = seq_data[k][c]
                    dt = _COMPACT_DTYPES.get(k, arr.dtype)
                    chunk[k] = np.array(arr, dtype=dt, copy=True)
                chunk["actions"] = np.array(actions_all[c], dtype=np.int64, copy=True)
                chunk["dones"] = np.array(dones_all[c], dtype=np.float32, copy=True)
                chunk["valid"] = np.array(gated_valid, dtype=bool, copy=True)
                chunk["is_spell_play"] = np.array(is_spell_sl, dtype=bool, copy=True)
                chunk["is_eq_play"] = np.array(is_eq_sl, dtype=bool, copy=True)
                chunk["is_wincon_bldg_play"] = np.array(is_wb_sl, dtype=bool, copy=True)
                chunk["is_sb_play"] = np.array(is_sb_sl, dtype=bool, copy=True)
                chunk["is_ability_play"] = np.array(is_ab_sl, dtype=bool, copy=True)
                chunk["awr_weight"] = np.array(awr_w, dtype=np.float32, copy=True)
                self._append_sil_chunk_stratified(pool_dq, chunk, eff_burn_in)
                added += 1
            added_counts.append(added)
        return added_counts[0], added_counts[1]

    def _is_sil_chunk_eq(self, chunk: dict[str, np.ndarray], eff_burn_in: int) -> bool:
        b = min(max(0, int(eff_burn_in)), max(0, len(chunk.get("actions", ())) // 2))
        if "is_eq_play" in chunk:
            return bool(chunk["is_eq_play"][b:].any())
        if "actions" not in chunk or "hand_ids" not in chunk or "valid" not in chunk:
            return False
        acts = np.asarray(chunk["actions"][b:])
        v_sl = np.asarray(chunk["valid"][b:], dtype=bool)
        p_sl = v_sl & (acts >= ACTION_PLAY_CARD) & (acts < FIRST_ABILITY_ACTION)
        if not np.any(p_sl):
            return False
        p_idx = np.flatnonzero(p_sl)
        slots = np.clip((acts[p_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1)
        n_v = max(1, len(self._sil_is_eq_lut))
        cids = np.clip(np.asarray(chunk["hand_ids"][b:])[p_idx, slots], 0, n_v - 1)
        return bool(self._sil_is_eq_lut[cids].any())

    @staticmethod
    def _is_sil_chunk_spell(chunk: dict[str, np.ndarray], eff_burn_in: int) -> bool:
        b = min(max(0, int(eff_burn_in)), max(0, len(chunk.get("actions", ())) // 2))
        return "is_spell_play" in chunk and bool(chunk["is_spell_play"][b:].any())

    @staticmethod
    def _is_sil_chunk_priority(chunk: dict[str, np.ndarray], eff_burn_in: int) -> bool:
        b = min(max(0, int(eff_burn_in)), max(0, len(chunk.get("actions", ())) // 2))
        has_sp = "is_spell_play" in chunk and bool(chunk["is_spell_play"][b:].any())
        has_wb = "is_wincon_bldg_play" in chunk and bool(chunk["is_wincon_bldg_play"][b:].any())
        return has_sp or has_wb

    def _append_sil_chunk_stratified(
        self,
        pool_dq: deque[dict[str, np.ndarray]],
        chunk: dict[str, np.ndarray],
        eff_burn_in: int,
    ) -> None:
        """Append to SIL pool while protecting Earthquake, spell, and wincon/bldg chunks."""
        if pool_dq.maxlen is not None and len(pool_dq) >= pool_dq.maxlen:
            eq_q = float(np.clip(self.config.bc_aux_sil_eq_quota, 0.0, 1.0))
            sp_q = float(np.clip(self.config.bc_aux_sil_spell_quota, 0.0, 1.0))
            wb_q = float(np.clip(self.config.bc_aux_sil_spell_wb_quota, 0.0, 1.0))
            min_eq = int(math.ceil(eq_q * float(pool_dq.maxlen))) if eq_q > 0.0 else 0
            min_sp = int(math.ceil(sp_q * float(pool_dq.maxlen))) if sp_q > 0.0 else 0
            if (
                min_eq > 0
                and not self._is_sil_chunk_eq(chunk, eff_burn_in)
                and self._is_sil_chunk_eq(pool_dq[0], eff_burn_in)
            ):
                n_eq = sum(1 for item in pool_dq if self._is_sil_chunk_eq(item, eff_burn_in))
                if n_eq <= min_eq:
                    evict_idx = next(
                        (
                            idx
                            for idx, item in enumerate(pool_dq)
                            if not self._is_sil_chunk_priority(item, eff_burn_in)
                            and not self._is_sil_chunk_eq(item, eff_burn_in)
                        ),
                        None,
                    )
                    if evict_idx is None:
                        evict_idx = next(
                            (
                                idx
                                for idx, item in enumerate(pool_dq)
                                if not self._is_sil_chunk_spell(item, eff_burn_in)
                                and not self._is_sil_chunk_eq(item, eff_burn_in)
                            ),
                            None,
                        )
                    if evict_idx is None:
                        evict_idx = next(
                            (
                                idx
                                for idx, item in enumerate(pool_dq)
                                if not self._is_sil_chunk_eq(item, eff_burn_in)
                            ),
                            None,
                        )
                    if evict_idx is not None:
                        del pool_dq[evict_idx]
            elif (
                min_sp > 0
                and not self._is_sil_chunk_spell(chunk, eff_burn_in)
                and self._is_sil_chunk_spell(pool_dq[0], eff_burn_in)
            ):
                n_sp = sum(1 for item in pool_dq if self._is_sil_chunk_spell(item, eff_burn_in))
                if n_sp <= min_sp:
                    evict_idx = next(
                        (
                            idx
                            for idx, item in enumerate(pool_dq)
                            if not self._is_sil_chunk_priority(item, eff_burn_in)
                            and not self._is_sil_chunk_eq(item, eff_burn_in)
                        ),
                        None,
                    )
                    if evict_idx is None:
                        evict_idx = next(
                            (
                                idx
                                for idx, item in enumerate(pool_dq)
                                if not self._is_sil_chunk_spell(item, eff_burn_in)
                                and not self._is_sil_chunk_eq(item, eff_burn_in)
                            ),
                            None,
                        )
                    if evict_idx is not None:
                        del pool_dq[evict_idx]
            elif (
                wb_q > 0.0
                and not self._is_sil_chunk_priority(chunk, eff_burn_in)
                and self._is_sil_chunk_priority(pool_dq[0], eff_burn_in)
            ):
                evict_idx = next(
                    (
                        idx
                        for idx, item in enumerate(pool_dq)
                        if not self._is_sil_chunk_priority(item, eff_burn_in)
                        and not self._is_sil_chunk_eq(item, eff_burn_in)
                    ),
                    None,
                )
                if evict_idx is not None:
                    del pool_dq[evict_idx]
        pool_dq.append(chunk)

    def _refresh_el_relabel_bc_aux(self, *, save_and_sync: bool = True) -> int:
        """Refresh `bc_aux` pool with on-policy `SearchTeacher(d=1)` losing-EL chunks."""
        el_relabel_chunks_n = int(self.config.bc_aux_el_relabel_chunks)
        el_relabel_eps_n = int(self.config.bc_aux_el_relabel_episodes)
        el_opp = self._prestarted_everlight or self._opp_callables.get("everlight")
        if el_opp is None or el_relabel_chunks_n <= 0 or el_relabel_eps_n <= 0:
            return 0
        aux_cache_name = str(self.config.bc_cache_aux_name or "bc_aux_chunks.pt")
        aux_cache_path = self.out_dir / aux_cache_name
        new_cnt = 0
        rebuilt = False
        if self.is_main_process:
            t0 = time.time()
            eval_m = self.ema_model if self.ema_model is not None else self.model
            new_chunks, stats = collect_onpolicy_el_loss_d1_aux_chunks(
                eval_m,
                self.encoder,
                el_opp,
                self._fl_catalog,
                self.device,
                num_episodes=el_relabel_eps_n,
                max_chunks=el_relabel_chunks_n,
                seq_len=int(self.config.seq_len),
                burn_in=int(self.config.bc_aux_burn_in),
                decision_ticks=int(self.config.decision_ticks),
                fast_chain_ticks=int(self.config.fast_chain_ticks),
                max_fast_chain=int(self.config.max_fast_chain),
                level=int(self.config.level),
                tower_level=int(self.config.tower_level),
                horizon_ticks=int(self.config.bc_aux_el_relabel_horizon_ticks),
                max_candidates=int(self.config.bc_aux_el_relabel_max_candidates),
                relabel_stride=int(self.config.bc_aux_el_relabel_stride),
                spell_quota_frac=float(self.config.bc_aux_d1_spell_quota),
                wincon_bldg_quota_frac=float(self.config.bc_aux_d1_wb_quota),
                ability_quota_frac=float(self.config.bc_aux_d1_ability_quota),
                use_amp=self.use_amp,
                threads=max(1, min(4, int(self.config.threads))),
                seed=int(self.config.det_eval_seed) + 5000 + int(self.update_step) * 97,
                install=self.env.install_dir,
                tables=self.env.tables_dir,
            )
            new_cnt = len(new_chunks)
            if new_chunks:
                drill_chunks = [
                    ch
                    for ch in self._bc_aux_chunks
                    if bool(ch.get("is_micro_drill", np.zeros(1, dtype=bool)).any())
                ]
                static_chunks = [
                    ch
                    for ch in self._bc_aux_chunks
                    if not bool(ch.get("is_micro_drill", np.zeros(1, dtype=bool)).any())
                    and not bool(ch.get("is_el_relabel", np.zeros(1, dtype=bool)).any())
                ]
                max_ch_cap = int(self.config.bc_aux_max_chunks)
                if max_ch_cap > 0:
                    keep_static = max(0, max_ch_cap - len(drill_chunks) - len(new_chunks))
                    merged = (drill_chunks + static_chunks[:keep_static] + new_chunks)[:max_ch_cap]
                else:
                    merged = drill_chunks + static_chunks + new_chunks
                self._bc_aux_chunks = merged
                rebuilt = True
                if save_and_sync:
                    torch.save(self._bc_aux_chunks, aux_cache_path)
                    if self.syncer is not None:
                        self.syncer.sync_auxiliary_file(aux_cache_path, aux_cache_name)
            print(
                f"[PPO] el_relabel bc_aux upd={self.update_step}: "
                f"losses={stats['losses']}/{stats['episodes']} new_chunks={new_cnt} "
                f"total_aux={len(self._bc_aux_chunks)} ({time.time() - t0:.1f}s)",
                flush=True,
            )
        if self.is_distributed:
            payload = [rebuilt, new_cnt]
            torch_dist.broadcast_object_list(payload, src=0)
            rebuilt = bool(payload[0])
            new_cnt = int(payload[1])
            torch_dist.barrier()
            if rebuilt and not self.is_main_process and aux_cache_path.is_file():
                try:
                    self._bc_aux_chunks = list(
                        torch.load(aux_cache_path, map_location="cpu", weights_only=False)
                    )
                except Exception:
                    pass
        bc_aux_enabled = float(self.config.bc_aux_coef) > 0.0 or (
            self.config.bc_aux_coef_end is not None
            and float(self.config.bc_aux_coef_end) > 0.0
        )
        has_aux_local = int(
            bc_aux_enabled
            and (
                len(self._bc_aux_chunks) > 0
                or (
                    bool(self.config.bc_aux_sil_enabled)
                    and (
                        len(self._sil_everlight_chunks) > 0
                        or len(self._sil_mirror_chunks) > 0
                    )
                )
            )
        )
        if self.is_distributed:
            aux_t = torch.tensor([has_aux_local], dtype=torch.int32, device=self.device)
            op = (
                torch_dist.ReduceOp.MAX
                if bool(self.config.bc_aux_sil_enabled)
                else torch_dist.ReduceOp.MIN
            )
            torch_dist.all_reduce(aux_t, op=op)
            has_aux_local = int(aux_t.item())
        self._has_bc_aux = has_aux_local > 0
        return new_cnt

    def _maybe_refresh_el_relabel_bc_aux(self, target_updates: int) -> None:
        interval = int(self.config.bc_aux_el_relabel_interval)
        if (
            interval <= 0
            or (self.update_step % interval) != 0
            or self.update_step >= target_updates
        ):
            return
        bc_aux_enabled = float(self.config.bc_aux_coef) > 0.0 or (
            self.config.bc_aux_coef_end is not None
            and float(self.config.bc_aux_coef_end) > 0.0
        )
        if not bc_aux_enabled:
            return
        self._refresh_el_relabel_bc_aux(save_and_sync=True)

    def _sample_bc_aux_chunks(self, b_aux: int) -> list[dict[str, np.ndarray]]:
        """Sample up to `b_aux` chunks across static `d1`/drill and online SIL pools."""
        static_pool = self._bc_aux_chunks
        drill_min_frac = float(np.clip(self.config.bc_aux_drill_min_frac, 0.0, 1.0))
        drill_pool = [
            ch
            for ch in static_pool
            if "is_micro_drill" in ch and bool(np.asarray(ch["is_micro_drill"]).any())
        ]
        non_drill_static = (
            [
                ch
                for ch in static_pool
                if not ("is_micro_drill" in ch and bool(np.asarray(ch["is_micro_drill"]).any()))
            ]
            if drill_min_frac > 0.0 and drill_pool
            else static_pool
        )

        sampled: list[dict[str, np.ndarray]] = []
        unused_drill: list[dict[str, np.ndarray]] = []
        if drill_min_frac > 0.0 and drill_pool:
            n_drill = min(len(drill_pool), max(1, int(math.ceil(drill_min_frac * float(b_aux)))))
            d_idxs = self.rng.choice(len(drill_pool), size=n_drill, replace=False)
            d_set = {int(ci) for ci in d_idxs}
            sampled.extend(drill_pool[int(ci)] for ci in d_idxs)
            unused_drill = [drill_pool[i] for i in range(len(drill_pool)) if i not in d_set]

        rem_budget = max(0, int(b_aux) - len(sampled))
        if rem_budget <= 0:
            return sampled

        use_sil = bool(self.config.bc_aux_sil_enabled) and (
            bool(self._sil_everlight_chunks) or bool(self._sil_mirror_chunks)
        )
        if not use_sil:
            take_s = min(rem_budget, len(non_drill_static))
            if take_s > 0:
                chosen = self.rng.choice(len(non_drill_static), size=take_s, replace=False)
                sampled.extend(non_drill_static[int(ci)] for ci in chosen)
            if len(sampled) < b_aux and unused_drill:
                take_u = min(b_aux - len(sampled), len(unused_drill))
                u_idxs = self.rng.choice(len(unused_drill), size=take_u, replace=False)
                sampled.extend(unused_drill[int(ci)] for ci in u_idxs)
            return sampled

        el_pool = list(self._sil_everlight_chunks)
        mir_pool = list(self._sil_mirror_chunks)
        sil_frac = float(np.clip(self.config.bc_aux_sil_sample_frac, 0.0, 1.0))
        n_sil_target = (
            rem_budget
            if not non_drill_static
            else min(rem_budget, int(round(sil_frac * float(b_aux))))
        )
        n_sil_target = max(0, min(rem_budget, n_sil_target))

        el_frac = float(np.clip(self.config.bc_aux_sil_everlight_frac, 0.0, 1.0))
        if el_pool and mir_pool:
            n_el = min(len(el_pool), int(round(el_frac * float(n_sil_target))))
            n_mir = min(len(mir_pool), n_sil_target - n_el)
            if n_el + n_mir < n_sil_target:
                n_el = min(len(el_pool), n_sil_target - n_mir)
        elif el_pool:
            n_el = min(len(el_pool), n_sil_target)
            n_mir = 0
        else:
            n_el = 0
            n_mir = min(len(mir_pool), n_sil_target)

        n_static = min(len(non_drill_static), rem_budget - (n_el + n_mir))
        rem = rem_budget - (n_el + n_mir + n_static)
        if rem > 0 and n_el < len(el_pool):
            add = min(rem, len(el_pool) - n_el)
            n_el += add
            rem -= add
        if rem > 0 and n_mir < len(mir_pool):
            add = min(rem, len(mir_pool) - n_mir)
            n_mir += add
            rem -= add
        if rem > 0 and n_static < len(non_drill_static):
            add = min(rem, len(non_drill_static) - n_static)
            n_static += add

        sil_eq_quota = float(np.clip(self.config.bc_aux_sil_eq_quota, 0.0, 1.0))
        sil_spell_quota = float(np.clip(self.config.bc_aux_sil_spell_quota, 0.0, 1.0))
        sil_prio_quota = float(np.clip(self.config.bc_aux_sil_spell_wb_quota, 0.0, 1.0))
        for pool, cnt, is_sil_pool in (
            (el_pool, n_el, True),
            (mir_pool, n_mir, True),
            (non_drill_static, n_static, False),
        ):
            if cnt > 0 and pool:
                if is_sil_pool and (
                    sil_eq_quota > 0.0 or sil_spell_quota > 0.0 or sil_prio_quota > 0.0
                ):
                    eq_idxs: list[int] = []
                    other_spell_idxs: list[int] = []
                    wb_only_idxs: list[int] = []
                    for idx_p, ch in enumerate(pool):
                        b_ch = min(
                            max(0, int(self.config.bc_aux_burn_in)),
                            max(0, len(ch.get("actions", ())) // 2),
                        )
                        has_eq = self._is_sil_chunk_eq(ch, b_ch)
                        has_sp = "is_spell_play" in ch and bool(ch["is_spell_play"][b_ch:].any())
                        has_wb = "is_wincon_bldg_play" in ch and bool(
                            ch["is_wincon_bldg_play"][b_ch:].any()
                        )
                        if has_eq:
                            eq_idxs.append(idx_p)
                        elif has_sp:
                            other_spell_idxs.append(idx_p)
                        elif has_wb:
                            wb_only_idxs.append(idx_p)
                    spell_idxs = eq_idxs + other_spell_idxs
                    n_eq_req = (
                        min(cnt, int(math.ceil(sil_eq_quota * float(cnt))))
                        if sil_eq_quota > 0.0
                        else 0
                    )
                    n_sp_req = max(
                        n_eq_req,
                        min(cnt, int(math.ceil(sil_spell_quota * float(cnt))))
                        if sil_spell_quota > 0.0
                        else 0,
                    )
                    n_prio = max(
                        n_sp_req,
                        min(cnt, int(math.ceil(sil_prio_quota * float(cnt)))),
                    )
                    chosen_idxs: list[int] = []
                    if n_eq_req > 0 and eq_idxs:
                        take_eq = min(n_eq_req, len(eq_idxs))
                        chosen_idxs.extend(
                            int(x)
                            for x in self.rng.choice(eq_idxs, size=take_eq, replace=False)
                        )
                    if sil_spell_quota > 0.0:
                        need_sp = max(0, n_sp_req - len(chosen_idxs))
                        if need_sp > 0 and other_spell_idxs:
                            take_sp = min(need_sp, len(other_spell_idxs))
                            chosen_idxs.extend(
                                int(x)
                                for x in self.rng.choice(
                                    other_spell_idxs, size=take_sp, replace=False
                                )
                            )
                        if len(chosen_idxs) < n_sp_req:
                            chosen_set = set(chosen_idxs)
                            rem_eq = [i for i in eq_idxs if i not in chosen_set]
                            if rem_eq:
                                take_eq2 = min(n_sp_req - len(chosen_idxs), len(rem_eq))
                                chosen_idxs.extend(
                                    int(x)
                                    for x in self.rng.choice(rem_eq, size=take_eq2, replace=False)
                                )
                        if len(chosen_idxs) < n_prio and wb_only_idxs:
                            take_wb = min(n_prio - len(chosen_idxs), len(wb_only_idxs))
                            chosen_idxs.extend(
                                int(x)
                                for x in self.rng.choice(wb_only_idxs, size=take_wb, replace=False)
                            )
                        if len(chosen_idxs) < n_prio:
                            chosen_set = set(chosen_idxs)
                            rem_sp = [i for i in spell_idxs if i not in chosen_set]
                            if rem_sp:
                                take_sp2 = min(n_prio - len(chosen_idxs), len(rem_sp))
                                chosen_idxs.extend(
                                    int(x)
                                    for x in self.rng.choice(rem_sp, size=take_sp2, replace=False)
                                )
                    else:
                        if len(chosen_idxs) < n_prio and spell_idxs:
                            chosen_set = set(chosen_idxs)
                            rem_sp = [i for i in spell_idxs if i not in chosen_set]
                            if rem_sp:
                                take_sp = min(n_prio - len(chosen_idxs), len(rem_sp))
                                chosen_idxs.extend(
                                    int(x)
                                    for x in self.rng.choice(rem_sp, size=take_sp, replace=False)
                                )
                        if len(chosen_idxs) < n_prio and wb_only_idxs:
                            take_wb = min(n_prio - len(chosen_idxs), len(wb_only_idxs))
                            chosen_idxs.extend(
                                int(x)
                                for x in self.rng.choice(wb_only_idxs, size=take_wb, replace=False)
                            )
                    if len(chosen_idxs) < cnt:
                        chosen_set = set(chosen_idxs)
                        rem_pool = [i for i in range(len(pool)) if i not in chosen_set]
                        if rem_pool:
                            take_rem = min(cnt - len(chosen_idxs), len(rem_pool))
                            chosen_idxs.extend(
                                int(x)
                                for x in self.rng.choice(rem_pool, size=take_rem, replace=False)
                            )
                    sampled.extend(pool[ci] for ci in chosen_idxs)
                else:
                    idxs = self.rng.choice(len(pool), size=cnt, replace=False)
                    sampled.extend(pool[int(ci)] for ci in idxs)
        if len(sampled) < b_aux and unused_drill:
            take_u = min(b_aux - len(sampled), len(unused_drill))
            u_idxs = self.rng.choice(len(unused_drill), size=take_u, replace=False)
            sampled.extend(unused_drill[int(ci)] for ci in u_idxs)
        return sampled

    def _compute_bc_aux_loss(self) -> torch.Tensor:
        """Compute stratified de-biased BC slot/tile NLL with GRU burn-in on cached/SIL chunks."""
        n_sil = (
            len(self._sil_everlight_chunks) + len(self._sil_mirror_chunks)
            if bool(self.config.bc_aux_sil_enabled)
            else 0
        )
        n_avail = len(self._bc_aux_chunks) + n_sil
        if n_avail == 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        b_aux = min(max(1, int(self.config.bc_aux_batch_chunks)), n_avail)
        chosen_chunks = self._sample_bc_aux_chunks(b_aux)
        if not chosen_chunks:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        b_aux = len(chosen_chunks)

        sel_obs: list[dict[str, np.ndarray]] = []
        sel_acts: list[np.ndarray] = []
        sel_dones: list[np.ndarray] = []
        sel_valid: list[np.ndarray] = []
        sel_spell: list[np.ndarray] = []
        sel_eq: list[np.ndarray] = []
        sel_wb: list[np.ndarray] = []
        sel_awr: list[np.ndarray] = []
        sel_is_sil: list[np.ndarray] = []
        sel_is_drill: list[np.ndarray] = []
        drill_pair_indices: list[tuple[int, int]] = []
        has_stratified = True
        for ch in chosen_chunks:
            if not all(k in ch for k in _ACTOR_OBS_KEYS):
                continue
            obs_d = {
                k: np.asarray(ch[k], dtype=_RUNTIME_DTYPES.get(k, ch[k].dtype))
                for k in _ACTOR_OBS_KEYS
            }
            acts_i = ch["actions"]
            if "is_eq_play" in ch:
                eq_sl = np.asarray(ch["is_eq_play"], dtype=bool)
            else:
                eq_sl = np.zeros_like(ch["valid"], dtype=bool)
                p_sl = (
                    np.asarray(ch["valid"], dtype=bool)
                    & (acts_i >= ACTION_PLAY_CARD)
                    & (acts_i < FIRST_ABILITY_ACTION)
                )
                if np.any(p_sl):
                    p_idx = np.flatnonzero(p_sl)
                    slots = np.clip(
                        (acts_i[p_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1
                    )
                    n_v = max(1, len(self._sil_is_eq_lut))
                    cids = np.clip(obs_d["hand_ids"][p_idx, slots], 0, n_v - 1)
                    eq_sl[p_idx] = self._sil_is_eq_lut[cids]
            if "is_spell_play" in ch and "is_wincon_bldg_play" in ch:
                sp_sl = ch["is_spell_play"]
                wb_sl = ch["is_wincon_bldg_play"]
            else:
                has_stratified = False
                sp_sl = np.zeros_like(ch["valid"], dtype=bool)
                wb_sl = ch["is_sb_play"]
            if "awr_weight" in ch:
                awr_sl = np.asarray(ch["awr_weight"], dtype=np.float32)
                is_sil_sl = np.ones_like(ch["valid"], dtype=bool)
            else:
                awr_sl = np.ones_like(ch["valid"], dtype=np.float32)
                is_sil_sl = np.zeros_like(ch["valid"], dtype=bool)
            is_drill_ch = ("is_micro_drill" in ch) and bool(
                np.asarray(ch["is_micro_drill"]).any()
            )
            drill_sl = (
                np.asarray(ch["is_micro_drill"], dtype=bool)
                if "is_micro_drill" in ch
                else np.zeros_like(ch["valid"], dtype=bool)
            )

            def _append_aux_view(
                v_obs: dict[str, np.ndarray],
                v_acts: np.ndarray,
                _ch: dict[str, np.ndarray] = ch,
                _sp_sl: np.ndarray = sp_sl,
                _eq_sl: np.ndarray = eq_sl,
                _wb_sl: np.ndarray = wb_sl,
                _awr_sl: np.ndarray = awr_sl,
                _is_sil_sl: np.ndarray = is_sil_sl,
                _drill_sl: np.ndarray = drill_sl,
            ) -> int:
                idx_out = len(sel_obs)
                sel_obs.append(v_obs)
                sel_acts.append(v_acts)
                sel_dones.append(_ch["dones"])
                sel_valid.append(_ch["valid"])
                sel_spell.append(_sp_sl)
                sel_wb.append(_wb_sl)
                sel_eq.append(_eq_sl)
                sel_awr.append(_awr_sl)
                sel_is_sil.append(_is_sil_sl)
                sel_is_drill.append(_drill_sl)
                return idx_out

            if (
                is_drill_ch
                and self.config.mirror_augment
                and bool(self.config.bc_aux_drill_paired_mirror)
            ):
                orig_idx = _append_aux_view(obs_d, acts_i)
                mir_idx = _append_aux_view(
                    mirror_dict_np(obs_d, mask=None),
                    mirror_actions_np(acts_i),
                )
                drill_pair_indices.append((orig_idx, mir_idx))
            else:
                if self.config.mirror_augment and bool(self.rng.random() < 0.5):
                    obs_d = mirror_dict_np(obs_d, mask=None)
                    acts_i = mirror_actions_np(acts_i)
                _append_aux_view(obs_d, acts_i)

        if not sel_obs:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        b_aux = len(sel_obs)

        aux_obs: dict[str, torch.Tensor] = {}
        for k in _ACTOR_OBS_KEYS:
            t_arr = torch.from_numpy(
                np.ascontiguousarray(np.stack([o[k] for o in sel_obs], axis=1))
            ).to(self.device)
            if self.use_amp and k == "grid_base":
                t_arr = t_arr.half()
            aux_obs[k] = t_arr
        aux_acts = (
            torch.from_numpy(np.ascontiguousarray(np.stack(sel_acts, axis=1)))
            .to(self.device)
            .reshape(-1)
        )
        aux_dones = torch.from_numpy(np.ascontiguousarray(np.stack(sel_dones, axis=1))).to(
            self.device
        )
        aux_valid_2d = torch.from_numpy(np.ascontiguousarray(np.stack(sel_valid, axis=1))).to(
            self.device
        )
        t_aux = int(aux_valid_2d.shape[0])
        eff_burn_in = min(max(0, int(self.config.bc_aux_burn_in)), t_aux // 2)
        if eff_burn_in > 0:
            aux_valid_2d = aux_valid_2d.clone()
            aux_valid_2d[:eff_burn_in] = False
        aux_valid = aux_valid_2d.reshape(-1)
        aux_spell = (
            torch.from_numpy(np.ascontiguousarray(np.stack(sel_spell, axis=1)))
            .to(self.device)
            .reshape(-1)
        )
        aux_eq = (
            torch.from_numpy(np.ascontiguousarray(np.stack(sel_eq, axis=1)))
            .to(self.device)
            .reshape(-1)
        )
        aux_wb = (
            torch.from_numpy(np.ascontiguousarray(np.stack(sel_wb, axis=1)))
            .to(self.device)
            .reshape(-1)
        )
        aux_awr = (
            torch.from_numpy(np.ascontiguousarray(np.stack(sel_awr, axis=1)))
            .to(self.device)
            .reshape(-1)
        )
        aux_is_sil = (
            torch.from_numpy(np.ascontiguousarray(np.stack(sel_is_sil, axis=1)))
            .to(self.device)
            .reshape(-1)
        )
        aux_is_drill = (
            torch.from_numpy(np.ascontiguousarray(np.stack(sel_is_drill, axis=1)))
            .to(self.device)
            .reshape(-1)
        )

        aux_hx = self.model.init_hidden(b_aux, self.device)
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            dist_raw, _, _, _ = self.model.forward_sequence(
                aux_obs, aux_hx, aux_dones, include_critic_full=False
            )
        dist_f = _dist_to_fp32(dist_raw)
        _, lp_t, lp_s, lp_tl, _, _, _ = self.model.action_head.evaluate_actions_parts(
            dist_f, aux_acts
        )
        if has_stratified:
            sb_w = torch.ones_like(lp_t)
            sb_w = torch.where(
                aux_wb, torch.full_like(lp_t, float(self.config.bc_aux_wb_weight)), sb_w
            )
            sb_w = torch.where(
                aux_spell, torch.full_like(lp_t, float(self.config.bc_aux_spell_weight)), sb_w
            )
        else:
            sb_w = torch.where(
                aux_wb,
                torch.full_like(lp_t, float(self.config.bc_aux_sb_weight)),
                torch.ones_like(lp_t),
            )
        if float(self.config.bc_aux_eq_weight) > 0.0:
            sb_w = torch.where(
                aux_eq, torch.full_like(lp_t, float(self.config.bc_aux_eq_weight)), sb_w
            )
        is_play_raw = (aux_acts >= ACTION_PLAY_CARD) & (aux_acts < FIRST_ABILITY_ACTION)
        is_ab0_raw = aux_acts == FIRST_ABILITY_ACTION
        is_ab1_raw = aux_acts == (FIRST_ABILITY_ACTION + 1)
        a_type = torch.where(
            is_ab0_raw,
            torch.full_like(aux_acts, ACTION_ABILITY_0),
            torch.where(
                is_ab1_raw,
                torch.full_like(aux_acts, ACTION_ABILITY_1),
                torch.where(is_play_raw, torch.full_like(aux_acts, ACTION_PLAY_CARD), 0),
            ),
        )
        rel_idx = (aux_acts - ACTION_PLAY_CARD).clamp(min=0, max=HAND_SLOTS * NUM_TILES - 1)
        a_slot = rel_idx // NUM_TILES
        a_tile = rel_idx % NUM_TILES
        type_legal = dist_f.type_mask.gather(-1, a_type.unsqueeze(-1)).squeeze(-1)
        slot_legal = dist_f.slot_mask.gather(-1, a_slot.unsqueeze(-1)).squeeze(-1)
        slot_tile_mask = dist_f.tile_mask.gather(
            1, a_slot.view(-1, 1, 1).expand(-1, 1, NUM_TILES)
        ).squeeze(1)
        tile_legal = slot_tile_mask.gather(-1, a_tile.unsqueeze(-1)).squeeze(-1)

        is_play = aux_valid & is_play_raw & type_legal & slot_legal & tile_legal
        is_ab_act = aux_valid & (is_ab0_raw | is_ab1_raw) & type_legal
        if bool(self.config.bc_aux_sil_awr_unit_mean):
            sil_play = is_play & aux_is_sil & (aux_awr > 0.0)
            if bool(sil_play.any()):
                sil_mean = aux_awr[sil_play].mean().clamp_min(1e-6)
                aux_awr = torch.where(sil_play, aux_awr / sil_mean, aux_awr)
        policy_valid = aux_valid & type_legal & (dist_f.type_mask.sum(dim=-1) > 1)
        slot_multi = is_play & (dist_f.slot_mask.sum(dim=-1) > 1)
        type_w = float(self.config.bc_aux_type_weight)
        ab_mult = max(1.0, float(self.config.bc_aux_drill_ab_type_weight))
        g_aux = (
            aux_obs["global_scalars"].reshape(-1, aux_obs["global_scalars"].shape[-1])
            if (type_w > 0.0 and bool(self.config.bc_aux_type_high_elixir_only))
            else None
        )
        no_pending_aux = g_aux[:, 33:49:4].sum(dim=-1) < 0.5 if g_aux is not None else None

        base_tile_w = float(self.config.bc_aux_tile_weight)
        drill_tile_w = (
            float(self.config.bc_aux_drill_tile_weight)
            if self.config.bc_aux_drill_tile_weight is not None
            else base_tile_w
        )

        def _subset_aux_loss(
            sub_mask: torch.Tensor, *, tile_weight: float | torch.Tensor | None = None
        ) -> tuple[torch.Tensor, bool]:
            sub_play = is_play & sub_mask
            sub_ab = is_ab_act & sub_mask
            sub_pol = policy_valid & sub_mask
            has_any = False

            if type_w > 0.0 and bool(sub_pol.any()):
                if g_aux is not None and no_pending_aux is not None:
                    type_mask_use = sub_pol & (
                        (
                            sub_play
                            & (g_aux[:, 7] >= float(self.config.bc_aux_type_min_elixir))
                            & no_pending_aux
                        )
                        | sub_ab
                        | (aux_is_drill & sub_play)
                    )
                else:
                    type_mask_use = sub_pol
                if bool(type_mask_use.any()):
                    w_type = torch.where(
                        sub_ab & type_mask_use,
                        torch.full_like(lp_t, ab_mult),
                        type_mask_use.float(),
                    )
                    type_nll = (-lp_t * w_type).sum() / w_type.sum().clamp_min(1.0)
                    has_any = True
                else:
                    type_nll = torch.zeros((), device=self.device, dtype=torch.float32)
            else:
                type_nll = torch.zeros((), device=self.device, dtype=torch.float32)

            w_slot = (slot_multi & sub_mask).float() * sb_w * aux_awr
            if bool((w_slot > 0.0).any()):
                slot_nll = (-lp_s * w_slot).sum() / w_slot.sum().clamp_min(1e-6)
                has_any = True
            else:
                slot_nll = torch.zeros((), device=self.device, dtype=torch.float32)

            w_tile = sub_play.float() * sb_w * aux_awr
            if bool((w_tile > 0.0).any()):
                if isinstance(tile_weight, torch.Tensor):
                    weighted_tile_term = (
                        (-lp_tl * w_tile * tile_weight).sum() / w_tile.sum().clamp_min(1e-6)
                    )
                else:
                    eff_tile_w = base_tile_w if tile_weight is None else float(tile_weight)
                    weighted_tile_term = eff_tile_w * (
                        (-lp_tl * w_tile).sum() / w_tile.sum().clamp_min(1e-6)
                    )
                has_any = True
            else:
                weighted_tile_term = torch.zeros((), device=self.device, dtype=torch.float32)

            loss_sub = type_w * type_nll + 1.5 * slot_nll + weighted_tile_term
            return loss_sub, has_any

        drill_mir_sym = torch.zeros((), device=self.device, dtype=torch.float32)
        if (
            drill_pair_indices
            and float(self.config.bc_aux_drill_mirror_kl_weight) > 0.0
            and float(self.config.mirror_kl_coef) > 0.0
        ):
            lp_t_all, lp_s_all, lp_tl_all = self.model.action_head._log_probs(dist_f)
            orig_b = torch.tensor(
                [p[0] for p in drill_pair_indices], dtype=torch.long, device=self.device
            )
            mir_b = torch.tensor(
                [p[1] for p in drill_pair_indices], dtype=torch.long, device=self.device
            )
            n_pairs = int(orig_b.numel())

            def _gather_pair(flat_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                seq_t = flat_t.reshape(t_aux, b_aux, *flat_t.shape[1:])
                o_t = seq_t[:, orig_b].reshape(t_aux * n_pairs, *flat_t.shape[1:])
                m_t = seq_t[:, mir_b].reshape(t_aux * n_pairs, *flat_t.shape[1:])
                return o_t, m_t

            lp_t_o, lp_t_m = _gather_pair(lp_t_all)
            lp_s_o, lp_s_m = _gather_pair(lp_s_all)
            lp_tl_o, lp_tl_m = _gather_pair(lp_tl_all)
            tl_o, tl_m = _gather_pair(dist_f.tile_logits.float())
            t_mask_o, _ = _gather_pair(dist_f.type_mask)
            s_mask_o, _ = _gather_pair(dist_f.slot_mask)
            tl_mask_o, _ = _gather_pair(dist_f.tile_mask)
            val_p = aux_valid_2d[:, orig_b].reshape(-1)

            lp_tl_m_unflip = (
                lp_tl_m.reshape(-1, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
                .flip(-1)
                .reshape(-1, HAND_SLOTS, NUM_TILES)
            )
            tl_m_unflip = (
                tl_m.reshape(-1, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
                .flip(-1)
                .reshape(-1, HAND_SLOTS, NUM_TILES)
            )

            pol_p = (val_p & (t_mask_o.sum(dim=-1) > 1)).float()
            pol_p_denom = pol_p.sum().clamp_min(1.0)
            kl_t_p = (
                0.5
                * (
                    _categorical_forward_kl(lp_t_m.detach(), lp_t_o, t_mask_o)
                    + _categorical_forward_kl(lp_t_o.detach(), lp_t_m, t_mask_o)
                )
                * pol_p
            ).sum() / pol_p_denom

            sm_p = (
                val_p & t_mask_o[:, ACTION_PLAY_CARD] & (s_mask_o.sum(dim=-1) > 1)
            ).float()
            sm_p_active = (sm_p.sum() >= 1.0).to(kl_t_p.dtype)
            kl_s_p = (
                sm_p_active
                * (
                    0.5
                    * (
                        _categorical_forward_kl(lp_s_m.detach(), lp_s_o, s_mask_o)
                        + _categorical_forward_kl(lp_s_o.detach(), lp_s_m, s_mask_o)
                    )
                    * sm_p
                ).sum()
                / sm_p.sum().clamp_min(1.0)
            )

            p_slot_avg = 0.5 * (
                torch.where(s_mask_o, lp_s_o.detach().exp(), torch.zeros_like(lp_s_o))
                + torch.where(s_mask_o, lp_s_m.detach().exp(), torch.zeros_like(lp_s_m))
            )
            tile_mode = str(self.config.mirror_kl_tile_mode).strip().lower()
            if tile_mode == "logit_mse":
                peak_w = float(self.config.mirror_kl_tile_peak_weight)
                tile_sym_p = 0.5 * (
                    _masked_centered_logit_mse(
                        tl_m_unflip.detach(), tl_o, tl_mask_o, peak_weight=peak_w
                    )
                    + _masked_centered_logit_mse(
                        tl_o.detach(), tl_m_unflip, tl_mask_o, peak_weight=peak_w
                    )
                )
            elif tile_mode == "js":
                tile_sym_p = 0.5 * (
                    _categorical_js_div(lp_tl_m_unflip.detach(), lp_tl_o, tl_mask_o)
                    + _categorical_js_div(lp_tl_o.detach(), lp_tl_m_unflip, tl_mask_o)
                )
            elif tile_mode == "kl":
                tile_sym_p = 0.5 * (
                    _categorical_forward_kl(lp_tl_m_unflip.detach(), lp_tl_o, tl_mask_o)
                    + _categorical_forward_kl(lp_tl_o.detach(), lp_tl_m_unflip, tl_mask_o)
                )
            else:
                raise ValueError(f"Unknown mirror_kl_tile_mode: {tile_mode!r}")

            pl_p = (
                val_p & t_mask_o[:, ACTION_PLAY_CARD] & s_mask_o.any(dim=-1)
            ).float()
            pl_p_active = (pl_p.sum() >= 1.0).to(kl_t_p.dtype)
            kl_tl_p = (
                pl_p_active
                * ((p_slot_avg * tile_sym_p).sum(dim=-1) * pl_p).sum()
                / pl_p.sum().clamp_min(1.0)
            )
            drill_mir_sym = float(self.config.bc_aux_drill_mirror_kl_weight) * (
                kl_t_p + 0.5 * kl_s_p + float(self.config.mirror_kl_tile_weight) * kl_tl_p
            )

        if (
            bool(self.config.bc_aux_separate_drill_norm)
            and bool(aux_is_drill.any())
            and bool((~aux_is_drill).any())
        ):
            drill_loss, has_drill = _subset_aux_loss(aux_is_drill, tile_weight=drill_tile_w)
            drill_loss = drill_loss + drill_mir_sym
            base_loss, has_base = _subset_aux_loss(~aux_is_drill, tile_weight=base_tile_w)
            if has_drill and has_base:
                d_min = float(self.config.bc_aux_drill_min_frac)
                drill_alpha = (
                    float(np.clip(d_min, 0.1, 0.9))
                    if d_min > 0.0
                    else float(aux_is_drill.float().mean().item())
                )
                return (1.0 - drill_alpha) * base_loss + drill_alpha * drill_loss
            if has_drill:
                return drill_loss
            if has_base:
                return base_loss
            return torch.zeros((), device=self.device, dtype=torch.float32)

        if bool(aux_is_drill.all()):
            loss_d = _subset_aux_loss(torch.ones_like(aux_valid), tile_weight=drill_tile_w)[0]
            return loss_d + drill_mir_sym
        if not bool(aux_is_drill.any()):
            return _subset_aux_loss(torch.ones_like(aux_valid), tile_weight=base_tile_w)[0]
        tile_w_vec = torch.where(aux_is_drill, drill_tile_w, base_tile_w)
        loss_m = _subset_aux_loss(torch.ones_like(aux_valid), tile_weight=tile_w_vec)[0]
        return loss_m + drill_mir_sym

    def _reset_env(self) -> None:
        if self.config.opponent == "mixed":
            names, probs = self._current_opponent_mix({})
            self._env_opp_kind = [
                str(self.rng.choice(names, p=probs)) for _ in range(self.env.num_envs)
            ]
        else:
            self._env_opp_kind = [self.config.opponent] * self.env.num_envs
        opp_pool = META_OPPONENT_DECKS if self.config.use_meta_pool else ()
        if self.self_play and not self.config.use_meta_pool:
            mirror_p = 1.0
        else:
            mirror_p = self.config.mirror_prob
        opp_overrides = (
            [
                HOG_26_EQ
                if k == "self_snapshot"
                else (self._sample_meta_opponent_deck() if self.config.use_meta_pool else None)
                for k in self._env_opp_kind
            ]
            if self.config.opponent == "mixed"
            else (
                [self._sample_meta_opponent_deck() for _ in range(self.env.num_envs)]
                if (not self.self_play and self.config.use_meta_pool)
                else None
            )
        )
        obs, _, own_seats = self.env.reset_from_pool(
            seed=self.rank_seed,
            own_deck=HOG_26_EQ,
            opp_decks=opp_pool,
            mirror_prob=mirror_p,
            swap_seats_odd=True,
            opp_deck_overrides=opp_overrides,
        )
        for ei in range(self.env.num_envs):
            opp_cards = tuple(
                self.env.env_decks1[ei] if int(own_seats[ei]) == 0 else self.env.env_decks0[ei]
            )
            self._env_opp_deck_name[ei] = self._meta_cards_to_name.get(opp_cards, "")
        self.reward_shaper.reset(obs)
        self.hx = self.model.init_hidden(self.num_seats, self.device)
        if self.anchor_model is not None:
            self.anchor_hx = self.anchor_model.init_hidden(self.num_seats, self.device)
        if self.frozen_bc_model is not None:
            self.frozen_bc_hx = self.frozen_bc_model.init_hidden(self.num_seats, self.device)
        if self.config.mirror_kl_coef > 0.0:
            self.mir_hx = self.model.init_hidden(self.num_seats, self.device)
        if self._opp_hx is not None:
            self._opp_hx.zero_()
        if self.config.mirror_augment:
            self._seat_mirrored = self.rng.random(self.num_seats) < 0.5
        else:
            self._seat_mirrored = np.zeros(self.num_seats, dtype=bool)
        self._env_snap_id.fill(-1)
        if self.config.opponent == "mixed" and self._snapshot_pool:
            for ei, opp_k in enumerate(self._env_opp_kind):
                if opp_k == "self_snapshot":
                    new_sid = self._sample_pfsp_snap_id()
                    self._env_snap_id[ei] = new_sid
                    if new_sid >= 0:
                        self._get_or_load_opp_model(new_sid)
        self._fl_session_started.fill(False)
        self._fl_adapters.clear()

    def _select_batch_encode_subset(
        self,
        obs_all: np.ndarray,
        masks_all: np.ndarray,
        delay_all: np.ndarray,
        seat_sel: np.ndarray | None = None,
    ) -> EncoderBatch:
        if seat_sel is None:
            envs = self.env_indices
            seats = self.seat_indices
        else:
            envs = self.env_indices[seat_sel]
            seats = self.seat_indices[seat_sel]
        actor_obs = obs_all[envs, seats]
        actor_masks = masks_all[envs, seats]
        actor_delay = delay_all[envs, seats]
        opp_obs = obs_all[envs, 1 - seats]
        tiers = np.asarray(
            [encode_opp_tier(self._env_opp_kind[int(ei)]) for ei in envs], dtype=np.int64
        )
        enc = self.encoder.encode_batch(
            actor_obs,
            actor_masks,
            delay_pending=actor_delay,
            opp_obs=opp_obs,
            opp_tier=None if bool(self.config.mask_critic_opp_tier) else tiers,
            stream_ids=envs * 2 + seats,
        )
        if self.config.mirror_augment:
            mir_mask = self._seat_mirrored if seat_sel is None else self._seat_mirrored[seat_sel]
            if np.any(mir_mask):
                enc = mirror_encoder_batch_np(enc, mask=mir_mask)
        return enc

    def _select_batch_encode(
        self,
        obs_all: np.ndarray,
        masks_all: np.ndarray,
        delay_all: np.ndarray,
    ) -> EncoderBatch:
        return self._select_batch_encode_subset(obs_all, masks_all, delay_all, None)

    def save_checkpoint(
        self,
        path: str | Path,
        metrics: dict[str, float] | None = None,
        *,
        model_override: nn.Module | None = None,
    ) -> Path:
        """Save model, EMA/anchor/PFSP state, optimizer, metadata, and vocab info cleanly."""
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        save_m = model_override if model_override is not None else self.model
        payload: dict[str, Any] = {
            "model_state": save_m.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "model_config": self.config.model.to_dict(),
            "train_config": self.config.to_dict(),
            "vocab_names": list(self.env.vocab_names),
            "metadata": self.env.vb.metadata,
            "encoder_version": ENCODER_VERSION,
            "update": self.update_step,
            "env_steps": self.env_steps,
            "metrics": dict(metrics or {}),
            "best_det_key": [float(self._best_det_key[0]), float(self._best_det_key[1])],
            "best_el_key": [float(self._best_el_key[0]), float(self._best_el_key[1])],
            "top_det_ckpts": [
                [float(c), float(mw), int(u), str(fn_s)]
                for c, mw, u, fn_s in self._top_det_ckpts
            ],
            "next_snap_id": int(self._next_snap_id),
            "meta_deck_ema_wr": dict(self._meta_deck_ema_wr),
            "adaptive_bc_kl_mult": float(self._adaptive_bc_kl_mult),
        }
        if model_override is not None:
            payload["raw_model_state"] = self.model.state_dict()
        if self.ema_model is not None:
            payload["ema_model_state"] = self.ema_model.state_dict()
        if self.use_amp:
            payload["grad_scaler_state"] = self.grad_scaler.state_dict()
        if self.anchor_model is not None:
            payload["anchor_model_state"] = self.anchor_model.state_dict()
        if self.frozen_bc_model is not None:
            payload["frozen_bc_model_state"] = self.frozen_bc_model.state_dict()
        if self._snapshot_pool:
            payload["snapshot_pool"] = {
                int(sid): {
                    "state": {
                        k: (v.half() if v.is_floating_point() else v)
                        for k, v in rec["state"].items()
                    },
                    "games": float(rec["games"]),
                    "wins": float(rec["wins"]),
                }
                for sid, rec in self._snapshot_pool.items()
            }
        torch.save(payload, target)
        return target

    def load_checkpoint(self, path: str | Path, *, load_optimizer: bool = True) -> dict[str, Any]:
        """Restore learner state from a saved `.pt` checkpoint."""
        ckpt = torch.load(
            Path(path).expanduser().resolve(), map_location=self.device, weights_only=False
        )
        self.model.load_state_dict_compat(ckpt["model_state"], zero_init_new_branches=True)
        if load_optimizer and "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.use_amp and "grad_scaler_state" in ckpt:
            try:
                self.grad_scaler.load_state_dict(ckpt["grad_scaler_state"])
            except Exception:
                pass
        if "ema_model_state" in ckpt:
            self._restored_ema_state = ckpt["ema_model_state"]
            if self.ema_model is not None:
                self.ema_model.load_state_dict_compat(
                    self._restored_ema_state, zero_init_new_branches=True
                )
        if "anchor_model_state" in ckpt:
            self._restored_anchor_state = ckpt["anchor_model_state"]
            if self.anchor_model is not None:
                self.anchor_model.load_state_dict_compat(
                    self._restored_anchor_state, zero_init_new_branches=True
                )
        if "frozen_bc_model_state" in ckpt:
            self._restored_frozen_bc_state = ckpt["frozen_bc_model_state"]
            if self.frozen_bc_model is not None:
                self.frozen_bc_model.load_state_dict_compat(
                    self._restored_frozen_bc_state, zero_init_new_branches=True
                )
        if "snapshot_pool" in ckpt and isinstance(ckpt["snapshot_pool"], dict):
            self._snapshot_pool = {
                int(sid): {
                    "state": {
                        k: v.detach().cpu() for k, v in rec["state"].items()
                    },
                    "games": float(rec.get("games", 0.0)),
                    "wins": float(rec.get("wins", 0.0)),
                }
                for sid, rec in ckpt["snapshot_pool"].items()
            }
            self._next_snap_id = int(
                ckpt.get(
                    "next_snap_id",
                    (max(self._snapshot_pool.keys()) + 1) if self._snapshot_pool else 0,
                )
            )
        if "best_det_key" in ckpt and isinstance(ckpt["best_det_key"], (list, tuple)):
            bk = ckpt["best_det_key"]
            if len(bk) >= 2:
                self._best_det_key = (float(bk[0]), float(bk[1]))
        if "best_el_key" in ckpt and isinstance(ckpt["best_el_key"], (list, tuple)):
            ek = ckpt["best_el_key"]
            if len(ek) >= 2:
                self._best_el_key = (float(ek[0]), float(ek[1]))
        if "top_det_ckpts" in ckpt and isinstance(ckpt["top_det_ckpts"], list):
            parsed_top: list[tuple[float, float, int, str]] = []
            for item in ckpt["top_det_ckpts"]:
                if isinstance(item, (list, tuple)) and len(item) >= 4:
                    parsed_top.append((float(item[0]), float(item[1]), int(item[2]), str(item[3])))
            self._top_det_ckpts = parsed_top
        if "meta_deck_ema_wr" in ckpt and isinstance(ckpt["meta_deck_ema_wr"], dict):
            for k, v in ckpt["meta_deck_ema_wr"].items():
                if str(k) in self._meta_deck_ema_wr:
                    self._meta_deck_ema_wr[str(k)] = float(v)
        self._adaptive_bc_kl_mult = float(ckpt.get("adaptive_bc_kl_mult", 1.0))
        self.update_step = int(ckpt.get("update", 0))
        self.env_steps = int(ckpt.get("env_steps", 0))
        return ckpt

    def _save_sil_chunks(self) -> Path | None:
        """Persist rolling SIL replay pools locally when enabled and non-empty."""
        if not bool(self.config.bc_aux_sil_enabled) or (
            not self._sil_everlight_chunks and not self._sil_mirror_chunks
        ):
            return None
        sil_path = self.out_dir / "sil_chunks.pt"
        torch.save(
            {
                "everlight": list(self._sil_everlight_chunks),
                "mirror": list(self._sil_mirror_chunks),
            },
            sil_path,
        )
        return sil_path

    def try_resume(self) -> bool:
        """Resume from `out_dir/latest.pt` or remote `CheckpointSyncer` if available."""
        resumed = False
        ckpt_path_str = ""
        if self.is_main_process:
            local_latest = self.out_dir / "latest.pt"
            if local_latest.is_file():
                self.load_checkpoint(local_latest)
                resumed = True
                ckpt_path_str = str(local_latest)
            elif self.syncer is not None:
                try:
                    _, restored = self.syncer.load_latest(self.out_dir / "resumed")
                    pt = restored / "latest.pt" if restored.is_dir() else restored
                    if pt.is_file():
                        self.load_checkpoint(pt)
                        resumed = True
                        ckpt_path_str = str(pt)
                        metrics_dst = self.out_dir / "metrics.jsonl"
                        if not metrics_dst.is_file():
                            self.syncer.download_auxiliary_file("metrics.jsonl", metrics_dst)
                except FileNotFoundError:
                    resumed = False
        if self.is_distributed:
            payload = [resumed, ckpt_path_str]
            torch_dist.broadcast_object_list(payload, src=0)
            resumed = bool(payload[0])
            ckpt_path_str = str(payload[1])
            if resumed and not self.is_main_process:
                self.load_checkpoint(ckpt_path_str)
            torch_dist.barrier()
        return resumed

    def _ppo_microbatch_backward(
        self,
        gpu_seq: dict[str, torch.Tensor],
        micro_idx: np.ndarray,
        *,
        loss_weight: float,
        bc_kl_coef: float,
        ent_coef: float,
        apply_mir_kl: bool,
        freeze_type: bool,
        freeze_slot: bool,
        freeze_tile: bool,
        frozen_bc_kl_coef: float | None = None,
        mb_denoms: dict[str, float] | None = None,
        critic_only: bool = False,
    ) -> dict[str, float | bool]:
        """Run forward/loss/backward on one sequence microbatch to cap peak VRAM."""
        idx_t = torch.from_numpy(micro_idx).to(self.device)
        mb_batch = {k: gpu_seq[k][idx_t].transpose(0, 1).contiguous() for k in _ENCODER_KEYS}
        mb_actions = gpu_seq["actions"][idx_t].transpose(0, 1).reshape(-1)
        mb_old_lpt = gpu_seq["old_lp_type"][idx_t].transpose(0, 1).reshape(-1)
        mb_old_lps = gpu_seq["old_lp_slot"][idx_t].transpose(0, 1).reshape(-1)
        mb_old_lptl = gpu_seq["old_lp_tile"][idx_t].transpose(0, 1).reshape(-1)
        mb_old_vf = gpu_seq["old_values_full"][idx_t].transpose(0, 1).reshape(-1)
        mb_adv = gpu_seq["advantages"][idx_t].transpose(0, 1).reshape(-1)
        mb_adv_slot = (
            gpu_seq.get("advantages_slot", gpu_seq["advantages"])[idx_t]
            .transpose(0, 1)
            .reshape(-1)
        )
        mb_adv_tile = (
            gpu_seq.get("advantages_tile", gpu_seq["advantages"])[idx_t]
            .transpose(0, 1)
            .reshape(-1)
        )
        mb_ret = gpu_seq["returns"][idx_t].transpose(0, 1).reshape(-1)
        mb_valid = gpu_seq["valid"][idx_t].transpose(0, 1).reshape(-1)
        mb_outcome_target = gpu_seq["outcome_target"][idx_t].transpose(0, 1).reshape(-1)
        mb_outcome_mask = gpu_seq["outcome_mask"][idx_t].transpose(0, 1).reshape(-1)
        mb_dones_gru = gpu_seq["dones_gru"][idx_t].transpose(0, 1).contiguous()
        mb_hx0 = gpu_seq["hx0"][idx_t].unsqueeze(0).contiguous()

        valid_denom = mb_valid.sum().clamp(min=1.0)
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            dist_raw, v_obs, v_full, _ = self.model.forward_sequence(
                mb_batch, mb_hx0, mb_dones_gru, include_critic_full=True
            )
        p_win_logit_f = self.model.last_p_win_logit().float()

        dist = _dist_to_fp32(dist_raw)
        _, lp_t, lp_s, lp_tl, h_type, h_slot, h_tile = (
            self.model.action_head.evaluate_actions_parts(dist, mb_actions)
        )
        v_full_f = v_full.float()
        v_obs_f = v_obs.float()

        is_play = ((mb_actions >= 1) & (mb_actions < FIRST_ABILITY_ACTION)).float()
        policy_mask = mb_valid * (dist.type_mask.sum(dim=-1) > 1).float()
        policy_denom = policy_mask.sum().clamp(min=1.0)
        slot_act_mask = mb_valid * is_play * (dist.slot_mask.sum(dim=-1) > 1).float()
        tile_act_mask = mb_valid * is_play
        play_legal_mask = mb_valid * dist.type_mask[:, ACTION_PLAY_CARD].float()
        play_legal_denom = play_legal_mask.sum().clamp(min=1.0)
        slot_multi_mask = play_legal_mask * (dist.slot_mask.sum(dim=-1) > 1).float()
        slot_multi_denom = slot_multi_mask.sum().clamp(min=1.0)

        pg_type, kl_type_t, clip_t = _masked_clipped_pg(
            lp_t,
            mb_old_lpt,
            mb_adv,
            policy_mask,
            self.config.clip_coef,
            normalize_adv=False,
            denom_override=None if mb_denoms is None else mb_denoms["policy"],
        )
        pg_slot, kl_slot_t, _ = _masked_clipped_pg(
            lp_s,
            mb_old_lps,
            mb_adv_slot,
            slot_act_mask,
            self.config.clip_coef,
            normalize_adv=False,
            denom_override=None if mb_denoms is None else mb_denoms["slot_act"],
        )
        pg_tile, kl_tile_t, clip_tile_t = _masked_clipped_pg(
            lp_tl,
            mb_old_lptl,
            mb_adv_tile,
            tile_act_mask,
            self.config.clip_coef,
            normalize_adv=False,
            denom_override=None if mb_denoms is None else mb_denoms["tile_act"],
        )
        w_type = 0.0 if freeze_type else self.config.pg_type_weight
        w_slot = 0.0 if freeze_slot else self.config.pg_slot_weight
        w_tile = 0.0 if freeze_tile else self.config.pg_tile_weight
        pg_loss = w_type * pg_type + w_slot * pg_slot + w_tile * pg_tile

        if self.config.value_clip_coef > 0.0:
            v_clipped = mb_old_vf + torch.clamp(
                v_full_f - mb_old_vf,
                -self.config.value_clip_coef,
                self.config.value_clip_coef,
            )
            vf_loss1 = (v_full_f - mb_ret).pow(2)
            vf_loss2 = (v_clipped - mb_ret).pow(2)
            vf_loss = (
                0.5 * (torch.maximum(vf_loss1, vf_loss2) * mb_valid).sum() / valid_denom
            )
        else:
            vf_loss = 0.5 * ((v_full_f - mb_ret).pow(2) * mb_valid).sum() / valid_denom

        ret_obs_target = mb_ret.clamp(-1.0, 1.0)
        v_obs_loss = 0.5 * ((v_obs_f - ret_obs_target).pow(2) * mb_valid).sum() / valid_denom
        pw_mask = mb_valid * mb_outcome_mask
        pw_active = float(pw_mask.sum().item()) >= 1.0
        if pw_active:
            pw_denom = pw_mask.sum().clamp(min=1.0)
            pw_eps = float(np.clip(self.config.p_win_label_smoothing, 0.0, 0.49))
            pw_target = (
                mb_outcome_target * (1.0 - pw_eps) + 0.5 * pw_eps
                if pw_eps > 0.0
                else mb_outcome_target
            )
            pw_bce = fn.binary_cross_entropy_with_logits(
                p_win_logit_f, pw_target, reduction="none"
            )
            p_win_loss = (pw_bce * pw_mask).sum() / pw_denom
            with torch.no_grad():
                pw_prob = torch.sigmoid(p_win_logit_f)
                p_win_brier_t = ((pw_prob - mb_outcome_target).pow(2) * pw_mask).sum() / pw_denom
        else:
            p_win_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            p_win_brier_t = torch.zeros((), device=self.device, dtype=torch.float32)

        h_type_m = (h_type * policy_mask).sum() / policy_denom
        h_slot_m = (h_slot * play_legal_mask).sum() / play_legal_denom
        h_slot_multi_m = (h_slot * slot_multi_mask).sum() / slot_multi_denom
        h_tile_m = (h_tile * play_legal_mask).sum() / play_legal_denom
        ent_loss = (
            h_type_m
            + self.config.ent_slot_weight * h_slot_m
            + self.config.ent_tile_weight * h_tile_m
        )

        lp_type_cur, lp_slot_cur, lp_tile_cur = self.model.action_head._log_probs(dist)
        if self.anchor_model is not None and bc_kl_coef > 0.0:
            mb_anc_hx0 = (
                gpu_seq["anc_hx0"][idx_t].unsqueeze(0).contiguous()
                if "anc_hx0" in gpu_seq
                else mb_hx0
            )
            bc_kl_t = self._compute_anchor_kl(
                self.anchor_model,
                mb_batch,
                mb_anc_hx0,
                mb_dones_gru,
                dist,
                lp_type_cur,
                lp_slot_cur,
                lp_tile_cur,
                policy_mask,
                policy_denom,
                slot_multi_mask,
                slot_multi_denom,
                play_legal_mask,
                play_legal_denom,
            )
        else:
            bc_kl_t = torch.zeros((), device=self.device, dtype=torch.float32)

        fbc_coef = (
            float(self.config.frozen_bc_kl_coef)
            if frozen_bc_kl_coef is None
            else float(frozen_bc_kl_coef)
        )
        if self.frozen_bc_model is not None and fbc_coef > 0.0:
            mb_fbc_hx0 = (
                gpu_seq["fbc_hx0"][idx_t].unsqueeze(0).contiguous()
                if "fbc_hx0" in gpu_seq
                else mb_hx0
            )
            frozen_bc_kl_t = self._compute_anchor_kl(
                self.frozen_bc_model,
                mb_batch,
                mb_fbc_hx0,
                mb_dones_gru,
                dist,
                lp_type_cur,
                lp_slot_cur,
                lp_tile_cur,
                policy_mask,
                policy_denom,
                slot_multi_mask,
                slot_multi_denom,
                play_legal_mask,
                play_legal_denom,
            )
        else:
            frozen_bc_kl_t = torch.zeros((), device=self.device, dtype=torch.float32)

        if apply_mir_kl:
            mb_mir_hx0 = (
                gpu_seq["mir_hx0"][idx_t].unsqueeze(0).contiguous()
                if "mir_hx0" in gpu_seq
                else mb_hx0
            )
            with torch.no_grad():
                mir_batch = mirror_dict_torch(mb_batch)
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    mir_raw, _, _, _ = self.model.forward_sequence(
                        mir_batch, mb_mir_hx0, mb_dones_gru, include_critic_full=False
                    )
                mir_dist = _dist_to_fp32(mir_raw)
                mir_t, mir_s, mir_tl = self.model.action_head._log_probs(mir_dist)
                mir_tl_unflip = (
                    mir_tl.reshape(-1, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
                    .flip(-1)
                    .reshape(-1, HAND_SLOTS, NUM_TILES)
                )
                mir_tl_logits_unflip = (
                    mir_dist.tile_logits.reshape(-1, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
                    .flip(-1)
                    .reshape(-1, HAND_SLOTS, NUM_TILES)
                )
            kl_mir_t = (
                _categorical_forward_kl(mir_t, lp_type_cur, dist.type_mask) * policy_mask
            ).sum() / policy_denom
            sm_m_active = (slot_multi_mask.sum() >= 1.0).to(kl_mir_t.dtype)
            kl_mir_s = (
                sm_m_active
                * (_categorical_forward_kl(mir_s, lp_slot_cur, dist.slot_mask) * slot_multi_mask)
                .sum()
                / slot_multi_denom
            )
            p_cur_slot = torch.where(
                dist.slot_mask,
                lp_slot_cur.detach().exp(),
                torch.zeros_like(lp_slot_cur),
            )
            tile_mode = str(self.config.mirror_kl_tile_mode).strip().lower()
            if tile_mode == "logit_mse":
                tile_sym_per_slot = _masked_centered_logit_mse(
                    mir_tl_logits_unflip,
                    dist.tile_logits,
                    dist.tile_mask,
                    peak_weight=float(self.config.mirror_kl_tile_peak_weight),
                )
            elif tile_mode == "js":
                tile_sym_per_slot = _categorical_js_div(
                    mir_tl_unflip, lp_tile_cur, dist.tile_mask
                )
            elif tile_mode == "kl":
                tile_sym_per_slot = _categorical_forward_kl(
                    mir_tl_unflip, lp_tile_cur, dist.tile_mask
                )
            else:
                raise ValueError(f"Unknown mirror_kl_tile_mode: {tile_mode!r}")
            kl_mir_tl_row = (p_cur_slot * tile_sym_per_slot).sum(dim=-1)
            pl_m_active = (play_legal_mask.sum() >= 1.0).to(kl_mir_t.dtype)
            kl_mir_tl = (
                pl_m_active * (kl_mir_tl_row * play_legal_mask).sum() / play_legal_denom
            )
            mir_kl_t = (
                kl_mir_t + 0.5 * kl_mir_s + float(self.config.mirror_kl_tile_weight) * kl_mir_tl
            )
        else:
            mir_kl_t = torch.zeros((), device=self.device, dtype=torch.float32)

        if float(self.config.slot_uniform_kl_coef) > 0.0:
            n_legal_s = dist.slot_mask.float().sum(dim=-1).clamp_min(1.0)
            safe_lp_s = torch.where(dist.slot_mask, lp_slot_cur, torch.zeros_like(lp_slot_cur))
            kl_u_row = -(safe_lp_s.sum(dim=-1) / n_legal_s) - torch.log(n_legal_s)
            sm_u_active = (slot_multi_mask.sum() >= 1.0).to(kl_u_row.dtype)
            slot_unif_kl_t = (
                sm_u_active * (kl_u_row.clamp_min(0.0) * slot_multi_mask).sum() / slot_multi_denom
            )
        else:
            slot_unif_kl_t = torch.zeros((), device=self.device, dtype=torch.float32)

        if float(self.config.slot_logit_l2_coef) > 0.0:
            sl_l2_row = _masked_centered_slot_l2(dist.slot_logits, dist.slot_mask)
            sm_l2_active = (slot_multi_mask.sum() >= 1.0).to(sl_l2_row.dtype)
            slot_logit_l2_t = (
                sm_l2_active * (sl_l2_row * slot_multi_mask).sum() / slot_multi_denom
            )
        else:
            slot_logit_l2_t = torch.zeros((), device=self.device, dtype=torch.float32)

        if float(self.config.slot_logit_mean_l2_coef) > 0.0:
            sl_mean_l2_row = _masked_slot_mean_l2(dist.slot_logits, dist.slot_mask)
            pl_ml2_active = (play_legal_mask.sum() >= 1.0).to(sl_mean_l2_row.dtype)
            slot_mean_l2_t = (
                pl_ml2_active * (sl_mean_l2_row * play_legal_mask).sum() / play_legal_denom
            )
        else:
            slot_mean_l2_t = torch.zeros((), device=self.device, dtype=torch.float32)

        hi_margin_coef = float(self.config.high_elixir_play_margin_coef)
        if hi_margin_coef > 0.0:
            g_flat = mb_batch["global_scalars"].reshape(-1, mb_batch["global_scalars"].shape[-1])
            no_pending_mb = g_flat[:, 33:49:4].sum(dim=-1) < 0.5
            base_min_elix = float(self.config.high_elixir_play_min_elixir)
            empty_min_elix = float(self.config.high_elixir_empty_board_min_elixir)
            if empty_min_elix > base_min_elix:
                gb_flat = mb_batch["grid_base"].reshape(-1, *mb_batch["grid_base"].shape[2:])
                board_empty_mb = gb_flat[:, 0:2].abs().amax(dim=(1, 2, 3)) < 1e-4
                elix_thr: float | torch.Tensor = torch.where(
                    board_empty_mb,
                    torch.full_like(g_flat[:, 7], empty_min_elix),
                    torch.full_like(g_flat[:, 7], base_min_elix),
                )
            else:
                elix_thr = base_min_elix
            hi_clean = (
                (policy_mask > 0.5)
                & dist.type_mask[:, ACTION_WAIT]
                & dist.type_mask[:, ACTION_PLAY_CARD]
                & (g_flat[:, 7] >= elix_thr)
                & no_pending_mb
            )
            if bool(hi_clean.any()):
                logit_gap = (
                    dist.type_logits[:, ACTION_PLAY_CARD] - dist.type_logits[:, ACTION_WAIT]
                )
                hi_margin_loss = fn.relu(
                    float(self.config.high_elixir_play_margin) - logit_gap
                )[hi_clean].mean()
            else:
                hi_margin_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        else:
            hi_margin_loss = torch.zeros((), device=self.device, dtype=torch.float32)

        if critic_only:
            w_valid_mb = (
                float(mb_valid.sum().item()) / max(1.0, float(mb_denoms["valid"]))
                if mb_denoms is not None
                else float(loss_weight)
            )
            w_pw_mb = (
                (
                    float(pw_mask.sum().item()) / max(1.0, float(mb_denoms["pw"]))
                    if (float(mb_denoms["pw"]) >= 1.0 and pw_active)
                    else 0.0
                )
                if mb_denoms is not None
                else (float(loss_weight) if pw_active else 0.0)
            )
            scaled_loss = (
                float(self.config.vf_coef) * w_valid_mb * vf_loss
                + float(self.config.v_obs_coef) * w_valid_mb * v_obs_loss
                + float(self.config.p_win_coef) * w_pw_mb * p_win_loss
            )
        elif mb_denoms is not None:
            w_valid_mb = float(mb_valid.sum().item()) / max(1.0, float(mb_denoms["valid"]))
            w_pw_mb = (
                float(pw_mask.sum().item()) / max(1.0, float(mb_denoms["pw"]))
                if (float(mb_denoms["pw"]) >= 1.0 and pw_active)
                else 0.0
            )
            aux_reg_loss = (
                -ent_coef * ent_loss
                + bc_kl_coef * bc_kl_t
                + fbc_coef * frozen_bc_kl_t
                + float(self.config.mirror_kl_coef) * mir_kl_t
                + float(self.config.slot_uniform_kl_coef) * slot_unif_kl_t
                + float(self.config.slot_logit_l2_coef) * slot_logit_l2_t
                + float(self.config.slot_logit_mean_l2_coef) * slot_mean_l2_t
                + hi_margin_coef * hi_margin_loss
            )
            scaled_loss = (
                pg_loss
                + float(self.config.vf_coef) * w_valid_mb * vf_loss
                + float(self.config.v_obs_coef) * w_valid_mb * v_obs_loss
                + float(self.config.p_win_coef) * w_pw_mb * p_win_loss
                + float(loss_weight) * aux_reg_loss
            )
        else:
            w_valid_mb = float(loss_weight)
            w_pw_mb = float(loss_weight) if pw_active else 0.0
            loss = (
                pg_loss
                + self.config.vf_coef * vf_loss
                + self.config.v_obs_coef * v_obs_loss
                + float(self.config.p_win_coef) * p_win_loss
                - ent_coef * ent_loss
                + bc_kl_coef * bc_kl_t
                + fbc_coef * frozen_bc_kl_t
                + float(self.config.mirror_kl_coef) * mir_kl_t
                + float(self.config.slot_uniform_kl_coef) * slot_unif_kl_t
                + float(self.config.slot_logit_l2_coef) * slot_logit_l2_t
                + float(self.config.slot_logit_mean_l2_coef) * slot_mean_l2_t
                + hi_margin_coef * hi_margin_loss
            )
            scaled_loss = loss * float(loss_weight)
        if self.use_amp:
            self.grad_scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        with torch.no_grad():
            p_play_t = (
                lp_type_cur[:, ACTION_PLAY_CARD].exp() * play_legal_mask
            ).sum() / play_legal_denom

        return {
            "kl_type": float(kl_type_t.item()),
            "pg_loss": float(pg_loss.item()),
            "pg_type": float(pg_type.item()),
            "pg_slot": float(pg_slot.item()),
            "pg_tile": float(pg_tile.item()),
            "vf_loss": float(vf_loss.item()),
            "v_obs_loss": float(v_obs_loss.item()),
            "w_valid": float(w_valid_mb),
            "w_pw": float(w_pw_mb),
            "pw_active": bool(pw_active),
            "p_win_loss": float(p_win_loss.item()),
            "p_win_brier": float(p_win_brier_t.item()),
            "bc_kl": float(bc_kl_t.item()),
            "frozen_bc_kl": float(frozen_bc_kl_t.item()),
            "mir_kl": float(mir_kl_t.item()),
            "ent_loss": float(ent_loss.item()),
            "slot_active": float(slot_act_mask.sum().item()) >= 1.0,
            "kl_slot": float(kl_slot_t.item()),
            "tile_active": float(tile_act_mask.sum().item()) >= 1.0,
            "kl_tile": float(kl_tile_t.item()),
            "clip_tile": float(clip_tile_t.item()),
            "clip_frac": float(clip_t.item()),
            "p_play": float(p_play_t.item()),
            "h_type": float(h_type_m.item()),
            "h_slot": float(h_slot_m.item()),
            "h_slot_multi": float(h_slot_multi_m.item()),
            "h_tile": float(h_tile_m.item()),
        }

    def train(self, updates: int | None = None) -> list[dict[str, float]]:
        """Execute recurrent PPO rollout + update loop with fast-chain intra-decision sequencing."""
        target_updates = int(updates if updates is not None else self.config.total_updates)
        self.prepare_initialization()
        if int(self.config.force_opening_play_until_update) > 0:
            self.env.set_force_opening_play(
                bool(
                    self.config.force_opening_play
                    and (self.update_step + 1) <= int(self.config.force_opening_play_until_update)
                )
            )
        self._reset_env()
        history: list[dict[str, float]] = []
        t_start = time.time()
        metrics_path = self.out_dir / "metrics.jsonl"

        steps = self.config.steps_per_rollout
        winner_idx = self.env.schema.info["winner"]
        vb_ticks = self.env.vb_decision_ticks
        macro_ticks = max(1, int(self.config.decision_ticks))
        sub_steps = max(1, macro_ticks // vb_ticks)
        max_chain = min(max(1, int(self.config.max_fast_chain)), sub_steps)
        ab_cmd_idx = np.asarray(self.env.schema.header["ability_command_ticks"], dtype=np.int64)
        ab_slots = min(self.env.schema.ability_slots, len(ab_cmd_idx))
        hand_pending_idx = np.asarray(self.env.schema.header["hand_pending"], dtype=np.int64)
        recent_wins: deque[float] = deque(maxlen=100)
        recent_wins_by_opp: dict[str, deque[float]] = {
            k: deque(maxlen=100)
            for k in (
                self._all_configured_opponents()
                | {
                    "random",
                    "scripted",
                    "wait",
                    "search_d0",
                    "search_d1",
                    "everlight",
                    "self_snapshot",
                }
            )
        }
        cur_mix_names, cur_mix_probs = self._current_opponent_mix(recent_wins_by_opp)
        rollout_outcomes: list[tuple[str, float, int]] = []

        def _record_opp_outcome(env_i: int, outcome: float) -> None:
            opp_k = self._env_opp_kind[env_i]
            s_id = int(self._env_snap_id[env_i]) if opp_k == "self_snapshot" else -1
            rollout_outcomes.append((opp_k, float(outcome), s_id))
            prev_deck = self._env_opp_deck_name[env_i]
            pfsp_el_only = bool(self.config.meta_deck_pfsp_everlight_only) and _config_uses_opponent(
                self.config, "everlight"
            )
            pfsp_opp_match = (opp_k == "everlight") if pfsp_el_only else (opp_k != "self_snapshot")
            if pfsp_opp_match and prev_deck in self._meta_deck_ema_wr:
                alpha_m = float(np.clip(self.config.meta_deck_pfsp_ema_alpha, 0.0, 1.0))
                self._meta_deck_ema_wr[prev_deck] = (
                    (1.0 - alpha_m) * self._meta_deck_ema_wr[prev_deck] + alpha_m * float(outcome)
                )
            if self.config.opponent == "mixed":
                next_opp = str(self.rng.choice(cur_mix_names, p=cur_mix_probs))
                self._env_opp_kind[env_i] = next_opp
                if next_opp == "self_snapshot":
                    new_sid = self._sample_pfsp_snap_id()
                    self._env_snap_id[env_i] = new_sid
                    if new_sid >= 0:
                        self._get_or_load_opp_model(new_sid)
                    next_opp_deck = HOG_26_EQ
                    self._env_opp_deck_name[env_i] = ""
                else:
                    self._env_snap_id[env_i] = -1
                    if (not self.config.use_meta_pool) or (
                        float(self.config.mirror_prob) > 0.0
                        and bool(self.rng.random() < float(self.config.mirror_prob))
                    ):
                        next_opp_deck = HOG_26_EQ
                        self._env_opp_deck_name[env_i] = ""
                    else:
                        next_opp_deck = self._sample_meta_opponent_deck()
                        self._env_opp_deck_name[env_i] = next_opp_deck.name
                self.env.set_pending_opponent_deck(
                    env_i, int(self.seat_indices[env_i]), HOG_26_EQ, next_opp_deck
                )
                if self._opp_hx is not None:
                    self._opp_hx[:, env_i].zero_()
            elif not self.self_play and self.config.use_meta_pool:
                if float(self.config.mirror_prob) > 0.0 and bool(
                    self.rng.random() < float(self.config.mirror_prob)
                ):
                    next_opp_deck = HOG_26_EQ
                    self._env_opp_deck_name[env_i] = ""
                else:
                    next_opp_deck = self._sample_meta_opponent_deck()
                    self._env_opp_deck_name[env_i] = next_opp_deck.name
                self.env.set_pending_opponent_deck(
                    env_i, int(self.seat_indices[env_i]), HOG_26_EQ, next_opp_deck
                )

        while self.update_step < target_updates:
            if float(self.config.max_wall_minutes) > 0.0 and self.update_step > 0:
                stop_now = False
                if self.is_main_process:
                    stop_now = (time.time() - t_start) >= float(self.config.max_wall_minutes) * 60.0
                if self.is_distributed:
                    stop_payload = [stop_now]
                    torch_dist.broadcast_object_list(stop_payload, src=0)
                    stop_now = bool(stop_payload[0])
                if stop_now:
                    det_eval_int_w = int(self.config.det_eval_interval)
                    if (
                        bool(self.config.det_eval_on_wall_stop)
                        and det_eval_int_w > 0
                        and (self.update_step % det_eval_int_w) != 0
                    ):
                        self._run_det_eval()
                    if self.is_main_process:
                        last_m = history[-1] if history else {}
                        ckpt_path = self.save_checkpoint(
                            self.out_dir / "latest.pt",
                            metrics=last_m or None,
                        )
                        sil_path = self._save_sil_chunks()
                        if self.syncer is not None:
                            self.syncer.save_checkpoint(
                                step=self.env_steps,
                                source_path=ckpt_path,
                                metrics={
                                    "win_rate": float(last_m.get("win_rate_100", 0.0)),
                                    "wr100_random": float(last_m.get("wr100_random", 0.0)),
                                    "wr100_scripted": float(last_m.get("wr100_scripted", 0.0)),
                                    "wr100_search_d0": float(last_m.get("wr100_search_d0", 0.0)),
                                    "wr100_search_d1": float(last_m.get("wr100_search_d1", 0.0)),
                                    "wr100_everlight": float(last_m.get("wr100_everlight", 0.0)),
                                    "wr100_self_snapshot": float(
                                        last_m.get("wr100_self_snapshot", 0.0)
                                    ),
                                    "wr100_min_st": float(last_m.get("wr100_min_st", 0.0)),
                                    "det_min_wr": self._last_det_min_wr,
                                    "det_composite_score": self._last_det_composite_score,
                                    "elo": 800.0 + 400.0 * float(last_m.get("win_rate_100", 0.0)),
                                },
                            )
                            self.syncer.sync_auxiliary_file(metrics_path, "metrics.jsonl")
                            if sil_path is not None:
                                self.syncer.sync_auxiliary_file(sil_path, "sil_chunks.pt")
                        print(
                            f"[PPO] max_wall_minutes={float(self.config.max_wall_minutes):.1f} "
                            f"reached at upd={self.update_step}; saved & synced latest.pt cleanly.",
                            flush=True,
                        )
                    if self.is_distributed:
                        torch_dist.barrier()
                    break

            self.update_step += 1
            if int(self.config.force_opening_play_until_update) > 0:
                self.env.set_force_opening_play(
                    bool(
                        self.config.force_opening_play
                        and self.update_step <= int(self.config.force_opening_play_until_update)
                    )
                )
            upd_t0 = time.time()
            self._maybe_push_snapshot()
            cur_mix_names, cur_mix_probs = self._current_opponent_mix(recent_wins_by_opp)
            if self.config.opponent == "mixed" and self._snapshot_pool:
                for ei in range(self.env.num_envs):
                    if self._env_opp_kind[ei] == "self_snapshot" and self._env_snap_id[ei] < 0:
                        new_sid = self._sample_pfsp_snap_id()
                        self._env_snap_id[ei] = new_sid
                        if new_sid >= 0:
                            self._get_or_load_opp_model(new_sid)
            frac = min(1.0, float(self.update_step - 1) / float(max(1, target_updates - 1)))
            if str(self.config.lr_schedule).strip().lower() == "cosine":
                cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
                lr_now = float(self.config.lr_end) + cos_w * (
                    float(self.config.lr) - float(self.config.lr_end)
                )
            else:
                lr_now = self.config.lr + frac * (self.config.lr_end - self.config.lr)
            ent_coef = self.config.entropy_coef_start + frac * (
                self.config.entropy_coef_end - self.config.entropy_coef_start
            )
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

            if self.anchor_model is not None and (
                self.config.bc_kl_coef_start > 0.0 or self.config.bc_kl_coef_end > 0.0
            ):
                if int(self.config.bc_kl_anneal_updates) <= 1:
                    bc_kl_coef = float(self.config.bc_kl_coef_end)
                else:
                    kl_frac = min(
                        1.0,
                        float(self.update_step - 1)
                        / float(self.config.bc_kl_anneal_updates - 1),
                    )
                    bc_kl_coef = float(
                        self.config.bc_kl_coef_start
                        + kl_frac * (self.config.bc_kl_coef_end - self.config.bc_kl_coef_start)
                    )
            else:
                bc_kl_coef = 0.0
            if float(self.config.adaptive_bc_kl_target) > 0.0 and bc_kl_coef > 0.0:
                bc_kl_coef = float(bc_kl_coef * self._adaptive_bc_kl_mult)

            frozen_bc_kl_coef_now = self._current_frozen_bc_kl_coef()
            track_anc = (
                self.anchor_model is not None and self.anchor_hx is not None and bc_kl_coef > 0.0
            )
            track_fbc = (
                self.frozen_bc_model is not None
                and self.frozen_bc_hx is not None
                and frozen_bc_kl_coef_now > 0.0
            )
            track_mir = float(self.config.mirror_kl_coef) > 0.0 and self.mir_hx is not None

            # 1. Collect rollout (500 ms macro windows with 1-tick/50 ms intra-window fast chains)
            self.model.eval()
            self.storage.clear()
            rollout_outcomes.clear()
            ep_wins = 0
            ep_losses = 0
            ep_draws = 0
            ep_truncs = 0
            ep_total = 0
            ep_faults = 0
            ep_reward_sum = 0.0
            decisions_collected = 0
            chain_opps = 0
            chain_plays = 0

            delay_feat = self.env.delay_buffer.pending_features()
            for _ in range(steps):
                open_idx = np.full(self.num_seats, -1, dtype=np.int32)
                last_non_wait = np.zeros(self.num_seats, dtype=bool)
                window_closed = np.zeros(self.num_seats, dtype=bool)
                chain_cnt = np.zeros(self.num_seats, dtype=np.int32)

                # Sub-step k = 0: query learner across all seats + fixed-cadence opponent
                obs_all = self.env.observations
                masks_all = self.env.masks
                valid_env = ~self.env.resetting
                prev_hand_pending = obs_all[self.env_indices, self.seat_indices][
                    :, hand_pending_idx
                ] > 0
                enc_batch = self._select_batch_encode_subset(obs_all, masks_all, delay_feat, None)
                t_batch = enc_batch.to_torch(self.device)
                hx_before_np = self.hx.squeeze(0).detach().cpu().numpy()
                anc_hx_before_np = (
                    self.anchor_hx.squeeze(0).detach().cpu().numpy() if track_anc else None
                )
                fbc_hx_before_np = (
                    self.frozen_bc_hx.squeeze(0).detach().cpu().numpy() if track_fbc else None
                )
                mir_hx_before_np = (
                    self.mir_hx.squeeze(0).detach().cpu().numpy() if track_mir else None
                )

                with torch.no_grad():
                    with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                        dist, v_obs, v_full, next_hx = self.model.forward_step(
                            t_batch, self.hx, include_critic_full=True
                        )
                        if track_anc:
                            assert self.anchor_model is not None and self.anchor_hx is not None
                            _, _, _, next_anc_hx = self.anchor_model.forward_step(
                                t_batch, self.anchor_hx, include_critic_full=False
                            )
                        if track_fbc:
                            assert (
                                self.frozen_bc_model is not None and self.frozen_bc_hx is not None
                            )
                            _, _, _, next_fbc_hx = self.frozen_bc_model.forward_step(
                                t_batch, self.frozen_bc_hx, include_critic_full=False
                            )
                        if track_mir:
                            assert self.mir_hx is not None
                            mir_t_batch = mirror_encoder_batch_np(enc_batch).to_torch(self.device)
                            _, _, _, next_mir_hx = self.model.forward_step(
                                mir_t_batch, self.mir_hx, include_critic_full=False
                            )
                    acts_t, lp_t, lpt_t, lps_t, lptl_t = (
                        self.model.action_head.sample_with_parts(dist)
                    )

                acts_np = acts_t.cpu().numpy().astype(np.int32)
                lp_np = lp_t.float().cpu().numpy()
                lpt_np = lpt_t.float().cpu().numpy()
                lps_np = lps_t.float().cpu().numpy()
                lptl_np = lptl_t.float().cpu().numpy()
                vf_np = v_full.float().cpu().numpy()
                vo_np = v_obs.float().cpu().numpy()

                for s in range(self.num_seats):
                    env_i = int(self.env_indices[s])
                    is_v = bool(valid_env[env_i])
                    open_idx[s] = self.storage.add_seat_step(
                        s,
                        enc_batch,
                        s,
                        hx_before_np[s],
                        int(acts_np[s]),
                        float(lp_np[s]),
                        float(vf_np[s]),
                        float(vo_np[s]),
                        valid=is_v,
                        lp_type=float(lpt_np[s]),
                        lp_slot=float(lps_np[s]),
                        lp_tile=float(lptl_np[s]),
                        opp_tier=encode_opp_tier(self._env_opp_kind[env_i]),
                        anc_hx_before=anc_hx_before_np[s] if anc_hx_before_np is not None else None,
                        fbc_hx_before=fbc_hx_before_np[s] if fbc_hx_before_np is not None else None,
                        mir_hx_before=mir_hx_before_np[s] if mir_hx_before_np is not None else None,
                    )
                    if is_v:
                        decisions_collected += 1

                env_acts = (
                    np.where(self._seat_mirrored, mirror_actions_np(acts_np), acts_np)
                    if self.config.mirror_augment and np.any(self._seat_mirrored)
                    else acts_np
                )
                full_actions = np.zeros((self.env.num_envs, 2), dtype=np.int32)
                full_actions[self.env_indices, self.seat_indices] = env_acts
                if not self.self_play:
                    snap_envs: list[int] = []
                    d1_envs: list[int] = []
                    everlight_envs: list[int] = []
                    for i in np.flatnonzero(valid_env):
                        env_i = int(i)
                        opp_s = 1 - int(self.seat_indices[env_i])
                        opp_k = self._env_opp_kind[env_i]
                        if self.config.opponent == "mixed" and opp_k == "self_snapshot":
                            snap_envs.append(env_i)
                            continue
                        if opp_k == "search_d1":
                            d1_envs.append(env_i)
                            continue
                        if opp_k == "everlight":
                            everlight_envs.append(env_i)
                            continue
                        opp_fn = (
                            self._opp_callables[opp_k]
                            if self.config.opponent == "mixed"
                            else self.opponent_policy
                        )
                        if opp_fn is not None:
                            full_actions[env_i, opp_s] = int(
                                opp_fn(
                                    obs_all[env_i, opp_s],
                                    masks_all[env_i, opp_s],
                                    self.opp_rngs[env_i],
                                )
                            )
                    if d1_envs:
                        d1_opp = (
                            self._opp_callables.get("search_d1")
                            if self.config.opponent == "mixed"
                            else self.opponent_policy
                        )
                        if d1_opp is not None:
                            d1_arr = np.asarray(d1_envs, dtype=np.int64)
                            d1_seats = 1 - self.seat_indices[d1_arr]
                            d1_acts = d1_opp.act_batch(
                                self.env.vb,
                                d1_arr,
                                d1_seats,
                                self.opp_rngs[int(d1_arr[0])],
                            )
                            full_actions[d1_arr, d1_seats] = d1_acts
                    if everlight_envs:
                        fl_opp = (
                            self._opp_callables.get("everlight")
                            if self.config.opponent == "mixed"
                            else self.opponent_policy
                        )
                        if fl_opp is not None and self._fl_catalog is not None:
                            from teachers.fl_royale_adapter import CrforgeToFirstLightAdapter

                            sample_p = (
                                float(self.config.everlight_sample_prob)
                                if float(self.config.everlight_sample_prob) >= 0.0
                                else (1.0 if bool(self.config.everlight_sample) else 0.0)
                            )
                            det_items: list[tuple[str, Any, np.ndarray, np.ndarray]] = []
                            det_envs: list[int] = []
                            sto_items: list[tuple[str, Any, np.ndarray, np.ndarray]] = []
                            sto_envs: list[int] = []
                            for ei in everlight_envs:
                                opp_s = 1 - int(self.seat_indices[ei])
                                sid = f"env_{ei}"
                                if not self._fl_session_started[ei]:
                                    d0 = self.env.env_decks0[ei]
                                    d1 = self.env.env_decks1[ei]
                                    sl0 = self.env.env_slots0[ei]
                                    sl1 = self.env.env_slots1[ei]
                                    t0 = self.env.env_towers0[ei]
                                    t1 = self.env.env_towers1[ei]
                                    self._fl_ep_seq += 1
                                    self._fl_env_sample[ei] = bool(self.rng.random() < sample_p)
                                    adapter = CrforgeToFirstLightAdapter(
                                        self._fl_catalog,
                                        self.env.schema,
                                        self.env.vocab_names,
                                        seat=opp_s,
                                        own_deck=d0 if opp_s == 0 else d1,
                                        own_slots=sl0 if opp_s == 0 else sl1,
                                        enemy_deck=d1 if opp_s == 0 else d0,
                                        enemy_slots=sl1 if opp_s == 0 else sl0,
                                        own_tower_troop=t0 if opp_s == 0 else t1,
                                        enemy_tower_troop=t1 if opp_s == 0 else t0,
                                        episode_id=f"r{self.rank}-e{ei}-ep{self._fl_ep_seq}",
                                        seed=int(self.rank_seed + self._fl_ep_seq),
                                    )
                                    self._fl_adapters[ei] = adapter
                                    fl_opp.start_session(
                                        sid,
                                        adapter,
                                        obs_all[ei, opp_s],
                                        masks_all[ei, opp_s],
                                    )
                                    self._fl_session_started[ei] = True
                                item = (
                                    sid,
                                    self._fl_adapters[ei],
                                    obs_all[ei, opp_s],
                                    masks_all[ei, opp_s],
                                )
                                if self._fl_env_sample[ei]:
                                    sto_items.append(item)
                                    sto_envs.append(ei)
                                else:
                                    det_items.append(item)
                                    det_envs.append(ei)
                            if det_items:
                                det_acts = fl_opp.step_batch(det_items, sample=False)
                                for ei, act_v in zip(det_envs, det_acts, strict=True):
                                    opp_s = 1 - int(self.seat_indices[ei])
                                    full_actions[ei, opp_s] = int(act_v)
                            if sto_items:
                                sto_acts = fl_opp.step_batch(sto_items, sample=True)
                                for ei, act_v in zip(sto_envs, sto_acts, strict=True):
                                    opp_s = 1 - int(self.seat_indices[ei])
                                    full_actions[ei, opp_s] = int(act_v)
                    if snap_envs:
                        by_sid: dict[int, list[int]] = {}
                        for ei in snap_envs:
                            sid = int(self._env_snap_id[ei])
                            if sid < 0 or self._get_or_load_opp_model(sid) is None:
                                sid = self._sample_pfsp_snap_id()
                                self._env_snap_id[ei] = sid
                            if sid >= 0:
                                by_sid.setdefault(sid, []).append(ei)
                        for sid, grp in by_sid.items():
                            opp_m = self._get_or_load_opp_model(sid)
                            if opp_m is None or self._opp_hx is None:
                                continue
                            snap_arr = np.asarray(grp, dtype=np.int64)
                            opp_s_arr = 1 - self.seat_indices[snap_arr]
                            opp_enc = self.encoder.encode_batch(
                                obs_all[snap_arr, opp_s_arr],
                                masks_all[snap_arr, opp_s_arr],
                                delay_pending=delay_feat[snap_arr, opp_s_arr],
                                opp_obs=None,
                                stream_ids=snap_arr * 2 + opp_s_arr,
                            )
                            with torch.no_grad():
                                with torch.autocast(
                                    device_type=self.device.type, enabled=self.use_amp
                                ):
                                    opp_dist, _, _, next_opp_hx = opp_m.forward_step(
                                        opp_enc.to_torch(self.device),
                                        self._opp_hx[:, snap_arr],
                                        include_critic_full=False,
                                    )
                                opp_acts_t, _, _ = opp_m.action_head.sample(opp_dist)
                            self._opp_hx = self._opp_hx.clone()
                            self._opp_hx[:, snap_arr] = next_opp_hx.float()
                            full_actions[snap_arr, opp_s_arr] = (
                                opp_acts_t.cpu().numpy().astype(np.int32)
                            )

                res = self.env.step(full_actions)
                delay_feat = res.delay_pending
                shaped_rewards, _ = self.reward_shaper.step(
                    res.observations,
                    res.rewards,
                    res.dones,
                    res.truncated,
                    res.faults,
                    res.reset_flags,
                    res.elixir_leaked,
                    res.inactivity_stall,
                    high_elixir_wait=res.high_elixir_wait,
                    ab_retrigger=res.ab_retrigger,
                    early_heavy_open=res.early_heavy_open,
                    unilateral_elixir_leaked=res.unilateral_elixir_leaked,
                )

                for s in range(self.num_seats):
                    env_i = int(self.env_indices[s])
                    seat_i = int(self.seat_indices[s])
                    is_v = bool(res.valid_mask[env_i])
                    forced = bool(res.forced_action[env_i, seat_i])
                    if not is_v:
                        window_closed[s] = True
                        last_non_wait[s] = False
                        continue
                    r_val = float(shaped_rewards[env_i, seat_i])
                    done_i = bool(res.dones[env_i])
                    trunc_i = bool(res.truncated[env_i])
                    self.storage.accumulate_outcome(
                        s, open_idx[s], r_val, res.dt_ticks, done_i, trunc_i, forced
                    )
                    if not forced:
                        ep_reward_sum += r_val
                    if done_i:
                        window_closed[s] = True
                        last_non_wait[s] = False
                        prev_hand_pending[s] = False
                        chain_cnt[s] = 0
                        winner_i = int(res.infos[env_i, winner_idx])
                        ep_out = (
                            1.0
                            if winner_i == seat_i
                            else (0.0 if winner_i == (1 - seat_i) else 0.5)
                        )
                        self.storage.mark_episode_outcome(s, open_idx[s], ep_out, trunc_i)
                    else:
                        last_non_wait[s] = (acts_np[s] != ACTION_WAIT) and (not forced)
                        if last_non_wait[s]:
                            chain_cnt[s] = 1
                    if res.reset_flags[env_i]:
                        prev_hand_pending[s] = False
                        chain_cnt[s] = 0

                fl_opp_end = (
                    self._opp_callables.get("everlight")
                    if self.config.opponent == "mixed"
                    else self.opponent_policy
                )
                for ei_done in np.flatnonzero(res.dones | res.reset_flags):
                    ei_int = int(ei_done)
                    if self._fl_session_started[ei_int]:
                        self._fl_session_started[ei_int] = False
                        self._fl_adapters.pop(ei_int, None)
                        if fl_opp_end is not None and hasattr(fl_opp_end, "end_session"):
                            fl_opp_end.end_session(f"env_{ei_int}")

                reset_hx = res.dones[self.env_indices] | res.reset_flags[self.env_indices]
                hx_np_mask = torch.from_numpy((~reset_hx).astype(np.float32)).to(self.device)
                self.hx = next_hx.float() * hx_np_mask.view(1, self.num_seats, 1)
                if track_anc:
                    self.anchor_hx = next_anc_hx.float() * hx_np_mask.view(1, self.num_seats, 1)
                if track_fbc:
                    self.frozen_bc_hx = next_fbc_hx.float() * hx_np_mask.view(1, self.num_seats, 1)
                if track_mir:
                    self.mir_hx = next_mir_hx.float() * hx_np_mask.view(1, self.num_seats, 1)
                if self._opp_hx is not None:
                    opp_reset = res.dones | res.reset_flags
                    opp_mask = torch.from_numpy((~opp_reset).astype(np.float32)).to(self.device)
                    self._opp_hx = self._opp_hx * opp_mask.view(1, self.env.num_envs, 1)
                if self.config.mirror_augment:
                    for s_idx in np.flatnonzero(res.reset_flags[self.env_indices]):
                        self._seat_mirrored[s_idx] = bool(self.rng.random() < 0.5)

                for i in np.flatnonzero(res.dones & res.valid_mask):
                    ep_total += 1
                    ep_faults += int(res.faults[i] != 0)
                    winner = int(res.infos[i, winner_idx])
                    if not self.self_play:
                        l_seat = int(self.seat_indices[i])
                        if winner == l_seat:
                            ep_wins += 1
                            _record_opp_outcome(int(i), 1.0)
                        elif winner == (1 - l_seat):
                            ep_losses += 1
                            _record_opp_outcome(int(i), 0.0)
                        elif winner == self.env.schema.winner_draw:
                            ep_draws += 1
                            _record_opp_outcome(int(i), 0.0)
                        else:
                            ep_truncs += 1
                            _record_opp_outcome(int(i), 0.0)

                # Sub-steps k = 1 .. sub_steps - 1: fast-chain 50 ms & hand_pending wakeup
                use_chain = 0 < vb_ticks < macro_ticks
                for _k in range(1, sub_steps):
                    full_actions = np.zeros((self.env.num_envs, 2), dtype=np.int32)
                    wake_by_pending: set[int] = set()
                    if use_chain:
                        obs_sub = self.env.observations
                        masks_sub = self.env.masks
                        resetting_now = self.env.resetting
                        active_list: list[int] = []
                        for s in np.flatnonzero(~window_closed):
                            env_i = int(self.env_indices[s])
                            seat_i = int(self.seat_indices[s])
                            if resetting_now[env_i]:
                                prev_hand_pending[s] = False
                                chain_cnt[s] = 0
                                continue
                            cur_hp = obs_sub[env_i, seat_i, hand_pending_idx] > 0
                            pending_wake = (
                                bool(self.config.hand_pending_wakeup)
                                and (chain_cnt[s] < max_chain)
                                and has_hand_pending_wakeup(
                                    prev_hand_pending[s], cur_hp, masks_sub[env_i, seat_i]
                                )
                            )
                            chain_wake = False
                            if last_non_wait[s] and chain_cnt[s] < max_chain:
                                has_play = bool(
                                    masks_sub[env_i, seat_i, 1:FIRST_ABILITY_ACTION].any()
                                )
                                has_ab = any(
                                    bool(masks_sub[env_i, seat_i, FIRST_ABILITY_ACTION + ab_k])
                                    and int(obs_sub[env_i, seat_i, ab_cmd_idx[ab_k]]) <= 0
                                    for ab_k in range(ab_slots)
                                )
                                chain_wake = has_play or has_ab
                            prev_hand_pending[s] = cur_hp
                            if pending_wake or chain_wake:
                                active_list.append(int(s))
                                if pending_wake:
                                    wake_by_pending.add(int(s))
                            else:
                                last_non_wait[s] = False
                        active_s = np.asarray(active_list, dtype=np.int64)
                    else:
                        active_s = np.empty(0, dtype=np.int64)

                    next_non_wait = np.zeros(self.num_seats, dtype=bool)
                    if len(active_s) > 0:
                        enc_sub = self._select_batch_encode_subset(
                            obs_sub, masks_sub, delay_feat, active_s
                        )
                        t_sub = enc_sub.to_torch(self.device)
                        hx_sub_in = self.hx[:, active_s]
                        hx_sub_before = hx_sub_in.squeeze(0).detach().cpu().numpy()
                        anc_sub_before = (
                            self.anchor_hx[:, active_s].squeeze(0).detach().cpu().numpy()
                            if track_anc
                            else None
                        )
                        fbc_sub_before = (
                            self.frozen_bc_hx[:, active_s].squeeze(0).detach().cpu().numpy()
                            if track_fbc
                            else None
                        )
                        mir_sub_before = (
                            self.mir_hx[:, active_s].squeeze(0).detach().cpu().numpy()
                            if track_mir
                            else None
                        )
                        with torch.no_grad():
                            with torch.autocast(
                                device_type=self.device.type, enabled=self.use_amp
                            ):
                                dist_s, vo_s, vf_s, next_hx_s = self.model.forward_step(
                                    t_sub, hx_sub_in, include_critic_full=True
                                )
                                if track_anc:
                                    assert (
                                        self.anchor_model is not None
                                        and self.anchor_hx is not None
                                    )
                                    _, _, _, next_anc_s = self.anchor_model.forward_step(
                                        t_sub,
                                        self.anchor_hx[:, active_s],
                                        include_critic_full=False,
                                    )
                                if track_fbc:
                                    assert (
                                        self.frozen_bc_model is not None
                                        and self.frozen_bc_hx is not None
                                    )
                                    _, _, _, next_fbc_s = self.frozen_bc_model.forward_step(
                                        t_sub,
                                        self.frozen_bc_hx[:, active_s],
                                        include_critic_full=False,
                                    )
                                if track_mir:
                                    assert self.mir_hx is not None
                                    mir_t_sub = mirror_encoder_batch_np(enc_sub).to_torch(
                                        self.device
                                    )
                                    _, _, _, next_mir_s = self.model.forward_step(
                                        mir_t_sub,
                                        self.mir_hx[:, active_s],
                                        include_critic_full=False,
                                    )
                            acts_s_t, lp_s_t, lpt_s_t, lps_s_t, lptl_s_t = (
                                self.model.action_head.sample_with_parts(dist_s)
                            )

                        acts_s_np = acts_s_t.cpu().numpy().astype(np.int32)
                        lp_s_np = lp_s_t.float().cpu().numpy()
                        lpt_s_np = lpt_s_t.float().cpu().numpy()
                        lps_s_np = lps_s_t.float().cpu().numpy()
                        lptl_s_np = lptl_s_t.float().cpu().numpy()
                        vf_s_np = vf_s.float().cpu().numpy()
                        vo_s_np = vo_s.float().cpu().numpy()

                        self.hx = self.hx.clone()
                        self.hx[:, active_s] = next_hx_s.float()
                        if track_anc:
                            assert self.anchor_hx is not None
                            self.anchor_hx = self.anchor_hx.clone()
                            self.anchor_hx[:, active_s] = next_anc_s.float()
                        if track_fbc:
                            assert self.frozen_bc_hx is not None
                            self.frozen_bc_hx = self.frozen_bc_hx.clone()
                            self.frozen_bc_hx[:, active_s] = next_fbc_s.float()
                        if track_mir:
                            assert self.mir_hx is not None
                            self.mir_hx = self.mir_hx.clone()
                            self.mir_hx[:, active_s] = next_mir_s.float()

                        for j, s in enumerate(active_s):
                            env_i = int(self.env_indices[s])
                            seat_i = int(self.seat_indices[s])
                            act_j = int(acts_s_np[j])
                            open_idx[s] = self.storage.add_seat_step(
                                int(s),
                                enc_sub,
                                j,
                                hx_sub_before[j],
                                act_j,
                                float(lp_s_np[j]),
                                float(vf_s_np[j]),
                                float(vo_s_np[j]),
                                valid=True,
                                lp_type=float(lpt_s_np[j]),
                                lp_slot=float(lps_s_np[j]),
                                lp_tile=float(lptl_s_np[j]),
                                opp_tier=encode_opp_tier(self._env_opp_kind[env_i]),
                                anc_hx_before=anc_sub_before[j]
                                if anc_sub_before is not None
                                else None,
                                fbc_hx_before=fbc_sub_before[j]
                                if fbc_sub_before is not None
                                else None,
                                mir_hx_before=mir_sub_before[j]
                                if mir_sub_before is not None
                                else None,
                            )
                            act_env_j = (
                                int(mirror_actions_np(act_j))
                                if (self.config.mirror_augment and bool(self._seat_mirrored[s]))
                                else act_j
                            )
                            full_actions[env_i, seat_i] = act_env_j
                            decisions_collected += 1
                            chain_opps += 1
                            if act_j != ACTION_WAIT:
                                chain_plays += 1
                                next_non_wait[s] = True
                                chain_cnt[s] += 1
                            elif int(s) in wake_by_pending:
                                chain_cnt[s] += 1
                    last_non_wait = next_non_wait

                    res = self.env.step(full_actions)
                    delay_feat = res.delay_pending
                    shaped_rewards, _ = self.reward_shaper.step(
                        res.observations,
                        res.rewards,
                        res.dones,
                        res.truncated,
                        res.faults,
                        res.reset_flags,
                        res.elixir_leaked,
                        res.inactivity_stall,
                        high_elixir_wait=res.high_elixir_wait,
                        ab_retrigger=res.ab_retrigger,
                        early_heavy_open=res.early_heavy_open,
                        unilateral_elixir_leaked=res.unilateral_elixir_leaked,
                    )

                    for s in range(self.num_seats):
                        env_i = int(self.env_indices[s])
                        seat_i = int(self.seat_indices[s])
                        if res.reset_flags[env_i]:
                            prev_hand_pending[s] = False
                            chain_cnt[s] = 0
                            self.hx[:, s].zero_()
                            if track_anc and self.anchor_hx is not None:
                                self.anchor_hx[:, s].zero_()
                            if track_fbc and self.frozen_bc_hx is not None:
                                self.frozen_bc_hx[:, s].zero_()
                            if track_mir and self.mir_hx is not None:
                                self.mir_hx[:, s].zero_()
                            if self.config.mirror_augment:
                                self._seat_mirrored[s] = bool(self.rng.random() < 0.5)
                        if window_closed[s] or not bool(res.valid_mask[env_i]):
                            last_non_wait[s] = False
                            continue
                        r_val = float(shaped_rewards[env_i, seat_i])
                        done_i = bool(res.dones[env_i])
                        trunc_i = bool(res.truncated[env_i])
                        forced = bool(res.forced_action[env_i, seat_i])
                        self.storage.accumulate_outcome(
                            s, open_idx[s], r_val, res.dt_ticks, done_i, trunc_i, forced
                        )
                        if not forced:
                            ep_reward_sum += r_val
                        if done_i:
                            window_closed[s] = True
                            last_non_wait[s] = False
                            prev_hand_pending[s] = False
                            chain_cnt[s] = 0
                            winner_i = int(res.infos[env_i, winner_idx])
                            ep_out = (
                                1.0
                                if winner_i == seat_i
                                else (0.0 if winner_i == (1 - seat_i) else 0.5)
                            )
                            self.storage.mark_episode_outcome(s, open_idx[s], ep_out, trunc_i)
                            self.hx[:, s].zero_()
                            if track_anc and self.anchor_hx is not None:
                                self.anchor_hx[:, s].zero_()
                            if track_fbc and self.frozen_bc_hx is not None:
                                self.frozen_bc_hx[:, s].zero_()
                            if track_mir and self.mir_hx is not None:
                                self.mir_hx[:, s].zero_()
                        elif forced:
                            last_non_wait[s] = False
                    fl_opp_end_sub = (
                        self._opp_callables.get("everlight")
                        if self.config.opponent == "mixed"
                        else self.opponent_policy
                    )
                    for ei_done in np.flatnonzero(res.dones | res.reset_flags):
                        ei_int = int(ei_done)
                        if self._fl_session_started[ei_int]:
                            self._fl_session_started[ei_int] = False
                            self._fl_adapters.pop(ei_int, None)
                            if fl_opp_end_sub is not None and hasattr(
                                fl_opp_end_sub, "end_session"
                            ):
                                fl_opp_end_sub.end_session(f"env_{ei_int}")
                    if self._opp_hx is not None:
                        opp_reset = res.dones | res.reset_flags
                        opp_mask = torch.from_numpy((~opp_reset).astype(np.float32)).to(
                            self.device
                        )
                        self._opp_hx = self._opp_hx * opp_mask.view(1, self.env.num_envs, 1)

                    for i in np.flatnonzero(res.dones & res.valid_mask):
                        ep_total += 1
                        ep_faults += int(res.faults[i] != 0)
                        winner = int(res.infos[i, winner_idx])
                        if not self.self_play:
                            l_seat = int(self.seat_indices[i])
                            if winner == l_seat:
                                ep_wins += 1
                                _record_opp_outcome(int(i), 1.0)
                            elif winner == (1 - l_seat):
                                ep_losses += 1
                                _record_opp_outcome(int(i), 0.0)
                            elif winner == self.env.schema.winner_draw:
                                ep_draws += 1
                                _record_opp_outcome(int(i), 0.0)
                            else:
                                ep_truncs += 1
                                _record_opp_outcome(int(i), 0.0)

            # Bootstrap value at end of rollout
            with torch.no_grad():
                last_enc = self._select_batch_encode_subset(
                    self.env.observations, self.env.masks, delay_feat, None
                )
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    _, _, next_v_full_t, _ = self.model.forward_step(
                        last_enc.to_torch(self.device), self.hx, include_critic_full=True
                    )
                next_v_full = next_v_full_t.float().cpu().numpy()

            seq_data, gae_stats = self.storage.compute_gae_and_pack(
                next_v_full,
                self.config.gamma,
                self.config.gae_lambda,
                self.config.decision_ticks,
            )
            bc_aux_enabled = float(self.config.bc_aux_coef) > 0.0 or (
                self.config.bc_aux_coef_end is not None
                and float(self.config.bc_aux_coef_end) > 0.0
            )
            n_seq = seq_data["actions"].shape[0]
            n_mb = min(n_seq, max(1, int(self.config.num_minibatches)))
            if self.is_distributed:
                mb_t = torch.tensor([n_mb], dtype=torch.long, device=self.device)
                torch_dist.all_reduce(mb_t, op=torch_dist.ReduceOp.MIN)
                n_mb = max(1, int(mb_t.item()))

            # Upload rollout tensors to target device once per update (saves 12x host-device copies)
            gpu_seq: dict[str, torch.Tensor] = {}
            for k, arr in seq_data.items():
                t_arr = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
                if self.use_amp and k == "grid_base":
                    t_arr = t_arr.half()
                gpu_seq[k] = t_arr

            valid_b = gpu_seq["valid"] > 0.5
            policy_mask_r = valid_b & (gpu_seq["type_mask"].sum(dim=-1) > 1)
            adv_base = normalize_rollout_advantages(
                gpu_seq["advantages"],
                policy_mask_r.float() if bool(self.config.adv_stage_center) else gpu_seq["valid"],
                gpu_seq["opp_tier"],
                outcome_target=gpu_seq["outcome_target"],
                outcome_mask=gpu_seq["outcome_mask"],
                is_distributed=self.is_distributed,
                min_tier_samples=int(self.config.adv_norm_min_tier_samples),
                min_tier_win_frames=int(self.config.adv_norm_min_tier_win_frames),
            )
            self._harvest_sil_chunks(seq_data, adv_base=adv_base.detach().cpu().numpy())
            if bool(self.config.bc_aux_sil_enabled) and bc_aux_enabled:
                has_aux_now = int(
                    len(self._bc_aux_chunks) > 0
                    or len(self._sil_everlight_chunks) > 0
                    or len(self._sil_mirror_chunks) > 0
                )
                if self.is_distributed:
                    aux_now_t = torch.tensor([has_aux_now], dtype=torch.int32, device=self.device)
                    torch_dist.all_reduce(aux_now_t, op=torch_dist.ReduceOp.MAX)
                    has_aux_now = int(aux_now_t.item())
                self._has_bc_aux = has_aux_now > 0

            if bool(self.config.adv_stage_center):
                is_play_r = (gpu_seq["actions"] >= ACTION_PLAY_CARD) & (
                    gpu_seq["actions"] < FIRST_ABILITY_ACTION
                )
                slot_act_mask_r = valid_b & is_play_r & (gpu_seq["slot_mask"].sum(dim=-1) > 1)
                tile_act_mask_r = valid_b & is_play_r
                gpu_seq["advantages"] = center_stage_advantages(
                    adv_base,
                    policy_mask_r,
                    opp_tier=gpu_seq["opp_tier"],
                    outcome_target=gpu_seq["outcome_target"],
                    outcome_mask=gpu_seq["outcome_mask"],
                    win_ref_mask=valid_b,
                    is_distributed=self.is_distributed,
                    scale_std=False,
                    min_tier_samples=int(self.config.adv_norm_min_tier_samples),
                    min_tier_win_frames=int(self.config.adv_norm_min_tier_win_frames),
                    loss_only_pg_scale=float(self.config.adv_stage_loss_only_scale),
                )
                gpu_seq["advantages_slot"] = center_stage_advantages(
                    adv_base,
                    slot_act_mask_r,
                    opp_tier=gpu_seq["opp_tier"],
                    outcome_target=gpu_seq["outcome_target"],
                    outcome_mask=gpu_seq["outcome_mask"],
                    win_ref_mask=valid_b,
                    is_distributed=self.is_distributed,
                    scale_std=bool(self.config.adv_stage_scale_std),
                    min_tier_samples=int(self.config.adv_stage_min_tier_samples),
                    min_tier_win_frames=int(self.config.adv_norm_min_tier_win_frames),
                    loss_only_pg_scale=float(self.config.adv_stage_loss_only_scale),
                )
                gpu_seq["advantages_tile"] = center_stage_advantages(
                    adv_base,
                    tile_act_mask_r,
                    opp_tier=gpu_seq["opp_tier"],
                    outcome_target=gpu_seq["outcome_target"],
                    outcome_mask=gpu_seq["outcome_mask"],
                    win_ref_mask=valid_b,
                    is_distributed=self.is_distributed,
                    scale_std=bool(self.config.adv_stage_scale_std),
                    min_tier_samples=int(self.config.adv_stage_min_tier_samples),
                    min_tier_win_frames=int(self.config.adv_norm_min_tier_win_frames),
                    loss_only_pg_scale=float(self.config.adv_stage_loss_only_scale),
                )
            else:
                gpu_seq["advantages"] = adv_base

            # 2. PPO Recurrent Optimization (stage-balanced surrogate + per-stage KL freeze)
            self.model.train()
            pg_losses: list[float] = []
            pg_type_losses: list[float] = []
            pg_slot_losses: list[float] = []
            pg_tile_losses: list[float] = []
            pg_type_num_sum = 0.0
            pg_type_den_sum = 0.0
            pg_slot_num_sum = 0.0
            pg_slot_den_sum = 0.0
            pg_tile_num_sum = 0.0
            pg_tile_den_sum = 0.0
            pg_w_type_num_sum = 0.0
            pg_w_slot_num_sum = 0.0
            pg_w_tile_num_sum = 0.0
            vf_losses: list[float] = []
            vo_losses: list[float] = []
            p_win_losses: list[float] = []
            p_win_briers: list[float] = []
            bc_kls: list[float] = []
            fbc_kls: list[float] = []
            mir_kls: list[float] = []
            bc_aux_losses: list[float] = []
            entropies: list[float] = []
            kls: list[float] = []
            kl_slots: list[float] = []
            kl_tiles: list[float] = []
            clip_fracs: list[float] = []
            clip_tiles: list[float] = []
            p_plays: list[float] = []
            h_types: list[float] = []
            h_slots: list[float] = []
            h_slots_multi: list[float] = []
            h_tiles: list[float] = []

            critic_warmup = self.update_step <= int(self.config.critic_warmup_updates)
            freeze_type = critic_warmup
            freeze_slot = critic_warmup
            freeze_tile = critic_warmup

            aux_interval = max(1, int(self.config.bc_aux_interval))
            bc_aux_coef_now = self._current_bc_aux_coef()
            run_bc_aux_upd = (
                (not critic_warmup)
                and self._has_bc_aux
                and bc_aux_coef_now > 0.0
                and ((self.update_step - 1) % aux_interval == 0)
            )
            mb_stride = max(1, int(self.config.mirror_kl_mb_stride))
            for epoch_idx in range(self.config.update_epochs):
                if (not critic_warmup) and freeze_type and freeze_slot and freeze_tile:
                    break
                epoch_mir_kl_enabled = float(self.config.mirror_kl_coef) > 0.0 and (
                    int(self.config.mirror_kl_epochs) <= 0
                    or epoch_idx < int(self.config.mirror_kl_epochs)
                )
                perm = self.rng.permutation(n_seq)
                epoch_kl_type: list[float] = []
                epoch_kl_slot: list[float] = []
                epoch_kl_tile: list[float] = []
                for mb_idx, idx in enumerate(np.array_split(perm, n_mb)):
                    if len(idx) == 0:
                        continue
                    apply_mir_kl = epoch_mir_kl_enabled and (
                        mb_stride <= 1 or ((epoch_idx * n_mb + mb_idx) % mb_stride == 0)
                    )
                    idx_mb_t = torch.from_numpy(idx).to(self.device)
                    valid_mb_b = gpu_seq["valid"][idx_mb_t] > 0.5
                    acts_mb = gpu_seq["actions"][idx_mb_t]
                    tmask_mb = gpu_seq["type_mask"][idx_mb_t]
                    smask_mb = gpu_seq["slot_mask"][idx_mb_t]
                    is_play_mb = (acts_mb >= ACTION_PLAY_CARD) & (acts_mb < FIRST_ABILITY_ACTION)
                    policy_mb_b = valid_mb_b & (tmask_mb.sum(dim=-1) > 1)
                    slot_act_mb_b = valid_mb_b & is_play_mb & (smask_mb.sum(dim=-1) > 1)
                    tile_act_mb_b = valid_mb_b & is_play_mb
                    play_legal_mb_b = valid_mb_b & tmask_mb[..., ACTION_PLAY_CARD]
                    slot_multi_mb_b = play_legal_mb_b & (smask_mb.sum(dim=-1) > 1)
                    pw_mb_b = valid_mb_b & (gpu_seq["outcome_mask"][idx_mb_t] > 0.5)
                    mb_denoms = {
                        "valid": float(valid_mb_b.sum().item()),
                        "policy": float(policy_mb_b.sum().item()),
                        "slot_act": float(slot_act_mb_b.sum().item()),
                        "tile_act": float(tile_act_mb_b.sum().item()),
                        "play_legal": float(play_legal_mb_b.sum().item()),
                        "slot_multi": float(slot_multi_mb_b.sum().item()),
                        "pw": float(pw_mb_b.sum().item()),
                    }

                    seq_len_actual = int(gpu_seq["actions"].shape[1])
                    cap_frames = int(self.config.max_frames_per_microbatch)
                    if cap_frames > 0 and len(idx) * seq_len_actual > cap_frames:
                        max_seqs_micro = max(1, cap_frames // max(1, seq_len_actual))
                        n_micro = math.ceil(len(idx) / max_seqs_micro)
                        micro_splits = [sp for sp in np.array_split(idx, n_micro) if len(sp) > 0]
                    else:
                        micro_splits = [idx]

                    self.optimizer.zero_grad(set_to_none=True)
                    mb_stats = {
                        "kl_type": 0.0,
                        "pg_loss": 0.0,
                        "pg_type": 0.0,
                        "pg_slot": 0.0,
                        "pg_tile": 0.0,
                        "vf_loss": 0.0,
                        "v_obs_loss": 0.0,
                        "bc_kl": 0.0,
                        "frozen_bc_kl": 0.0,
                        "mir_kl": 0.0,
                        "ent_loss": 0.0,
                        "clip_frac": 0.0,
                        "p_play": 0.0,
                        "h_type": 0.0,
                        "h_slot": 0.0,
                        "h_slot_multi": 0.0,
                        "h_tile": 0.0,
                    }
                    mb_pw_loss_sum = 0.0
                    mb_pw_brier_sum = 0.0
                    mb_pw_w = 0.0
                    mb_slot_sum = 0.0
                    mb_slot_w = 0.0
                    mb_tile_sum = 0.0
                    mb_clip_tile_sum = 0.0
                    mb_tile_w = 0.0

                    for micro_idx in micro_splits:
                        micro_w = float(len(micro_idx)) / float(len(idx))
                        ms = self._ppo_microbatch_backward(
                            gpu_seq,
                            micro_idx,
                            loss_weight=micro_w,
                            bc_kl_coef=bc_kl_coef,
                            ent_coef=ent_coef,
                            apply_mir_kl=apply_mir_kl,
                            freeze_type=freeze_type,
                            freeze_slot=freeze_slot,
                            freeze_tile=freeze_tile,
                            frozen_bc_kl_coef=frozen_bc_kl_coef_now,
                            mb_denoms=mb_denoms,
                            critic_only=critic_warmup,
                        )
                        mb_stats["kl_type"] += float(ms["kl_type"])
                        mb_stats["pg_loss"] += float(ms["pg_loss"])
                        mb_stats["pg_type"] += float(ms["pg_type"])
                        mb_stats["pg_slot"] += float(ms["pg_slot"])
                        mb_stats["pg_tile"] += float(ms["pg_tile"])
                        mb_stats["clip_frac"] += float(ms["clip_frac"])
                        w_val_m = float(ms["w_valid"])
                        mb_stats["vf_loss"] += w_val_m * float(ms["vf_loss"])
                        mb_stats["v_obs_loss"] += w_val_m * float(ms["v_obs_loss"])
                        for k in (
                            "bc_kl",
                            "frozen_bc_kl",
                            "mir_kl",
                            "ent_loss",
                            "p_play",
                            "h_type",
                            "h_slot",
                            "h_slot_multi",
                            "h_tile",
                        ):
                            mb_stats[k] += micro_w * float(ms[k])
                        if mb_denoms["pw"] >= 1.0 and ms["pw_active"]:
                            w_pw_m = float(ms["w_pw"])
                            mb_pw_loss_sum += w_pw_m * float(ms["p_win_loss"])
                            mb_pw_brier_sum += w_pw_m * float(ms["p_win_brier"])
                            mb_pw_w = 1.0
                        if mb_denoms["slot_act"] >= 1.0:
                            mb_slot_sum += float(ms["kl_slot"])
                            mb_slot_w = 1.0
                        if mb_denoms["tile_act"] >= 1.0:
                            mb_tile_sum += float(ms["kl_tile"])
                            mb_clip_tile_sum += float(ms["clip_tile"])
                            mb_tile_w = 1.0

                    aux_fn = None
                    if (
                        run_bc_aux_upd
                        and mb_idx == 0
                        and (bool(self.config.bc_aux_all_epochs) or epoch_idx == 0)
                    ):

                        def _aux_loss_fn(
                            _losses: list[float] = bc_aux_losses,
                            _coef: float = bc_aux_coef_now,
                        ) -> torch.Tensor:
                            raw_aux = self._compute_bc_aux_loss()
                            _losses.append(float(raw_aux.detach().item()))
                            return _coef * raw_aux

                        aux_fn = _aux_loss_fn

                    if critic_warmup:
                        for pname, param in self.model.named_parameters():
                            if not pname.startswith("critic_head."):
                                param.grad = None

                    _distributed_amp_finish_step(
                        self.model,
                        self.optimizer,
                        self.grad_scaler,
                        device=self.device,
                        max_grad_norm=self.config.max_grad_norm,
                        use_amp=self.use_amp,
                        world_size=self.world_size,
                        aux_loss_fn=aux_fn,
                    )

                    kl_val = mb_stats["kl_type"]
                    epoch_kl_type.append(kl_val)
                    pg_losses.append(mb_stats["pg_loss"])
                    pg_type_losses.append(mb_stats["pg_type"])
                    pg_slot_losses.append(mb_stats["pg_slot"])
                    pg_tile_losses.append(mb_stats["pg_tile"])
                    w_t_eff = 0.0 if freeze_type else float(self.config.pg_type_weight)
                    w_s_eff = 0.0 if freeze_slot else float(self.config.pg_slot_weight)
                    w_tl_eff = 0.0 if freeze_tile else float(self.config.pg_tile_weight)
                    d_pol = mb_denoms["policy"]
                    d_sl = mb_denoms["slot_act"]
                    d_tl = mb_denoms["tile_act"]
                    pg_type_num_sum += mb_stats["pg_type"] * d_pol
                    pg_type_den_sum += d_pol
                    pg_slot_num_sum += mb_stats["pg_slot"] * d_sl
                    pg_slot_den_sum += d_sl
                    pg_tile_num_sum += mb_stats["pg_tile"] * d_tl
                    pg_tile_den_sum += d_tl
                    pg_w_type_num_sum += w_t_eff * mb_stats["pg_type"] * d_pol
                    pg_w_slot_num_sum += w_s_eff * mb_stats["pg_slot"] * d_sl
                    pg_w_tile_num_sum += w_tl_eff * mb_stats["pg_tile"] * d_tl
                    vf_losses.append(mb_stats["vf_loss"])
                    vo_losses.append(mb_stats["v_obs_loss"])
                    if mb_pw_w > 0.0:
                        p_win_losses.append(mb_pw_loss_sum / mb_pw_w)
                        p_win_briers.append(mb_pw_brier_sum / mb_pw_w)
                    bc_kls.append(mb_stats["bc_kl"])
                    fbc_kls.append(mb_stats["frozen_bc_kl"])
                    if apply_mir_kl or float(self.config.mirror_kl_coef) <= 0.0:
                        mir_kls.append(mb_stats["mir_kl"])
                    entropies.append(mb_stats["ent_loss"])
                    kls.append(kl_val)
                    if mb_slot_w > 0.0:
                        kl_slot_val = mb_slot_sum / mb_slot_w
                        kl_slots.append(kl_slot_val)
                        epoch_kl_slot.append(kl_slot_val)
                    if mb_tile_w > 0.0:
                        kl_tile_val = mb_tile_sum / mb_tile_w
                        kl_tiles.append(kl_tile_val)
                        epoch_kl_tile.append(kl_tile_val)
                        clip_tiles.append(mb_clip_tile_sum / mb_tile_w)
                    clip_fracs.append(mb_stats["clip_frac"])
                    p_plays.append(mb_stats["p_play"])
                    h_types.append(mb_stats["h_type"])
                    h_slots.append(mb_stats["h_slot"])
                    h_slots_multi.append(mb_stats["h_slot_multi"])
                    h_tiles.append(mb_stats["h_tile"])

                if (not critic_warmup) and self.config.target_kl > 0.0:
                    acc_dtype = torch.float32 if self.device.type == "mps" else torch.float64
                    kl_stats = torch.tensor(
                        [
                            float(sum(epoch_kl_type)),
                            float(len(epoch_kl_type)),
                            float(sum(epoch_kl_slot)),
                            float(len(epoch_kl_slot)),
                            float(sum(epoch_kl_tile)),
                            float(len(epoch_kl_tile)),
                        ],
                        dtype=acc_dtype,
                        device=self.device,
                    )
                    if self.is_distributed:
                        torch_dist.all_reduce(kl_stats, op=torch_dist.ReduceOp.SUM)
                    if (
                        not freeze_type
                        and float(kl_stats[1].item()) > 0.0
                        and float((kl_stats[0] / kl_stats[1]).item()) > self.config.target_kl
                    ):
                        freeze_type = True
                    if (
                        not freeze_slot
                        and float(kl_stats[3].item()) > 0.0
                        and float((kl_stats[2] / kl_stats[3]).item()) > self.config.target_kl
                    ):
                        freeze_slot = True
                    if (
                        not freeze_tile
                        and float(kl_stats[5].item()) > 0.0
                        and float((kl_stats[4] / kl_stats[5]).item()) > self.config.target_kl
                    ):
                        freeze_tile = True
                    if freeze_type and freeze_slot and freeze_tile:
                        break

            del gpu_seq
            if self.is_distributed:
                _broadcast_model(self.model, src=0)
                gathered_outcomes: list[list[tuple[str, float, int]]] = [
                    [] for _ in range(self.world_size)
                ]
                torch_dist.all_gather_object(gathered_outcomes, rollout_outcomes)
                all_outcomes = [item for sub in gathered_outcomes for item in sub]
            else:
                all_outcomes = list(rollout_outcomes)
            self._update_ema()

            for opp_k, outcome, s_id in all_outcomes:
                recent_wins.append(outcome)
                recent_wins_by_opp.setdefault(opp_k, deque(maxlen=100)).append(outcome)
                if opp_k == "self_snapshot" and s_id in self._snapshot_pool:
                    self._snapshot_pool[s_id]["games"] += 1.0
                    self._snapshot_pool[s_id]["wins"] += 1.0 - outcome
            self._gc_opp_models()

            if self.is_distributed:
                acc_dtype = torch.float32 if self.device.type == "mps" else torch.float64
                cnt_t = torch.tensor(
                    [
                        float(ep_wins),
                        float(ep_losses),
                        float(ep_draws),
                        float(ep_truncs),
                        float(ep_total),
                        float(ep_faults),
                        float(decisions_collected),
                        float(chain_plays),
                        float(chain_opps),
                        float(ep_reward_sum),
                    ],
                    dtype=acc_dtype,
                    device=self.device,
                )
                torch_dist.all_reduce(cnt_t, op=torch_dist.ReduceOp.SUM)
                (
                    ep_wins,
                    ep_losses,
                    ep_draws,
                    ep_truncs,
                    ep_total,
                    ep_faults,
                    decisions_collected,
                    chain_plays,
                    chain_opps,
                ) = [int(round(float(x))) for x in cnt_t[:9].tolist()]
                ep_reward_sum = float(cnt_t[9].item())

                diag_t = torch.tensor(
                    [
                        float(np.mean(pg_losses)),
                        float(np.mean(vf_losses)),
                        float(np.mean(vo_losses)),
                        float(np.mean(bc_kls)),
                        float(np.mean(fbc_kls)),
                        float(np.mean(mir_kls)) if mir_kls else 0.0,
                        float(gae_stats["explained_variance"]),
                        float(np.mean(entropies)),
                        float(np.mean(h_types)),
                        float(np.mean(h_slots)),
                        float(np.mean(h_slots_multi)),
                        float(np.mean(h_tiles)),
                        float(np.mean(kls)),
                        float(sum(kl_slots)),
                        float(len(kl_slots)),
                        float(sum(kl_tiles)),
                        float(len(kl_tiles)),
                        float(np.mean(clip_fracs)),
                        float(sum(clip_tiles)),
                        float(len(clip_tiles)),
                        float(np.mean(p_plays)),
                        float(np.mean(bc_aux_losses)) if bc_aux_losses else 0.0,
                        float(sum(p_win_losses)),
                        float(len(p_win_losses)),
                        float(sum(p_win_briers)),
                        float(pg_type_num_sum),
                        float(pg_type_den_sum),
                        float(pg_slot_num_sum),
                        float(pg_slot_den_sum),
                        float(pg_tile_num_sum),
                        float(pg_tile_den_sum),
                        float(pg_w_type_num_sum),
                        float(pg_w_slot_num_sum),
                        float(pg_w_tile_num_sum),
                    ],
                    dtype=acc_dtype,
                    device=self.device,
                )
                torch_dist.all_reduce(diag_t, op=torch_dist.ReduceOp.SUM)
                inv_w = 1.0 / float(self.world_size)
                vf_mean = float(diag_t[1].item()) * inv_w
                vo_mean = float(diag_t[2].item()) * inv_w
                bc_kl_mean = float(diag_t[3].item()) * inv_w
                fbc_kl_mean = float(diag_t[4].item()) * inv_w
                mir_kl_mean = float(diag_t[5].item()) * inv_w
                ev_mean = float(diag_t[6].item()) * inv_w
                ent_mean = float(diag_t[7].item()) * inv_w
                h_type_mean = float(diag_t[8].item()) * inv_w
                h_slot_mean = float(diag_t[9].item()) * inv_w
                h_slot_multi_mean = float(diag_t[10].item()) * inv_w
                h_tile_mean = float(diag_t[11].item()) * inv_w
                kl_mean = float(diag_t[12].item()) * inv_w
                kl_slot_mean = (
                    float((diag_t[13] / diag_t[14]).item())
                    if float(diag_t[14].item()) > 0.0
                    else 0.0
                )
                kl_tile_mean = (
                    float((diag_t[15] / diag_t[16]).item())
                    if float(diag_t[16].item()) > 0.0
                    else 0.0
                )
                clip_mean = float(diag_t[17].item()) * inv_w
                clip_tile_mean = (
                    float((diag_t[18] / diag_t[19]).item())
                    if float(diag_t[19].item()) > 0.0
                    else 0.0
                )
                p_play_mean = float(diag_t[20].item()) * inv_w
                bc_aux_mean = float(diag_t[21].item()) * inv_w
                pw_cnt = float(diag_t[23].item())
                p_win_loss_mean = float(diag_t[22].item()) / pw_cnt if pw_cnt > 0.0 else 0.0
                p_win_brier_mean = float(diag_t[24].item()) / pw_cnt if pw_cnt > 0.0 else 0.0
                d_pol_tot = float(diag_t[26].item())
                d_sl_tot = float(diag_t[28].item())
                d_tl_tot = float(diag_t[30].item())
                pg_type_mean = float(diag_t[25].item()) / d_pol_tot if d_pol_tot > 0.0 else 0.0
                pg_slot_mean = float(diag_t[27].item()) / d_sl_tot if d_sl_tot > 0.0 else 0.0
                pg_tile_mean = float(diag_t[29].item()) / d_tl_tot if d_tl_tot > 0.0 else 0.0
                pg_mean = (
                    (float(diag_t[31].item()) / d_pol_tot if d_pol_tot > 0.0 else 0.0)
                    + (float(diag_t[32].item()) / d_sl_tot if d_sl_tot > 0.0 else 0.0)
                    + (float(diag_t[33].item()) / d_tl_tot if d_tl_tot > 0.0 else 0.0)
                )
            else:
                pg_type_mean = pg_type_num_sum / pg_type_den_sum if pg_type_den_sum > 0.0 else 0.0
                pg_slot_mean = pg_slot_num_sum / pg_slot_den_sum if pg_slot_den_sum > 0.0 else 0.0
                pg_tile_mean = pg_tile_num_sum / pg_tile_den_sum if pg_tile_den_sum > 0.0 else 0.0
                pg_mean = (
                    (pg_w_type_num_sum / pg_type_den_sum if pg_type_den_sum > 0.0 else 0.0)
                    + (pg_w_slot_num_sum / pg_slot_den_sum if pg_slot_den_sum > 0.0 else 0.0)
                    + (pg_w_tile_num_sum / pg_tile_den_sum if pg_tile_den_sum > 0.0 else 0.0)
                )
                vf_mean = float(np.mean(vf_losses))
                vo_mean = float(np.mean(vo_losses))
                bc_kl_mean = float(np.mean(bc_kls))
                fbc_kl_mean = float(np.mean(fbc_kls))
                mir_kl_mean = float(np.mean(mir_kls)) if mir_kls else 0.0
                ev_mean = float(gae_stats["explained_variance"])
                ent_mean = float(np.mean(entropies))
                h_type_mean = float(np.mean(h_types))
                h_slot_mean = float(np.mean(h_slots))
                h_slot_multi_mean = float(np.mean(h_slots_multi))
                h_tile_mean = float(np.mean(h_tiles))
                kl_mean = float(np.mean(kls))
                kl_slot_mean = float(np.mean(kl_slots)) if kl_slots else 0.0
                kl_tile_mean = float(np.mean(kl_tiles)) if kl_tiles else 0.0
                clip_mean = float(np.mean(clip_fracs))
                clip_tile_mean = float(np.mean(clip_tiles)) if clip_tiles else 0.0
                p_play_mean = float(np.mean(p_plays))
                bc_aux_mean = float(np.mean(bc_aux_losses)) if bc_aux_losses else 0.0
                p_win_loss_mean = float(np.mean(p_win_losses)) if p_win_losses else 0.0
                p_win_brier_mean = float(np.mean(p_win_briers)) if p_win_briers else 0.0

            kl_target_adapt = float(self.config.adaptive_bc_kl_target)
            if (
                (not critic_warmup)
                and kl_target_adapt > 0.0
                and self.anchor_model is not None
                and bc_kl_coef > 0.0
            ):
                min_m = max(1e-3, float(self.config.adaptive_bc_kl_min_mult))
                max_m = max(min_m, float(self.config.adaptive_bc_kl_max_mult))
                step_m = max(1.0, float(self.config.adaptive_bc_kl_step))
                band = float(self.config.adaptive_bc_kl_band)
                hi_thr = (kl_target_adapt + band) if band > 0.0 else (1.5 * kl_target_adapt)
                lo_thr = (
                    max(0.0, kl_target_adapt - band)
                    if band > 0.0
                    else (kl_target_adapt / 1.5)
                )
                if bc_kl_mean > hi_thr:
                    self._adaptive_bc_kl_mult = min(max_m, self._adaptive_bc_kl_mult * step_m)
                elif bc_kl_mean < lo_thr:
                    self._adaptive_bc_kl_mult = max(min_m, self._adaptive_bc_kl_mult / step_m)

            self.env_steps += decisions_collected
            elapsed = time.time() - t_start
            upd_dt = max(1e-6, time.time() - upd_t0)
            steps_per_sec = float(decisions_collected) / upd_dt
            win_rate = float(ep_wins) / float(max(1, ep_total)) if not self.self_play else 0.5
            decided_total = ep_wins + ep_losses + ep_draws
            decided_wr = (
                float(ep_wins) / float(max(1, decided_total)) if not self.self_play else 0.5
            )
            wr100 = (
                float(sum(recent_wins)) / float(len(recent_wins))
                if (recent_wins and not self.self_play)
                else win_rate
            )
            wr100_random = (
                float(sum(recent_wins_by_opp["random"]))
                / float(len(recent_wins_by_opp["random"]))
                if recent_wins_by_opp.get("random")
                else 0.0
            )
            wr100_scripted = (
                float(sum(recent_wins_by_opp["scripted"]))
                / float(len(recent_wins_by_opp["scripted"]))
                if recent_wins_by_opp.get("scripted")
                else 0.0
            )
            wr100_search_d0 = (
                float(sum(recent_wins_by_opp["search_d0"]))
                / float(len(recent_wins_by_opp["search_d0"]))
                if recent_wins_by_opp.get("search_d0")
                else 0.0
            )
            wr100_search_d1 = (
                float(sum(recent_wins_by_opp["search_d1"]))
                / float(len(recent_wins_by_opp["search_d1"]))
                if recent_wins_by_opp.get("search_d1")
                else 0.0
            )
            wr100_everlight = (
                float(sum(recent_wins_by_opp["everlight"]))
                / float(len(recent_wins_by_opp["everlight"]))
                if recent_wins_by_opp.get("everlight")
                else 0.0
            )
            wr100_self_snap = (
                float(sum(recent_wins_by_opp["self_snapshot"]))
                / float(len(recent_wins_by_opp["self_snapshot"]))
                if recent_wins_by_opp.get("self_snapshot")
                else 0.0
            )
            all_opps = self._all_configured_opponents()
            wr100_min_st = (
                min(wr100_scripted, wr100_search_d0)
                if ("scripted" in all_opps and "search_d0" in all_opps)
                else wr100_scripted
            )

            det_eval_int = int(self.config.det_eval_interval)
            if det_eval_int > 0 and (
                (self.update_step % det_eval_int) == 0 or self.update_step == target_updates
            ):
                self._run_det_eval()

            self._maybe_refresh_anchor(wr100_scripted)
            self._maybe_refresh_el_relabel_bc_aux(target_updates)
            row = {
                "update": float(self.update_step),
                "env_steps": float(self.env_steps),
                "elapsed_s": round(elapsed, 2),
                "steps_per_sec": round(steps_per_sec, 1),
                "episodes": float(ep_total),
                "wins": float(ep_wins),
                "losses": float(ep_losses),
                "draws": float(ep_draws),
                "truncated": float(ep_truncs),
                "win_rate": round(win_rate, 4),
                "decided_win_rate": round(decided_wr, 4),
                "win_rate_100": round(wr100, 4),
                "wr100_random": round(wr100_random, 4),
                "wr100_scripted": round(wr100_scripted, 4),
                "wr100_search_d0": round(wr100_search_d0, 4),
                "wr100_search_d1": round(wr100_search_d1, 4),
                "wr100_everlight": round(wr100_everlight, 4),
                "wr100_self_snapshot": round(wr100_self_snap, 4),
                "wr100_min_st": round(wr100_min_st, 4),
                "det_wr_scripted": round(self._last_det_wr_scripted, 4),
                "det_wr_search_d0": round(self._last_det_wr_search_d0, 4),
                "det_wr_search_d1": round(self._last_det_wr_search_d1, 4),
                "det_wr_everlight": round(self._last_det_wr_everlight, 4),
                "det_wr_everlight_meta": round(self._last_det_wr_everlight_meta, 4),
                "det_wr_everlight_mirror": round(self._last_det_wr_everlight_mirror, 4),
                "det_wr_everlight_raw": round(self._last_det_wr_everlight_raw, 4),
                "det_wr_everlight_t05": round(self._last_det_wr_everlight_t05, 4),
                "det_wait10_rate": round(self._last_det_wait10_rate, 4),
                "det_wait10_clean_rate": round(self._last_det_wait10_clean_rate, 4),
                "det_wait10_clean_count": float(self._last_det_wait10_clean_count),
                "det_wait10_clean_total": float(max(0, self._last_det_wait10_clean_total)),
                "det_wait10_uncond_rate": round(self._last_det_wait10_uncond_rate, 5),
                "det_min_wr": round(self._last_det_min_wr, 4),
                "det_micro_pass_rate": round(self._last_det_micro_pass_rate, 4),
                "det_active_cards": float(self._last_det_active_cards),
                "det_composite_score": round(self._last_det_composite_score, 4),
                "faults": float(ep_faults),
                "mean_step_reward": round(ep_reward_sum / float(max(1, decisions_collected)), 5),
                "policy_loss": round(pg_mean, 5),
                "pg_type": round(pg_type_mean, 5),
                "pg_slot": round(pg_slot_mean, 5),
                "pg_tile": round(pg_tile_mean, 5),
                "value_loss": round(vf_mean, 5),
                "v_obs_loss": round(vo_mean, 5),
                "p_win_loss": round(p_win_loss_mean, 5),
                "p_win_brier": round(p_win_brier_mean, 5),
                "bc_kl": round(bc_kl_mean, 5),
                "bc_kl_coef": round(bc_kl_coef, 5),
                "adaptive_bc_kl_mult": round(self._adaptive_bc_kl_mult, 4),
                "frozen_bc_kl": round(fbc_kl_mean, 5),
                "frozen_bc_kl_coef": round(frozen_bc_kl_coef_now, 5),
                "mir_kl": round(mir_kl_mean, 5),
                "bc_aux_loss": round(bc_aux_mean, 5),
                "bc_aux_coef": round(bc_aux_coef_now, 5),
                "sil_el_chunks": float(len(self._sil_everlight_chunks)),
                "sil_mir_chunks": float(len(self._sil_mirror_chunks)),
                "explained_variance": round(ev_mean, 4),
                "entropy": round(ent_mean, 4),
                "h_type": round(h_type_mean, 4),
                "h_slot": round(h_slot_mean, 4),
                "h_slot_multi": round(h_slot_multi_mean, 4),
                "h_tile": round(h_tile_mean, 4),
                "approx_kl": round(kl_mean, 5),
                "kl_slot": round(kl_slot_mean, 5),
                "kl_tile": round(kl_tile_mean, 5),
                "clip_frac": round(clip_mean, 4),
                "clip_tile": round(clip_tile_mean, 4),
                "p_play": round(p_play_mean, 4),
                "chain_plays": float(chain_plays),
                "chain_opps": float(chain_opps),
                "lr": lr_now,
            }
            history.append(row)
            if self.is_main_process:
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")

                if (
                    self.update_step % self.config.save_every_updates == 0
                    or self.update_step == target_updates
                ):
                    ckpt_path = self.save_checkpoint(self.out_dir / "latest.pt", metrics=row)
                    sil_path = self._save_sil_chunks()
                    if self.syncer is not None and (
                        self.syncer.should_sync(self.config.sync_interval_minutes)
                        or self.update_step == target_updates
                    ):
                        self.syncer.save_checkpoint(
                            step=self.env_steps,
                            source_path=ckpt_path,
                            metrics={
                                "win_rate": wr100,
                                "wr100_random": wr100_random,
                                "wr100_scripted": wr100_scripted,
                                "wr100_search_d0": wr100_search_d0,
                                "wr100_search_d1": wr100_search_d1,
                                "wr100_everlight": wr100_everlight,
                                "wr100_self_snapshot": wr100_self_snap,
                                "wr100_min_st": wr100_min_st,
                                "det_min_wr": self._last_det_min_wr,
                                "det_composite_score": self._last_det_composite_score,
                                "elo": 800.0 + 400.0 * wr100,
                            },
                        )
                        self.syncer.sync_auxiliary_file(metrics_path, "metrics.jsonl")
                        if sil_path is not None:
                            self.syncer.sync_auxiliary_file(sil_path, "sil_chunks.pt")
                if self.update_step in {int(u) for u in self.config.milestone_updates}:
                    eval_m = self.ema_model if self.ema_model is not None else self.model
                    ms_name = f"ckpt_u{self.update_step}.pt"
                    ms_path = self.save_checkpoint(
                        self.out_dir / ms_name, metrics=row, model_override=eval_m
                    )
                    if self.syncer is not None:
                        self.syncer.sync_auxiliary_file(ms_path, ms_name)
                opp_str = (
                    f" wrR/S/T/E/P=({wr100_random:.2f}/{wr100_scripted:.2f}/"
                    f"{wr100_search_d0:.2f}/{wr100_everlight:.2f}/{wr100_self_snap:.2f})"
                    if self.config.opponent == "mixed"
                    else ""
                )
                print(
                    f"[PPO] upd={self.update_step:4d}/{target_updates} steps={self.env_steps:8d} "
                    f"({steps_per_sec:5.0f}/s) ep={ep_total:3d} wr={win_rate:.2f} wr100={wr100:.2f}"
                    f"{opp_str} "
                    f"pg={row['policy_loss']:+.4f} vf={row['value_loss']:.4f} "
                    f"pw={row['p_win_brier']:.3f} "
                    f"ev={row['explained_variance']:+.2f} "
                    f"kl=({row['approx_kl']:.4f},{row['kl_slot']:.4f},{row['kl_tile']:.4f}) "
                    f"clip={row['clip_frac']:.2f} "
                    f"pP={row['p_play']:.2f} "
                    f"H=({row['h_type']:.2f},{row['h_slot_multi']:.2f},{row['h_tile']:.2f}) "
                    f"bcKL={row['bc_kl']:.3f} ch={chain_plays}/{chain_opps} t={elapsed:.1f}s",
                    flush=True,
                )

        return history

    def _run_det_eval(self) -> None:
        """Run deterministic mini-gauntlet + micro-tests + @10 freeze gate & sync best ckpts."""
        el_eval_eps = int(self.config.det_eval_everlight_episodes)
        el_eval_opp = (
            (self._prestarted_everlight or self._opp_callables.get("everlight"))
            if el_eval_eps > 0
            else None
        )
        det_payload: list[Any] = [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            False,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
            0.0,
            False,
            0.0,
            0.0,
        ]
        if self.is_main_process:
            from eval.gauntlet import run_fast_det_eval

            eval_model = self.ema_model if self.ema_model is not None else self.model
            raw_el_m = (
                self.model
                if (bool(self.config.det_eval_log_raw_everlight) and self.ema_model is not None)
                else None
            )
            det_res = run_fast_det_eval(
                eval_model,
                self.encoder,
                self.card_stats,
                self.device,
                episodes_per_opponent=int(self.config.det_eval_episodes),
                decision_ticks=int(self.config.decision_ticks),
                fast_chain_ticks=int(self.config.fast_chain_ticks),
                max_fast_chain=int(self.config.max_fast_chain),
                hand_pending_wakeup=bool(self.config.hand_pending_wakeup),
                level=int(self.config.level),
                tower_level=int(self.config.tower_level),
                seed=int(self.config.det_eval_seed),
                use_amp=self.use_amp,
                threads=max(1, min(4, int(self.config.threads))),
                mirror_average=bool(self.config.det_eval_mirror_average),
                d1_episodes=int(self.config.det_eval_d1_episodes),
                d1_max_candidates=int(self.config.search_d1_max_candidates),
                d1_horizon_ticks=int(self.config.search_d1_horizon_ticks),
                everlight_episodes=el_eval_eps,
                everlight_mirror_frac=float(self.config.det_eval_everlight_mirror_frac),
                everlight_opponent=el_eval_opp,
                everlight_catalog=self._fl_catalog,
                eval_micro_tests=bool(self.config.det_eval_micro_tests),
                micro_penalty_threshold=float(self.config.det_eval_micro_penalty_threshold),
                micro_penalty=float(self.config.det_eval_micro_penalty),
                wait10_penalty_threshold=float(self.config.det_eval_wait10_penalty_threshold),
                wait10_penalty=float(self.config.det_eval_wait10_penalty),
                wait10_min_clean_samples=int(self.config.det_eval_wait10_min_clean_samples),
                wait10_unconditional_threshold=float(
                    self.config.det_eval_wait10_uncond_threshold
                ),
                raw_everlight_model=raw_el_m,
                everlight_temp_eval=float(self.config.det_eval_everlight_temp),
            )
            cur_key = (
                float(det_res["det_composite_score"]),
                float(det_res["det_min_wr"]),
            )
            micro_ok = (not bool(self.config.det_eval_micro_tests)) or (
                float(det_res["det_micro_pass_rate"])
                >= float(self.config.best_det_min_micro_rate)
            )
            wait10_triggered = bool(det_res.get("det_wait10_triggered", 0.0) > 0.5)
            wait10_ok = (
                (not bool(self.config.det_eval_wait10_hard_gate))
                or (float(self.config.det_eval_wait10_penalty) <= 0.0)
                or (not wait10_triggered)
            )
            eligible_best = (
                (self.update_step >= int(self.config.best_det_min_update))
                and micro_ok
                and wait10_ok
            )
            det_ckpt_metrics = {
                "update": float(self.update_step),
                "env_steps": float(self.env_steps),
                **det_res,
            }
            improved = eligible_best and (cur_key > self._best_det_key)
            if improved:
                self._best_det_key = cur_key
                best_det_path = self.save_checkpoint(
                    self.out_dir / "best_det.pt",
                    metrics=det_ckpt_metrics,
                    model_override=eval_model,
                )
                if self.syncer is not None:
                    self.syncer.sync_auxiliary_file(best_det_path, "best_det.pt")
            el_min_upd = (
                int(self.config.best_el_min_update)
                if int(self.config.best_el_min_update) >= 0
                else int(self.config.best_det_min_update)
            )
            if (
                el_eval_eps > 0
                and el_eval_opp is not None
                and self.update_step >= el_min_upd
                and wait10_ok
            ):
                el_key = (
                    float(det_res.get("det_wr_everlight", 0.0)),
                    float(det_res["det_composite_score"]),
                )
                if el_key > self._best_el_key:
                    self._best_el_key = el_key
                    best_el_path = self.save_checkpoint(
                        self.out_dir / "best_el.pt",
                        metrics=det_ckpt_metrics,
                        model_override=eval_model,
                    )
                    if self.syncer is not None:
                        self.syncer.sync_auxiliary_file(best_el_path, "best_el.pt")
            top_k = max(0, int(self.config.det_eval_keep_top_k))
            if eligible_best and top_k > 0:
                qualifies = len(self._top_det_ckpts) < top_k or (
                    cur_key > (self._top_det_ckpts[-1][0], self._top_det_ckpts[-1][1])
                )
                if qualifies:
                    top_name = f"top_det_u{self.update_step}.pt"
                    top_path = self.save_checkpoint(
                        self.out_dir / top_name,
                        metrics=det_ckpt_metrics,
                        model_override=eval_model,
                    )
                    if self.syncer is not None:
                        self.syncer.sync_auxiliary_file(top_path, top_name)
                    filtered = [
                        item
                        for item in self._top_det_ckpts
                        if item[2] != int(self.update_step) and item[3] != top_name
                    ]
                    filtered.append((cur_key[0], cur_key[1], int(self.update_step), top_name))
                    filtered.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                    self._top_det_ckpts = filtered[:top_k]
                    for _, _, _, ev_name in filtered[top_k:]:
                        ev_p = self.out_dir / ev_name
                        if ev_p.is_file():
                            ev_p.unlink()
                        if self.syncer is not None:
                            self.syncer.backend.delete_file(ev_name)
            det_payload = [
                float(det_res["det_wr_scripted"]),
                float(det_res["det_wr_search_d0"]),
                float(det_res["det_wr_search_d1"]),
                float(det_res["det_micro_pass_rate"]),
                float(det_res["det_active_cards"]),
                float(det_res["det_composite_score"]),
                float(det_res.get("det_wr_everlight", 0.0)),
                float(det_res.get("det_wr_everlight_raw", 0.0)),
                float(det_res.get("det_wait10_rate", 0.0)),
                bool(improved),
                float(det_res.get("det_wait10_clean_rate", 0.0)),
                float(det_res.get("det_wr_everlight_t05", 0.0)),
                int(det_res.get("det_wait10_count", 0.0)),
                int(det_res.get("det_wait10_total", 0.0)),
                int(det_res.get("det_wait10_clean_count", 0.0)),
                int(det_res.get("det_wait10_clean_total", 0.0)),
                float(det_res.get("det_wait10_uncond_rate", 0.0)),
                bool(wait10_triggered),
                float(det_res.get("det_wr_everlight_meta", 0.0)),
                float(det_res.get("det_wr_everlight_mirror", 0.0)),
            ]
        if self.is_distributed:
            torch_dist.broadcast_object_list(det_payload, src=0)
        self._last_det_wr_scripted = float(det_payload[0])
        self._last_det_wr_search_d0 = float(det_payload[1])
        self._last_det_wr_search_d1 = float(det_payload[2])
        self._last_det_micro_pass_rate = float(det_payload[3])
        self._last_det_active_cards = float(det_payload[4])
        self._last_det_composite_score = float(det_payload[5])
        self._last_det_wr_everlight = float(det_payload[6])
        self._last_det_wr_everlight_raw = float(det_payload[7])
        self._last_det_wait10_rate = float(det_payload[8])
        self._last_det_wait10_clean_rate = float(det_payload[10])
        self._last_det_wr_everlight_t05 = float(det_payload[11])
        self._last_det_wait10_count = int(det_payload[12])
        self._last_det_wait10_total = int(det_payload[13])
        self._last_det_wait10_clean_count = int(det_payload[14])
        self._last_det_wait10_clean_total = int(det_payload[15])
        self._last_det_wait10_uncond_rate = float(det_payload[16])
        self._last_det_wait10_triggered = bool(det_payload[17])
        self._last_det_wr_everlight_meta = float(det_payload[18])
        self._last_det_wr_everlight_mirror = float(det_payload[19])
        self._last_det_min_wr = min(self._last_det_wr_scripted, self._last_det_wr_search_d0)
        self._last_det_mean_wr = 0.5 * (
            self._last_det_wr_scripted + self._last_det_wr_search_d0
        )
        if self.is_main_process:
            d1_str = (
                f" detD1={self._last_det_wr_search_d1:.2f}"
                if int(self.config.det_eval_d1_episodes) > 0
                else ""
            )
            if el_eval_eps > 0 and el_eval_opp is not None:
                if float(self.config.det_eval_everlight_mirror_frac) > 0.0:
                    el_str = (
                        f" detEL={self._last_det_wr_everlight:.2f}"
                        f"(M={self._last_det_wr_everlight_meta:.2f},"
                        f"Mir={self._last_det_wr_everlight_mirror:.2f})"
                    )
                else:
                    el_str = f" detEL={self._last_det_wr_everlight:.2f}"
            else:
                el_str = ""
            el_raw_str = (
                f" detEL_raw={self._last_det_wr_everlight_raw:.2f}"
                if el_eval_eps > 0
                and el_eval_opp is not None
                and bool(self.config.det_eval_log_raw_everlight)
                and self.ema_model is not None
                else ""
            )
            el_t05_str = (
                f" detEL_T0.5={self._last_det_wr_everlight_t05:.2f}"
                if el_eval_eps > 0
                and el_eval_opp is not None
                and float(self.config.det_eval_everlight_temp) > 0.0
                else ""
            )
            mic_str = (
                f" micro={self._last_det_micro_pass_rate:.2f}"
                if bool(self.config.det_eval_micro_tests)
                else ""
            )
            best_el_str = (
                f" bestEL={max(0.0, self._best_el_key[0]):.2f}"
                if el_eval_eps > 0 and el_eval_opp is not None
                else ""
            )
            print(
                f"[DET_EVAL] upd={self.update_step} "
                f"detS={self._last_det_wr_scripted:.2f} "
                f"detT={self._last_det_wr_search_d0:.2f}"
                f"{d1_str}{el_str}{el_raw_str}{el_t05_str}{mic_str} "
                f"w10={self._last_det_wait10_rate:.3f}"
                f"({self._last_det_wait10_count}/{self._last_det_wait10_total},"
                f"cln={self._last_det_wait10_clean_rate:.3f}="
                f"{self._last_det_wait10_clean_count}/"
                f"{max(0, self._last_det_wait10_clean_total)},"
                f"unc={self._last_det_wait10_uncond_rate:.4f}) "
                f"cards={int(self._last_det_active_cards)}/8 "
                f"comp={self._last_det_composite_score:.3f} "
                f"bestComp={self._best_det_key[0]:.3f}{best_el_str}",
                flush=True,
            )

    def close(self) -> None:
        closed_ids: set[int] = set()
        for opp in self._opp_callables.values():
            if id(opp) in closed_ids:
                continue
            closed_ids.add(id(opp))
            close_fn = getattr(opp, "close", None)
            if callable(close_fn):
                close_fn()
        if (
            self._prestarted_everlight is not None
            and id(self._prestarted_everlight) not in closed_ids
        ):
            self._prestarted_everlight.close()
        self._prestarted_everlight = None
        self.env.close()

    def __enter__(self) -> RecurrentPPOLearner:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoyaleEngine Recurrent CTDE PPO trainer")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--updates", type=int, default=None, help="Override total_updates")
    parser.add_argument("--out-dir", default=None, help="Override output directory")
    parser.add_argument("--sync-local-dir", default=None, help="Override local sync directory")
    parser.add_argument("--init-checkpoint", default=None, help="Warm-start checkpoint path")
    parser.add_argument(
        "--frozen-bc-checkpoint", default=None, help="Frozen BC KL anchor checkpoint path"
    )
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    args = parser.parse_args(argv)

    cfg = PPOConfig.from_yaml(args.config)
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.sync_local_dir is not None:
        cfg.sync_local_dir = args.sync_local_dir
    if args.init_checkpoint is not None:
        cfg.init_checkpoint = args.init_checkpoint
    if args.frozen_bc_checkpoint is not None:
        cfg.frozen_bc_checkpoint = args.frozen_bc_checkpoint

    try:
        with RecurrentPPOLearner(cfg) as learner:
            if args.resume:
                resumed = learner.try_resume()
                if learner.is_main_process:
                    print(
                        f"[PPO] resume={resumed} update={learner.update_step} "
                        f"steps={learner.env_steps}"
                    )
            learner.train(updates=args.updates)
    finally:
        if torch_dist.is_available() and torch_dist.is_initialized():
            torch_dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
