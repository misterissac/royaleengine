"""Recurrent PPO trainer with CTDE dual critics, GAE, CUDA-graph/AMP hooks, and sync."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from crforge_env import ScriptedBot, random_opponent, wait_opponent
from torch import nn

from features.card_stats import CardStatsTable
from features.encoder import (
    ENCODER_VERSION,
    EncoderBatch,
    ObsEncoder,
)
from features.mirror import mirror_actions_np, mirror_encoder_batch_np
from infra.checkpoint_sync import CheckpointSyncer, build_backend
from models.action_heads import ActionDist
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.action_space import ACTION_PLAY_CARD, ACTION_WAIT, FIRST_ABILITY_ACTION
from sim.crforge_env import CrforgeVecEnv, EnvConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.delay_wrapper import DelayWrapperConfig

from .bc_warmstart import BCWarmstartConfig, train_bc_warmstart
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
    level: int = 11
    tower_level: int = 11
    max_ticks: int | None = None
    inactivity_limit_seconds: float = 15.0
    inactivity_mode: str = "penalty"
    force_opening_play: bool = False
    opening_trigger_elixir: float = 9.5
    opening_cycle_max_cost: int = 3
    extra_delay_enabled: bool = False
    extra_delay_min_ticks: int = 3
    extra_delay_max_ticks: int = 7
    jvm_heap: str = "2g"

    # Matchups & opponent
    opponent: str = "random"  # "random" | "wait" | "scripted" | "search_d0" | "mixed" | "self"
    opponent_mix: dict[str, float] = field(
        default_factory=lambda: {"random": 0.70, "scripted": 0.20, "wait": 0.10}
    )
    mirror_prob: float = 0.0
    mirror_augment: bool = True
    use_meta_pool: bool = True

    # Model & initialization
    model: DilatedResNetGRUConfig = field(default_factory=DilatedResNetGRUConfig)
    init_checkpoint: str = ""
    bc_warmstart: BCWarmstartConfig = field(default_factory=BCWarmstartConfig)
    bc_kl_coef_start: float = 0.05
    bc_kl_coef_end: float = 0.005
    bc_kl_anneal_updates: int = 250

    # Reward
    reward: RewardConfig = field(default_factory=RewardConfig)

    # PPO hyperparameters
    steps_per_rollout: int = 128
    seq_len: int = 32
    total_updates: int = 200
    gamma: float = 0.998
    gae_lambda: float = 0.97
    lr: float = 3e-4
    lr_end: float = 1e-4
    tile_prior_lr_scale: float = 0.20
    clip_coef: float = 0.2
    value_clip_coef: float = 0.0
    vf_coef: float = 0.5
    v_obs_coef: float = 0.50
    entropy_coef_start: float = 0.015
    entropy_coef_end: float = 0.005
    ent_slot_weight: float = 0.15
    ent_tile_weight: float = 0.015
    pg_type_weight: float = 1.0
    pg_slot_weight: float = 1.2
    pg_tile_weight: float = 0.15
    target_kl: float = 0.02
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    update_epochs: int = 3
    num_minibatches: int = 2
    use_amp: bool = False
    use_cuda_graphs: bool = False

    # Checkpoint sync
    sync_backend: str = "local"
    sync_interval_minutes: float = 20.0
    sync_local_dir: str = "runs/local_remote"
    sync_hf_repo_id: str = ""
    sync_r2_bucket: str = ""
    sync_prefix: str = "royaleengine/checkpoints"
    keep_top_k: int = 3
    milestone_interval: int = 1000
    save_every_updates: int = 20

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


def _masked_norm(adv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Center and std-normalize `adv` strictly over `mask > 0.5` without stream sync."""
    denom = mask.sum()
    denom_safe = denom.clamp(min=1.0)
    mean = (adv * mask).sum() / denom_safe
    diff = (adv - mean) * mask
    var = (diff.pow(2) * mask).sum() / denom_safe
    normed = diff / (var.sqrt() + 1e-8)
    return torch.where(denom >= 2.0, normed, adv * mask)


def _masked_clipped_pg(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    clip_coef: float,
    *,
    min_samples_scale: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked clipped PPO surrogate, approx KL, and clip fraction for one stage."""
    denom = mask.sum()
    active = (denom >= 1.0).to(new_lp.dtype)
    sample_scale = (denom / max(1.0, min_samples_scale)).clamp(max=1.0)
    denom_safe = denom.clamp(min=1.0)
    dlp = new_lp - old_lp
    ratio = torch.exp(dlp.clamp(-20.0, 20.0))
    adv_n = _masked_norm(adv, mask)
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
    ) -> int:
        """Append one decision transition for `seat_idx` and return its transition index."""
        obs_lists = self._obs[seat_idx]
        for k in _ENCODER_KEYS:
            val = getattr(enc_batch, k)
            obs_lists[k].append(val[batch_row])
        self._hx_init[seat_idx].append(hx_before)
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
        chunk_hx0: list[np.ndarray] = []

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
            hx_indices = [c * sl for c in range(n_chunks_s)]
            chunk_hx0.append(
                np.stack([self._hx_init[s][idx] for idx in hx_indices], axis=0).astype(np.float32)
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
        out["hx0"] = np.concatenate(chunk_hx0, axis=0)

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
        self.device = resolve_device(config.device)
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)

        self.out_dir = Path(config.out_dir).expanduser().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)

        env_cfg = EnvConfig(
            num_envs=config.num_envs,
            threads=config.threads,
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
            delay=DelayWrapperConfig(
                enabled=config.extra_delay_enabled,
                min_ticks=config.extra_delay_min_ticks,
                max_ticks=config.extra_delay_max_ticks,
                decision_ticks=config.decision_ticks,
            ),
            jvm_heap=config.jvm_heap,
            seed=config.seed,
        )
        self.env = CrforgeVecEnv(env_cfg)
        self.card_stats = CardStatsTable(self.env.tables_dir)
        self.encoder = ObsEncoder(self.env.schema, self.env.vocab_names, self.card_stats)
        self.model = DilatedResNetGRU(self.encoder.card_stats_matrix, config.model).to(self.device)
        self.optimizer = self._build_optimizer()
        self.use_amp = bool(config.use_amp and self.device.type == "cuda")
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.reward_shaper = RewardShaper(self.env.schema, self.env.num_envs, config.reward)

        self.self_play = config.opponent == "self"
        if self.self_play:
            self.env_indices = np.repeat(np.arange(config.num_envs), 2)
            self.seat_indices = np.tile(np.array([0, 1], dtype=np.int32), config.num_envs)
        else:
            self.env_indices = np.arange(config.num_envs, dtype=np.int32)
            self.seat_indices = (np.arange(config.num_envs, dtype=np.int32)) % 2

        self._opp_callables: dict[str, Any] = {}
        self._opp_mix_names, self._opp_mix_probs = self._parse_opponent_mix()
        self.opponent_policy = self._build_opponent(config.opponent)
        self._env_opp_kind: list[str] = [config.opponent] * config.num_envs
        self.opp_rngs = [
            np.random.default_rng(config.seed + 1000 + i) for i in range(config.num_envs)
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
        self._anchor_source: Path | None = None
        self._initialized = False
        self.syncer = self._build_syncer()

    def _build_optimizer(self) -> torch.optim.AdamW:
        spatial_head_keys = (
            "tile_prior_proj",
            "tile_prior_basis",
            "tile_conv",
            "spatial_proj",
            "slot_film",
        )
        prior_params: list[nn.Parameter] = []
        base_params: list[nn.Parameter] = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if any(k in name for k in spatial_head_keys):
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
        raise ValueError(f"Unsupported training opponent: {name!r}")

    def _build_opponent(self, name: str):
        if name == "self":
            return None
        if name == "mixed":
            for k in self._opp_mix_names:
                self._opp_callables[k] = self._build_single_opponent(k)
            return self._opp_callables[self._opp_mix_names[0]]
        opp = self._build_single_opponent(name)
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
        return CheckpointSyncer(
            backend,
            keep_top_k=self.config.keep_top_k,
            milestone_interval=self.config.milestone_interval,
            primary_metric="win_rate",
        )

    def prepare_initialization(self) -> None:
        """Apply `init_checkpoint` or BC warm-start and build frozen KL anchor if needed."""
        if self._initialized:
            return
        if self.update_step == 0:
            if self.config.init_checkpoint:
                ckpt_path = Path(self.config.init_checkpoint).expanduser().resolve()
                ckpt = torch.load(ckpt_path, map_location=self.device)
                self.model.load_state_dict(ckpt["model_state"])
                self._anchor_source = ckpt_path
                print(f"[PPO] loaded init_checkpoint={ckpt_path}")
            elif self.config.bc_warmstart.enabled:
                bc_cfg = BCWarmstartConfig(
                    **{
                        **asdict(self.config.bc_warmstart),
                        "num_envs": self.config.num_envs,
                        "threads": self.config.threads,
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
                bc_path = self.out_dir / "bc_init.pt"
                train_bc_warmstart(
                    bc_cfg,
                    model=self.model,
                    model_config=self.config.model,
                    env=self.env,
                    encoder=self.encoder,
                    reward_cfg=self.config.reward,
                    out_path=bc_path,
                    device=self.device,
                )
                self.optimizer = self._build_optimizer()
                self.update_step = 0
                self.env_steps = 0
                self._anchor_source = bc_path
        else:
            if self.config.init_checkpoint:
                p = Path(self.config.init_checkpoint).expanduser().resolve()
                if p.is_file():
                    self._anchor_source = p
            elif (self.out_dir / "bc_init.pt").is_file():
                self._anchor_source = self.out_dir / "bc_init.pt"

        need_anchor = self._anchor_source is not None and (
            self.config.bc_kl_coef_end > 0.0
            or (
                self.config.bc_kl_coef_start > 0.0
                and self.update_step < max(1, int(self.config.bc_kl_anneal_updates))
            )
        )
        if need_anchor and self._anchor_source is not None:
            anc = DilatedResNetGRU(self.encoder.card_stats_matrix, self.config.model).to(
                self.device
            )
            anc_ckpt = torch.load(self._anchor_source, map_location=self.device)
            anc.load_state_dict(anc_ckpt["model_state"])
            anc.eval()
            for p in anc.parameters():
                p.requires_grad_(False)
            self.anchor_model = anc
            print(f"[PPO] initialized frozen BC KL anchor from {self._anchor_source.name}")
        self._initialized = True

    def _reset_env(self) -> None:
        opp_pool = META_OPPONENT_DECKS if self.config.use_meta_pool else ()
        if self.self_play and not self.config.use_meta_pool:
            mirror_p = 1.0
        else:
            mirror_p = self.config.mirror_prob
        obs, _, _ = self.env.reset_from_pool(
            seed=self.config.seed,
            own_deck=HOG_26_EQ,
            opp_decks=opp_pool,
            mirror_prob=mirror_p,
            swap_seats_odd=True,
        )
        self.reward_shaper.reset(obs)
        self.hx = self.model.init_hidden(self.num_seats, self.device)
        if self.config.mirror_augment:
            self._seat_mirrored = self.rng.random(self.num_seats) < 0.5
        else:
            self._seat_mirrored = np.zeros(self.num_seats, dtype=bool)
        if self.config.opponent == "mixed":
            self._env_opp_kind = [
                str(self.rng.choice(self._opp_mix_names, p=self._opp_mix_probs))
                for _ in range(self.env.num_envs)
            ]
        else:
            self._env_opp_kind = [self.config.opponent] * self.env.num_envs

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
        enc = self.encoder.encode_batch(
            actor_obs,
            actor_masks,
            delay_pending=actor_delay,
            opp_obs=opp_obs,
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
    ) -> Path:
        """Save model, optimizer, metadata, and vocab info cleanly."""
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "model_config": self.config.model.to_dict(),
            "train_config": self.config.to_dict(),
            "vocab_names": list(self.env.vocab_names),
            "metadata": self.env.vb.metadata,
            "encoder_version": ENCODER_VERSION,
            "update": self.update_step,
            "env_steps": self.env_steps,
            "metrics": dict(metrics or {}),
        }
        torch.save(payload, target)
        return target

    def load_checkpoint(self, path: str | Path, *, load_optimizer: bool = True) -> dict[str, Any]:
        """Restore learner state from a saved `.pt` checkpoint."""
        ckpt = torch.load(Path(path).expanduser().resolve(), map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        if load_optimizer and "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.update_step = int(ckpt.get("update", 0))
        self.env_steps = int(ckpt.get("env_steps", 0))
        return ckpt

    def try_resume(self) -> bool:
        """Resume from `out_dir/latest.pt` or remote `CheckpointSyncer` if available."""
        local_latest = self.out_dir / "latest.pt"
        if local_latest.is_file():
            self.load_checkpoint(local_latest)
            return True
        if self.syncer is not None:
            try:
                _, restored = self.syncer.load_latest(self.out_dir / "resumed")
                pt = restored / "latest.pt" if restored.is_dir() else restored
                if pt.is_file():
                    self.load_checkpoint(pt)
                    return True
            except FileNotFoundError:
                return False
        return False

    def train(self, updates: int | None = None) -> list[dict[str, float]]:
        """Execute recurrent PPO rollout + update loop with fast-chain intra-decision sequencing."""
        target_updates = int(updates if updates is not None else self.config.total_updates)
        self.prepare_initialization()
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
        recent_wins: deque[float] = deque(maxlen=100)
        recent_wins_by_opp: dict[str, deque[float]] = {
            k: deque(maxlen=100)
            for k in (set(self._opp_mix_names) | {"random", "scripted", "wait"})
        }

        def _record_opp_outcome(env_i: int, outcome: float) -> None:
            recent_wins.append(outcome)
            opp_k = self._env_opp_kind[env_i]
            recent_wins_by_opp.setdefault(opp_k, deque(maxlen=100)).append(outcome)
            if self.config.opponent == "mixed":
                self._env_opp_kind[env_i] = str(
                    self.rng.choice(self._opp_mix_names, p=self._opp_mix_probs)
                )

        while self.update_step < target_updates:
            self.update_step += 1
            upd_t0 = time.time()
            frac = min(1.0, float(self.update_step - 1) / float(max(1, target_updates - 1)))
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

            # 1. Collect rollout (500 ms macro windows with 1-tick/50 ms intra-window fast chains)
            self.model.eval()
            self.storage.clear()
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

                # Sub-step k = 0: query learner across all seats + fixed-cadence opponent
                obs_all = self.env.observations
                masks_all = self.env.masks
                valid_env = ~self.env.resetting
                enc_batch = self._select_batch_encode_subset(obs_all, masks_all, delay_feat, None)
                t_batch = enc_batch.to_torch(self.device)
                hx_before_np = self.hx.squeeze(0).detach().cpu().numpy()

                with torch.no_grad():
                    with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                        dist, v_obs, v_full, next_hx = self.model.forward_step(
                            t_batch, self.hx, include_critic_full=True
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
                    )
                    if is_v:
                        decisions_collected += 1
                        self.env_steps += 1

                env_acts = (
                    np.where(self._seat_mirrored, mirror_actions_np(acts_np), acts_np)
                    if self.config.mirror_augment and np.any(self._seat_mirrored)
                    else acts_np
                )
                full_actions = np.zeros((self.env.num_envs, 2), dtype=np.int32)
                full_actions[self.env_indices, self.seat_indices] = env_acts
                if not self.self_play:
                    for i in np.flatnonzero(valid_env):
                        opp_s = 1 - int(self.seat_indices[i])
                        opp_fn = (
                            self._opp_callables[self._env_opp_kind[i]]
                            if self.config.opponent == "mixed"
                            else self.opponent_policy
                        )
                        if opp_fn is not None:
                            full_actions[i, opp_s] = int(
                                opp_fn(obs_all[i, opp_s], masks_all[i, opp_s], self.opp_rngs[i])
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
                    else:
                        last_non_wait[s] = (acts_np[s] != ACTION_WAIT) and (not forced)

                reset_hx = res.dones[self.env_indices] | res.reset_flags[self.env_indices]
                hx_np_mask = torch.from_numpy((~reset_hx).astype(np.float32)).to(self.device)
                self.hx = next_hx.float() * hx_np_mask.view(1, self.num_seats, 1)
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

                # Sub-steps k = 1 .. sub_steps - 1: fast-chain 50 ms card sequencing
                for k in range(1, sub_steps):
                    full_actions = np.zeros((self.env.num_envs, 2), dtype=np.int32)
                    if k < max_chain and np.any(last_non_wait):
                        obs_sub = self.env.observations
                        masks_sub = self.env.masks
                        resetting_now = self.env.resetting
                        active_list: list[int] = []
                        for s in np.flatnonzero(last_non_wait & (~window_closed)):
                            env_i = int(self.env_indices[s])
                            seat_i = int(self.seat_indices[s])
                            if not resetting_now[env_i] and bool(
                                masks_sub[env_i, seat_i, 1:].any()
                            ):
                                active_list.append(int(s))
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
                        with torch.no_grad():
                            with torch.autocast(
                                device_type=self.device.type, enabled=self.use_amp
                            ):
                                dist_s, vo_s, vf_s, next_hx_s = self.model.forward_step(
                                    t_sub, hx_sub_in, include_critic_full=True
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
                            )
                            act_env_j = (
                                int(mirror_actions_np(act_j))
                                if (self.config.mirror_augment and bool(self._seat_mirrored[s]))
                                else act_j
                            )
                            full_actions[env_i, seat_i] = act_env_j
                            decisions_collected += 1
                            self.env_steps += 1
                            chain_opps += 1
                            if act_j != ACTION_WAIT:
                                chain_plays += 1
                                next_non_wait[s] = True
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
                    )

                    for s in range(self.num_seats):
                        env_i = int(self.env_indices[s])
                        seat_i = int(self.seat_indices[s])
                        if res.reset_flags[env_i]:
                            self.hx[:, s].zero_()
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
                            self.hx[:, s].zero_()
                        elif forced:
                            last_non_wait[s] = False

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
            n_seq = seq_data["actions"].shape[0]
            mb_size = max(1, n_seq // max(1, self.config.num_minibatches))

            # Upload rollout tensors to target device once per update (saves 12x host-device copies)
            gpu_seq: dict[str, torch.Tensor] = {}
            for k, arr in seq_data.items():
                t_arr = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
                if self.use_amp and k == "grid_base":
                    t_arr = t_arr.half()
                gpu_seq[k] = t_arr

            # 2. PPO Recurrent Optimization (stage-balanced surrogate + per-stage KL freeze)
            self.model.train()
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            vo_losses: list[float] = []
            bc_kls: list[float] = []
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

            freeze_type = False
            freeze_slot = False
            freeze_tile = False

            for _ in range(self.config.update_epochs):
                if freeze_type and freeze_slot and freeze_tile:
                    break
                perm = self.rng.permutation(n_seq)
                epoch_kl_type: list[float] = []
                epoch_kl_slot: list[float] = []
                epoch_kl_tile: list[float] = []
                for start_idx in range(0, n_seq, mb_size):
                    idx = perm[start_idx : start_idx + mb_size]
                    if len(idx) == 0:
                        continue
                    idx_t = torch.from_numpy(idx).to(self.device)

                    mb_batch = {
                        k: gpu_seq[k][idx_t].transpose(0, 1).contiguous() for k in _ENCODER_KEYS
                    }
                    mb_actions = gpu_seq["actions"][idx_t].transpose(0, 1).reshape(-1)
                    mb_old_lpt = gpu_seq["old_lp_type"][idx_t].transpose(0, 1).reshape(-1)
                    mb_old_lps = gpu_seq["old_lp_slot"][idx_t].transpose(0, 1).reshape(-1)
                    mb_old_lptl = gpu_seq["old_lp_tile"][idx_t].transpose(0, 1).reshape(-1)
                    mb_old_vf = gpu_seq["old_values_full"][idx_t].transpose(0, 1).reshape(-1)
                    mb_adv = gpu_seq["advantages"][idx_t].transpose(0, 1).reshape(-1)
                    mb_ret = gpu_seq["returns"][idx_t].transpose(0, 1).reshape(-1)
                    mb_valid = gpu_seq["valid"][idx_t].transpose(0, 1).reshape(-1)
                    mb_dones_gru = gpu_seq["dones_gru"][idx_t].transpose(0, 1).contiguous()
                    mb_hx0 = gpu_seq["hx0"][idx_t].unsqueeze(0).contiguous()

                    valid_denom = mb_valid.sum().clamp(min=1.0)
                    with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                        dist_raw, v_obs, v_full, _ = self.model.forward_sequence(
                            mb_batch, mb_hx0, mb_dones_gru, include_critic_full=True
                        )

                    # Compute stage log-probs, decoupled entropies, and balanced PPO losses in FP32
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
                    slot_multi_mask = (
                        play_legal_mask * (dist.slot_mask.sum(dim=-1) > 1).float()
                    )
                    slot_multi_denom = slot_multi_mask.sum().clamp(min=1.0)

                    pg_type, kl_type_t, clip_t = _masked_clipped_pg(
                        lp_t, mb_old_lpt, mb_adv, policy_mask, self.config.clip_coef
                    )
                    pg_slot, kl_slot_t, _ = _masked_clipped_pg(
                        lp_s, mb_old_lps, mb_adv, slot_act_mask, self.config.clip_coef
                    )
                    pg_tile, kl_tile_t, clip_tile_t = _masked_clipped_pg(
                        lp_tl, mb_old_lptl, mb_adv, tile_act_mask, self.config.clip_coef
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
                    v_obs_loss = (
                        0.5 * ((v_obs_f - ret_obs_target).pow(2) * mb_valid).sum() / valid_denom
                    )

                    h_type_m = (h_type * policy_mask).sum() / policy_denom
                    h_slot_m = (h_slot * play_legal_mask).sum() / play_legal_denom
                    h_slot_multi_m = (h_slot * slot_multi_mask).sum() / slot_multi_denom
                    h_tile_m = (h_tile * play_legal_mask).sum() / play_legal_denom
                    ent_loss = (
                        h_type_m
                        + self.config.ent_slot_weight * h_slot_m
                        + self.config.ent_tile_weight * h_tile_m
                    )

                    lp_type_cur, lp_slot_cur, lp_tile_cur = (
                        self.model.action_head._log_probs(dist)
                    )
                    if self.anchor_model is not None and bc_kl_coef > 0.0:
                        with torch.no_grad():
                            with torch.autocast(
                                device_type=self.device.type, enabled=self.use_amp
                            ):
                                anc_raw, _, _, _ = self.anchor_model.forward_sequence(
                                    mb_batch, mb_hx0, mb_dones_gru, include_critic_full=False
                                )
                            anc_dist = _dist_to_fp32(anc_raw)
                            anc_t, anc_s, anc_tl = self.anchor_model.action_head._log_probs(
                                anc_dist
                            )
                        kl_bc_type = (
                            _categorical_forward_kl(anc_t, lp_type_cur, dist.type_mask)
                            * policy_mask
                        ).sum() / policy_denom
                        sm_active = (slot_multi_mask.sum() >= 1.0).to(kl_bc_type.dtype)
                        kl_bc_slot = (
                            sm_active
                            * (
                                _categorical_forward_kl(anc_s, lp_slot_cur, dist.slot_mask)
                                * slot_multi_mask
                            ).sum()
                            / slot_multi_denom
                        )
                        p_anc_slot = torch.where(
                            dist.slot_mask, anc_s.exp(), torch.zeros_like(anc_s)
                        )
                        kl_tile_row = (
                            p_anc_slot
                            * _categorical_forward_kl(anc_tl, lp_tile_cur, dist.tile_mask)
                        ).sum(dim=-1)
                        pl_active = (play_legal_mask.sum() >= 1.0).to(kl_bc_type.dtype)
                        kl_bc_tile = (
                            pl_active
                            * (kl_tile_row * play_legal_mask).sum()
                            / play_legal_denom
                        )
                        bc_kl_t = kl_bc_type + 0.5 * kl_bc_slot + 0.25 * kl_bc_tile
                    else:
                        bc_kl_t = torch.zeros((), device=self.device, dtype=torch.float32)

                    loss = (
                        pg_loss
                        + self.config.vf_coef * vf_loss
                        + self.config.v_obs_coef * v_obs_loss
                        - ent_coef * ent_loss
                        + bc_kl_coef * bc_kl_t
                    )

                    self.optimizer.zero_grad()
                    self.grad_scaler.scale(loss).backward()
                    self.grad_scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.grad_scaler.step(self.optimizer)
                    self.grad_scaler.update()

                    with torch.no_grad():
                        p_play_t = (
                            lp_type_cur[:, ACTION_PLAY_CARD].exp() * play_legal_mask
                        ).sum() / play_legal_denom

                    kl_val = float(kl_type_t.item())
                    epoch_kl_type.append(kl_val)
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    vo_losses.append(float(v_obs_loss.item()))
                    bc_kls.append(float(bc_kl_t.item()))
                    entropies.append(float(ent_loss.item()))
                    kls.append(kl_val)
                    if float(slot_act_mask.sum().item()) >= 1.0:
                        kl_slot_val = float(kl_slot_t.item())
                        kl_slots.append(kl_slot_val)
                        epoch_kl_slot.append(kl_slot_val)
                    if float(tile_act_mask.sum().item()) >= 1.0:
                        kl_tile_val = float(kl_tile_t.item())
                        kl_tiles.append(kl_tile_val)
                        epoch_kl_tile.append(kl_tile_val)
                        clip_tiles.append(float(clip_tile_t.item()))
                    clip_fracs.append(float(clip_t.item()))
                    p_plays.append(float(p_play_t.item()))
                    h_types.append(float(h_type_m.item()))
                    h_slots.append(float(h_slot_m.item()))
                    h_slots_multi.append(float(h_slot_multi_m.item()))
                    h_tiles.append(float(h_tile_m.item()))

                if self.config.target_kl > 0.0:
                    if (
                        not freeze_type
                        and epoch_kl_type
                        and float(np.mean(epoch_kl_type)) > self.config.target_kl
                    ):
                        freeze_type = True
                    if (
                        not freeze_slot
                        and epoch_kl_slot
                        and float(np.mean(epoch_kl_slot)) > self.config.target_kl
                    ):
                        freeze_slot = True
                    if (
                        not freeze_tile
                        and epoch_kl_tile
                        and float(np.mean(epoch_kl_tile)) > self.config.target_kl
                    ):
                        freeze_tile = True
                    if freeze_type and freeze_slot and freeze_tile:
                        break

            del gpu_seq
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
                "faults": float(ep_faults),
                "mean_step_reward": round(ep_reward_sum / float(max(1, decisions_collected)), 5),
                "policy_loss": round(float(np.mean(pg_losses)), 5),
                "value_loss": round(float(np.mean(vf_losses)), 5),
                "v_obs_loss": round(float(np.mean(vo_losses)), 5),
                "bc_kl": round(float(np.mean(bc_kls)), 5),
                "bc_kl_coef": round(bc_kl_coef, 5),
                "explained_variance": round(gae_stats["explained_variance"], 4),
                "entropy": round(float(np.mean(entropies)), 4),
                "h_type": round(float(np.mean(h_types)), 4),
                "h_slot": round(float(np.mean(h_slots)), 4),
                "h_slot_multi": round(float(np.mean(h_slots_multi)), 4),
                "h_tile": round(float(np.mean(h_tiles)), 4),
                "approx_kl": round(float(np.mean(kls)), 5),
                "kl_slot": round(float(np.mean(kl_slots)) if kl_slots else 0.0, 5),
                "kl_tile": round(float(np.mean(kl_tiles)) if kl_tiles else 0.0, 5),
                "clip_frac": round(float(np.mean(clip_fracs)), 4),
                "clip_tile": round(float(np.mean(clip_tiles)) if clip_tiles else 0.0, 4),
                "p_play": round(float(np.mean(p_plays)), 4),
                "chain_plays": float(chain_plays),
                "chain_opps": float(chain_opps),
                "lr": lr_now,
            }
            history.append(row)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

            if (
                self.update_step % self.config.save_every_updates == 0
                or self.update_step == target_updates
            ):
                ckpt_path = self.save_checkpoint(self.out_dir / "latest.pt", metrics=row)
                if self.syncer is not None and (
                    self.syncer.should_sync(self.config.sync_interval_minutes)
                    or self.update_step == target_updates
                ):
                    self.syncer.save_checkpoint(
                        step=self.env_steps,
                        source_path=ckpt_path,
                        metrics={"win_rate": wr100, "elo": 800.0 + 400.0 * wr100},
                    )
            opp_str = (
                f" wrR/S=({wr100_random:.2f}/{wr100_scripted:.2f})"
                if self.config.opponent == "mixed"
                else ""
            )
            print(
                f"[PPO] upd={self.update_step:4d}/{target_updates} steps={self.env_steps:8d} "
                f"({steps_per_sec:5.0f}/s) ep={ep_total:3d} wr={win_rate:.2f} wr100={wr100:.2f}"
                f"{opp_str} "
                f"pg={row['policy_loss']:+.4f} vf={row['value_loss']:.4f} "
                f"ev={row['explained_variance']:+.2f} "
                f"kl=({row['approx_kl']:.4f},{row['kl_slot']:.4f},{row['kl_tile']:.4f}) "
                f"clip={row['clip_frac']:.2f} "
                f"pP={row['p_play']:.2f} "
                f"H=({row['h_type']:.2f},{row['h_slot_multi']:.2f},{row['h_tile']:.2f}) "
                f"bcKL={row['bc_kl']:.3f} ch={chain_plays}/{chain_opps} t={elapsed:.1f}s",
                flush=True,
            )

        return history

    def close(self) -> None:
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
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    args = parser.parse_args(argv)

    cfg = PPOConfig.from_yaml(args.config)
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.sync_local_dir is not None:
        cfg.sync_local_dir = args.sync_local_dir
    if args.init_checkpoint is not None:
        cfg.init_checkpoint = args.init_checkpoint

    with RecurrentPPOLearner(cfg) as learner:
        if args.resume:
            resumed = learner.try_resume()
            print(f"[PPO] resume={resumed} update={learner.update_step} steps={learner.env_steps}")
        learner.train(updates=args.updates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
