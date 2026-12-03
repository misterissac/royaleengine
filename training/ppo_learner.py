"""Recurrent PPO trainer with CTDE dual critics, GAE, CUDA-graph/AMP hooks, and sync."""

from __future__ import annotations

import argparse
import json
import time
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
from infra.checkpoint_sync import CheckpointSyncer, build_backend
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.crforge_env import CrforgeVecEnv, EnvConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.delay_wrapper import DelayWrapperConfig

from .reward import RewardConfig, RewardShaper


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
    decision_ticks: int = 5
    level: int = 11
    tower_level: int = 11
    max_ticks: int = 6000
    inactivity_limit_seconds: float = 15.0
    inactivity_mode: str = "force_action"
    extra_delay_enabled: bool = False
    extra_delay_min_ticks: int = 3
    extra_delay_max_ticks: int = 7
    jvm_heap: str = "2g"

    # Matchups & opponent
    opponent: str = "random"  # "random" | "wait" | "scripted" | "search_d0" | "self"
    mirror_prob: float = 0.0
    use_meta_pool: bool = True

    # Model
    model: DilatedResNetGRUConfig = field(default_factory=DilatedResNetGRUConfig)

    # Reward
    reward: RewardConfig = field(default_factory=RewardConfig)

    # PPO hyperparameters
    steps_per_rollout: int = 128
    seq_len: int = 16
    total_updates: int = 200
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr: float = 3e-4
    lr_end: float = 1e-4
    clip_coef: float = 0.2
    value_clip_coef: float = 0.2
    vf_coef: float = 0.5
    v_obs_coef: float = 0.25
    entropy_coef_start: float = 0.015
    entropy_coef_end: float = 0.003
    max_grad_norm: float = 0.5
    update_epochs: int = 3
    num_minibatches: int = 4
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


class _RolloutStorage:
    """Pre-allocated sequence storage for `(T, B, ...)` recurrent CTDE PPO rollouts."""

    def __init__(
        self,
        steps: int,
        num_seats: int,
        seq_len: int,
        gru_dim: int,
    ) -> None:
        if steps % seq_len != 0:
            raise ValueError(
                f"steps_per_rollout ({steps}) must be divisible by seq_len ({seq_len})"
            )
        self.steps = steps
        self.num_seats = num_seats
        self.seq_len = seq_len
        self.gru_dim = gru_dim

        # Per-step encoded arrays stored on CPU (compact & low VRAM overhead)
        self._batches: list[EncoderBatch] = []
        self.actions = np.zeros((steps, num_seats), dtype=np.int64)
        self.log_probs = np.zeros((steps, num_seats), dtype=np.float32)
        self.values_full = np.zeros((steps, num_seats), dtype=np.float32)
        self.values_obs = np.zeros((steps, num_seats), dtype=np.float32)
        self.rewards = np.zeros((steps, num_seats), dtype=np.float32)
        self.dones = np.zeros((steps, num_seats), dtype=np.float32)
        self.truncated = np.zeros((steps, num_seats), dtype=bool)
        self.valid = np.zeros((steps, num_seats), dtype=bool)
        self.hx_init = np.zeros((steps, num_seats, gru_dim), dtype=np.float32)

    def clear_batches(self) -> None:
        self._batches.clear()

    def add_step(
        self,
        t: int,
        enc_batch: EncoderBatch,
        hx_before: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        v_full: np.ndarray,
        v_obs: np.ndarray,
    ) -> None:
        if t == len(self._batches):
            self._batches.append(enc_batch)
        else:
            self._batches[t] = enc_batch
        self.hx_init[t] = hx_before
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values_full[t] = v_full
        self.values_obs[t] = v_obs

    def set_outcome(
        self,
        t: int,
        rewards: np.ndarray,
        dones: np.ndarray,
        truncated: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        self.rewards[t] = rewards
        self.dones[t] = dones.astype(np.float32)
        self.truncated[t] = truncated
        self.valid[t] = valid

    def compute_gae(
        self,
        next_v_full: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and returns, masking autoreset frames and bootstrapping cuts."""
        adv = np.zeros((self.steps, self.num_seats), dtype=np.float32)
        last = np.zeros(self.num_seats, dtype=np.float32)

        for t in reversed(range(self.steps)):
            is_valid = self.valid[t]
            is_done = self.dones[t] > 0.5
            is_trunc = self.truncated[t]

            running = np.where(is_done, 0.0, 1.0).astype(np.float32)
            next_v = next_v_full if t == self.steps - 1 else self.values_full[t + 1]
            # For truncated/faulted episodes, bootstrap at V(s_t) so no artificial zero terminal
            bootstrap = np.where(is_trunc, self.values_full[t], next_v * running)
            delta = self.rewards[t] + gamma * bootstrap - self.values_full[t]
            cur_adv = delta + gamma * gae_lambda * running * last
            adv[t] = np.where(is_valid, cur_adv, 0.0)
            last = np.where(is_valid, cur_adv, 0.0)

        returns = adv + self.values_full
        return adv, returns

    def stacked_sequences(
        self,
        advantages: np.ndarray,
        returns: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Stack `(T, B, ...)` tensors into `(num_chunks * B, seq_len, ...)` sequences."""
        t_len = self.steps
        n_chunks = t_len // self.seq_len
        bsz = self.num_seats

        def _stack(attr: str) -> np.ndarray:
            arr = np.stack([getattr(b, attr) for b in self._batches], axis=0)  # (T, B, ...)
            return arr.reshape(n_chunks, self.seq_len, bsz, *arr.shape[2:])

        seq_dict: dict[str, np.ndarray] = {}
        for attr in (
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
        ):
            seq_dict[attr] = _stack(attr)

        # Transpose (n_chunks, seq_len, B, ...) -> (n_chunks * B, seq_len, ...) for easy chunking
        out: dict[str, np.ndarray] = {}
        for k, v in seq_dict.items():
            perm = (0, 2, 1, *range(3, v.ndim))
            v_t = np.transpose(v, perm)
            out[k] = v_t.reshape(n_chunks * bsz, self.seq_len, *v.shape[3:])

        def _reshape_step(arr: np.ndarray) -> np.ndarray:
            r = arr.reshape(n_chunks, self.seq_len, bsz)
            return np.transpose(r, (0, 2, 1)).reshape(n_chunks * bsz, self.seq_len)

        out["actions"] = _reshape_step(self.actions)
        out["old_log_probs"] = _reshape_step(self.log_probs)
        out["old_values_full"] = _reshape_step(self.values_full)
        out["advantages"] = _reshape_step(advantages)
        out["returns"] = _reshape_step(returns)
        out["dones_gru"] = _reshape_step(
            ((self.dones > 0.5) | (~self.valid)).astype(np.float32)
        )
        out["valid"] = _reshape_step(self.valid.astype(np.float32))
        hx_chunks = self.hx_init.reshape(n_chunks, self.seq_len, bsz, self.gru_dim)[:, 0]
        out["hx0"] = hx_chunks.reshape(n_chunks * bsz, self.gru_dim)
        return out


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
            level=config.level,
            tower_level=config.tower_level,
            max_ticks=config.max_ticks,
            inactivity_limit_seconds=config.inactivity_limit_seconds,
            inactivity_mode=config.inactivity_mode,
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
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, eps=1e-5, weight_decay=1e-4
        )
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

        self.opponent_policy = self._build_opponent(config.opponent)
        self.opp_rngs = [
            np.random.default_rng(config.seed + 1000 + i) for i in range(config.num_envs)
        ]

        self.num_seats = len(self.env_indices)
        self.storage = _RolloutStorage(
            config.steps_per_rollout,
            self.num_seats,
            config.seq_len,
            config.model.gru_dim,
        )
        self.update_step = 0
        self.env_steps = 0
        self.hx = self.model.init_hidden(self.num_seats, self.device)
        self.syncer = self._build_syncer()

    def _build_opponent(self, name: str):
        if name == "self":
            return None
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

    def _select_batch_encode(
        self,
        obs_all: np.ndarray,
        masks_all: np.ndarray,
        delay_all: np.ndarray,
    ) -> EncoderBatch:
        actor_obs = obs_all[self.env_indices, self.seat_indices]
        actor_masks = masks_all[self.env_indices, self.seat_indices]
        actor_delay = delay_all[self.env_indices, self.seat_indices]
        opp_obs = obs_all[self.env_indices, 1 - self.seat_indices]
        return self.encoder.encode_batch(
            actor_obs,
            actor_masks,
            delay_pending=actor_delay,
            opp_obs=opp_obs,
        )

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
        """Execute recurrent PPO rollout + update loop."""
        target_updates = int(updates if updates is not None else self.config.total_updates)
        self._reset_env()
        history: list[dict[str, float]] = []
        t_start = time.time()
        metrics_path = self.out_dir / "metrics.jsonl"

        steps = self.config.steps_per_rollout
        winner_idx = self.env.schema.info["winner"]

        while self.update_step < target_updates:
            self.update_step += 1
            frac = min(1.0, float(self.update_step - 1) / float(max(1, target_updates - 1)))
            lr_now = self.config.lr + frac * (self.config.lr_end - self.config.lr)
            ent_coef = self.config.entropy_coef_start + frac * (
                self.config.entropy_coef_end - self.config.entropy_coef_start
            )
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

            # 1. Collect rollout
            self.model.eval()
            self.storage.clear_batches()
            ep_wins = 0
            ep_losses = 0
            ep_draws = 0
            ep_total = 0
            ep_faults = 0
            ep_reward_sum = 0.0

            delay_feat = self.env.delay_buffer.pending_features()
            for t in range(steps):
                obs_all = self.env.observations
                masks_all = self.env.masks
                valid_env = ~self.env.resetting
                enc_batch = self._select_batch_encode(obs_all, masks_all, delay_feat)
                t_batch = enc_batch.to_torch(self.device)
                hx_before_np = self.hx.squeeze(0).detach().cpu().numpy()

                with torch.no_grad():
                    dist, v_obs, v_full, next_hx = self.model.forward_step(
                        t_batch, self.hx, include_critic_full=True
                    )
                    acts_t, lp_t, _ = self.model.action_head.sample(dist)

                acts_np = acts_t.cpu().numpy().astype(np.int32)
                self.storage.add_step(
                    t,
                    enc_batch,
                    hx_before_np,
                    acts_np,
                    lp_t.cpu().numpy(),
                    v_full.cpu().numpy(),
                    v_obs.cpu().numpy(),
                )

                full_actions = np.zeros((self.env.num_envs, 2), dtype=np.int32)
                full_actions[self.env_indices, self.seat_indices] = acts_np
                if self.opponent_policy is not None:
                    for i in np.flatnonzero(valid_env):
                        opp_s = 1 - int(self.seat_indices[i])
                        full_actions[i, opp_s] = int(
                            self.opponent_policy(
                                obs_all[i, opp_s], masks_all[i, opp_s], self.opp_rngs[i]
                            )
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

                seat_rewards = shaped_rewards[self.env_indices, self.seat_indices]
                seat_dones = res.dones[self.env_indices]
                seat_trunc = res.truncated[self.env_indices]
                seat_valid = res.valid_mask[self.env_indices]
                self.storage.set_outcome(t, seat_rewards, seat_dones, seat_trunc, seat_valid)

                ep_reward_sum += float(seat_rewards[seat_valid].sum())
                self.env_steps += int(seat_valid.sum())

                # Reset GRU hidden state on episode finish or autoreset
                reset_hx = res.dones[self.env_indices] | res.reset_flags[self.env_indices]
                hx_np_mask = torch.from_numpy((~reset_hx).astype(np.float32)).to(self.device)
                self.hx = next_hx * hx_np_mask.view(1, self.num_seats, 1)

                for i in np.flatnonzero(res.dones & res.valid_mask):
                    ep_total += 1
                    ep_faults += int(res.faults[i] != 0)
                    winner = int(res.infos[i, winner_idx])
                    if not self.self_play:
                        l_seat = int(self.seat_indices[i])
                        if winner == l_seat:
                            ep_wins += 1
                        elif winner == (1 - l_seat):
                            ep_losses += 1
                        elif winner == self.env.schema.winner_draw:
                            ep_draws += 1

            # Bootstrap value at end of rollout
            with torch.no_grad():
                last_enc = self._select_batch_encode(
                    self.env.observations, self.env.masks, delay_feat
                )
                _, _, next_v_full_t, _ = self.model.forward_step(
                    last_enc.to_torch(self.device), self.hx, include_critic_full=True
                )
                next_v_full = next_v_full_t.cpu().numpy()

            adv, ret = self.storage.compute_gae(
                next_v_full, self.config.gamma, self.config.gae_lambda
            )
            seq_data = self.storage.stacked_sequences(adv, ret)
            n_seq = seq_data["actions"].shape[0]
            mb_size = max(1, n_seq // max(1, self.config.num_minibatches))

            # Normalize advantages globally across valid rollout entries
            valid_flat = seq_data["valid"] > 0.5
            if np.any(valid_flat):
                v_adv = seq_data["advantages"][valid_flat]
                seq_data["advantages"] = (seq_data["advantages"] - v_adv.mean()) / (
                    v_adv.std() + 1e-8
                )

            # 2. PPO Recurrent Optimization
            self.model.train()
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            vo_losses: list[float] = []
            entropies: list[float] = []

            for _ in range(self.config.update_epochs):
                perm = self.rng.permutation(n_seq)
                for start_idx in range(0, n_seq, mb_size):
                    idx = perm[start_idx : start_idx + mb_size]
                    if len(idx) == 0:
                        continue

                    # Transpose from (B_mb, seq_len, ...) -> (seq_len, B_mb, ...)
                    def _seq_t(
                        key: str,
                        *,
                        _data: dict[str, np.ndarray] = seq_data,
                        _idx: np.ndarray = idx,
                    ) -> torch.Tensor:
                        arr = _data[key][_idx]
                        arr_t = np.swapaxes(arr, 0, 1)
                        return torch.from_numpy(np.ascontiguousarray(arr_t)).to(self.device)

                    mb_batch = {
                        k: _seq_t(k)
                        for k in (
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
                    }
                    mb_actions = _seq_t("actions").reshape(-1)
                    mb_old_lp = _seq_t("old_log_probs").reshape(-1)
                    mb_old_vf = _seq_t("old_values_full").reshape(-1)
                    mb_adv = _seq_t("advantages").reshape(-1)
                    mb_ret = _seq_t("returns").reshape(-1)
                    mb_valid = _seq_t("valid").reshape(-1)
                    mb_dones_gru = _seq_t("dones_gru")
                    mb_hx0 = (
                        torch.from_numpy(np.ascontiguousarray(seq_data["hx0"][idx]))
                        .unsqueeze(0)
                        .to(self.device)
                    )

                    valid_denom = mb_valid.sum().clamp(min=1.0)
                    with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                        dist, v_obs, v_full, _ = self.model.forward_sequence(
                            mb_batch, mb_hx0, mb_dones_gru, include_critic_full=True
                        )

                    # Compute log-probs, entropy, and PPO losses strictly in FP32
                    new_lp, ent = self.model.action_head.evaluate_actions(dist, mb_actions)
                    v_full_f = v_full.float()
                    v_obs_f = v_obs.float()

                    ratio = torch.exp((new_lp - mb_old_lp).clamp(-20.0, 20.0))
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(
                        ratio, 1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef
                    )
                    pg_loss = (torch.maximum(pg1, pg2) * mb_valid).sum() / valid_denom

                    # Clipped value loss for V_full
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

                    # Observable value head regression against bounded returns [-1, 1]
                    ret_obs_target = mb_ret.clamp(-1.0, 1.0)
                    v_obs_loss = (
                        0.5 * ((v_obs_f - ret_obs_target).pow(2) * mb_valid).sum() / valid_denom
                    )

                    ent_loss = (ent * mb_valid).sum() / valid_denom
                    loss = (
                        pg_loss
                        + self.config.vf_coef * vf_loss
                        + self.config.v_obs_coef * v_obs_loss
                        - ent_coef * ent_loss
                    )

                    self.optimizer.zero_grad()
                    self.grad_scaler.scale(loss).backward()
                    self.grad_scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.grad_scaler.step(self.optimizer)
                    self.grad_scaler.update()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    vo_losses.append(float(v_obs_loss.item()))
                    entropies.append(float(ent_loss.item()))

            elapsed = time.time() - t_start
            win_rate = float(ep_wins) / float(max(1, ep_total)) if not self.self_play else 0.5
            row = {
                "update": float(self.update_step),
                "env_steps": float(self.env_steps),
                "elapsed_s": round(elapsed, 2),
                "episodes": float(ep_total),
                "wins": float(ep_wins),
                "losses": float(ep_losses),
                "draws": float(ep_draws),
                "win_rate": round(win_rate, 4),
                "faults": float(ep_faults),
                "mean_step_reward": round(ep_reward_sum / float(max(1, steps * self.num_seats)), 5),
                "policy_loss": round(float(np.mean(pg_losses)), 5),
                "value_loss": round(float(np.mean(vf_losses)), 5),
                "v_obs_loss": round(float(np.mean(vo_losses)), 5),
                "entropy": round(float(np.mean(entropies)), 4),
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
                        metrics={"win_rate": win_rate, "elo": 800.0 + 400.0 * win_rate},
                    )
            print(
                f"[PPO] upd={self.update_step:4d}/{target_updates} steps={self.env_steps:8d} "
                f"ep={ep_total:3d} wr={win_rate:.2f} "
                f"pg={row['policy_loss']:+.4f} vf={row['value_loss']:.4f} "
                f"ent={row['entropy']:.3f} t={elapsed:.1f}s",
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
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    args = parser.parse_args(argv)

    cfg = PPOConfig.from_yaml(args.config)
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.sync_local_dir is not None:
        cfg.sync_local_dir = args.sync_local_dir

    with RecurrentPPOLearner(cfg) as learner:
        if args.resume:
            resumed = learner.try_resume()
            print(f"[PPO] resume={resumed} update={learner.update_step} steps={learner.env_steps}")
        learner.train(updates=args.updates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
