"""Vectorized RL environment wrapper over crforge's VectorBattle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from crforge_env import LadderConfig, SideSetup, VectorBattle
from crforge_env.schema import Schema

from .action_space import ACTION_WAIT, FactorizedActionSpace
from .crforge_snapshot import default_arena
from .deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, DeckSpec
from .delay_wrapper import DelayWrapperConfig, ExtraDelayBuffer
from .jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@dataclass(frozen=True)
class EnvConfig:
    """Configuration for vectorized crforge RL training and evaluation."""

    num_envs: int = 16
    threads: int = 4
    decision_ticks: int = 5
    fast_chain_ticks: int = 1
    max_fast_chain: int = 3
    level: int = 11
    tower_level: int = 11
    max_ticks: int = 6000
    arena: str | None = None
    fields: bool = False
    inactivity_limit_seconds: float = 15.0
    inactivity_mode: str = "penalty"  # "none" | "penalty" | "force_action" | "both"
    delay: DelayWrapperConfig = field(default_factory=DelayWrapperConfig)
    jvm_heap: str = "2g"
    seed: int = 42
    install: str | Path | None = None
    tables: str | Path | None = None


@dataclass(frozen=True)
class StepResult:
    """Outputs produced by one vectorized environment step."""

    observations: np.ndarray  # (N, 2, seat_ints) int32
    masks: np.ndarray  # (N, 2, 2307) uint8
    rewards: np.ndarray  # (N, 2) float32 raw terminal rewards from crforge
    dones: np.ndarray  # (N,) bool
    valid_mask: np.ndarray  # (N,) bool (False when step skipped actions to process autoreset)
    truncated: np.ndarray  # (N,) bool
    faults: np.ndarray  # (N,) int32 fault code (0 = none)
    reset_flags: np.ndarray  # (N,) bool (True on fresh episode tick-0 emitted by autoreset)
    elixir_leaked: np.ndarray  # (N, 2) float32 whole elixir leaked during this step
    inactivity_stall: np.ndarray  # (N, 2) bool
    forced_action: np.ndarray  # (N, 2) bool
    dt_ticks: int
    delay_pending: np.ndarray  # (N, 2, 6) float32
    infos: np.ndarray  # (N, info_ints) int32


class CrforgeVecEnv:
    """CTDE-ready vectorized environment wrapping `VectorBattle` with leak/stall tracking."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config = config or EnvConfig()
        if self.config.inactivity_mode not in ("none", "penalty", "force_action", "both"):
            raise ValueError(f"Unsupported inactivity_mode: {self.config.inactivity_mode!r}")

        ensure_java_home()
        inst, tbl = resolve_crforge_paths(self.config.install, self.config.tables)
        self.install_dir = inst
        self.tables_dir = tbl
        arena = default_arena(tbl) if self.config.arena == "auto" else self.config.arena
        self.vb_decision_ticks = (
            int(self.config.fast_chain_ticks)
            if 0 < int(self.config.fast_chain_ticks) < int(self.config.decision_ticks)
            else int(self.config.decision_ticks)
        )
        self.fast_chain_enabled = self.vb_decision_ticks < int(self.config.decision_ticks)

        self.vb = VectorBattle(
            self.config.num_envs,
            self.config.threads,
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=self.vb_decision_ticks,
                level=self.config.level,
                tower_level=self.config.tower_level,
                max_ticks=self.config.max_ticks,
                arena=arena,
            ),
            fields=self.config.fields,
            jvm_args=default_jvm_args(self.config.jvm_heap),
        )
        self.schema: Schema = self.vb.schema
        self.num_envs = self.config.num_envs
        self.action_space = FactorizedActionSpace.from_schema(self.schema)
        self.rng = np.random.default_rng(self.config.seed)
        delay_cfg = DelayWrapperConfig(
            enabled=self.config.delay.enabled,
            min_ticks=self.config.delay.min_ticks,
            max_ticks=self.config.delay.max_ticks,
            decision_ticks=self.vb_decision_ticks,
        )
        self.delay_buffer = ExtraDelayBuffer(
            self.num_envs,
            delay_cfg,
            action_space=self.action_space,
            seed=self.config.seed + 10_000,
        )

        self._elixir_scale = float(self.schema.scales.get("elixir_scale", 10_000))
        self._elixir_idx = self.schema.header["elixir"][0]
        self._pending_count_idx = self.schema.header["pending_count"][0]
        self._full_bar_ms_idx = self.schema.header["full_bar_ms"][0]
        self._play_open_idx = self.schema.header["play_open_in_ticks"][0]
        self._winner_idx = self.schema.info["winner"]
        self._fault_idx = self.schema.info["fault"]
        self._reset_idx = self.schema.info["reset"]
        self._truncated_idx = self.schema.info["truncated"]

        self._resetting = np.zeros(self.num_envs, dtype=bool)
        self._stall_decisions = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._prev_elixir = np.zeros((self.num_envs, 2), dtype=np.float32)
        self._prev_full_bar_ms = np.full((self.num_envs, 2), 28_000.0, dtype=np.float32)
        self._prev_play_open = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._closed = False

        decisions_per_sec = 20.0 / float(max(1, self.vb_decision_ticks))
        self._stall_threshold = max(
            1, int(round(self.config.inactivity_limit_seconds * decisions_per_sec))
        )

    @property
    def vocab_names(self) -> list[str]:
        return self.vb.vocabulary

    @property
    def vocabulary_size(self) -> int:
        return self.vb.vocabulary_size

    @property
    def observations(self) -> np.ndarray:
        return self.vb.observations

    @property
    def masks(self) -> np.ndarray:
        return self.vb.masks

    @property
    def resetting(self) -> np.ndarray:
        return self._resetting

    def _sync_prev_state(self, env_mask: np.ndarray | None = None) -> None:
        obs = self.vb.observations
        if env_mask is None:
            self._prev_elixir[:] = (
                obs[:, :, self._elixir_idx].astype(np.float32) / self._elixir_scale
            )
            self._prev_full_bar_ms[:] = np.maximum(1.0, obs[:, :, self._full_bar_ms_idx])
            self._prev_play_open[:] = obs[:, :, self._play_open_idx]
        else:
            m = np.asarray(env_mask, dtype=bool)
            if np.any(m):
                self._prev_elixir[m] = (
                    obs[m, :, self._elixir_idx].astype(np.float32) / self._elixir_scale
                )
                self._prev_full_bar_ms[m] = np.maximum(1.0, obs[m, :, self._full_bar_ms_idx])
                self._prev_play_open[m] = obs[m, :, self._play_open_idx]
                self._stall_decisions[m] = 0

    def reset(
        self,
        seeds: Sequence[int],
        deck0: Sequence[str] | Sequence[Sequence[str]],
        deck1: Sequence[str] | Sequence[Sequence[str]],
        slots0: Sequence[int] | Sequence[Sequence[int]] | None = None,
        slots1: Sequence[int] | Sequence[Sequence[int]] | None = None,
        setup0: SideSetup | Sequence[SideSetup | None] | None = None,
        setup1: SideSetup | Sequence[SideSetup | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reset all environments with explicit decks, slot flags, and optional setups."""
        self.vb.reset(
            seeds, deck0, deck1, slots0=slots0, slots1=slots1, setup0=setup0, setup1=setup1
        )
        self._resetting.fill(False)
        self._stall_decisions.fill(0)
        self.delay_buffer.reset_all()
        self._sync_prev_state()
        return self.vb.observations, self.vb.masks

    def reset_from_pool(
        self,
        seed: int | None = None,
        own_deck: DeckSpec = HOG_26_EQ,
        opp_decks: Sequence[DeckSpec] = META_OPPONENT_DECKS,
        *,
        mirror_prob: float = 0.0,
        swap_seats_odd: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reset environments pairing `own_deck` against sampled opponents from `opp_decks`.

        Returns `(observations, masks, own_seat_per_env)` where `own_seat_per_env` is `(N,)` int32.
        """
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        seeds = [int(x) for x in rng.integers(1, 2**31 - 1, size=self.num_envs)]
        deck0: list[list[str]] = []
        deck1: list[list[str]] = []
        slots0: list[list[int]] = []
        slots1: list[list[int]] = []
        setup0: list[SideSetup] = []
        setup1: list[SideSetup] = []
        own_seats = np.zeros(self.num_envs, dtype=np.int32)

        opp_perm = rng.permutation(len(opp_decks)) if len(opp_decks) > 0 else None
        for i in range(self.num_envs):
            if opp_perm is None or rng.random() < mirror_prob:
                opp = own_deck
            else:
                opp = opp_decks[int(opp_perm[i % len(opp_decks)])]
            own_seat = (i % 2) if swap_seats_odd else 0
            own_seats[i] = own_seat
            if own_seat == 0:
                d0, s0, t0 = own_deck.cards, own_deck.slots, own_deck.tower_troop
                d1, s1, t1 = opp.cards, opp.slots, opp.tower_troop
            else:
                d0, s0, t0 = opp.cards, opp.slots, opp.tower_troop
                d1, s1, t1 = own_deck.cards, own_deck.slots, own_deck.tower_troop
            deck0.append(list(d0))
            deck1.append(list(d1))
            slots0.append(list(s0))
            slots1.append(list(s1))
            setup0.append(SideSetup(towers=t0))
            setup1.append(SideSetup(towers=t1))

        obs, masks = self.reset(
            seeds, deck0, deck1, slots0=slots0, slots1=slots1, setup0=setup0, setup1=setup1
        )
        return obs, masks, own_seats

    def step(self, actions: np.ndarray) -> StepResult:
        """Step all environments one decision, enforcing delay buffer & inactivity safeguard."""
        raw_actions = np.asarray(actions, dtype=np.int32).reshape(self.num_envs, 2).copy()
        valid_mask = ~self._resetting
        obs_before = self.vb.observations
        masks_before = self.vb.masks

        # 1. Inactivity safeguard check & optional forced action
        inactivity_stall = np.zeros((self.num_envs, 2), dtype=bool)
        forced_action = np.zeros((self.num_envs, 2), dtype=bool)
        at_max_elixir = (
            (obs_before[:, :, self._elixir_idx] >= 99_500)
            & (obs_before[:, :, self._pending_count_idx] == 0)
            & (obs_before[:, :, self._play_open_idx] == 0)
        )
        waiting = raw_actions == ACTION_WAIT
        stalling_now = valid_mask[:, None] & at_max_elixir & waiting
        self._stall_decisions = np.where(stalling_now, self._stall_decisions + 1, 0)

        if self.config.inactivity_mode != "none":
            inactivity_stall = valid_mask[:, None] & (
                self._stall_decisions >= self._stall_threshold
            )
            if self.config.inactivity_mode in ("force_action", "both") and np.any(
                inactivity_stall
            ):
                for i, seat in zip(*np.nonzero(inactivity_stall), strict=True):
                    legal_non_wait = np.flatnonzero(masks_before[i, seat, 1:]) + 1
                    if len(legal_non_wait) > 0:
                        raw_actions[i, seat] = int(self.rng.choice(legal_non_wait))
                        forced_action[i, seat] = True
                        self._stall_decisions[i, seat] = 0

        # 2. Optional extra reaction jitter (disabled in Phase 1-2)
        env_actions = self.delay_buffer.step(raw_actions, masks_before, active_envs=valid_mask)
        if np.any(~valid_mask):
            env_actions[~valid_mask] = ACTION_WAIT

        # 3. Step crforge VectorBattle
        self.vb.step(env_actions)

        obs_after = self.vb.observations
        masks_after = self.vb.masks
        dones = self.vb.dones.astype(bool).copy()
        infos = self.vb.infos
        reset_flags = infos[:, self._reset_idx].astype(bool).copy()
        faults = infos[:, self._fault_idx].astype(np.int32).copy()
        truncated = (
            dones & (infos[:, self._winner_idx] == self.schema.winner_none)
        ) | infos[:, self._truncated_idx].astype(bool)

        # 4. Compute exact elixir leaked during active decision steps
        cur_elixir = obs_after[:, :, self._elixir_idx].astype(np.float32) / self._elixir_scale
        dt_ms = float(self.vb_decision_ticks * self.schema.scales.get("ms_per_tick", 50))
        expected_regen = (10.0 * dt_ms) / np.maximum(1.0, self._prev_full_bar_ms)
        can_leak = (
            valid_mask[:, None]
            & (~reset_flags[:, None])
            & (~dones[:, None])
            & (self._prev_play_open == 0)
            & (self._prev_elixir >= 9.95)
            & (cur_elixir >= 9.99)
            & (cur_elixir >= self._prev_elixir)
        )
        elixir_leaked = np.where(
            can_leak,
            np.minimum(expected_regen, np.maximum(0.0, self._prev_elixir + expected_regen - 10.0)),
            0.0,
        ).astype(np.float32)

        # 5. Reset buffers on fresh episodes and update prev telemetry
        if np.any(reset_flags):
            self.delay_buffer.reset_envs(reset_flags)
            self._stall_decisions[reset_flags] = 0
        self._sync_prev_state()
        self._resetting = dones

        return StepResult(
            observations=obs_after,
            masks=masks_after,
            rewards=self.vb.rewards.copy(),
            dones=dones,
            valid_mask=valid_mask,
            truncated=truncated,
            faults=faults,
            reset_flags=reset_flags,
            elixir_leaked=elixir_leaked,
            inactivity_stall=inactivity_stall,
            forced_action=forced_action,
            dt_ticks=self.vb_decision_ticks,
            delay_pending=self.delay_buffer.pending_features(),
            infos=infos,
        )

    def close(self) -> None:
        if not self._closed:
            self.vb.close()
            self._closed = True

    def __enter__(self) -> CrforgeVecEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
