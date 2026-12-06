"""Stochastic human reaction jitter wrapper on top of crforge's native 20-tick play delay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .action_space import (
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    ARENA_COLS,
    ARENA_ROWS,
    HAND_SLOTS,
    NUM_ACTION_TYPES,
    FactorizedActionSpace,
)

EXTRA_PENDING_VALID_IDX = 0
EXTRA_PENDING_TYPE_START = 1
EXTRA_PENDING_SLOT_START = EXTRA_PENDING_TYPE_START + NUM_ACTION_TYPES  # 5
EXTRA_PENDING_COL_IDX = EXTRA_PENDING_SLOT_START + HAND_SLOTS  # 9
EXTRA_PENDING_ROW_IDX = EXTRA_PENDING_COL_IDX + 1  # 10
EXTRA_PENDING_TICKS_IDX = EXTRA_PENDING_ROW_IDX + 1  # 11
EXTRA_PENDING_DIM = EXTRA_PENDING_TICKS_IDX + 1  # 12


@dataclass(frozen=True)
class DelayWrapperConfig:
    """Configuration for optional extra reaction delay (disabled in Phase 1-2, on in Phase 3+)."""

    enabled: bool = False
    min_ticks: int = 3
    max_ticks: int = 7
    decision_ticks: int = 5


class ExtraDelayBuffer:
    """Maintains per-`(num_envs, 2)` buffered actions and Markov pending observation features.

    When ``enabled=False``, actions pass through identically and pending features are zeros.
    When ``enabled=True``, a newly requested non-WAIT action is queued for
    ``d ~ Uniform{min_ticks, ..., max_ticks}`` ticks before being submitted to ``VectorBattle``
    (where crforge's native 20-tick play delay also applies).
    """

    def __init__(
        self,
        num_envs: int,
        config: DelayWrapperConfig,
        action_space: FactorizedActionSpace | None = None,
        seed: int = 0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.config = config
        self.action_space = action_space or FactorizedActionSpace()
        self.rng = np.random.default_rng(seed)

        self._has_pending = np.zeros((self.num_envs, 2), dtype=bool)
        self._action = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._a_type = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._slot = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._tile = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._ticks_left = np.zeros((self.num_envs, 2), dtype=np.int32)

    def reset_all(self) -> None:
        """Clear all queued commands across all environments."""
        self._has_pending.fill(False)
        self._action.fill(0)
        self._a_type.fill(0)
        self._slot.fill(0)
        self._tile.fill(0)
        self._ticks_left.fill(0)

    def reset_envs(self, env_mask: np.ndarray) -> None:
        """Clear queued commands for environments where ``env_mask`` is True."""
        mask = np.asarray(env_mask, dtype=bool)
        if not np.any(mask):
            return
        self._has_pending[mask] = False
        self._action[mask] = 0
        self._a_type[mask] = 0
        self._slot[mask] = 0
        self._tile[mask] = 0
        self._ticks_left[mask] = 0

    def step(
        self,
        requested_actions: np.ndarray,
        raw_masks: np.ndarray,
        active_envs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply extra reaction jitter and return actions ready to send to `VectorBattle.step()`.

        Args:
            requested_actions: `(num_envs, 2)` int32 policy actions.
            raw_masks: `(num_envs, 2, total_actions)` legality masks at the current step.
            active_envs: optional `(num_envs,)` bool mask; False skips stepping buffer (resetting).
        """
        actions = np.asarray(requested_actions, dtype=np.int32)
        if not self.config.enabled:
            return actions

        out = np.full((self.num_envs, 2), ACTION_WAIT, dtype=np.int32)
        dt = max(1, int(self.config.decision_ticks))
        min_t = max(0, int(self.config.min_ticks))
        max_t = max(min_t, int(self.config.max_ticks))

        for i in range(self.num_envs):
            if active_envs is not None and not bool(active_envs[i]):
                continue
            for seat in (0, 1):
                if self._has_pending[i, seat]:
                    self._ticks_left[i, seat] -= dt
                    if self._ticks_left[i, seat] <= 0:
                        queued = int(self._action[i, seat])
                        if bool(raw_masks[i, seat, queued]):
                            out[i, seat] = queued
                        self._has_pending[i, seat] = False
                        self._action[i, seat] = 0
                        self._a_type[i, seat] = 0
                        self._slot[i, seat] = 0
                        self._tile[i, seat] = 0
                        self._ticks_left[i, seat] = 0
                    continue

                req = int(actions[i, seat])
                if req == ACTION_WAIT:
                    continue
                delay = int(self.rng.integers(min_t, max_t + 1))
                if delay <= 0:
                    out[i, seat] = req if bool(raw_masks[i, seat, req]) else ACTION_WAIT
                else:
                    a_type, slot, tile = self.action_space.decode(req)
                    self._has_pending[i, seat] = True
                    self._action[i, seat] = req
                    self._a_type[i, seat] = a_type
                    self._slot[i, seat] = slot
                    self._tile[i, seat] = tile
                    self._ticks_left[i, seat] = delay
        return out

    def pending_features(self) -> np.ndarray:
        """Return Markovian pending-command vector of shape `(num_envs, 2, 12)` float32:
        `[has_extra_pending, type_onehot(4), slot_onehot(4), col/17, row/31, ticks_left/max_ticks]`.
        """
        out = np.zeros((self.num_envs, 2, EXTRA_PENDING_DIM), dtype=np.float32)
        if not self.config.enabled or not np.any(self._has_pending):
            return out

        cols = (self._tile % ARENA_COLS).astype(np.float32) / float(ARENA_COLS - 1)
        rows = (self._tile // ARENA_COLS).astype(np.float32) / float(ARENA_ROWS - 1)
        max_t = float(max(1, self.config.max_ticks))
        active = self._has_pending.astype(np.float32)
        is_play = active * (self._a_type == ACTION_PLAY_CARD).astype(np.float32)
        out[..., EXTRA_PENDING_VALID_IDX] = active
        for t in range(NUM_ACTION_TYPES):
            out[..., EXTRA_PENDING_TYPE_START + t] = active * (self._a_type == t).astype(np.float32)
        for s in range(HAND_SLOTS):
            out[..., EXTRA_PENDING_SLOT_START + s] = is_play * (self._slot == s).astype(np.float32)
        out[..., EXTRA_PENDING_COL_IDX] = cols * is_play
        out[..., EXTRA_PENDING_ROW_IDX] = rows * is_play
        out[..., EXTRA_PENDING_TICKS_IDX] = (
            np.clip(self._ticks_left.astype(np.float32) / max_t, 0.0, 1.0) * active
        )
        return out
