"""Potential-based reward shaping with elixir-leak and premature King-activation penalties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from crforge_env.schema import Schema


@dataclass
class RewardConfig:
    """Hyperparameters for zero-sum potential-based shaping (annealed to 0 in Phase 3)."""

    beta_hp: float = 0.20
    lambda_leak: float = 0.005
    lambda_overflow_personal: float = 0.0
    lambda_overflow_unilateral: float = 0.0
    overflow_grace_elixir: float = 0.0
    lambda_king: float = 0.15
    lambda_stall: float = 0.02
    lambda_high_elixir_wait: float = 0.0
    lambda_ab_retrigger: float = 0.0
    lambda_early_heavy_open: float = 0.0
    draw_tiebreak_coef: float = 0.05
    alpha_stage: float = 1.0
    potential_mode: str = "legacy"


def tower_hp_potential(
    schema: Schema,
    seat_obs: np.ndarray,
    *,
    mode: str = "legacy",
) -> np.ndarray:
    """Compute weighted normalized tower HP potential Phi_HP(s) in [-1, 1].

    Supports inputs of shape `(seat_ints,)`, `(N, seat_ints)`, or `(N, 2, seat_ints)`.
    - ``mode='legacy'``: 0.35*(L+R) + 0.15*min(L,R) + 0.15*K.
    - ``mode='hp_point_weighted'``: urgency-annealed tiebreaker weighting shifting weight from
      split Princess HP toward `min(L, R)` as the match enters late-game / overtime.
    """
    obs = np.asarray(seat_obs, dtype=np.int32)
    orig_ndim = obs.ndim
    if orig_ndim == 1:
        obs = obs[None, :]

    def _ratio(hp_name: str, max_name: str) -> np.ndarray:
        hp = np.maximum(0.0, obs[..., schema.header[hp_name][0]].astype(np.float32))
        mhp = np.maximum(1.0, obs[..., schema.header[max_name][0]].astype(np.float32))
        return np.clip(hp / mhp, 0.0, 1.0)

    own_k = _ratio("own_king_hp", "own_king_max_hp")
    own_l = _ratio("own_left_hp", "own_left_max_hp")
    own_r = _ratio("own_right_hp", "own_right_max_hp")
    en_k = _ratio("enemy_king_hp", "enemy_king_max_hp")
    en_l = _ratio("enemy_left_hp", "enemy_left_max_hp")
    en_r = _ratio("enemy_right_hp", "enemy_right_max_hp")

    mode_norm = str(mode).strip().lower()
    if mode_norm == "legacy":
        w_p: float | np.ndarray = 0.35
        w_min: float | np.ndarray = 0.15
        w_k = 0.15
    elif mode_norm == "hp_point_weighted":
        time_ms = obs[..., schema.header["time_ms"][0]].astype(np.float32)
        overtime = obs[..., schema.header["overtime"][0]] > 0
        urgency = np.where(overtime, np.float32(1.0), np.clip(time_ms / 180_000.0, 0.0, 1.0))
        w_p = np.float32(0.30) - np.float32(0.10) * urgency
        w_min = np.float32(0.25) + np.float32(0.20) * urgency
        w_k = 0.15
    else:
        raise ValueError(f"Unknown tower_hp_potential mode: {mode!r}")

    own_score = w_p * (own_l + own_r) + w_min * np.minimum(own_l, own_r) + w_k * own_k
    en_score = w_p * (en_l + en_r) + w_min * np.minimum(en_l, en_r) + w_k * en_k
    phi = (own_score - en_score).astype(np.float32)
    return phi[0] if orig_ndim == 1 else phi


class RewardShaper:
    """Stateful potential-based reward shaper handling autoresets, King activation, and leaks."""

    def __init__(
        self,
        schema: Schema,
        num_envs: int,
        config: RewardConfig | None = None,
    ) -> None:
        self.schema = schema
        self.num_envs = int(num_envs)
        self.config = config or RewardConfig()
        self.alpha_stage = float(self.config.alpha_stage)

        self._tick_idx = schema.header["tick"][0]
        self._result_idx = schema.header["result"][0]
        self._result_draw = schema.results["draw"]

        self._en_left_hp_idx = schema.header["enemy_left_hp"][0]
        self._en_right_hp_idx = schema.header["enemy_right_hp"][0]
        self._en_king_hp_idx = schema.header["enemy_king_hp"][0]
        self._en_king_max_idx = schema.header["enemy_king_max_hp"][0]

        self._ent_count_idx = schema.header["entity_count"][0]
        self._ent_start = schema.header_ints
        self._ent_ints = schema.entity_ints
        self._max_ent = schema.max_entities
        self._e_kind = schema.entity["kind"]
        self._e_side = schema.entity["side"]
        self._e_flags = schema.entity["flags"]
        self._kind_tower = schema.kinds["tower"]
        self._flag_king = schema.flags["king"]
        self._flag_awake = schema.flags["awake"]

        self._prev_phi = np.zeros((self.num_envs, 2), dtype=np.float32)
        self._prev_en_king_awake = np.zeros((self.num_envs, 2), dtype=bool)
        self._king_penalized = np.zeros((self.num_envs, 2), dtype=bool)
        self._cum_leaked = np.zeros((self.num_envs, 2), dtype=np.float32)

    def set_alpha(self, alpha: float) -> None:
        """Update shaping multiplier `alpha_stage` in `[0.0, 1.0]`."""
        self.alpha_stage = float(np.clip(alpha, 0.0, 1.0))

    def linear_anneal_alpha(
        self,
        step: int,
        start_step: int,
        end_step: int,
        *,
        start_alpha: float = 1.0,
        end_alpha: float = 0.0,
    ) -> float:
        """Linearly anneal `alpha_stage` between `start_step` and `end_step`."""
        if step <= start_step:
            alpha = start_alpha
        elif step >= end_step or end_step <= start_step:
            alpha = end_alpha
        else:
            frac = float(step - start_step) / float(end_step - start_step)
            alpha = start_alpha + frac * (end_alpha - start_alpha)
        self.set_alpha(alpha)
        return self.alpha_stage

    def _enemy_king_awake_flags(
        self, obs: np.ndarray, active_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Return `(N, 2)` bool indicating whether enemy King is awake (False at tick < 2)."""
        out = np.zeros((self.num_envs, 2), dtype=bool)
        for i in range(self.num_envs):
            for seat in (0, 1):
                if active_mask is not None and not bool(active_mask[i, seat]):
                    continue
                tick = int(obs[i, seat, self._tick_idx])
                if tick < 2:
                    continue
                n_ent = min(int(obs[i, seat, self._ent_count_idx]), self._max_ent)
                if n_ent <= 0:
                    continue
                rows = obs[
                    i, seat, self._ent_start : self._ent_start + n_ent * self._ent_ints
                ].reshape(n_ent, self._ent_ints)
                # Towers are emitted at the head of entity rows; scan head first, fallback to rest
                head_n = min(n_ent, 8)
                chunks = (rows[:head_n], rows[head_n:]) if n_ent > head_n else (rows,)
                for chunk in chunks:
                    mask = (
                        (chunk[:, self._e_kind] == self._kind_tower)
                        & (chunk[:, self._e_side] == 1)
                        & ((chunk[:, self._e_flags] & self._flag_king) != 0)
                    )
                    if np.any(mask):
                        out[i, seat] = bool(chunk[mask, self._e_flags][0] & self._flag_awake)
                        break
        return out

    def reset(self, obs: np.ndarray) -> None:
        """Initialize potential and King-activation trackers from reset obs `(N, 2, ...)`."""
        self._prev_phi = tower_hp_potential(
            self.schema, obs, mode=self.config.potential_mode
        )
        self._prev_en_king_awake.fill(False)
        self._king_penalized.fill(False)
        self._cum_leaked.fill(0.0)

    def step(
        self,
        next_obs: np.ndarray,
        env_rewards: np.ndarray,
        dones: np.ndarray,
        truncated: np.ndarray,
        faults: np.ndarray,
        reset_flags: np.ndarray,
        elixir_leaked: np.ndarray,
        inactivity_stall: np.ndarray | None = None,
        high_elixir_wait: np.ndarray | None = None,
        ab_retrigger: np.ndarray | None = None,
        early_heavy_open: np.ndarray | None = None,
        unilateral_elixir_leaked: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute shaped rewards `(N, 2)` float32 and diagnostic components."""
        cur_phi = tower_hp_potential(
            self.schema, next_obs, mode=self.config.potential_mode
        )

        invalid = (
            np.asarray(reset_flags, dtype=bool)
            | np.asarray(truncated, dtype=bool)
            | (np.asarray(faults) != 0)
        )
        valid_2 = (~invalid)[:, None]

        # Potential delta
        phi_delta = np.where(valid_2, cur_phi - self._prev_phi, 0.0)

        # Premature enemy King activation: enemy King damaged or awoken while both Princesses stand
        ticks = next_obs[:, :, self._tick_idx]
        both_princess_up = (next_obs[:, :, self._en_left_hp_idx] > 0) & (
            next_obs[:, :, self._en_right_hp_idx] > 0
        )
        king_damaged = (
            next_obs[:, :, self._en_king_hp_idx] < next_obs[:, :, self._en_king_max_idx]
        )
        active_mask = (
            valid_2 & (ticks >= 2) & (~self._king_penalized) & both_princess_up & (~king_damaged)
        )
        cur_en_king_awake = (
            self._enemy_king_awake_flags(next_obs, active_mask)
            if np.any(active_mask)
            else np.zeros((self.num_envs, 2), dtype=bool)
        )
        king_awoken = (~self._prev_en_king_awake) & cur_en_king_awake
        premature_king = (
            valid_2
            & (ticks >= 2)
            & (~self._king_penalized)
            & both_princess_up
            & (king_damaged | king_awoken)
        )
        self._king_penalized |= premature_king

        leaked = np.where(valid_2, np.asarray(elixir_leaked, dtype=np.float32), 0.0)
        prev_cum = self._cum_leaked
        new_cum = prev_cum + leaked
        grace = max(0.0, float(self.config.overflow_grace_elixir))
        personal_overflow = (
            np.maximum(0.0, new_cum - grace) - np.maximum(0.0, prev_cum - grace)
        ).astype(np.float32)
        self._cum_leaked = new_cum
        unilat = (
            np.where(valid_2, np.asarray(unilateral_elixir_leaked, dtype=np.float32), 0.0)
            if unilateral_elixir_leaked is not None
            else np.zeros((self.num_envs, 2), dtype=np.float32)
        )
        stall = (
            np.where(valid_2, np.asarray(inactivity_stall, dtype=np.float32), 0.0)
            if inactivity_stall is not None
            else np.zeros((self.num_envs, 2), dtype=np.float32)
        )
        hew = (
            np.where(valid_2, np.asarray(high_elixir_wait, dtype=np.float32), 0.0)
            if high_elixir_wait is not None
            else np.zeros((self.num_envs, 2), dtype=np.float32)
        )
        ab_ret = (
            np.where(valid_2, np.asarray(ab_retrigger, dtype=np.float32), 0.0)
            if ab_retrigger is not None
            else np.zeros((self.num_envs, 2), dtype=np.float32)
        )
        eho = (
            np.where(valid_2, np.asarray(early_heavy_open, dtype=np.float32), 0.0)
            if early_heavy_open is not None
            else np.zeros((self.num_envs, 2), dtype=np.float32)
        )

        # Terminal draw tiebreak based on HP potential
        is_draw = (
            np.asarray(dones, dtype=bool)[:, None]
            & valid_2
            & (next_obs[:, :, self._result_idx] == self._result_draw)
        )
        r_term = np.asarray(env_rewards, dtype=np.float32).copy()
        r_term = np.where(invalid[:, None], 0.0, r_term)
        r_term = np.where(is_draw, r_term + self.config.draw_tiebreak_coef * cur_phi, r_term)

        shaping = self.alpha_stage * (
            self.config.beta_hp * phi_delta
            - self.config.lambda_leak * leaked
            - self.config.lambda_overflow_personal * personal_overflow
            - self.config.lambda_overflow_unilateral * unilat
            - self.config.lambda_king * premature_king.astype(np.float32)
            - self.config.lambda_stall * stall
            - self.config.lambda_high_elixir_wait * hew
            - self.config.lambda_ab_retrigger * ab_ret
            - self.config.lambda_early_heavy_open * eho
        )
        total = (r_term + shaping).astype(np.float32)

        # Update trackers; clear state on reset_flags
        self._prev_phi = cur_phi
        self._prev_en_king_awake = cur_en_king_awake
        rf = np.asarray(reset_flags, dtype=bool)
        if np.any(rf):
            self._prev_en_king_awake[rf] = False
            self._king_penalized[rf] = False
            self._cum_leaked[rf] = 0.0

        return total, {
            "phi_delta": phi_delta,
            "premature_king": premature_king,
            "leaked": leaked,
            "personal_overflow": personal_overflow,
            "unilateral_overflow": unilat,
            "high_elixir_wait": hew,
            "ab_retrigger": ab_ret,
            "early_heavy_open": eho,
            "shaping": shaping,
        }
