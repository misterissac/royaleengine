"""Strict Fog-of-War opponent belief tracker built exclusively from Actor-observable state.

Enforces post-September 29, 2025 Clash Royale cycle rules:
Champion 3-card cycle has been removed; ALL cards (including Champions and Heroes)
follow the standard 4-card cycle (`CYCLE_LENGTH = 4`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from crforge_env.schema import Schema

CYCLE_LENGTH = 4
DECK_SIZE = 8
MAX_PLAY_RING = 8
MAX_TICKS_NORM = 600.0  # 30 seconds at 20 Hz
MAX_PLAY_COUNT_NORM = 50.0


@dataclass(frozen=True)
class OpponentBeliefBatch:
    """Vectorized Fog-of-War opponent belief tensors extracted from a seat's FAIR observation."""

    seen_ids: np.ndarray  # (B, 8) int64, vocab_id + 1 (0 = unseen)
    scalars: np.ndarray  # (B, 3) float32: [enemy_elixir/10, seen_count/8, play_count/50]
    per_seen_features: np.ndarray  # (B, 8, 5) float32 per enemy_seen slot:
    # [is_seen, likely_in_hand (4-card cycle), cards_until_hand/4, ticks_norm, evo_prog]
    cards_until_hand: np.ndarray  # (B, 8) int64: exact 0..4 for seen cards, -1 for unseen


class OpponentBeliefTracker:
    """Extracts legal opponent elixir, card cycle (strict 4-card cycle), and evo progress.

    Reads ONLY from a seat's own FAIR `crforge` observation headers (`enemy_elixir`,
    `enemy_seen`, `enemy_play_*`, `enemy_seen_evolution*`) and never accesses hidden
    opponent observations.
    """

    def __init__(self, schema: Schema) -> None:
        self.schema = schema
        self._elixir_scale = float(schema.scales.get("elixir_scale", 10_000))
        self._enemy_elixir_idx = schema.header["enemy_elixir"][0]
        self._enemy_play_count_idx = schema.header["enemy_play_count"][0]
        self._enemy_seen_idx = np.asarray(schema.header["enemy_seen"], dtype=np.int64)
        self._enemy_play_card_idx = np.asarray(schema.header["enemy_play_card"], dtype=np.int64)
        self._enemy_play_ticks_idx = np.asarray(schema.header["enemy_play_ticks"], dtype=np.int64)
        self._enemy_play_kind_idx = np.asarray(schema.header["enemy_play_kind"], dtype=np.int64)
        self._enemy_evo_idx = np.asarray(schema.header["enemy_seen_evolution"], dtype=np.int64)
        self._enemy_evo_need_idx = np.asarray(
            schema.header["enemy_seen_evolution_need"], dtype=np.int64
        )

    def extract_batch(self, seat_obs: np.ndarray) -> OpponentBeliefBatch:
        """Vectorized extraction from a `(B, seat_ints)` or `(seat_ints,)` FAIR observation."""
        obs = np.asarray(seat_obs, dtype=np.int32)
        if obs.ndim == 1:
            obs = obs[None, :]
        bsz = obs.shape[0]

        enemy_elixir = np.clip(
            obs[:, self._enemy_elixir_idx].astype(np.float32) / self._elixir_scale, 0.0, 10.0
        )
        play_count = np.maximum(0, obs[:, self._enemy_play_count_idx]).astype(np.float32)

        seen_raw = obs[:, self._enemy_seen_idx]  # (B, 8), -1 if unseen
        is_seen = seen_raw >= 0
        seen_ids = np.where(is_seen, seen_raw.astype(np.int64) + 1, 0)

        play_cards = obs[:, self._enemy_play_card_idx]  # (B, 8), newest first
        play_ticks = obs[:, self._enemy_play_ticks_idx]  # (B, 8)
        play_kinds = obs[:, self._enemy_play_kind_idx]  # (B, 8), 0=none
        valid_play = play_kinds != 0  # (B, 8), includes unrevealed tunnels!

        # Prefix sum of valid plays before each ring-buffer position p (p=0 -> 0 plays since)
        # Note: valid_play[:, p] == True means row p holds an actual play.
        plays_before = np.cumsum(valid_play.astype(np.int32), axis=1) - valid_play.astype(np.int32)

        # Match each seen card j in 0..7 against ring buffer p in 0..7 (smallest p = most recent)
        match = (
            is_seen[:, :, None]
            & valid_play[:, None, :]
            & (seen_raw[:, :, None] == play_cards[:, None, :])
        )  # (B, 8, 8)
        has_recent = match.any(axis=2)  # (B, 8)
        first_pos = np.argmax(match, axis=2)  # (B, 8), 0 when no match

        batch_idx = np.arange(bsz)[:, None]
        matched_other_plays = plays_before[batch_idx, first_pos]
        matched_ticks = play_ticks[batch_idx, first_pos].astype(np.float32)

        # If seen earlier in match but pushed past the 8-row play ring, at least 8 plays occurred
        other_plays_since = np.where(has_recent, matched_other_plays, MAX_PLAY_RING)
        other_plays_since = np.where(is_seen, other_plays_since, 0)

        # Universal 4-card cycle (post-Sept 2025: NO 3-card Champion cycle)
        cards_until_hand_int = np.where(
            is_seen, np.maximum(0, CYCLE_LENGTH - other_plays_since), -1
        ).astype(np.int64)
        cards_until_hand = np.where(
            is_seen, np.maximum(0, CYCLE_LENGTH - other_plays_since), CYCLE_LENGTH
        ).astype(np.float32)
        likely_in_hand = np.where(
            is_seen & (other_plays_since >= CYCLE_LENGTH), 1.0, 0.0
        ).astype(np.float32)

        ticks_since = np.where(has_recent, np.maximum(0.0, matched_ticks), MAX_TICKS_NORM)
        ticks_since_norm = np.where(
            is_seen, np.clip(ticks_since / MAX_TICKS_NORM, 0.0, 1.0), 0.0
        ).astype(np.float32)

        evo_done = obs[:, self._enemy_evo_idx].astype(np.float32)
        evo_need = obs[:, self._enemy_evo_need_idx].astype(np.float32)
        evo_valid = is_seen & (evo_need > 0.0) & (evo_done >= 0.0)
        evo_progress = np.where(
            evo_valid, np.clip(evo_done / np.maximum(evo_need, 1.0), 0.0, 1.0), 0.0
        ).astype(np.float32)

        per_seen = np.stack(
            [
                is_seen.astype(np.float32),
                likely_in_hand,
                cards_until_hand / float(CYCLE_LENGTH),
                ticks_since_norm,
                evo_progress,
            ],
            axis=-1,
        )  # (B, 8, 5)

        num_seen = is_seen.sum(axis=1).astype(np.float32)
        scalars = np.stack(
            [
                enemy_elixir / 10.0,
                num_seen / float(DECK_SIZE),
                np.clip(play_count / MAX_PLAY_COUNT_NORM, 0.0, 1.0),
            ],
            axis=-1,
        ).astype(np.float32)

        return OpponentBeliefBatch(
            seen_ids=seen_ids,
            scalars=scalars,
            per_seen_features=per_seen,
            cards_until_hand=cards_until_hand_int,
        )
