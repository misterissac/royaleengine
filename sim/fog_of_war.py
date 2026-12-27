"""Strict Fog-of-War opponent belief tracker built exclusively from Actor-observable state.

Enforces post-September 29, 2025 Clash Royale cycle rules:
Champion 3-card cycle has been removed; ALL cards (including Champions and Heroes)
follow the standard 4-card cycle (`CYCLE_LENGTH = 4`).
"""

from __future__ import annotations

from collections.abc import Sequence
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
SELF_CYCLE_BASE_DIM = 6


@dataclass(frozen=True)
class SelfCycleBatch:
    """Vectorized Fog-of-War self cycle tensors extracted from a seat's FAIR observation."""

    deck_ids: np.ndarray  # (B, 8) int64, vocab_id + 1 (0 = empty/invalid)
    per_card_features: np.ndarray  # (B, 8, 6) float32 per deck slot:
    # [pos_known, in_hand, is_next, cards_until_hand/4 (0 when unknown), is_pending, evo_prog]
    cards_until_hand: np.ndarray  # (B, 8) int64: exact 0..4 when known, -1 when unknown


@dataclass
class _SelfCycleStreamState:
    last_tick: int
    deck_set: frozenset[int]
    prev_hand: tuple[int, ...]
    prev_next: int
    prev_pending_order: tuple[int, ...]
    played_queue: list[int]


class SelfCycleTracker:
    """Tracks own card cycle distances from strictly Actor-observable FAIR headers.

    Reads ONLY `tick`, `seat`, `deck`, `deck_evolution`, `hand_card`, `hand_pending`,
    `next_card`, `pending_card`, and `pending_ticks`. Never reads `queue` (which
    contains hidden initial queue ordering) or any opponent fields.
    """

    def __init__(
        self,
        schema: Schema,
        evo_need_by_id: np.ndarray | None = None,
    ) -> None:
        self.schema = schema
        self._evo_need_by_id = (
            np.asarray(evo_need_by_id, dtype=np.float32) if evo_need_by_id is not None else None
        )
        self._tick_idx = schema.header["tick"][0]
        self._seat_idx = schema.header["seat"][0]
        self._deck_idx = np.asarray(schema.header["deck"], dtype=np.int64)
        self._deck_evo_idx = np.asarray(schema.header["deck_evolution"], dtype=np.int64)
        self._hand_card_idx = np.asarray(schema.header["hand_card"], dtype=np.int64)
        self._hand_pending_idx = np.asarray(schema.header["hand_pending"], dtype=np.int64)
        self._next_card_idx = schema.header["next_card"][0]
        self._pending_card_idx = np.asarray(schema.header["pending_card"], dtype=np.int64)
        self._pending_ticks_idx = np.asarray(schema.header["pending_ticks"], dtype=np.int64)
        self._states: dict[int, _SelfCycleStreamState] = {}

    def reset_all(self) -> None:
        """Clear all tracked per-stream self cycle histories."""
        self._states.clear()

    def reset_stream(self, stream_id: int) -> None:
        """Clear tracked self cycle history for one stream ID."""
        self._states.pop(int(stream_id), None)

    def snapshot_stream(self, stream_id: int) -> _SelfCycleStreamState | None:
        """Return a defensive copy of one stream's tracked cycle state (or None if unset)."""
        st = self._states.get(int(stream_id))
        if st is None:
            return None
        return _SelfCycleStreamState(
            last_tick=st.last_tick,
            deck_set=st.deck_set,
            prev_hand=st.prev_hand,
            prev_next=st.prev_next,
            prev_pending_order=st.prev_pending_order,
            played_queue=list(st.played_queue),
        )

    def seed_streams(
        self, stream_ids: Sequence[int], state: _SelfCycleStreamState | None
    ) -> None:
        """Populate multiple stream IDs with isolated copies of `state` (or reset if None)."""
        for sid in stream_ids:
            sid_i = int(sid)
            if state is None:
                self._states.pop(sid_i, None)
            else:
                self._states[sid_i] = _SelfCycleStreamState(
                    last_tick=state.last_tick,
                    deck_set=state.deck_set,
                    prev_hand=state.prev_hand,
                    prev_next=state.prev_next,
                    prev_pending_order=state.prev_pending_order,
                    played_queue=list(state.played_queue),
                )

    def extract_and_step(
        self,
        seat_obs: np.ndarray,
        *,
        stream_ids: Sequence[int] | np.ndarray | None = None,
    ) -> SelfCycleBatch:
        """Update per-stream cycle state and extract `(B, 8, 6)` self cycle features."""
        obs = np.asarray(seat_obs, dtype=np.int32)
        if obs.ndim == 1:
            obs = obs[None, :]
        bsz = obs.shape[0]
        if stream_ids is not None and len(stream_ids) != bsz:
            raise ValueError(
                f"Expected stream_ids length {bsz}, got {len(stream_ids)}"
            )

        deck_ids = np.zeros((bsz, DECK_SIZE), dtype=np.int64)
        per_card_features = np.zeros((bsz, DECK_SIZE, SELF_CYCLE_BASE_DIM), dtype=np.float32)
        cards_until_hand = np.full((bsz, DECK_SIZE), -1, dtype=np.int64)

        n_pending_rows = len(self._pending_card_idx)
        evo_need_len = int(len(self._evo_need_by_id)) if self._evo_need_by_id is not None else 0

        for b in range(bsz):
            key = (
                int(stream_ids[b])
                if stream_ids is not None
                else -(b * 2 + int(obs[b, self._seat_idx]) + 1)
            )
            cur_tick = int(obs[b, self._tick_idx])
            cur_deck = tuple(int(x) for x in obs[b, self._deck_idx])
            cur_hand = tuple(int(x) for x in obs[b, self._hand_card_idx])
            cur_hand_pending = tuple(int(x) for x in obs[b, self._hand_pending_idx])
            cur_next = int(obs[b, self._next_card_idx])
            cur_deck_evo = obs[b, self._deck_evo_idx]

            pend_rows = [
                (int(obs[b, self._pending_ticks_idx[r]]), r, int(obs[b, self._pending_card_idx[r]]))
                for r in range(n_pending_rows)
                if int(obs[b, self._pending_card_idx[r]]) >= 0
            ]
            pend_rows.sort(key=lambda item: (item[0], item[1]))
            cur_pending_order = tuple(item[2] for item in pend_rows)

            cur_deck_set = frozenset(c for c in cur_deck if c >= 0)
            state = self._states.get(key)
            if (
                state is None
                or cur_tick <= 1
                or cur_tick < state.last_tick
                or cur_deck_set != state.deck_set
            ):
                state = _SelfCycleStreamState(
                    last_tick=cur_tick,
                    deck_set=cur_deck_set,
                    prev_hand=cur_hand,
                    prev_next=cur_next,
                    prev_pending_order=cur_pending_order,
                    played_queue=[],
                )
                self._states[key] = state
            elif (
                cur_tick == state.last_tick
                and cur_hand == state.prev_hand
                and cur_next == state.prev_next
            ):
                state.prev_pending_order = cur_pending_order
            else:
                cur_hand_set = {c for c in cur_hand if c >= 0}
                n_empty = sum(1 for c in cur_hand if c < 0)
                departed_slots: list[tuple[int, int]] = []
                seen_dep: set[int] = set()
                for sl, c in enumerate(state.prev_hand):
                    if c >= 0 and c not in cur_hand_set and c not in seen_dep:
                        departed_slots.append((sl, c))
                        seen_dep.add(c)
                if len(departed_slots) > 1:
                    order_map = {c: idx for idx, c in enumerate(state.prev_pending_order)}
                    n_po = len(state.prev_pending_order)
                    departed_slots.sort(
                        key=lambda item: order_map.get(item[1], n_po + item[0])
                    )
                for _, c in departed_slots:
                    if c in state.played_queue:
                        state.played_queue = [x for x in state.played_queue if x != c]
                    state.played_queue.append(c)
                if cur_hand_set:
                    state.played_queue = [x for x in state.played_queue if x not in cur_hand_set]
                max_keep = CYCLE_LENGTH + n_empty
                if len(state.played_queue) > max_keep:
                    state.played_queue = state.played_queue[-max_keep:]
                state.last_tick = cur_tick
                state.prev_hand = cur_hand
                state.prev_next = cur_next
                state.prev_pending_order = cur_pending_order

            in_hand_set = {c for c in cur_hand if c >= 0}
            n_empty = sum(1 for c in cur_hand if c < 0)
            pending_set = {
                cur_hand[sl]
                for sl in range(len(cur_hand))
                if cur_hand[sl] >= 0 and cur_hand_pending[sl] > 0
            }

            dist_map: dict[int, int] = {}
            for c in in_hand_set:
                dist_map[c] = 0
            q_len = len(state.played_queue)
            for idx, c in enumerate(state.played_queue):
                plays_after = (q_len - 1) - idx
                dist_map[c] = max(0, CYCLE_LENGTH - plays_after)
            if cur_next >= 0 and cur_next not in in_hand_set:
                dist_map[cur_next] = max(0, 1 - n_empty)

            if (
                len(cur_deck_set) == DECK_SIZE
                and (len(in_hand_set) + n_empty) == 4
                and cur_next >= 0
            ):
                unassigned = [c for c in cur_deck_set if c not in dist_map]
                if len(unassigned) == 1:
                    used_q = {
                        d
                        for c, d in dist_map.items()
                        if c not in in_hand_set and 1 <= d <= CYCLE_LENGTH
                    }
                    missing = [d for d in range(1, CYCLE_LENGTH + 1) if d not in used_q]
                    if len(missing) == 1:
                        dist_map[unassigned[0]] = missing[0]

            for j in range(DECK_SIZE):
                vid = cur_deck[j]
                if vid < 0:
                    continue
                emb_id = vid + 1
                deck_ids[b, j] = emb_id
                in_hand = 1.0 if vid in in_hand_set else 0.0
                is_next = 1.0 if (cur_next >= 0 and vid == cur_next) else 0.0
                is_pending = 1.0 if vid in pending_set else 0.0

                evo_prog = 0.0
                if self._evo_need_by_id is not None and 0 <= emb_id < evo_need_len:
                    need = float(self._evo_need_by_id[emb_id])
                    done = float(cur_deck_evo[j])
                    if need > 0.0 and done >= 0.0:
                        evo_prog = float(np.clip(done / max(need, 1.0), 0.0, 1.0))

                cuh = dist_map.get(vid, -1)
                if cuh >= 0:
                    cards_until_hand[b, j] = cuh
                    pos_known = 1.0
                    cuh_norm = float(cuh) / float(CYCLE_LENGTH)
                else:
                    pos_known = 0.0
                    cuh_norm = 0.0

                per_card_features[b, j] = (
                    pos_known,
                    in_hand,
                    is_next,
                    cuh_norm,
                    is_pending,
                    evo_prog,
                )

        return SelfCycleBatch(
            deck_ids=deck_ids,
            per_card_features=per_card_features,
            cards_until_hand=cards_until_hand,
        )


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
