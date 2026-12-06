"""Factorized action space and legality masking for crforge Schema v4 (2,307 discrete actions)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from crforge_env.schema import Schema

ACTION_WAIT = 0
ACTION_PLAY_CARD = 1
ACTION_ABILITY_0 = 2
ACTION_ABILITY_1 = 3
NUM_ACTION_TYPES = 4

HAND_SLOTS = 4
ARENA_COLS = 18
ARENA_ROWS = 32
NUM_TILES = ARENA_COLS * ARENA_ROWS  # 576
ABILITY_SLOTS = 2
FIRST_ABILITY_ACTION = 1 + HAND_SLOTS * NUM_TILES  # 2305
TOTAL_ACTIONS = FIRST_ABILITY_ACTION + ABILITY_SLOTS  # 2307


@dataclass(frozen=True)
class FactorizedMasks:
    """Hierarchical boolean legality masks derived from crforge's flat 2,307-dim action mask."""

    type_mask: np.ndarray  # (..., 4) bool: [WAIT, PLAY_CARD, ABILITY_0, ABILITY_1]
    slot_mask: np.ndarray  # (..., 4) bool: legal hand slots for PLAY_CARD
    tile_mask: np.ndarray  # (..., 4, 576) bool: legal 18x32 tiles per hand slot


class FactorizedActionSpace:
    """Maps between flat crforge action IDs (0..2306) and `(a_type, slot, tile)` tuples."""

    def __init__(
        self,
        *,
        cols: int = ARENA_COLS,
        rows: int = ARENA_ROWS,
        hand_slots: int = HAND_SLOTS,
        ability_slots: int = ABILITY_SLOTS,
    ) -> None:
        self.cols = int(cols)
        self.rows = int(rows)
        self.num_tiles = self.cols * self.rows
        self.hand_slots = int(hand_slots)
        self.ability_slots = int(ability_slots)
        self.first_ability = 1 + self.hand_slots * self.num_tiles
        self.total_actions = self.first_ability + self.ability_slots

    @classmethod
    def from_schema(cls, schema: Schema) -> FactorizedActionSpace:
        """Build from a live crforge Schema instance."""
        return cls(
            cols=schema.cols,
            rows=schema.rows,
            hand_slots=schema.hand_slots,
            ability_slots=schema.ability_slots,
        )

    def tile_to_col_row(self, tile: int) -> tuple[int, int]:
        """Convert flattened tile index (0..575) to `(col, row)` in seat frame."""
        if not 0 <= tile < self.num_tiles:
            raise ValueError(f"tile index {tile} out of range [0, {self.num_tiles})")
        row, col = divmod(int(tile), self.cols)
        return col, row

    def col_row_to_tile(self, col: int, row: int) -> int:
        """Convert `(col, row)` in seat frame to flattened tile index."""
        if not (0 <= col < self.cols and 0 <= row < self.rows):
            raise ValueError(f"tile ({col}, {row}) out of bounds ({self.cols}x{self.rows})")
        return int(row) * self.cols + int(col)

    def encode(self, a_type: int, slot: int = 0, tile: int = 0) -> int:
        """Encode `(a_type, slot, tile)` into a flat crforge action ID."""
        t = int(a_type)
        if t == ACTION_WAIT:
            return 0
        if t == ACTION_PLAY_CARD:
            sl = int(slot)
            tl = int(tile)
            if not (0 <= sl < self.hand_slots and 0 <= tl < self.num_tiles):
                raise ValueError(f"Invalid play coordinates: slot={sl}, tile={tl}")
            return 1 + sl * self.num_tiles + tl
        if t == ACTION_ABILITY_0:
            return self.first_ability
        if t == ACTION_ABILITY_1:
            if self.ability_slots < 2:
                raise ValueError("ABILITY_1 unavailable when ability_slots < 2")
            return self.first_ability + 1
        raise ValueError(f"Invalid action type {a_type}")

    def encode_batch(
        self,
        a_type: np.ndarray,
        slot: np.ndarray,
        tile: np.ndarray,
    ) -> np.ndarray:
        """Vectorized encoding of `(a_type, slot, tile)` arrays into flat int32 crforge actions."""
        t = np.asarray(a_type, dtype=np.int32)
        sl = np.asarray(slot, dtype=np.int32)
        tl = np.asarray(tile, dtype=np.int32)
        out = np.zeros_like(t, dtype=np.int32)
        play_mask = t == ACTION_PLAY_CARD
        out[play_mask] = 1 + sl[play_mask] * self.num_tiles + tl[play_mask]
        out[t == ACTION_ABILITY_0] = self.first_ability
        if self.ability_slots >= 2:
            out[t == ACTION_ABILITY_1] = self.first_ability + 1
        return out

    def decode(self, action_id: int) -> tuple[int, int, int]:
        """Decode a flat crforge action ID into `(a_type, slot, tile)`."""
        act = int(action_id)
        if act == 0:
            return ACTION_WAIT, 0, 0
        if 1 <= act < self.first_ability:
            slot, tile = divmod(act - 1, self.num_tiles)
            return ACTION_PLAY_CARD, int(slot), int(tile)
        if act == self.first_ability:
            return ACTION_ABILITY_0, 0, 0
        if self.ability_slots >= 2 and act == self.first_ability + 1:
            return ACTION_ABILITY_1, 0, 0
        raise ValueError(f"Action ID {act} out of range [0, {self.total_actions})")

    def decode_batch(self, action_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized decoding of flat crforge action IDs into `(a_type, slot, tile)`."""
        acts = np.asarray(action_ids, dtype=np.int32)
        a_type = np.zeros_like(acts, dtype=np.int32)
        slot = np.zeros_like(acts, dtype=np.int32)
        tile = np.zeros_like(acts, dtype=np.int32)

        play_mask = (acts >= 1) & (acts < self.first_ability)
        if np.any(play_mask):
            rel = acts[play_mask] - 1
            a_type[play_mask] = ACTION_PLAY_CARD
            slot[play_mask] = rel // self.num_tiles
            tile[play_mask] = rel % self.num_tiles

        a_type[acts == self.first_ability] = ACTION_ABILITY_0
        if self.ability_slots >= 2:
            a_type[acts == self.first_ability + 1] = ACTION_ABILITY_1
        return a_type, slot, tile

    def factorize_masks(
        self,
        raw_masks: np.ndarray,
        hand_pending: np.ndarray | None = None,
        ability_command_ticks: np.ndarray | None = None,
    ) -> FactorizedMasks:
        """Convert flat `(..., total_actions)` crforge masks into factorized boolean masks."""
        masks = np.asarray(raw_masks, dtype=bool)
        if masks.shape[-1] != self.total_actions:
            raise ValueError(
                f"Expected mask last dimension {self.total_actions}, got {masks.shape[-1]}"
            )
        prefix = masks.shape[:-1]
        tile_mask = masks[..., 1 : self.first_ability].reshape(
            *prefix, self.hand_slots, self.num_tiles
        )
        if hand_pending is not None:
            pending = np.asarray(hand_pending, dtype=bool)
            tile_mask = tile_mask & (~pending[..., None])
        else:
            tile_mask = tile_mask.copy()

        slot_mask = tile_mask.any(axis=-1)
        type_mask = np.zeros((*prefix, NUM_ACTION_TYPES), dtype=bool)
        type_mask[..., ACTION_PLAY_CARD] = slot_mask.any(axis=-1)
        type_mask[..., ACTION_ABILITY_0] = masks[..., self.first_ability]
        if self.ability_slots >= 2:
            type_mask[..., ACTION_ABILITY_1] = masks[..., self.first_ability + 1]
        if ability_command_ticks is not None:
            ab_pend = np.asarray(ability_command_ticks) > 0
            type_mask[..., ACTION_ABILITY_0] &= ~ab_pend[..., 0]
            if self.ability_slots >= 2 and ab_pend.shape[-1] >= 2:
                type_mask[..., ACTION_ABILITY_1] &= ~ab_pend[..., 1]
        has_non_wait = (
            type_mask[..., ACTION_PLAY_CARD]
            | type_mask[..., ACTION_ABILITY_0]
            | type_mask[..., ACTION_ABILITY_1]
        )
        type_mask[..., ACTION_WAIT] = masks[..., 0] | (~has_non_wait)
        return FactorizedMasks(type_mask=type_mask, slot_mask=slot_mask, tile_mask=tile_mask)

    def format_action(self, action_id: int) -> str:
        """Human-readable representation of a crforge action ID."""
        a_type, slot, tile = self.decode(action_id)
        if a_type == ACTION_WAIT:
            return "WAIT"
        if a_type == ACTION_ABILITY_0:
            return "CHAMP_ABILITY_0"
        if a_type == ACTION_ABILITY_1:
            return "CHAMP_ABILITY_1"
        col, row = self.tile_to_col_row(tile)
        return f"PLAY(slot={slot}, col={col}, row={row})"

    def sample_random_legal(
        self,
        raw_masks: np.ndarray,
        rng: np.random.Generator,
        play_prob: float = 0.15,
    ) -> np.ndarray:
        """Sample legal actions across a batch of masks `(B, total_actions)`."""
        masks = np.asarray(raw_masks, dtype=bool)
        single = masks.ndim == 1
        if single:
            masks = masks[None, :]
        batch_size = masks.shape[0]
        actions = np.zeros(batch_size, dtype=np.int32)
        for i in range(batch_size):
            legal = np.flatnonzero(masks[i])
            if len(legal) > 1 and rng.random() < play_prob:
                non_wait = legal[legal != 0]
                if len(non_wait) > 0:
                    actions[i] = int(rng.choice(non_wait))
        return actions[0] if single else actions
