"""Vectorized CTDE observation encoder for crforge Schema v4.

Produces strictly Actor-observable inputs (spatial `(B, 24, 32, 18)` + vocab ID maps +
`(B, 110)` global/hand-summary/dual-ability/FoW-scalar vectors + `(B, 8, 10)` per-seen
enemy card cycle metadata) and optional Critic-only privileged opponent inputs (`(B, 81)`
scalars + opponent card IDs + opponent-tier one-hot) for training.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from sim.action_space import (
    ARENA_COLS,
    ARENA_ROWS,
    HAND_SLOTS,
    FactorizedActionSpace,
)
from sim.delay_wrapper import EXTRA_PENDING_DIM
from sim.fog_of_war import (
    CYCLE_LENGTH,
    SELF_CYCLE_BASE_DIM,
    OpponentBeliefTracker,
    SelfCycleTracker,
)

from .card_stats import CardStatsTable, hero_or_evo_base_name
from .tower_troop import TowerResourceTracker, TowerTroopRegistry

if TYPE_CHECKING:
    from crforge_env.schema import Schema

ENCODER_VERSION = "v3.0"
ENCODER_VERSION_V31 = "v3.1"
GRID_BASE_CHANNELS = 24
HAND_META_DIM = 6
CORE_GLOBAL_CTX_DIM = 19
HAND_SUMMARY_OFFSET = CORE_GLOBAL_CTX_DIM  # 19
HAND_SUMMARY_DIM = 2 * HAND_META_DIM + 2  # 14
NATIVE_PENDING_OFFSET = HAND_SUMMARY_OFFSET + HAND_SUMMARY_DIM  # 33
NATIVE_PENDING_DIM = 16
EXTRA_PENDING_OFFSET = NATIVE_PENDING_OFFSET + NATIVE_PENDING_DIM  # 49
ABILITY_STATE_NUM_CLASSES = 15  # crforge ChampionController.STATE_NAMES (0..14)
ABILITY_SLOT_DIM = 8 + ABILITY_STATE_NUM_CLASSES  # 23
ABILITY_CTX_START = EXTRA_PENDING_OFFSET + EXTRA_PENDING_DIM  # 61
ABILITY_CTX_DIM = 2 * ABILITY_SLOT_DIM  # 46
ABILITY_CTX_END = ABILITY_CTX_START + ABILITY_CTX_DIM  # 107
BELIEF_OFFSET = ABILITY_CTX_END  # 107
BELIEF_DIM = 3
GLOBAL_SCALAR_DIM = BELIEF_OFFSET + BELIEF_DIM  # 110
ENEMY_SEEN_META_DIM = 5 + (CYCLE_LENGTH + 1)  # 10: 5 base + 5-way one-hot(cards_until_hand)
SELF_CYCLE_META_DIM = SELF_CYCLE_BASE_DIM + (CYCLE_LENGTH + 1)  # 11: 6 base + 5-way one-hot(cuh)

PRIV_PENDING_OFFSET = 20
PRIV_ABILITY_OFFSET = 36
PRIV_ABILITY_SLOT_DIM = 5 + ABILITY_STATE_NUM_CLASSES  # 20
PRIV_ABILITY_DIM = 2 * PRIV_ABILITY_SLOT_DIM  # 40
OPP_TIER_OFFSET = PRIV_ABILITY_OFFSET + PRIV_ABILITY_DIM  # 76
OPP_TIER_DIM = 5
PRIV_SCALAR_DIM = OPP_TIER_OFFSET + OPP_TIER_DIM  # 81

OPP_TIER_INDEX: dict[str, int] = {
    "random": 0,
    "wait": 0,
    "scripted": 1,
    "search_d0": 2,
    "search_d1": 2,
    "everlight": 3,
    "self": 4,
    "self_snapshot": 4,
    "multi_deck": 4,
    "exploiter": 4,
}


def encode_opp_tier(kind: str) -> int:
    """Map opponent name to tier index (0 random/wait..4 self)."""
    return OPP_TIER_INDEX.get(str(kind), 4)


def _one_hot_ability_state(ab_state: np.ndarray) -> np.ndarray:
    """One-hot encode `(B, 2)` ChampionController ability_state codes (`0..14`) to `(B, 2, 15)`."""
    raw = np.asarray(ab_state, dtype=np.int64)
    bsz, n_slots = raw.shape
    out = np.zeros((bsz, n_slots, ABILITY_STATE_NUM_CLASSES), dtype=np.float32)
    safe = np.where((raw >= 0) & (raw < ABILITY_STATE_NUM_CLASSES), raw, 0)
    b_idx = np.arange(bsz)[:, None]
    s_idx = np.arange(n_slots)[None, :]
    out[b_idx, s_idx, safe] = 1.0
    return out


@dataclass
class EncoderBatch:
    """NumPy batch ready to convert to PyTorch tensors or ONNX inputs."""

    # Actor-observable spatial inputs
    grid_base: np.ndarray  # (B, 24, 32, 18) float32
    grid_friendly_ids: np.ndarray  # (B, 32, 18) int64 (vocab_id + 1, 0=none)
    grid_enemy_ids: np.ndarray  # (B, 32, 18) int64 (vocab_id + 1, 0=none)

    # Actor-observable global & card ID inputs
    global_scalars: np.ndarray  # (B, 110) float32
    hand_meta: np.ndarray  # (B, 4, 6) float32
    hand_ids: np.ndarray  # (B, 4) int64
    next_id: np.ndarray  # (B,) int64
    queue_ids: np.ndarray  # (B, 4) int64
    ability_champ_ids: np.ndarray  # (B, 2) int64
    enemy_seen_ids: np.ndarray  # (B, 8) int64
    enemy_seen_meta: np.ndarray  # (B, 8, 10) float32
    self_cycle_ids: np.ndarray  # (B, 8) int64
    self_cycle_meta: np.ndarray  # (B, 8, 11) float32

    # Action factorized masks
    type_mask: np.ndarray  # (B, 4) bool
    slot_mask: np.ndarray  # (B, 4) bool
    tile_mask: np.ndarray  # (B, 4, 576) bool

    # Critic-only privileged inputs (None during inference)
    priv_scalars: np.ndarray | None = None  # (B, 81) float32
    priv_hand_ids: np.ndarray | None = None  # (B, 4) int64
    priv_next_id: np.ndarray | None = None  # (B,) int64
    priv_queue_ids: np.ndarray | None = None  # (B, 4) int64
    priv_deck_ids: np.ndarray | None = None  # (B, 8) int64
    priv_ability_ids: np.ndarray | None = None  # (B, 2) int64

    # Simulator-agnostic v3.1 Tower-Troop inputs (None when enable_tower_troop_obs=False)
    tower_archetype_ids: np.ndarray | None = None  # (B, 2) int64
    tower_spec_stats: np.ndarray | None = None  # (B, 2, 11) float32
    tower_princess_dyn: np.ndarray | None = None  # (B, 4, 12) float32
    tower_king_dyn: np.ndarray | None = None  # (B, 2, 9) float32
    tower_spatial: np.ndarray | None = None  # (B, 4, 32, 18) float32

    def to_torch(self, device) -> dict[str, object]:
        """Convert arrays into PyTorch tensors on `device`."""
        import torch

        out: dict[str, object] = {
            "grid_base": torch.from_numpy(self.grid_base).to(device),
            "grid_friendly_ids": torch.from_numpy(self.grid_friendly_ids).to(device),
            "grid_enemy_ids": torch.from_numpy(self.grid_enemy_ids).to(device),
            "global_scalars": torch.from_numpy(self.global_scalars).to(device),
            "hand_meta": torch.from_numpy(self.hand_meta).to(device),
            "hand_ids": torch.from_numpy(self.hand_ids).to(device),
            "next_id": torch.from_numpy(self.next_id).to(device),
            "queue_ids": torch.from_numpy(self.queue_ids).to(device),
            "ability_champ_ids": torch.from_numpy(self.ability_champ_ids).to(device),
            "enemy_seen_ids": torch.from_numpy(self.enemy_seen_ids).to(device),
            "enemy_seen_meta": torch.from_numpy(self.enemy_seen_meta).to(device),
            "self_cycle_ids": torch.from_numpy(self.self_cycle_ids).to(device),
            "self_cycle_meta": torch.from_numpy(self.self_cycle_meta).to(device),
            "type_mask": torch.from_numpy(self.type_mask).to(device),
            "slot_mask": torch.from_numpy(self.slot_mask).to(device),
            "tile_mask": torch.from_numpy(self.tile_mask).to(device),
        }
        if self.priv_scalars is not None:
            out["priv_scalars"] = torch.from_numpy(self.priv_scalars).to(device)
            out["priv_hand_ids"] = torch.from_numpy(self.priv_hand_ids).to(device)
            out["priv_next_id"] = torch.from_numpy(self.priv_next_id).to(device)
            out["priv_queue_ids"] = torch.from_numpy(self.priv_queue_ids).to(device)
            out["priv_deck_ids"] = torch.from_numpy(self.priv_deck_ids).to(device)
            out["priv_ability_ids"] = torch.from_numpy(self.priv_ability_ids).to(device)
        if self.tower_archetype_ids is not None:
            out["tower_archetype_ids"] = torch.from_numpy(self.tower_archetype_ids).to(device)
            out["tower_spec_stats"] = torch.from_numpy(self.tower_spec_stats).to(device)
            out["tower_princess_dyn"] = torch.from_numpy(self.tower_princess_dyn).to(device)
            out["tower_king_dyn"] = torch.from_numpy(self.tower_king_dyn).to(device)
            out["tower_spatial"] = torch.from_numpy(self.tower_spatial).to(device)
        return out


class ObsEncoder:
    """Vectorized encoder mapping crforge Schema v4 observations to CTDE neural inputs."""

    def __init__(
        self,
        schema: Schema,
        vocab_names: Sequence[str],
        card_stats: CardStatsTable,
        *,
        enable_tower_troop_obs: bool = False,
        exact_gauge_dropout_p: float = 0.0,
        gauge_mask_dropout_p: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.schema = schema
        self.vocab_names = tuple(vocab_names)
        self.vocab_size = len(self.vocab_names)
        self.card_stats = card_stats
        self.enable_tower_troop_obs = bool(enable_tower_troop_obs)
        self.encoder_version = (
            ENCODER_VERSION_V31 if self.enable_tower_troop_obs else ENCODER_VERSION
        )
        self.exact_gauge_dropout_p = float(exact_gauge_dropout_p)
        self.gauge_mask_dropout_p = float(gauge_mask_dropout_p)
        self._tower_rng = np.random.default_rng(int(seed))
        self.tower_registry = (
            TowerTroopRegistry(card_stats.tables_dir) if self.enable_tower_troop_obs else None
        )
        self.tower_tracker = (
            TowerResourceTracker(schema, self.vocab_names, self.tower_registry)
            if self.enable_tower_troop_obs and self.tower_registry is not None
            else None
        )
        self.card_stats_matrix = card_stats.build_vocab_matrix(self.vocab_names)
        self.evo_need_by_id = card_stats.evo_cycle_need_for_vocab(self.vocab_names)
        self.action_space = FactorizedActionSpace.from_schema(schema)
        self.belief_tracker = OpponentBeliefTracker(schema)
        self.self_cycle_tracker = SelfCycleTracker(schema, evo_need_by_id=self.evo_need_by_id)

        # Lookup table flagging evo/hero/champion vocabulary rows (index = vocab_id + 1)
        self._is_special_form = np.zeros(self.vocab_size + 1, dtype=np.float32)
        for idx, name in enumerate(self.vocab_names):
            if (
                "_EV" in name
                or name.endswith("Hero")
                or name.endswith("_hero")
                or hero_or_evo_base_name(name) != name
                or self.card_stats_matrix[idx + 1, 21] > 0.5
            ):
                self._is_special_form[idx + 1] = 1.0

        # Static arena maps (river rows 15..16 excluding bridges at cols 2..4 & 13..15)
        self._river_map = np.zeros((ARENA_ROWS, ARENA_COLS), dtype=np.float32)
        self._bridge_map = np.zeros((ARENA_ROWS, ARENA_COLS), dtype=np.float32)
        for r in (15, 16):
            self._river_map[r, :] = 1.0
            for c in (2, 3, 4, 13, 14, 15):
                self._river_map[r, c] = 0.0
                self._bridge_map[r, c] = 1.0

        # Cache schema indices for fast slicing
        s = schema
        self._tick_idx = s.header["tick"][0]
        self._elixir_scale = float(s.scales.get("elixir_scale", 10_000))
        self._tile_units = float(s.tile_units)
        self._width_units = float(s.width_units)
        self._height_units = float(s.height_units)

        self._h_elixir = s.header["elixir"][0]
        self._h_elixir_res = s.header["elixir_reserved"][0]
        self._h_refill = s.header["hand_refill_ms"][0]
        self._h_time_ms = s.header["time_ms"][0]
        self._h_section_left = s.header["section_left_ms"][0]
        self._h_overtime = s.header["overtime"][0]
        self._h_full_bar = s.header["full_bar_ms"][0]
        self._h_play_open = s.header["play_open_in_ticks"][0]
        self._h_crowns = s.header["crowns"][0]
        self._h_crowns_enemy = s.header["crowns_enemy"][0]
        self._h_ent_count = s.header["entity_count"][0]

        self._h_hand_card = np.asarray(s.header["hand_card"], dtype=np.int64)
        self._h_hand_cost = np.asarray(s.header["hand_cost"], dtype=np.int64)
        self._h_hand_pending = np.asarray(s.header["hand_pending"], dtype=np.int64)
        self._h_hand_form = np.asarray(s.header["hand_form"], dtype=np.int64)
        self._h_next_card = s.header["next_card"][0]
        self._h_queue = np.asarray(s.header["queue"], dtype=np.int64)
        self._h_deck = np.asarray(s.header["deck"], dtype=np.int64)
        self._h_deck_evo = np.asarray(s.header["deck_evolution"], dtype=np.int64)

        self._h_pending_card = np.asarray(s.header["pending_card"], dtype=np.int64)
        self._h_pending_x = np.asarray(s.header["pending_x"], dtype=np.int64)
        self._h_pending_y = np.asarray(s.header["pending_y"], dtype=np.int64)
        self._h_pending_ticks = np.asarray(s.header["pending_ticks"], dtype=np.int64)

        self._h_ab_champ = np.asarray(s.header["ability_champion"], dtype=np.int64)
        self._h_ab_unit = np.asarray(s.header["ability_unit"], dtype=np.int64)
        self._h_ab_state = np.asarray(s.header["ability_state"], dtype=np.int64)
        self._h_ab_cd = np.asarray(s.header["ability_cooldown_ms"], dtype=np.int64)
        self._h_ab_charges = np.asarray(s.header["ability_charges"], dtype=np.int64)
        self._h_ab_cmd_ticks = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)

        self._tower_hp_idx = np.asarray(
            [
                s.header["own_king_hp"][0],
                s.header["own_left_hp"][0],
                s.header["own_right_hp"][0],
                s.header["enemy_king_hp"][0],
                s.header["enemy_left_hp"][0],
                s.header["enemy_right_hp"][0],
            ],
            dtype=np.int64,
        )
        self._tower_max_idx = np.asarray(
            [
                s.header["own_king_max_hp"][0],
                s.header["own_left_max_hp"][0],
                s.header["own_right_max_hp"][0],
                s.header["enemy_king_max_hp"][0],
                s.header["enemy_left_max_hp"][0],
                s.header["enemy_right_max_hp"][0],
            ],
            dtype=np.int64,
        )

        # Standard tower tile positions in seat frame (3x3 King, 2x2 Princess centers)
        self._tower_tiles: list[tuple[int, int, slice, slice]] = [
            # (side, is_king_idx_in_tower_hp, row_slice, col_slice)
            (0, 0, slice(1, 5), slice(7, 11)),  # own king (x=9000, y=3000)
            (0, 1, slice(5, 8), slice(2, 5)),  # own left princess (x=3500, y=6500)
            (0, 2, slice(5, 8), slice(13, 16)),  # own right princess (x=14500, y=6500)
            (1, 3, slice(27, 31), slice(7, 11)),  # enemy king (x=9000, y=29000)
            (1, 4, slice(24, 27), slice(2, 5)),  # enemy left princess (x=3500, y=25500)
            (1, 5, slice(24, 27), slice(13, 16)),  # enemy right princess (x=14500, y=25500)
        ]

        self._e = dict(s.entity)
        self._e_id = self._e["id"]
        self._e_kind = self._e["kind"]
        self._e_side = self._e["side"]
        self._e_flags = self._e["flags"]
        self._e_row = self._e["row"]
        self._e_x = self._e["x"]
        self._e_y = self._e["y"]
        self._e_hp = self._e["hp"]
        self._e_max_hp = self._e["max_hp"]
        self._e_shield = self._e["shield"]
        self._e_dx = self._e["dx"]
        self._e_dy = self._e["dy"]
        self._e_deploy_ms = self._e["deploy_ms"]
        self._e_spd_pct = self._e["speed_percent"]
        self._e_hit_spd_pct = self._e["hit_speed_percent"]
        self._e_target = self._e["target"]
        self._tile_units_int = int(self._tile_units)
        self._kind_char = s.kinds["character"]
        self._kind_tower = s.kinds["tower"]
        self._kind_proj = s.kinds["projectile"]
        self._kind_area = s.kinds["area"]
        self._flag_alive = s.flags["alive"]
        self._flag_king = s.flags["king"]
        self._flag_awake = s.flags["awake"]
        self._flag_air = s.flags["air"]
        self._flag_hidden = s.flags["hidden"]
        self._flag_invisible = s.flags["invisible"]
        self._flag_underground = s.flags["underground"]

    def reset_trackers(self) -> None:
        """Reset stateful observation trackers (self cycle and tower-troop estimators)."""
        self.self_cycle_tracker.reset_all()
        if self.tower_tracker is not None:
            for slot_idx in range(self.tower_tracker._bsz):
                self.tower_tracker.reset_slot(slot_idx)

    def snapshot_stream_state(self, stream_id: int, tower_slot: int = 0) -> dict[str, object]:
        """Snapshot stateful trackers for `stream_id` and `tower_slot` without mutation."""
        return {
            "self_cycle": self.self_cycle_tracker.snapshot_stream(stream_id),
            "tower": (
                self.tower_tracker.snapshot_slot(tower_slot)
                if self.tower_tracker is not None
                else None
            ),
        }

    def seed_from_snapshot(
        self, stream_ids: Sequence[int], snapshot: dict[str, object] | None
    ) -> None:
        """Seed stateful trackers for all `stream_ids` from a snapshot (or reset if None)."""
        sc_state = snapshot.get("self_cycle") if snapshot is not None else None
        self.self_cycle_tracker.seed_streams(stream_ids, sc_state)  # type: ignore[arg-type]
        if self.tower_tracker is not None:
            tw_state = snapshot.get("tower") if snapshot is not None else None
            self.tower_tracker.seed_slots(max(1, len(stream_ids)), tw_state)  # type: ignore[arg-type]

    @staticmethod
    def _to_emb_id(raw_ids: np.ndarray, vocab_size: int) -> np.ndarray:
        valid = raw_ids >= 0
        return np.where(valid, np.clip(raw_ids.astype(np.int64) + 1, 0, vocab_size), 0)

    def _encode_privileged(
        self,
        opp_obs: np.ndarray,
        opp_tier: np.ndarray | int | None = None,
    ) -> tuple[np.ndarray, ...]:
        opp = np.asarray(opp_obs, dtype=np.int32)
        if opp.ndim == 1:
            opp = opp[None, :]
        bsz = opp.shape[0]
        priv = np.zeros((bsz, PRIV_SCALAR_DIM), dtype=np.float32)

        o_elix = np.clip(
            opp[:, self._h_elixir].astype(np.float32) / self._elixir_scale, 0.0, 10.0
        )
        o_res = np.clip(
            opp[:, self._h_elixir_res].astype(np.float32) / self._elixir_scale, 0.0, 10.0
        )
        o_eff = np.maximum(0.0, o_elix - o_res)
        priv[:, 0] = o_elix / 10.0
        priv[:, 1] = o_res / 10.0
        priv[:, 2] = o_eff / 10.0
        priv[:, 3] = np.clip(opp[:, self._h_refill].astype(np.float32) / 3000.0, 0.0, 1.0)

        h_cost = np.clip(opp[:, self._h_hand_cost].astype(np.float32) / 10.0, 0.0, 1.0)
        h_pend = (opp[:, self._h_hand_pending] > 0).astype(np.float32)
        h_form = opp[:, self._h_hand_form]
        h_evo = (h_form == self.schema.form_evolved).astype(np.float32)
        h_hero = (h_form == self.schema.form_hero).astype(np.float32)
        opp_hm = np.stack([h_cost, h_pend, h_evo, h_hero], axis=-1)  # (B, 4, 4)
        priv[:, 4:8] = opp_hm.mean(axis=1)
        priv[:, 8:12] = opp_hm.max(axis=1)

        # Opponent deck evolution progress (8) -> [12:20]
        o_deck_ids = self._to_emb_id(opp[:, self._h_deck], self.vocab_size)
        o_evo_done = opp[:, self._h_deck_evo].astype(np.float32)
        o_evo_need = self.evo_need_by_id[o_deck_ids].astype(np.float32)
        o_evo_prog = np.where(
            (o_evo_need > 0.0) & (o_evo_done >= 0.0),
            np.clip(o_evo_done / np.maximum(o_evo_need, 1.0), 0.0, 1.0),
            0.0,
        )
        priv[:, 12:20] = o_evo_prog

        # Opponent pending plays (4 x 4 = 16) -> [20:36]
        p_card = opp[:, self._h_pending_card]
        p_active = (p_card >= 0).astype(np.float32)
        p_x = np.clip(opp[:, self._h_pending_x].astype(np.float32) / self._width_units, 0.0, 1.0)
        p_y = np.clip(opp[:, self._h_pending_y].astype(np.float32) / self._height_units, 0.0, 1.0)
        p_t = np.clip(opp[:, self._h_pending_ticks].astype(np.float32) / 20.0, 0.0, 1.0)
        pend_block = np.stack([p_active, p_x * p_active, p_y * p_active, p_t * p_active], axis=-1)
        priv[:, PRIV_PENDING_OFFSET : PRIV_PENDING_OFFSET + 16] = pend_block.reshape(bsz, 16)

        # Opponent dual ability slots (2 x 20 = 40) -> [36:76]
        ab_champ = opp[:, self._h_ab_champ]
        ab_unit = opp[:, self._h_ab_unit]
        ab_state = opp[:, self._h_ab_state]
        ab_cd = opp[:, self._h_ab_cd]
        ab_chg = opp[:, self._h_ab_charges]
        ab_cmd = opp[:, self._h_ab_cmd_ticks]
        ab_scalars = np.stack(
            [
                (ab_champ >= 0).astype(np.float32),
                (ab_unit >= 0).astype(np.float32),
                np.clip(ab_cd.astype(np.float32) / 30_000.0, 0.0, 1.0),
                np.clip(np.maximum(0, ab_chg).astype(np.float32) / 5.0, 0.0, 1.0),
                np.clip(ab_cmd.astype(np.float32) / 20.0, 0.0, 1.0),
            ],
            axis=-1,
        )
        ab_state_oh = _one_hot_ability_state(ab_state)
        ab_block = np.concatenate([ab_scalars, ab_state_oh], axis=-1)
        priv[:, PRIV_ABILITY_OFFSET : PRIV_ABILITY_OFFSET + PRIV_ABILITY_DIM] = ab_block.reshape(
            bsz, PRIV_ABILITY_DIM
        )

        # Opponent-policy tier one-hot (5) -> [76:81] (strictly Critic V_full only)
        if opp_tier is not None:
            tier_arr = np.asarray(opp_tier)
            if tier_arr.ndim == 2 and tier_arr.shape == (bsz, OPP_TIER_DIM):
                priv[:, OPP_TIER_OFFSET : OPP_TIER_OFFSET + OPP_TIER_DIM] = tier_arr.astype(
                    np.float32
                )
            else:
                if tier_arr.ndim == 0:
                    tier_ids = np.full((bsz,), int(tier_arr), dtype=np.int64)
                else:
                    tier_ids = tier_arr.astype(np.int64).reshape(bsz)
                valid_t = (tier_ids >= 0) & (tier_ids < OPP_TIER_DIM)
                if np.any(valid_t):
                    vb = np.flatnonzero(valid_t)
                    priv[vb, OPP_TIER_OFFSET + tier_ids[vb]] = 1.0

        priv_hand_ids = self._to_emb_id(opp[:, self._h_hand_card], self.vocab_size)
        priv_next_id = self._to_emb_id(opp[:, self._h_next_card], self.vocab_size)
        priv_queue_ids = self._to_emb_id(opp[:, self._h_queue], self.vocab_size)
        priv_ability_ids = self._to_emb_id(ab_champ, self.vocab_size)
        return (
            priv,
            priv_hand_ids,
            priv_next_id,
            priv_queue_ids,
            o_deck_ids,
            priv_ability_ids,
        )

    def encode_batch(
        self,
        seat_obs: np.ndarray,
        seat_masks: np.ndarray,
        delay_pending: np.ndarray | None = None,
        opp_obs: np.ndarray | None = None,
        opp_tier: np.ndarray | int | None = None,
        *,
        stream_ids: Sequence[int] | np.ndarray | None = None,
    ) -> EncoderBatch:
        """Encode `(B, seat_ints)` FAIR observations & `(B, 2307)` masks into `EncoderBatch`."""
        obs = np.asarray(seat_obs, dtype=np.int32)
        masks = np.asarray(seat_masks, dtype=bool)
        if obs.ndim == 1:
            obs = obs[None, :]
        if masks.ndim == 1:
            masks = masks[None, :]
        bsz = obs.shape[0]

        hand_pending_raw = obs[:, self._h_hand_pending]
        ab_champ_raw = obs[:, self._h_ab_champ]
        ab_unit = obs[:, self._h_ab_unit]
        ab_state = obs[:, self._h_ab_state]
        ab_cd = obs[:, self._h_ab_cd]
        ab_chg = obs[:, self._h_ab_charges]
        ab_cmd = obs[:, self._h_ab_cmd_ticks]
        fact_masks = self.action_space.factorize_masks(
            masks, hand_pending=hand_pending_raw, ability_command_ticks=ab_cmd
        )

        grid_base = np.zeros((bsz, GRID_BASE_CHANNELS, ARENA_ROWS, ARENA_COLS), dtype=np.float32)
        grid_friendly_ids = np.zeros((bsz, ARENA_ROWS, ARENA_COLS), dtype=np.int64)
        grid_enemy_ids = np.zeros((bsz, ARENA_ROWS, ARENA_COLS), dtype=np.int64)

        hand_raw = obs[:, self._h_hand_card]
        hand_ids = self._to_emb_id(hand_raw, self.vocab_size)

        # Static terrain & tower HP maps + slot-permutation-invariant legal placement maps
        grid_base[:, 16] = self._river_map[None, :, :]
        grid_base[:, 17] = self._bridge_map[None, :, :]
        t_hp = np.maximum(0.0, obs[:, self._tower_hp_idx].astype(np.float32))
        t_max = np.maximum(1.0, obs[:, self._tower_max_idx].astype(np.float32))
        tower_fracs = np.clip(t_hp / t_max, 0.0, 1.0)  # (B, 6)
        for side, idx, r_sl, c_sl in self._tower_tiles:
            ch = 18 if side == 0 else 19
            grid_base[:, ch, r_sl, c_sl] = tower_fracs[:, idx, None, None]
        tm_2d = fact_masks.tile_mask.reshape(bsz, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
        is_spell_slot = self.card_stats_matrix[hand_ids, 15] > 0.5  # (B, 4)
        grid_base[:, 20] = tm_2d.any(axis=1).astype(np.float32)
        grid_base[:, 21] = tm_2d.mean(axis=1).astype(np.float32)
        grid_base[:, 22] = (tm_2d & is_spell_slot[:, :, None, None]).any(axis=1).astype(
            np.float32
        )
        grid_base[:, 23] = (tm_2d & (~is_spell_slot)[:, :, None, None]).any(axis=1).astype(
            np.float32
        )

        # Global scalar tensor (B, 110)
        g = np.zeros((bsz, GLOBAL_SCALAR_DIM), dtype=np.float32)
        ticks = obs[:, self._tick_idx]
        full_bar = np.maximum(1.0, obs[:, self._h_full_bar].astype(np.float32))
        elixir_mult = np.where(full_bar <= 10_000.0, 3.0, np.where(full_bar <= 18_000.0, 2.0, 1.0))

        # [0..7] match clock & crowns
        g[:, 0] = np.clip(obs[:, self._h_time_ms].astype(np.float32) / 300_000.0, 0.0, 1.5)
        g[:, 1] = np.clip(obs[:, self._h_section_left].astype(np.float32) / 180_000.0, 0.0, 1.0)
        g[:, 2] = (obs[:, self._h_overtime] > 0).astype(np.float32)
        g[:, 3] = elixir_mult / 3.0
        g[:, 4] = np.clip(obs[:, self._h_play_open].astype(np.float32) / 100.0, 0.0, 1.0)
        g[:, 5] = np.clip(obs[:, self._h_crowns].astype(np.float32) / 3.0, 0.0, 1.0)
        g[:, 6] = np.clip(obs[:, self._h_crowns_enemy].astype(np.float32) / 3.0, 0.0, 1.0)

        # [7..11] own economy
        raw_elix = np.clip(
            obs[:, self._h_elixir].astype(np.float32) / self._elixir_scale, 0.0, 10.0
        )
        res_elix = np.clip(
            obs[:, self._h_elixir_res].astype(np.float32) / self._elixir_scale, 0.0, 10.0
        )
        eff_elix = np.maximum(0.0, raw_elix - res_elix)
        g[:, 7] = raw_elix / 10.0
        g[:, 8] = res_elix / 10.0
        g[:, 9] = eff_elix / 10.0
        g[:, 10] = np.clip(obs[:, self._h_refill].astype(np.float32) / 3000.0, 0.0, 1.0)

        # [11..19] towers (6 HPs + 2 king_awake flags populated below from entities)
        g[:, 11:17] = tower_fracs

        # [19..33] slot-invariant hand summary (mean[6], max[6], min_cost, min_legal_cost)
        deck_raw = obs[:, self._h_deck]
        deck_evo = obs[:, self._h_deck_evo].astype(np.float32)
        hand_evo_prog = np.zeros((bsz, HAND_SLOTS), dtype=np.float32)
        for sl in range(HAND_SLOTS):
            matches = deck_raw == hand_raw[:, sl : sl + 1]  # (B, 8)
            has_m = matches.any(axis=1)
            d_idx = np.argmax(matches, axis=1)
            b_idx = np.arange(bsz)
            done = np.where(has_m, deck_evo[b_idx, d_idx], 0.0)
            need = self.evo_need_by_id[hand_ids[:, sl]].astype(np.float32)
            hand_evo_prog[:, sl] = np.where(
                (need > 0.0) & (done >= 0.0),
                np.clip(done / np.maximum(need, 1.0), 0.0, 1.0),
                0.0,
            )

        hand_form = obs[:, self._h_hand_form]
        hand_meta = np.stack(
            [
                np.clip(obs[:, self._h_hand_cost].astype(np.float32) / 10.0, 0.0, 1.0),
                (hand_pending_raw > 0).astype(np.float32),
                (hand_form == self.schema.form_evolved).astype(np.float32),
                (hand_form == self.schema.form_hero).astype(np.float32),
                fact_masks.slot_mask.astype(np.float32),
                hand_evo_prog,
            ],
            axis=-1,
        ).astype(np.float32)  # (B, 4, 6)
        hm_mean = hand_meta.mean(axis=1)
        hm_max = hand_meta.max(axis=1)
        hm_min_cost = hand_meta[:, :, 0].min(axis=1, keepdims=True)
        hm_legal_costs = np.where(hand_meta[:, :, 4] > 0.5, hand_meta[:, :, 0], 1.0)
        hm_min_legal_cost = hm_legal_costs.min(axis=1, keepdims=True)
        g[:, HAND_SUMMARY_OFFSET : HAND_SUMMARY_OFFSET + HAND_SUMMARY_DIM] = np.concatenate(
            [hm_mean, hm_max, hm_min_cost, hm_min_legal_cost], axis=-1
        )

        # [33..49] native pending plays (4 x 4 = 16)
        p_card = obs[:, self._h_pending_card]
        p_act = (p_card >= 0).astype(np.float32)
        p_x = np.clip(obs[:, self._h_pending_x].astype(np.float32) / self._width_units, 0.0, 1.0)
        p_y = np.clip(obs[:, self._h_pending_y].astype(np.float32) / self._height_units, 0.0, 1.0)
        p_t = np.clip(obs[:, self._h_pending_ticks].astype(np.float32) / 20.0, 0.0, 1.0)
        g[:, NATIVE_PENDING_OFFSET : NATIVE_PENDING_OFFSET + NATIVE_PENDING_DIM] = np.stack(
            [p_act, p_x * p_act, p_y * p_act, p_t * p_act], axis=-1
        ).reshape(bsz, NATIVE_PENDING_DIM)

        # [49..61] extra DelayWrapper pending (12, with one-hot type & slot)
        if delay_pending is not None:
            dp = np.asarray(delay_pending, dtype=np.float32).reshape(bsz, EXTRA_PENDING_DIM)
            g[:, EXTRA_PENDING_OFFSET : EXTRA_PENDING_OFFSET + EXTRA_PENDING_DIM] = dp

        # [61..107] dual Champion/Hero ability slots (2 x 23 = 46)
        ability_champ_ids = self._to_emb_id(ab_champ_raw, self.vocab_size)

        # [107..110] legal FoW opponent belief scalars + (B, 8, 10) per-seen card cycle meta
        belief = self.belief_tracker.extract_batch(obs)
        g[:, BELIEF_OFFSET : BELIEF_OFFSET + BELIEF_DIM] = belief.scalars
        is_seen_mask = belief.seen_ids > 0
        base5 = belief.per_seen_features * is_seen_mask[:, :, None].astype(np.float32)
        cuh_onehot = np.zeros((bsz, 8, CYCLE_LENGTH + 1), dtype=np.float32)
        cuh_idx = np.clip(belief.cards_until_hand, 0, CYCLE_LENGTH)
        b_idx_seen = np.arange(bsz)[:, None]
        s_idx_seen = np.arange(8)[None, :]
        cuh_onehot[b_idx_seen, s_idx_seen, cuh_idx] = is_seen_mask.astype(np.float32)
        enemy_seen_meta = np.concatenate([base5, cuh_onehot], axis=-1).astype(np.float32)

        # Fog-of-War self cycle tracking: (B, 8) deck IDs + (B, 8, 11) cycle metadata
        self_cycle = self.self_cycle_tracker.extract_and_step(obs, stream_ids=stream_ids)
        self_cycle_ids = np.where(
            self_cycle.deck_ids > 0, np.clip(self_cycle.deck_ids, 0, self.vocab_size), 0
        ).astype(np.int64)
        sc_valid = self_cycle_ids > 0
        sc_pos_known = sc_valid & (self_cycle.cards_until_hand >= 0)
        sc_base = self_cycle.per_card_features * sc_valid[:, :, None].astype(np.float32)
        sc_cuh_oh = np.zeros((bsz, 8, CYCLE_LENGTH + 1), dtype=np.float32)
        sc_cuh_idx = np.clip(self_cycle.cards_until_hand, 0, CYCLE_LENGTH)
        sc_cuh_oh[b_idx_seen, s_idx_seen, sc_cuh_idx] = sc_pos_known.astype(np.float32)
        self_cycle_meta = np.concatenate([sc_base, sc_cuh_oh], axis=-1).astype(np.float32)

        # Vectorized entity rasterization onto (32, 18) grid + king_awake + ability coords
        ent_start = self.schema.header_ints
        ent_ints = self.schema.entity_ints
        max_ent = self.schema.max_entities
        ent_counts = np.minimum(np.maximum(obs[:, self._h_ent_count], 0), max_ent)
        max_active = int(ent_counts.max()) if bsz > 0 else 0

        ab_unit_pos = np.zeros((bsz, 2, 3), dtype=np.float32)  # [alive, x_norm, y_norm]

        if max_active > 0:
            ent_mat = obs[:, ent_start : ent_start + max_active * ent_ints].reshape(
                bsz, max_active, ent_ints
            )
            valid_slot = np.arange(max_active, dtype=np.int32)[None, :] < ent_counts[:, None]
            e_ids = ent_mat[:, :, self._e_id]
            kinds = ent_mat[:, :, self._e_kind]
            sides = ent_mat[:, :, self._e_side]
            flags = ent_mat[:, :, self._e_flags]
            row_vocab = ent_mat[:, :, self._e_row]

            is_tower = valid_slot & (kinds == self._kind_tower)

            # King awake state (crforge initializes FLAG_AWAKE at tick 0..1; suppress until >= 2)
            t_ge2 = ticks >= 2
            if np.any(t_ge2):
                king_rows = is_tower & ((flags & self._flag_king) != 0) & t_ge2[:, None]
                own_king = king_rows & (sides == 0)
                has_ok = own_king.any(axis=1)
                if np.any(has_ok):
                    kb = np.flatnonzero(has_ok)
                    km = np.argmax(own_king[kb], axis=1)
                    g[kb, 17] = ((flags[kb, km] & self._flag_awake) != 0).astype(np.float32)
                en_king = king_rows & (sides == 1)
                has_ek = en_king.any(axis=1)
                if np.any(has_ek):
                    kb = np.flatnonzero(has_ek)
                    km = np.argmax(en_king[kb], axis=1)
                    g[kb, 18] = ((flags[kb, km] & self._flag_awake) != 0).astype(np.float32)

            # Controlled Champion/Hero unit coordinates (tracks newest copy via ability_unit[k])
            for k in range(2):
                uk = ab_unit[:, k : k + 1]
                match_u = valid_slot & (uk >= 0) & (e_ids == uk)
                has_u = match_u.any(axis=1)
                if np.any(has_u):
                    hb = np.flatnonzero(has_u)
                    hm = np.argmax(match_u[hb], axis=1)
                    ab_unit_pos[hb, k, 0] = 1.0
                    ab_unit_pos[hb, k, 1] = np.clip(
                        ent_mat[hb, hm, self._e_x].astype(np.float64) / self._width_units,
                        0.0,
                        1.0,
                    ).astype(np.float32)
                    ab_unit_pos[hb, k, 2] = np.clip(
                        ent_mat[hb, hm, self._e_y].astype(np.float64) / self._height_units,
                        0.0,
                        1.0,
                    ).astype(np.float32)

            # Rasterize active non-tower entities onto 18x32 tiles in lexicographical (b, i) order
            active_mask = (
                valid_slot
                & (~is_tower)
                & ((flags & self._flag_alive) != 0)
                & ((sides == 0) | (sides == 1))
            )
            b_act, m_act = np.nonzero(active_mask)

            if b_act.size > 0:
                xs = ent_mat[b_act, m_act, self._e_x]
                ys = ent_mat[b_act, m_act, self._e_y]
                cols = np.clip(xs // self._tile_units_int, 0, ARENA_COLS - 1).astype(np.int64)
                t_rows = np.clip(ys // self._tile_units_int, 0, ARENA_ROWS - 1).astype(np.int64)
                cell = b_act * (ARENA_ROWS * ARENA_COLS) + t_rows * ARENA_COLS + cols

                a_kind = kinds[b_act, m_act]
                a_side = sides[b_act, m_act]
                a_flags = flags[b_act, m_act]
                a_vid = row_vocab[b_act, m_act]
                a_emb_id = np.where(
                    (a_vid >= 0) & (a_vid < self.vocab_size), a_vid.astype(np.int64) + 1, 0
                )

                a_hp = ent_mat[b_act, m_act, self._e_hp].astype(np.float32)
                a_raw_mhp = ent_mat[b_act, m_act, self._e_max_hp]
                a_mhp = np.maximum(np.float32(1.0), a_raw_mhp.astype(np.float32))
                a_hp_frac = np.where(
                    a_hp < 0.0,
                    np.float32(1.0),
                    np.clip(a_hp / a_mhp, np.float32(0.0), np.float32(1.0)),
                )
                a_log_mhp_f64 = np.log1p(np.maximum(0.0, a_raw_mhp.astype(np.float64))) / 10.0
                a_log_mhp = a_log_mhp_f64.astype(np.float32)
                a_shields = np.maximum(
                    np.float32(0.0), ent_mat[b_act, m_act, self._e_shield].astype(np.float32)
                )
                a_sh_frac = np.where(
                    a_hp >= 0.0,
                    np.clip(a_shields / a_mhp, np.float32(0.0), np.float32(1.0)),
                    np.float32(0.0),
                )

                total_cells = bsz * ARENA_ROWS * ARENA_COLS
                s0 = a_side == 0
                s1 = ~s0
                if np.any(s0):
                    cnt0 = (
                        np.bincount(cell[s0], minlength=total_cells).astype(np.float32)
                        * np.float32(0.25)
                    )
                    grid_base[:, 0] = np.minimum(np.float32(1.0), cnt0).reshape(
                        bsz, ARENA_ROWS, ARENA_COLS
                    )
                    np.maximum.at(
                        grid_base, (b_act[s0], 2, t_rows[s0], cols[s0]), a_hp_frac[s0]
                    )
                    np.maximum.at(
                        grid_base, (b_act[s0], 4, t_rows[s0], cols[s0]), a_log_mhp[s0]
                    )
                if np.any(s1):
                    cnt1 = (
                        np.bincount(cell[s1], minlength=total_cells).astype(np.float32)
                        * np.float32(0.25)
                    )
                    grid_base[:, 1] = np.minimum(np.float32(1.0), cnt1).reshape(
                        bsz, ARENA_ROWS, ARENA_COLS
                    )
                    np.maximum.at(
                        grid_base, (b_act[s1], 3, t_rows[s1], cols[s1]), a_hp_frac[s1]
                    )
                    np.maximum.at(
                        grid_base, (b_act[s1], 5, t_rows[s1], cols[s1]), a_log_mhp[s1]
                    )

                np.maximum.at(grid_base, (b_act, 6, t_rows, cols), a_sh_frac)

                is_char = a_kind == self._kind_char
                if np.any(is_char):
                    c_b = b_act[is_char]
                    c_r = t_rows[is_char]
                    c_c = cols[is_char]
                    sp = ent_mat[c_b, m_act[is_char], self._e_spd_pct]
                    hsp = ent_mat[c_b, m_act[is_char], self._e_hit_spd_pct]
                    debuff = np.where(
                        (sp == 0) | (hsp == 0),
                        np.float32(1.0),
                        np.where((sp < 100) | (hsp < 100), np.float32(0.5), np.float32(0.0)),
                    )
                    buff = np.where((sp > 100) | (hsp > 100), np.float32(1.0), np.float32(0.0))
                    np.maximum.at(grid_base, (c_b, 7, c_r, c_c), debuff)
                    np.maximum.at(grid_base, (c_b, 8, c_r, c_c), buff)

                a_dx = np.clip(
                    ent_mat[b_act, m_act, self._e_dx].astype(np.float32) / np.float32(1000.0),
                    np.float32(-1.5),
                    np.float32(1.5),
                )
                a_dy = np.clip(
                    ent_mat[b_act, m_act, self._e_dy].astype(np.float32) / np.float32(1000.0),
                    np.float32(-1.5),
                    np.float32(1.5),
                )
                a_dep = np.clip(
                    ent_mat[b_act, m_act, self._e_deploy_ms].astype(np.float32)
                    / np.float32(3000.0),
                    np.float32(0.0),
                    np.float32(1.0),
                )
                grid_base[b_act, 9, t_rows, cols] = a_dx
                grid_base[b_act, 10, t_rows, cols] = a_dy
                np.maximum.at(grid_base, (b_act, 11, t_rows, cols), a_dep)

                a_targets = ent_mat[b_act, m_act, self._e_target]
                tgt_tower = (is_tower[b_act] & (e_ids[b_act] == a_targets[:, None])).any(axis=1)
                if np.any(tgt_tower):
                    grid_base[
                        b_act[tgt_tower], 12, t_rows[tgt_tower], cols[tgt_tower]
                    ] = np.float32(1.0)

                spec_hit = self._is_special_form[a_emb_id] > 0.5
                if np.any(spec_hit):
                    grid_base[b_act[spec_hit], 13, t_rows[spec_hit], cols[spec_hit]] = np.float32(
                        1.0
                    )

                is_pa = (a_kind == self._kind_proj) | (a_kind == self._kind_area)
                if np.any(is_pa):
                    grid_base[b_act[is_pa], 14, t_rows[is_pa], cols[is_pa]] = np.where(
                        a_side[is_pa] == 0, np.float32(1.0), np.float32(-1.0)
                    )

                is_air = (a_flags & self._flag_air) != 0
                is_sub = (~is_air) & (
                    (
                        a_flags
                        & (self._flag_underground | self._flag_hidden | self._flag_invisible)
                    )
                    != 0
                )
                layer_mask = is_air | is_sub
                if np.any(layer_mask):
                    grid_base[
                        b_act[layer_mask], 15, t_rows[layer_mask], cols[layer_mask]
                    ] = np.where(is_air[layer_mask], np.float32(1.0), np.float32(-1.0))

                # Dominant card ID per tile: character (20) > area (10) > projectile (1) + log_mhp.
                # Lexsort ascending by priority & descending by index so earliest wins exact ties.
                kind_prio = np.where(
                    is_char, 20.0, np.where(a_kind == self._kind_area, 10.0, 1.0)
                )
                prio = (kind_prio + a_log_mhp_f64).astype(np.float32)
                if np.any(s0):
                    p0 = prio[s0]
                    ord0 = np.lexsort((-np.arange(len(p0), dtype=np.int64), p0))
                    grid_friendly_ids[b_act[s0][ord0], t_rows[s0][ord0], cols[s0][ord0]] = (
                        a_emb_id[s0][ord0]
                    )
                if np.any(s1):
                    p1 = prio[s1]
                    ord1 = np.lexsort((-np.arange(len(p1), dtype=np.int64), p1))
                    grid_enemy_ids[b_act[s1][ord1], t_rows[s1][ord1], cols[s1][ord1]] = a_emb_id[
                        s1
                    ][ord1]

        # Populate dual Champion/Hero ability slots [61..107]
        ab_scalars = np.stack(
            [
                (ab_champ_raw >= 0).astype(np.float32),
                ab_unit_pos[:, :, 0],
                ab_unit_pos[:, :, 1],
                ab_unit_pos[:, :, 2],
                np.clip(ab_cd.astype(np.float32) / 30_000.0, 0.0, 1.0),
                np.clip(np.maximum(0, ab_chg).astype(np.float32) / 5.0, 0.0, 1.0),
                np.clip(ab_cmd.astype(np.float32) / 20.0, 0.0, 1.0),
                fact_masks.type_mask[:, 2:4].astype(np.float32),
            ],
            axis=-1,
        )  # (B, 2, 8)
        ab_features = np.concatenate(
            [ab_scalars, _one_hot_ability_state(ab_state)], axis=-1
        )  # (B, 2, 23)
        g[:, ABILITY_CTX_START:ABILITY_CTX_END] = ab_features.reshape(bsz, ABILITY_CTX_DIM)

        next_id = self._to_emb_id(obs[:, self._h_next_card], self.vocab_size)
        # Strict FoW queue_ids: next_id first, then remaining out-of-hand deck cards sorted
        # ascending (never reads obs[:, self._h_queue], which exposes hidden initial queue order).
        big_id = self.vocab_size + 100
        nxt_valid = (next_id > 0) & (~(hand_ids == next_id[:, None]).any(axis=1))
        rem_mask = (
            (self_cycle_ids > 0)
            & (~(self_cycle_ids[:, :, None] == hand_ids[:, None, :]).any(axis=2))
            & (self_cycle_ids != next_id[:, None])
        )
        rem_sorted = np.sort(np.where(rem_mask, self_cycle_ids, big_id), axis=1)
        q_with_nxt = np.concatenate([next_id[:, None], rem_sorted[:, : HAND_SLOTS - 1]], axis=1)
        q_no_nxt = rem_sorted[:, :HAND_SLOTS]
        queue_ids = np.where(nxt_valid[:, None], q_with_nxt, q_no_nxt)
        queue_ids = np.where(queue_ids >= big_id, 0, queue_ids).astype(np.int64)

        priv_tuple: tuple[np.ndarray | None, ...] = (None,) * 6
        if opp_obs is not None:
            priv_tuple = self._encode_privileged(opp_obs, opp_tier=opp_tier)

        tower_tuple: tuple[np.ndarray | None, ...] = (None,) * 5
        if self.enable_tower_troop_obs and self.tower_tracker is not None:
            tower_tuple = self.tower_tracker.extract_and_step(
                obs,
                self._tower_tiles,
                slot_ids=stream_ids,
                exact_gauge_dropout_p=self.exact_gauge_dropout_p,
                gauge_mask_dropout_p=self.gauge_mask_dropout_p,
                rng=self._tower_rng,
            )

        return EncoderBatch(
            grid_base=grid_base,
            grid_friendly_ids=grid_friendly_ids,
            grid_enemy_ids=grid_enemy_ids,
            global_scalars=g,
            hand_meta=hand_meta,
            hand_ids=hand_ids,
            next_id=next_id,
            queue_ids=queue_ids,
            ability_champ_ids=ability_champ_ids,
            enemy_seen_ids=belief.seen_ids,
            enemy_seen_meta=enemy_seen_meta,
            self_cycle_ids=self_cycle_ids,
            self_cycle_meta=self_cycle_meta,
            type_mask=fact_masks.type_mask,
            slot_mask=fact_masks.slot_mask,
            tile_mask=fact_masks.tile_mask,
            priv_scalars=priv_tuple[0],
            priv_hand_ids=priv_tuple[1],
            priv_next_id=priv_tuple[2],
            priv_queue_ids=priv_tuple[3],
            priv_deck_ids=priv_tuple[4],
            priv_ability_ids=priv_tuple[5],
            tower_archetype_ids=tower_tuple[0],
            tower_spec_stats=tower_tuple[1],
            tower_princess_dyn=tower_tuple[2],
            tower_king_dyn=tower_tuple[3],
            tower_spatial=tower_tuple[4],
        )
