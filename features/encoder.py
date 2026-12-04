"""Vectorized CTDE observation encoder for crforge Schema v4.

Produces strictly Actor-observable inputs (spatial `(B, 24, 32, 18)` + vocab ID maps +
`(B, 126)` global/hand/dual-ability/FoW-belief vectors) and optional Critic-only privileged
opponent inputs (`(B, 56)` scalars + opponent card IDs) for training.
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
from sim.fog_of_war import OpponentBeliefTracker

from .card_stats import CardStatsTable, hero_or_evo_base_name

if TYPE_CHECKING:
    from crforge_env.schema import Schema

ENCODER_VERSION = "v1.0"
GRID_BASE_CHANNELS = 24
HAND_META_DIM = 6
GLOBAL_SCALAR_DIM = 126
PRIV_SCALAR_DIM = 56


@dataclass
class EncoderBatch:
    """NumPy batch ready to convert to PyTorch tensors or ONNX inputs."""

    # Actor-observable spatial inputs
    grid_base: np.ndarray  # (B, 24, 32, 18) float32
    grid_friendly_ids: np.ndarray  # (B, 32, 18) int64 (vocab_id + 1, 0=none)
    grid_enemy_ids: np.ndarray  # (B, 32, 18) int64 (vocab_id + 1, 0=none)

    # Actor-observable global & card ID inputs
    global_scalars: np.ndarray  # (B, 126) float32
    hand_meta: np.ndarray  # (B, 4, 6) float32
    hand_ids: np.ndarray  # (B, 4) int64
    next_id: np.ndarray  # (B,) int64
    queue_ids: np.ndarray  # (B, 4) int64
    ability_champ_ids: np.ndarray  # (B, 2) int64
    enemy_seen_ids: np.ndarray  # (B, 8) int64

    # Action factorized masks
    type_mask: np.ndarray  # (B, 4) bool
    slot_mask: np.ndarray  # (B, 4) bool
    tile_mask: np.ndarray  # (B, 4, 576) bool

    # Critic-only privileged inputs (None during inference)
    priv_scalars: np.ndarray | None = None  # (B, 56) float32
    priv_hand_ids: np.ndarray | None = None  # (B, 4) int64
    priv_next_id: np.ndarray | None = None  # (B,) int64
    priv_queue_ids: np.ndarray | None = None  # (B, 4) int64
    priv_deck_ids: np.ndarray | None = None  # (B, 8) int64
    priv_ability_ids: np.ndarray | None = None  # (B, 2) int64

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
        return out


class ObsEncoder:
    """Vectorized encoder mapping crforge Schema v4 observations to CTDE neural inputs."""

    def __init__(
        self,
        schema: Schema,
        vocab_names: Sequence[str],
        card_stats: CardStatsTable,
    ) -> None:
        self.schema = schema
        self.vocab_names = tuple(vocab_names)
        self.vocab_size = len(self.vocab_names)
        self.card_stats = card_stats
        self.card_stats_matrix = card_stats.build_vocab_matrix(self.vocab_names)
        self.evo_need_by_id = card_stats.evo_cycle_need_for_vocab(self.vocab_names)
        self.action_space = FactorizedActionSpace.from_schema(schema)
        self.belief_tracker = OpponentBeliefTracker(schema)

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

    @staticmethod
    def _to_emb_id(raw_ids: np.ndarray, vocab_size: int) -> np.ndarray:
        valid = raw_ids >= 0
        return np.where(valid, np.clip(raw_ids.astype(np.int64) + 1, 0, vocab_size), 0)

    def _encode_privileged(self, opp_obs: np.ndarray) -> tuple[np.ndarray, ...]:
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
        priv[:, 4:8] = h_cost
        priv[:, 8:12] = h_pend
        priv[:, 12:16] = h_evo
        priv[:, 16:20] = h_hero

        # Opponent deck evolution progress (8)
        o_deck_ids = self._to_emb_id(opp[:, self._h_deck], self.vocab_size)
        o_evo_done = opp[:, self._h_deck_evo].astype(np.float32)
        o_evo_need = self.evo_need_by_id[o_deck_ids].astype(np.float32)
        o_evo_prog = np.where(
            (o_evo_need > 0.0) & (o_evo_done >= 0.0),
            np.clip(o_evo_done / np.maximum(o_evo_need, 1.0), 0.0, 1.0),
            0.0,
        )
        priv[:, 20:28] = o_evo_prog

        # Opponent pending plays (4 x 4 = 16)
        p_card = opp[:, self._h_pending_card]
        p_active = (p_card >= 0).astype(np.float32)
        p_x = np.clip(opp[:, self._h_pending_x].astype(np.float32) / self._width_units, 0.0, 1.0)
        p_y = np.clip(opp[:, self._h_pending_y].astype(np.float32) / self._height_units, 0.0, 1.0)
        p_t = np.clip(opp[:, self._h_pending_ticks].astype(np.float32) / 20.0, 0.0, 1.0)
        pend_block = np.stack([p_active, p_x * p_active, p_y * p_active, p_t * p_active], axis=-1)
        priv[:, 28:44] = pend_block.reshape(bsz, 16)

        # Opponent dual ability slots (2 x 6 = 12)
        ab_champ = opp[:, self._h_ab_champ]
        ab_unit = opp[:, self._h_ab_unit]
        ab_state = opp[:, self._h_ab_state]
        ab_cd = opp[:, self._h_ab_cd]
        ab_chg = opp[:, self._h_ab_charges]
        ab_cmd = opp[:, self._h_ab_cmd_ticks]
        ab_block = np.stack(
            [
                (ab_champ >= 0).astype(np.float32),
                (ab_unit >= 0).astype(np.float32),
                np.clip(ab_state.astype(np.float32) / 16.0, 0.0, 1.0),
                np.clip(ab_cd.astype(np.float32) / 30_000.0, 0.0, 1.0),
                np.clip(np.maximum(0, ab_chg).astype(np.float32) / 5.0, 0.0, 1.0),
                np.clip(ab_cmd.astype(np.float32) / 20.0, 0.0, 1.0),
            ],
            axis=-1,
        )
        priv[:, 44:56] = ab_block.reshape(bsz, 12)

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
        fact_masks = self.action_space.factorize_masks(masks, hand_pending=hand_pending_raw)

        grid_base = np.zeros((bsz, GRID_BASE_CHANNELS, ARENA_ROWS, ARENA_COLS), dtype=np.float32)
        grid_friendly_ids = np.zeros((bsz, ARENA_ROWS, ARENA_COLS), dtype=np.int64)
        grid_enemy_ids = np.zeros((bsz, ARENA_ROWS, ARENA_COLS), dtype=np.int64)

        # Static terrain & tower HP maps + legal placement masks
        grid_base[:, 16] = self._river_map[None, :, :]
        grid_base[:, 17] = self._bridge_map[None, :, :]
        t_hp = np.maximum(0.0, obs[:, self._tower_hp_idx].astype(np.float32))
        t_max = np.maximum(1.0, obs[:, self._tower_max_idx].astype(np.float32))
        tower_fracs = np.clip(t_hp / t_max, 0.0, 1.0)  # (B, 6)
        for side, idx, r_sl, c_sl in self._tower_tiles:
            ch = 18 if side == 0 else 19
            grid_base[:, ch, r_sl, c_sl] = tower_fracs[:, idx, None, None]
        grid_base[:, 20:24] = fact_masks.tile_mask.reshape(
            bsz, HAND_SLOTS, ARENA_ROWS, ARENA_COLS
        ).astype(np.float32)

        # Global scalar tensor (B, 126)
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

        # [19..43] hand meta (4 x 6 = 24)
        hand_raw = obs[:, self._h_hand_card]
        hand_ids = self._to_emb_id(hand_raw, self.vocab_size)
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
        g[:, 19:43] = hand_meta.reshape(bsz, HAND_SLOTS * HAND_META_DIM)

        # [43..59] native pending plays (4 x 4 = 16)
        p_card = obs[:, self._h_pending_card]
        p_act = (p_card >= 0).astype(np.float32)
        p_x = np.clip(obs[:, self._h_pending_x].astype(np.float32) / self._width_units, 0.0, 1.0)
        p_y = np.clip(obs[:, self._h_pending_y].astype(np.float32) / self._height_units, 0.0, 1.0)
        p_t = np.clip(obs[:, self._h_pending_ticks].astype(np.float32) / 20.0, 0.0, 1.0)
        g[:, 43:59] = np.stack(
            [p_act, p_x * p_act, p_y * p_act, p_t * p_act], axis=-1
        ).reshape(bsz, 16)

        # [59..65] extra DelayWrapper pending (6)
        if delay_pending is not None:
            dp = np.asarray(delay_pending, dtype=np.float32).reshape(bsz, EXTRA_PENDING_DIM)
            g[:, 59:65] = dp

        # [65..83] dual Champion/Hero ability slots (2 x 9 = 18)
        ab_champ_raw = obs[:, self._h_ab_champ]
        ab_unit = obs[:, self._h_ab_unit]
        ab_state = obs[:, self._h_ab_state]
        ab_cd = obs[:, self._h_ab_cd]
        ab_chg = obs[:, self._h_ab_charges]
        ab_cmd = obs[:, self._h_ab_cmd_ticks]
        ability_champ_ids = self._to_emb_id(ab_champ_raw, self.vocab_size)

        # [83..126] legal FoW opponent belief (3 + 40 = 43)
        belief = self.belief_tracker.extract_batch(obs)
        g[:, 83:86] = belief.scalars
        g[:, 86:126] = belief.per_seen_features.reshape(bsz, 40)

        # Entity rasterization onto (32, 18) grid + king_awake + ability unit coordinates
        ent_start = self.schema.header_ints
        ent_ints = self.schema.entity_ints
        max_ent = self.schema.max_entities
        e = self._e
        ent_counts = obs[:, self._h_ent_count]

        # Track priority for dominant card ID per tile (character > area > projectile > tower)
        friendly_prio = np.full((bsz, ARENA_ROWS, ARENA_COLS), -1.0, dtype=np.float32)
        enemy_prio = np.full((bsz, ARENA_ROWS, ARENA_COLS), -1.0, dtype=np.float32)
        ab_unit_pos = np.zeros((bsz, 2, 3), dtype=np.float32)  # [alive, x_norm, y_norm]

        for b in range(bsz):
            n_ent = int(ent_counts[b])
            if n_ent <= 0:
                continue
            rows = obs[b, ent_start : ent_start + min(n_ent, max_ent) * ent_ints].reshape(
                -1, ent_ints
            )
            e_ids = rows[:, e["id"]]
            kinds = rows[:, e["kind"]]
            sides = rows[:, e["side"]]
            flags = rows[:, e["flags"]]
            row_vocab = rows[:, e["row"]]

            # Tower IDs (to detect targeting_tower flag) and King awake state
            # crforge initializes King FLAG_AWAKE at tick 0 and tick 1; suppress until tick >= 2
            is_tower = kinds == self._kind_tower
            tower_id_set = set(e_ids[is_tower].tolist())
            if ticks[b] >= 2:
                king_rows = is_tower & ((flags & self._flag_king) != 0)
                own_king = king_rows & (sides == 0)
                enemy_king = king_rows & (sides == 1)
                if np.any(own_king):
                    g[b, 17] = float((flags[own_king][0] & self._flag_awake) != 0)
                if np.any(enemy_king):
                    g[b, 18] = float((flags[enemy_king][0] & self._flag_awake) != 0)

            # Controlled Champion/Hero unit coordinates (tracks newest copy via ability_unit[k])
            for k in range(2):
                uid = int(ab_unit[b, k])
                if uid >= 0:
                    matches = np.flatnonzero(e_ids == uid)
                    if len(matches) > 0:
                        m_idx = int(matches[0])
                        ab_unit_pos[b, k, 0] = 1.0
                        ab_unit_pos[b, k, 1] = float(
                            np.clip(rows[m_idx, e["x"]] / self._width_units, 0.0, 1.0)
                        )
                        ab_unit_pos[b, k, 2] = float(
                            np.clip(rows[m_idx, e["y"]] / self._height_units, 0.0, 1.0)
                        )

            # Rasterize active non-tower entities onto 18x32 tiles
            xs = rows[:, e["x"]]
            ys = rows[:, e["y"]]
            cols = np.clip((xs // int(self._tile_units)).astype(np.int64), 0, ARENA_COLS - 1)
            t_rows = np.clip((ys // int(self._tile_units)).astype(np.int64), 0, ARENA_ROWS - 1)

            hps = rows[:, e["hp"]].astype(np.float32)
            max_hps = np.maximum(1.0, rows[:, e["max_hp"]].astype(np.float32))
            shields = np.maximum(0.0, rows[:, e["shield"]].astype(np.float32))
            dxs = np.clip(rows[:, e["dx"]].astype(np.float32) / 1000.0, -1.5, 1.5)
            dys = np.clip(rows[:, e["dy"]].astype(np.float32) / 1000.0, -1.5, 1.5)
            deploy_ms = np.clip(rows[:, e["deploy_ms"]].astype(np.float32) / 3000.0, 0.0, 1.0)
            spd_pct = rows[:, e["speed_percent"]]
            hit_spd_pct = rows[:, e["hit_speed_percent"]]
            targets = rows[:, e["target"]]

            for i in range(len(rows)):
                kind = int(kinds[i])
                if kind == self._kind_tower:
                    continue
                fl = int(flags[i])
                if not (fl & self._flag_alive):
                    continue
                side = int(sides[i])
                if side not in (0, 1):
                    continue
                r_idx = int(t_rows[i])
                c_idx = int(cols[i])
                vid = int(row_vocab[i])
                emb_id = vid + 1 if 0 <= vid < self.vocab_size else 0

                hp_val = hps[i]
                mhp = max_hps[i]
                hp_frac = 1.0 if hp_val < 0.0 else float(np.clip(hp_val / mhp, 0.0, 1.0))
                log_mhp = float(np.log1p(max(0.0, rows[i, e["max_hp"]])) / 10.0)
                sh_frac = float(np.clip(shields[i] / mhp, 0.0, 1.0)) if hp_val >= 0.0 else 0.0

                if side == 0:
                    grid_base[b, 0, r_idx, c_idx] = min(
                        1.0, grid_base[b, 0, r_idx, c_idx] + 0.25
                    )
                    grid_base[b, 2, r_idx, c_idx] = max(grid_base[b, 2, r_idx, c_idx], hp_frac)
                    grid_base[b, 4, r_idx, c_idx] = max(grid_base[b, 4, r_idx, c_idx], log_mhp)
                else:
                    grid_base[b, 1, r_idx, c_idx] = min(
                        1.0, grid_base[b, 1, r_idx, c_idx] + 0.25
                    )
                    grid_base[b, 3, r_idx, c_idx] = max(grid_base[b, 3, r_idx, c_idx], hp_frac)
                    grid_base[b, 5, r_idx, c_idx] = max(grid_base[b, 5, r_idx, c_idx], log_mhp)

                grid_base[b, 6, r_idx, c_idx] = max(grid_base[b, 6, r_idx, c_idx], sh_frac)

                sp = int(spd_pct[i])
                hsp = int(hit_spd_pct[i])
                if kind == self._kind_char:
                    if sp == 0 or hsp == 0:
                        debuff = 1.0
                    elif sp < 100 or hsp < 100:
                        debuff = 0.5
                    else:
                        debuff = 0.0
                    buff = 1.0 if (sp > 100 or hsp > 100) else 0.0
                    grid_base[b, 7, r_idx, c_idx] = max(grid_base[b, 7, r_idx, c_idx], debuff)
                    grid_base[b, 8, r_idx, c_idx] = max(grid_base[b, 8, r_idx, c_idx], buff)

                grid_base[b, 9, r_idx, c_idx] = float(dxs[i])
                grid_base[b, 10, r_idx, c_idx] = float(dys[i])
                grid_base[b, 11, r_idx, c_idx] = max(
                    grid_base[b, 11, r_idx, c_idx], float(deploy_ms[i])
                )
                if int(targets[i]) in tower_id_set:
                    grid_base[b, 12, r_idx, c_idx] = 1.0
                if self._is_special_form[emb_id] > 0.5:
                    grid_base[b, 13, r_idx, c_idx] = 1.0
                if kind in (self._kind_proj, self._kind_area):
                    grid_base[b, 14, r_idx, c_idx] = 1.0 if side == 0 else -1.0
                if fl & self._flag_air:
                    grid_base[b, 15, r_idx, c_idx] = 1.0
                elif fl & (self._flag_underground | self._flag_hidden | self._flag_invisible):
                    grid_base[b, 15, r_idx, c_idx] = -1.0

                if kind == self._kind_char:
                    kind_prio = 20.0
                elif kind == self._kind_area:
                    kind_prio = 10.0
                else:
                    kind_prio = 1.0
                prio = kind_prio + log_mhp
                if side == 0 and prio > friendly_prio[b, r_idx, c_idx]:
                    friendly_prio[b, r_idx, c_idx] = prio
                    grid_friendly_ids[b, r_idx, c_idx] = emb_id
                elif side == 1 and prio > enemy_prio[b, r_idx, c_idx]:
                    enemy_prio[b, r_idx, c_idx] = prio
                    grid_enemy_ids[b, r_idx, c_idx] = emb_id

        # Populate dual Champion/Hero ability slots [65..83]
        ab_features = np.stack(
            [
                (ab_champ_raw >= 0).astype(np.float32),
                ab_unit_pos[:, :, 0],
                ab_unit_pos[:, :, 1],
                ab_unit_pos[:, :, 2],
                np.clip(ab_state.astype(np.float32) / 16.0, 0.0, 1.0),
                np.clip(ab_cd.astype(np.float32) / 30_000.0, 0.0, 1.0),
                np.clip(np.maximum(0, ab_chg).astype(np.float32) / 5.0, 0.0, 1.0),
                np.clip(ab_cmd.astype(np.float32) / 20.0, 0.0, 1.0),
                fact_masks.type_mask[:, 2:4].astype(np.float32),
            ],
            axis=-1,
        )  # (B, 2, 9)
        g[:, 65:83] = ab_features.reshape(bsz, 18)

        next_id = self._to_emb_id(obs[:, self._h_next_card], self.vocab_size)
        queue_ids = self._to_emb_id(obs[:, self._h_queue], self.vocab_size)

        priv_tuple: tuple[np.ndarray | None, ...] = (None,) * 6
        if opp_obs is not None:
            priv_tuple = self._encode_privileged(opp_obs)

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
            type_mask=fact_masks.type_mask,
            slot_mask=fact_masks.slot_mask,
            tile_mask=fact_masks.tile_mask,
            priv_scalars=priv_tuple[0],
            priv_hand_ids=priv_tuple[1],
            priv_next_id=priv_tuple[2],
            priv_queue_ids=priv_tuple[3],
            priv_deck_ids=priv_tuple[4],
            priv_ability_ids=priv_tuple[5],
        )
