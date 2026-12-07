"""Clean-room depth-scaled search rule teacher on crforge (Blitz/ClashRoyaleAi pattern).

Depth 0: fast deterministic/heuristic policy (`teacher(obs, mask, rng) -> action`).
Depth 1: single batched `SnapshotManager.batched_lookahead` over top heuristic candidates.
Depth 2: `SnapshotManager.fork_fair_determinized` + 20-tick advance + batched minimax over
         opponent Depth-0 replies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from crforge_env import LadderConfig, VectorBattle
from crforge_env.schema import Schema
from crforge_env.vector import SpellFacts, UnitFacts

from features.card_stats import CardStatsTable
from sim.action_space import ACTION_WAIT, ARENA_COLS, ARENA_ROWS, FactorizedActionSpace
from sim.crforge_snapshot import SnapshotManager
from sim.deck_pool import HOG_26_EQ
from sim.jvm_utils import default_jvm_args, resolve_crforge_paths
from training.reward import tower_hp_potential


class SearchTeacher:
    """Clean-room rule + lookahead teacher supporting all meta decks and dual abilities."""

    ELIXIR = 10_000

    def __init__(
        self,
        *,
        depth: int = 0,
        horizon_ticks: int = 25,
        max_candidates: int = 6,
        depth2_top_k: int = 3,
        depth2_opp_replies: int = 2,
        reseed: int = 1337,
        card_stats: CardStatsTable | None = None,
        install: str | Path | None = None,
        tables: str | Path | None = None,
    ) -> None:
        if depth not in (0, 1, 2):
            raise ValueError(f"SearchTeacher depth must be 0, 1, or 2, got {depth}")
        self.depth = int(depth)
        self.horizon_ticks = int(horizon_ticks)
        self.max_candidates = max(1, int(max_candidates))
        self.depth2_top_k = max(1, int(depth2_top_k))
        self.depth2_opp_replies = max(1, int(depth2_opp_replies))
        self.reseed = int(reseed)
        self.card_stats = card_stats
        self._install = install
        self._tables = tables

        self.schema: Schema | None = None
        self.action_space: FactorizedActionSpace | None = None
        self.vocab_names: tuple[str, ...] = ()
        self.card_types: dict[int, str] = {}
        self.spell_facts: dict[int, SpellFacts] = {}
        self.unit_facts: dict[int, UnitFacts] = {}
        self.siege_cards: frozenset[int] = frozenset()
        self.attack_cards: frozenset[int] = frozenset()
        self.tank_cards: frozenset[int] = frozenset()
        self.direct_tower_cards: frozenset[int] = frozenset()
        self.building_dmg_spells: frozenset[int] = frozenset()

        self._scratch_vb: VectorBattle | None = None
        self._scratch_cfg_sig: tuple[int, int, int, int] | None = None
        self._fork_seed_counter = 100

    def bind(self, vector: VectorBattle) -> SearchTeacher:
        """Bind schema, vocabulary, and card/spell/unit metadata from a live `VectorBattle`."""
        self.schema = vector.schema
        self.action_space = FactorizedActionSpace.from_schema(self.schema)
        self.vocab_names = tuple(vector.vocabulary)
        self.card_types = vector.card_types()
        self.spell_facts = vector.spell_facts()
        self.unit_facts = vector.unit_facts()

        if self.card_stats is None and self._tables is not None:
            self.card_stats = CardStatsTable(self._tables)

        reach = (25 - 14) * self.schema.tile_units
        self.siege_cards = frozenset(
            cid
            for cid, uf in self.unit_facts.items()
            if self.card_types.get(cid) == "building" and uf.building and uf.range >= reach
        )
        self.attack_cards = self.siege_cards | frozenset(
            cid
            for cid, uf in self.unit_facts.items()
            if self.card_types.get(cid) == "troop" and uf.buildings_only
        )
        self.tank_cards = frozenset(
            cid
            for cid in (self.attack_cards - self.siege_cards)
            if self.unit_facts[cid].hitpoints >= 2500
        )

        # Direct-tower deploy cards (GoblinBarrel, GoblinDrill, Miner, Graveyard)
        direct_names = {"GoblinBarrel", "GoblinDrill", "Miner", "Graveyard"}
        self.direct_tower_cards = frozenset(
            vector.card_id(n) for n in direct_names if n in vector._ids
        )
        eq_names = {"Earthquake", "Poison", "Fireball", "Rocket", "Lightning"}
        self.building_dmg_spells = frozenset(
            vector.card_id(n) for n in eq_names if n in vector._ids
        )
        self._populate_aoe_spell_facts(vector)
        return self

    def _populate_aoe_spell_facts(self, vector: VectorBattle) -> None:
        """Backfill `SpellFacts` for multi-tick area spells (`Earthquake`, `Poison`)."""
        missing = [
            cid
            for cid, fact in self.spell_facts.items()
            if fact.damage == 0 and fact.tower_damage == 0 and 0 <= cid < len(self.vocab_names)
        ]
        if not missing:
            return
        try:
            _, tbl = resolve_crforge_paths(self._install, self._tables)
        except Exception:
            return
        spells_p = tbl / "spells_other.json"
        aeo_p = tbl / "area_effect_objects.json"
        buffs_p = tbl / "character_buffs.json"
        if not (spells_p.is_file() and aeo_p.is_file() and buffs_p.is_file()):
            return
        try:
            spells_rows = json.loads(spells_p.read_text(encoding="utf-8")).get("rows", {})
            aeo_rows = json.loads(aeo_p.read_text(encoding="utf-8")).get("rows", {})
            buff_rows = json.loads(buffs_p.read_text(encoding="utf-8")).get("rows", {})
        except Exception:
            return

        level = int(vector.metadata.get("config", {}).get("level", 11))
        rarity_base = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9, "Champion": 11}

        for cid in missing:
            name = self.vocab_names[cid]
            sp_cols = (spells_rows.get(name) or {}).get("columns", {})
            aeo_name = sp_cols.get("AreaEffectObject")
            if not aeo_name:
                continue
            aeo_cols = (aeo_rows.get(aeo_name) or {}).get("columns", {})
            buff_name = aeo_cols.get("Buff")
            if not buff_name:
                continue
            buff_cols = (buff_rows.get(buff_name) or {}).get("columns", {})
            dmg_info = buff_cols.get("Damage") or {}
            base_dmg = float(dmg_info.get("BaseDamage") or 0)
            tower_dmg = float(dmg_info.get("TowerDamage") or 0)
            if base_dmg <= 0 and tower_dmg <= 0:
                continue

            life_ms = float(aeo_cols.get("LifeDuration") or 0)
            hit_freq = float(buff_cols.get("HitFrequency") or 1000)
            ticks = max(1, int(round(life_ms / max(1.0, hit_freq)))) if life_ms > 0 else 1
            rarity = str(buff_cols.get("Rarity") or aeo_cols.get("Rarity") or "Common")
            base_lvl = rarity_base.get(rarity, 1)
            scale = 1.1 ** max(0, level - base_lvl)

            fact = self.spell_facts[cid]
            filt = str(aeo_cols.get("Filter") or "").lower()
            hits_air = False if "ground" in filt else fact.hits_air
            radius = fact.radius or int(aeo_cols.get("Radius") or sp_cols.get("Radius") or 0)
            self.spell_facts[cid] = SpellFacts(
                radius=radius,
                damage=int(round(base_dmg * scale)) * ticks,
                tower_damage=int(round(tower_dmg * scale)) * ticks,
                hits_air=hits_air,
                hits_ground=True,
                roll=fact.roll,
                max_targets=fact.max_targets,
            )

    def close(self) -> None:
        if self._scratch_vb is not None:
            self._scratch_vb.close()
            self._scratch_vb = None

    def _ensure_bound(self) -> Schema:
        if self.schema is None:
            raise RuntimeError("SearchTeacher must be bound via `bind(vector)` before acting")
        return self.schema

    def _ensure_scratch_vb(self, source_vb: VectorBattle, capacity: int) -> VectorBattle:
        cfg = source_vb.metadata.get("config", {})
        sig = (
            int(cfg.get("decision_ticks", 5)),
            int(cfg.get("level", 11)),
            int(cfg.get("tower_level", 11)),
            int(cfg.get("max_ticks", 6000)),
        )
        if (
            self._scratch_vb is not None
            and self._scratch_vb.count >= capacity
            and self._scratch_cfg_sig == sig
        ):
            return self._scratch_vb
        self.close()
        inst, tbl = resolve_crforge_paths(self._install, self._tables)
        vb = VectorBattle(
            capacity,
            min(4, capacity),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=sig[0],
                level=sig[1],
                tower_level=sig[2],
                max_ticks=sig[3],
            ),
            jvm_args=default_jvm_args(),
        )
        vb.reset(
            list(range(1, capacity + 1)),
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        self._scratch_vb = vb
        self._scratch_cfg_sig = sig
        return vb

    @staticmethod
    def _tile_from_xy(s: Schema, x: int, y: int) -> tuple[int, int]:
        return (
            min(max(x // s.tile_units, 0), s.cols - 1),
            min(max(y // s.tile_units, 0), s.rows - 1),
        )

    @staticmethod
    def _nearest_open_tile(
        mask: np.ndarray, s: Schema, slot: int, col: int, row: int
    ) -> int | None:
        act = s.play(slot, col, row)
        if mask[act]:
            return act
        n_tiles = s.cols * s.rows
        first = 1 + slot * n_tiles
        open_tiles = np.flatnonzero(mask[first : first + n_tiles])
        if len(open_tiles) == 0:
            return None
        rows, cols = np.divmod(open_tiles, s.cols)
        nearest = int(np.argmin((cols - col) ** 2 + (rows - row) ** 2))
        return int(first + open_tiles[nearest])

    def _slot_has_open(self, mask: np.ndarray, s: Schema, slot: int) -> bool:
        n_tiles = s.cols * s.rows
        start = 1 + slot * n_tiles
        return bool(mask[start : start + n_tiles].any())

    def propose_candidates(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> list[tuple[int, float]]:
        """Generate `(action_id, heuristic_score)` candidates ordered best-first."""
        s = self._ensure_bound()
        e = s.entity
        rows = s.entities(observation)
        hand = [int(x) for x in s.field(observation, "hand_card")]
        costs = [int(x) for x in s.field(observation, "hand_cost")]
        elixir = int(s.field(observation, "elixir")) - int(s.field(observation, "elixir_reserved"))
        pending_count = int(s.field(observation, "pending_count"))
        play_open = int(s.field(observation, "play_open_in_ticks"))

        candidates: dict[int, float] = {ACTION_WAIT: 0.05 if elixir < 85_000 else -1.5}

        def _add(act: int | None, score: float) -> None:
            if act is not None and mask[act]:
                prev = candidates.get(act)
                if prev is None or score > prev:
                    candidates[act] = float(score)

        enemy_chars = rows[
            (rows[:, e["kind"]] == s.kinds["character"])
            & (rows[:, e["side"]] == 1)
            & ((rows[:, e["flags"]] & s.flags["alive"]) != 0)
            & ((rows[:, e["flags"]] & (s.flags["hidden"] | s.flags["underground"])) == 0)
        ]
        own_chars = rows[
            (rows[:, e["kind"]] == s.kinds["character"])
            & (rows[:, e["side"]] == 0)
            & ((rows[:, e["flags"]] & s.flags["alive"]) != 0)
        ]
        enemy_buildings = enemy_chars[(enemy_chars[:, e["flags"]] & s.flags["building"]) != 0]

        # 1. Dual Champion/Hero abilities (ability(0) & ability(1))
        ab_units = [int(x) for x in s.field(observation, "ability_unit")]
        ab_cmds = [int(x) for x in s.field(observation, "ability_command_ticks")]
        for k in range(s.ability_slots):
            ab_act = s.ability(k)
            if not mask[ab_act] or ab_cmds[k] > 0:
                continue
            uid = ab_units[k]
            score = -1.0
            if uid >= 0 and len(own_chars) > 0:
                match = own_chars[own_chars[:, e["id"]] == uid]
                if len(match) > 0:
                    u = match[0]
                    ux, uy = int(u[e["x"]]), int(u[e["y"]])
                    uhp = float(u[e["hp"]]) / max(1.0, float(u[e["max_hp"]]))
                    nearby_enemies = 0
                    if len(enemy_chars) > 0:
                        dx = enemy_chars[:, e["x"]].astype(np.int64) - ux
                        dy = enemy_chars[:, e["y"]].astype(np.int64) - uy
                        nearby_enemies = int((dx * dx + dy * dy <= 4500 * 4500).sum())
                    # Use lane-switch/hero ability when low HP, swarmed, or meaningfully engaged
                    if (
                        (uhp < 0.45 and (nearby_enemies >= 1 or uy > 16_000))
                        or nearby_enemies >= 2
                        or (uy > 16_000 and nearby_enemies >= 1)
                        or (uy > 20_000 and uhp < 0.55)
                    ):
                        score = 4.5 + 0.5 * nearby_enemies
            _add(ab_act, score)

        if play_open > 0:
            ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
            return ranked[: self.max_candidates]

        # 2. Tower-finishing spells & value spells (plus Earthquake on buildings+tower)
        enemy_towers = rows[
            (rows[:, e["kind"]] == s.kinds["tower"])
            & (rows[:, e["side"]] == 1)
            & ((rows[:, e["flags"]] & s.flags["alive"]) != 0)
            & (rows[:, e["hp"]] > 0)
        ]
        if pending_count == 0:
            for sl, cid in enumerate(hand):
                if not self._slot_has_open(mask, s, sl):
                    continue
                fact = self.spell_facts.get(cid)
                if fact is None:
                    continue
                # Finish tower
                if not fact.roll and fact.tower_damage > 0:
                    for tw in enemy_towers:
                        if fact.tower_damage >= float(tw[e["hp"]] + tw[e["shield"]]):
                            col, row = self._tile_from_xy(s, int(tw[e["x"]]), int(tw[e["y"]]))
                            _add(s.play(sl, col, row), 25.0)
                # Value spell on enemy troop group
                if len(enemy_chars) > 0:
                    air = (enemy_chars[:, e["flags"]] & s.flags["air"]) != 0
                    hittable = np.where(air, fact.hits_air, fact.hits_ground)
                    if int(hittable.sum()) >= 2:
                        ex = enemy_chars[hittable, e["x"]]
                        ey = enemy_chars[hittable, e["y"]]
                        cx = int(np.median(ex))
                        cy = int(np.median(ey))
                        col, row = self._tile_from_xy(s, cx, cy)
                        if fact.roll:
                            row = max(0, row - 2)
                        dx = ex - (col * s.tile_units + s.tile_units // 2)
                        dy = ey - (row * s.tile_units + s.tile_units // 2)
                        if fact.roll:
                            hits = int(
                                (
                                    (np.abs(dx) <= fact.radius)
                                    & (dy >= -fact.radius)
                                    & (dy <= fact.roll)
                                ).sum()
                            )
                        else:
                            hits = int((dx * dx + dy * dy <= fact.radius * fact.radius).sum())
                        if hits >= 2:
                            _add(s.play(sl, col, row), 3.0 + 1.2 * hits)
                # Earthquake / Spell hitting enemy defensive building + princess tower
                if cid in self.building_dmg_spells and len(enemy_buildings) > 0:
                    eb = enemy_buildings[0]
                    col, row = self._tile_from_xy(s, int(eb[e["x"]]), int(eb[e["y"]]))
                    # Nudge toward nearest princess tower if close
                    row = min(ARENA_ROWS - 1, row + 1)
                    _add(s.play(sl, col, row), 5.5)

        # 3. Defense against threats on our half (y < 16000)
        threats = (
            enemy_chars[enemy_chars[:, e["y"]] < s.height_units // 2]
            if len(enemy_chars) > 0
            else enemy_chars
        )
        if len(threats) > 0 and pending_count == 0:
            deepest_idx = int(np.argmin(threats[:, e["y"]]))
            tx = int(threats[deepest_idx, e["x"]])
            ty = int(threats[deepest_idx, e["y"]])
            lane = 0 if tx < s.width_units // 2 else 1
            threat_is_air = bool(threats[deepest_idx, e["flags"]] & s.flags["air"])
            for sl, cid in enumerate(hand):
                if not self._slot_has_open(mask, s, sl):
                    continue
                ctype = self.card_types.get(cid)
                if ctype == "building" and cid not in self.siege_cards:
                    # Center pull / anti-EQ Cannon placement
                    b_col = 8 if lane == 0 else 9
                    b_row = 11 if ty < 11_000 else 10
                    _add(self._nearest_open_tile(mask, s, sl, b_col, b_row), 6.2 - 0.3 * costs[sl])
                elif ctype == "troop" and cid not in self.attack_cards:
                    uf = self.unit_facts.get(cid)
                    if uf is not None and uf.range >= 3500:
                        # Ranged troop behind Princess tower or offset center
                        col = 3 if lane == 0 else 14
                        row = 3
                    else:
                        # Melee/distraction troop slightly center-offset from threat
                        t_col, t_row = self._tile_from_xy(s, tx, ty)
                        col = min(max(t_col + (1 if lane == 0 else -1), 1), ARENA_COLS - 2)
                        row = min(max(t_row - 1, 2), 13)
                    bonus = 0.0
                    if (
                        threat_is_air
                        and self.card_stats is not None
                        and 0 <= cid < len(self.vocab_names)
                    ):
                        targets_air = (
                            self.card_stats.stats_for_name(self.vocab_names[cid])[10] > 0.5
                        )
                        bonus = 1.8 if targets_air else -2.5
                    _add(
                        self._nearest_open_tile(mask, s, sl, col, row),
                        5.4 - 0.35 * costs[sl] + bonus,
                    )

        # 4. Offense & Support
        en_left = int(s.field(observation, "enemy_left_hp"))
        en_right = int(s.field(observation, "enemy_right_hp"))
        if en_left == en_right:
            target_lane = int(rng.integers(2))
        else:
            target_lane = 0 if (0 < en_left < en_right or en_right == 0) else 1
        bridge_col = 3 if target_lane == 0 else 14
        tower_row_en = 25

        # Support our own advancing win-condition on the board
        own_attackers = [
            row
            for row in own_chars
            if (int(row[e["y"]]) > 11_000) and (int(row[e["flags"]]) & s.flags["building"]) == 0
        ]
        if own_attackers and elixir >= 40_000:
            lead = max(own_attackers, key=lambda r: int(r[e["y"]]))
            l_col, l_row = self._tile_from_xy(s, int(lead[e["x"]]), int(lead[e["y"]]))
            sup_row = max(1, min(14, l_row - 2))
            for sl, cid in enumerate(hand):
                if (
                    self.card_types.get(cid) == "troop"
                    and cid not in self.attack_cards
                    and self._slot_has_open(mask, s, sl)
                ):
                    _add(
                        self._nearest_open_tile(mask, s, sl, l_col, sup_row),
                        3.4 + 0.2 * costs[sl],
                    )

        # Launch attack when elixir is healthy (>= 5.0, or >= 4.0 w/ support/lead) or near 10
        enemy_elixir = int(s.field(observation, "enemy_elixir"))
        elixir_lead = elixir - enemy_elixir
        has_support = len(own_attackers) > 0
        can_attack = (
            (elixir >= 50_000 and len(threats) == 0)
            or (elixir >= 40_000 and len(threats) == 0 and (has_support or elixir_lead >= 15_000))
            or elixir >= 65_000
        )
        if can_attack:
            for sl, cid in enumerate(hand):
                if not self._slot_has_open(mask, s, sl):
                    continue
                if cid in self.direct_tower_cards:
                    _add(self._nearest_open_tile(mask, s, sl, bridge_col, tower_row_en), 4.1)
                elif cid in self.attack_cards:
                    if cid in self.tank_cards:
                        if elixir >= 60_000:
                            _add(self._nearest_open_tile(mask, s, sl, bridge_col, 1), 4.1)
                    else:
                        if elixir < 50_000 and enemy_elixir >= 70_000 and not has_support:
                            continue
                        hog_score = 3.6 if elixir < 60_000 else 3.9
                        if has_support or elixir_lead >= 20_000:
                            hog_score += 0.2
                        if len(enemy_buildings) > 0:
                            hog_score -= 0.8
                        _add(self._nearest_open_tile(mask, s, sl, bridge_col, 14), hog_score)
                elif cid in self.building_dmg_spells and costs[sl] <= 4:
                    fact = self.spell_facts.get(cid)
                    if fact is not None and fact.tower_damage > 0:
                        target_hp = en_left if target_lane == 0 else en_right
                        if elixir >= 50_000 or (0 < target_hp <= fact.tower_damage):
                            eq_score = 3.1 if elixir < 70_000 else 3.4
                            if 0 < target_hp <= fact.tower_damage:
                                eq_score = 4.3
                            _add(
                                self._nearest_open_tile(
                                    mask, s, sl, bridge_col, tower_row_en
                                ),
                                eq_score,
                            )
                elif elixir >= 85_000 and self.card_types.get(cid) in ("troop", "building"):
                    row = 1 if self.card_types.get(cid) == "troop" else 10
                    col = bridge_col if self.card_types.get(cid) == "troop" else 8
                    _add(self._nearest_open_tile(mask, s, sl, col, row), 2.5 - 0.1 * costs[sl])

        ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[: self.max_candidates]

    def evaluate_state(self, seat_obs: np.ndarray) -> float:
        """Evaluate a state from the perspective of `seat_obs`'s player (higher = better)."""
        s = self._ensure_bound()
        res = int(s.field(seat_obs, "result"))
        if res == s.results["won"]:
            return 100.0
        if res == s.results["lost"]:
            return -100.0

        crowns = int(s.field(seat_obs, "crowns"))
        crowns_en = int(s.field(seat_obs, "crowns_enemy"))
        phi = float(tower_hp_potential(s, seat_obs))

        elixir = float(s.field(seat_obs, "elixir")) / float(self.ELIXIR)
        res_e = float(s.field(seat_obs, "elixir_reserved")) / float(self.ELIXIR)
        en_elix = float(s.field(seat_obs, "enemy_elixir")) / float(self.ELIXIR)

        e = s.entity
        rows = s.entities(seat_obs)
        board_bal = 0.0
        for row in rows:
            kind = int(row[e["kind"]])
            if kind != s.kinds["character"]:
                continue
            fl = int(row[e["flags"]])
            if not (fl & s.flags["alive"]):
                continue
            side = int(row[e["side"]])
            if side not in (0, 1):
                continue
            mhp = max(1.0, float(row[e["max_hp"]]))
            hp = float(row[e["hp"]])
            hp_frac = 1.0 if hp < 0.0 else float(np.clip(hp / mhp, 0.0, 1.0))
            val = np.log1p(mhp) * 0.4 * hp_frac
            y_prog = float(row[e["y"]]) / float(s.height_units)
            if side == 0:
                board_bal += val * (0.8 + 0.4 * y_prog)
            else:
                board_bal -= val * (0.8 + 0.4 * (1.0 - y_prog))

        # Penalize premature King wake when both enemy Princesses still stand
        king_pen = 0.0
        if int(s.field(seat_obs, "tick")) > 0:
            en_l = int(s.field(seat_obs, "enemy_left_hp"))
            en_r = int(s.field(seat_obs, "enemy_right_hp"))
            en_k = int(s.field(seat_obs, "enemy_king_hp"))
            en_km = int(s.field(seat_obs, "enemy_king_max_hp"))
            if en_l > 0 and en_r > 0 and en_k < en_km:
                king_pen = 5.0

        return (
            15.0 * float(crowns - crowns_en)
            + 25.0 * phi
            + board_bal
            + 0.6 * ((elixir - res_e) - en_elix)
            - king_pen
        )

    def __call__(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> int:
        """Depth-0 compatible `Policy(obs, mask, rng) -> action` interface."""
        return self.propose_candidates(observation, mask, rng)[0][0]

    def act(
        self,
        vb: VectorBattle,
        env_idx: int,
        seat: int,
        rng: np.random.Generator,
    ) -> int:
        """Choose an action for `(env_idx, seat)` using configured search depth (0, 1, or 2)."""
        self._ensure_bound()
        obs = vb.observations[env_idx, seat]
        mask = vb.masks[env_idx, seat]
        cands = self.propose_candidates(obs, mask, rng)
        if self.depth == 0 or len(cands) <= 1:
            return cands[0][0]

        if self.depth == 1:
            actions = [a for a, _ in cands]
            obs_la, info_la = SnapshotManager.batched_lookahead(
                vb,
                indices=[env_idx] * len(actions),
                seats=[seat] * len(actions),
                actions=actions,
                horizon_ticks=self.horizon_ticks,
                reseed=self.reseed,
            )
            fault_col = vb.schema.info["fault"]
            best_act = actions[0]
            best_val = -1e18
            for j, act in enumerate(actions):
                if int(info_la[j, fault_col]) != 0:
                    continue
                val = self.evaluate_state(obs_la[j]) + 0.05 * cands[j][1]
                if val > best_val:
                    best_val = val
                    best_act = act
            return best_act

        # Depth 2: fair determinized forks -> advance 4 decisions -> minimax over opponent replies
        top_cands = cands[: self.depth2_top_k]
        k = len(top_cands)
        scratch = self._ensure_scratch_vb(vb, k)
        target_indices = list(range(k))
        self._fork_seed_counter += k
        shuffles = [self.reseed + self._fork_seed_counter + j for j in range(k)]
        seeds = [self.reseed * 17 + self._fork_seed_counter + j for j in range(k)]
        SnapshotManager.fork_fair_determinized(
            vb, env_idx, seat, scratch, target_indices, shuffles, seeds
        )

        # Apply each candidate action on step 0, then advance 3 more steps (20 ticks total)
        s = scratch.schema
        for step_i in range(4):
            scratch.actions[:, 0] = ACTION_WAIT
            scratch.actions[:, 1] = ACTION_WAIT
            if step_i == 0:
                for j, (cand_act, _) in enumerate(top_cands):
                    scratch.actions[j, seat] = cand_act
            scratch.step()

        opp_seat = 1 - seat
        la_indices: list[int] = []
        la_seats: list[int] = []
        la_actions: list[int] = []
        cand_slice: list[tuple[int, int]] = []
        for j in range(k):
            if scratch.dones[j]:
                cand_slice.append((len(la_indices), len(la_indices)))
                continue
            opp_cands = self.propose_candidates(
                scratch.observations[j, opp_seat],
                scratch.masks[j, opp_seat],
                rng,
            )[: self.depth2_opp_replies]
            if not opp_cands:
                opp_cands = [(ACTION_WAIT, 0.0)]
            start = len(la_indices)
            for opp_act, _ in opp_cands:
                la_indices.append(j)
                la_seats.append(opp_seat)
                la_actions.append(opp_act)
            cand_slice.append((start, len(la_indices)))

        if not la_indices:
            return top_cands[0][0]

        obs_la, info_la = SnapshotManager.batched_lookahead(
            scratch,
            indices=la_indices,
            seats=la_seats,
            actions=la_actions,
            horizon_ticks=self.horizon_ticks,
            reseed=self.reseed + 1,
        )
        fault_col = s.info["fault"]
        best_act = top_cands[0][0]
        best_score = -1e18
        for j, (cand_act, heur) in enumerate(top_cands):
            st, en = cand_slice[j]
            if st == en:
                # Battle ended before opp lookahead; evaluate terminal state directly for `seat`
                worst_val = self.evaluate_state(scratch.observations[j, seat])
            else:
                # Zero-sum: opponent's evaluated score negated gives `seat`'s minimax score
                vals = [
                    -self.evaluate_state(obs_la[r])
                    for r in range(st, en)
                    if int(info_la[r, fault_col]) == 0
                ]
                worst_val = min(vals) if vals else -1e18
            total = worst_val + 0.05 * heur
            if total > best_score:
                best_score = total
                best_act = cand_act
        return best_act

    def act_batch(
        self,
        vb: VectorBattle,
        env_indices: np.ndarray,
        seats: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Select actions for a batch of `(env_idx, seat)` pairs."""
        out = np.zeros(len(env_indices), dtype=np.int32)
        if self.depth == 0:
            for idx, (ei, st) in enumerate(zip(env_indices, seats, strict=True)):
                out[idx] = self(vb.observations[int(ei), int(st)], vb.masks[int(ei), int(st)], rng)
            return out
        if self.depth == 1:
            # Single batched lookahead call across all active envs
            la_env: list[int] = []
            la_seat: list[int] = []
            la_act: list[int] = []
            spans: list[tuple[int, int, list[tuple[int, float]]]] = []
            for ei, st in zip(env_indices, seats, strict=True):
                cands = self.propose_candidates(
                    vb.observations[int(ei), int(st)], vb.masks[int(ei), int(st)], rng
                )
                start = len(la_act)
                for act, _ in cands:
                    la_env.append(int(ei))
                    la_seat.append(int(st))
                    la_act.append(int(act))
                spans.append((start, len(la_act), cands))
            obs_la, info_la = SnapshotManager.batched_lookahead(
                vb,
                indices=la_env,
                seats=la_seat,
                actions=la_act,
                horizon_ticks=self.horizon_ticks,
                reseed=self.reseed,
            )
            fault_col = vb.schema.info["fault"]
            for idx, (st_i, _en_i, cands) in enumerate(spans):
                best_act = cands[0][0]
                best_val = -1e18
                for r_off, (act, heur) in enumerate(cands):
                    r = st_i + r_off
                    if int(info_la[r, fault_col]) != 0:
                        continue
                    val = self.evaluate_state(obs_la[r]) + 0.05 * heur
                    if val > best_val:
                        best_val = val
                        best_act = act
                out[idx] = best_act
            return out

        for idx, (ei, st) in enumerate(zip(env_indices, seats, strict=True)):
            out[idx] = self.act(vb, int(ei), int(st), rng)
        return out
