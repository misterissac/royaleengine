"""Simulator-agnostic Tower-Troop observation contract (v3.1) and Tier-1 dead-reckoning tracker."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from sim.action_space import ARENA_COLS, ARENA_ROWS
from sim.jvm_utils import DEFAULT_TABLES_DIR

if TYPE_CHECKING:
    from crforge_env.schema import Schema

NUM_TOWER_ARCHETYPES = 16
TOWER_SPEC_STAT_DIM = 11
TOWER_PRINCESS_DYN_DIM = 12
TOWER_KING_DYN_DIM = 9
TOWER_SPATIAL_CHANNELS = 4

ARCH_UNKNOWN = 0
ARCH_PRINCESS = 1
ARCH_CANNONEER = 2
ARCH_DAGGER_DUCHESS = 3
ARCH_ROYAL_CHEF = 4
ARCH_GOBLIN_QUEEN = 5

NAME_TO_ARCHETYPE: dict[str, int] = {
    "PrincessTower": ARCH_PRINCESS,
    "King_PrincessTowers": ARCH_PRINCESS,
    "Cannoneer": ARCH_CANNONEER,
    "King_CannonTowers": ARCH_CANNONEER,
    "DaggerDuchess": ARCH_DAGGER_DUCHESS,
    "King_KnifeTowers": ARCH_DAGGER_DUCHESS,
    "ChefTower": ARCH_ROYAL_CHEF,
    "King_ChefTowers": ARCH_ROYAL_CHEF,
    "GoblinQueen": ARCH_GOBLIN_QUEEN,
    "King_GoblinQueen": ARCH_GOBLIN_QUEEN,
}

ARCHETYPE_TO_BUILDING: dict[int, str] = {
    ARCH_PRINCESS: "PrincessTower",
    ARCH_CANNONEER: "Cannoneer",
    ARCH_DAGGER_DUCHESS: "DaggerDuchess",
    ARCH_ROYAL_CHEF: "ChefTower",
}

CHEF_BAR_SCALE = 20.0


class TowerTroopRegistry:
    """Reads tower-troop static profiles and resource parameters from game tables."""

    def __init__(self, tables_dir: str | Path = DEFAULT_TABLES_DIR) -> None:
        self.tables_dir = Path(tables_dir).expanduser().resolve()
        b_doc = self._load_json("buildings.json")
        p_doc = self._load_json("projectiles.json")
        a_doc = self._load_json("actions.json")

        self._buildings: dict[str, dict[str, Any]] = {
            k: dict(v.get("columns", {})) for k, v in (b_doc.get("rows") or {}).items()
        }
        self._projectiles: dict[str, dict[str, Any]] = {
            k: dict(v.get("columns", {})) for k, v in (p_doc.get("rows") or {}).items()
        }
        self._actions: dict[str, dict[str, Any]] = dict(a_doc.get("actions") or {})

        self.duchess_params: dict[str, float] = self._extract_duchess_params()
        self.chef_params: dict[str, float] = self._extract_chef_params()
        self.arch_stats: dict[int, np.ndarray] = self._build_archetype_stats()
        self.arch_hit_speed_ms: dict[int, float] = self._build_hit_speeds()
        self.arch_load_ms: dict[int, float] = self._build_load_times()

    def _load_json(self, name: str) -> dict[str, Any]:
        p = self.tables_dir / name
        if not p.is_file():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    def _extract_duchess_params(self) -> dict[str, float]:
        cols = self._buildings.get("DaggerDuchess", {})
        burst = cols.get("OnStartingAction")
        fields = burst if isinstance(burst, dict) else {}
        return {
            "max_charges": float(fields.get("MaxChargeCount", 8) or 8),
            "recharge_ms": float(fields.get("RechargeTime", 900) or 900),
            "recharge_inc": float(fields.get("RechargeIncrement", 1) or 1),
            "hit_speed_ms": float(cols.get("HitSpeed", 500) or 500),
        }

    def _extract_chef_params(self) -> dict[str, float]:
        act = self._actions.get("ChefTower_CookingAction") or {}
        fields = act.get("fields") if isinstance(act.get("fields"), dict) else {}
        return {
            "start_delay_ms": float(fields.get("StartCookingDelay", 13000) or 13000),
            "contribution_needed": float(fields.get("ContributionNeeded", 23000) or 23000),
            "contribution_baseline": float(fields.get("ContributionBaseline", 300) or 300),
            "contribution_idle": float(fields.get("ContributionIdle", 350) or 350),
            "contribution_attacking": float(fields.get("ContributionAttacking", 0) or 0),
            "contribution_destroyed": float(fields.get("ContributionDestroyed", 0) or 0),
            "bar_scale": CHEF_BAR_SCALE,
        }

    def _build_hit_speeds(self) -> dict[int, float]:
        out: dict[int, float] = {}
        for arch, b_name in ARCHETYPE_TO_BUILDING.items():
            cols = self._buildings.get(b_name, {})
            out[arch] = max(1.0, float(cols.get("HitSpeed", 800) or 800))
        return out

    def _build_load_times(self) -> dict[int, float]:
        out: dict[int, float] = {}
        for arch, b_name in ARCHETYPE_TO_BUILDING.items():
            cols = self._buildings.get(b_name, {})
            out[arch] = max(1.0, float(cols.get("LoadTime", cols.get("HitSpeed", 800)) or 800))
        return out

    def _build_archetype_stats(self) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for arch, b_name in ARCHETYPE_TO_BUILDING.items():
            cols = self._buildings.get(b_name, {})
            hp = float(cols.get("Hitpoints", 1400) or 1400)
            hit_speed_ms = max(1.0, float(cols.get("HitSpeed", 800) or 800))
            load_ms = float(cols.get("LoadTime", 0) or 0)
            rng = float(cols.get("Range", 7500) or 7500)
            proj_name = cols.get("Projectile")
            proj_cols = self._projectiles.get(str(proj_name), {}) if proj_name else {}
            dmg = float(cols.get("Damage") or proj_cols.get("Damage") or 50.0)
            splash_rad = float(
                cols.get("AreaDamageRadius") or proj_cols.get("AreaDamageRadius") or 0.0
            )
            is_splash = 1.0 if splash_rad > 0.0 else 0.0
            dps = dmg / (hit_speed_ms / 1000.0)
            has_burst = 1.0 if arch == ARCH_DAGGER_DUCHESS else 0.0
            max_chg = self.duchess_params["max_charges"] if has_burst > 0.5 else 0.0
            has_support = 1.0 if arch == ARCH_ROYAL_CHEF else 0.0
            vec = np.array(
                [
                    np.log1p(max(0.0, hp)) / 10.0,
                    float(np.clip(dmg / 400.0, 0.0, 2.0)),
                    float(np.clip(dps / 300.0, 0.0, 2.0)),
                    float(np.clip(hit_speed_ms / 3000.0, 0.0, 2.0)),
                    float(np.clip(load_ms / 2000.0, 0.0, 2.0)),
                    float(np.clip(rng / 10000.0, 0.0, 1.5)),
                    is_splash,
                    has_burst,
                    float(np.clip(max_chg / 10.0, 0.0, 2.0)),
                    has_support,
                    1.0,  # spec_known
                ],
                dtype=np.float32,
            )
            out[arch] = vec
        return out

    def spec_stats_for(self, arch: int) -> np.ndarray:
        """Return `(11,)` normalized spec vector for `arch`."""
        vec = self.arch_stats.get(int(arch))
        if vec is None:
            return np.zeros(TOWER_SPEC_STAT_DIM, dtype=np.float32)
        return vec


class TowerResourceTracker:
    """Vectorized Tier-1 dead-reckoning estimator for Duchess ammo and Royal Chef cook timer."""

    def __init__(
        self,
        schema: Schema,
        vocab_names: Sequence[str],
        registry: TowerTroopRegistry,
    ) -> None:
        self.schema = schema
        self.registry = registry
        self._e = dict(schema.entity)
        self._tick_idx = schema.header["tick"][0]
        self._ent_count_idx = schema.header["entity_count"][0]
        self._width_units = float(schema.width_units)
        self._height_units = float(schema.height_units)
        self._kind_tower = schema.kinds["tower"]
        self._kind_proj = schema.kinds["projectile"]
        self._flag_alive = schema.flags["alive"]
        self._flag_king = schema.flags["king"]
        self._flag_awake = schema.flags["awake"]
        self._flag_no_attack = schema.flags["no_attack"]

        name_to_vid = {n: i for i, n in enumerate(vocab_names)}
        self._vid_to_arch: dict[int, int] = {}
        for name, arch in NAME_TO_ARCHETYPE.items():
            if name in name_to_vid:
                self._vid_to_arch[name_to_vid[name]] = arch
        self._duchess_proj_vid = name_to_vid.get("TowerKnifeThrowerProjectile", -1)
        self._chef_pancake_vid = name_to_vid.get("ChefTower_pancake_projectile", -1)
        self._stun_buff_vids = frozenset(
            name_to_vid[n]
            for n in ("Freeze", "Zap", "IceWizardSlow", "Electrocute", "Stun")
            if n in name_to_vid
        )

        self._bsz = 0
        self._alloc(1)

    def _alloc(self, bsz: int) -> None:
        b = max(1, int(bsz))
        max_chg = self.registry.duchess_params["max_charges"]
        start_delay = self.registry.chef_params["start_delay_ms"]
        self._bsz = b
        self._last_tick = np.full(b, -1, dtype=np.int64)
        self._duchess_charges = np.full((b, 4), max_chg, dtype=np.float32)
        self._duchess_depleted = np.zeros((b, 4), dtype=np.float32)
        self._duchess_recharge_ms = np.zeros((b, 4), dtype=np.float32)
        self._duchess_prev_atk_ms = np.zeros((b, 4), dtype=np.int64)
        self._chef_delay_left_ms = np.full((b, 2), start_delay, dtype=np.float32)
        self._chef_bar = np.zeros((b, 2), dtype=np.float32)
        self._seen_proj_ids: list[set[int]] = [set() for _ in range(b)]

    def _ensure_capacity(self, min_bsz: int) -> None:
        need = max(1, int(min_bsz))
        if need <= self._bsz:
            return
        old_bsz = self._bsz
        old_last_tick = self._last_tick
        old_duchess_charges = self._duchess_charges
        old_duchess_depleted = self._duchess_depleted
        old_duchess_recharge_ms = self._duchess_recharge_ms
        old_duchess_prev_atk_ms = self._duchess_prev_atk_ms
        old_chef_delay_left_ms = self._chef_delay_left_ms
        old_chef_bar = self._chef_bar
        old_seen_proj_ids = self._seen_proj_ids
        self._alloc(need)
        if old_bsz > 0:
            self._last_tick[:old_bsz] = old_last_tick
            self._duchess_charges[:old_bsz] = old_duchess_charges
            self._duchess_depleted[:old_bsz] = old_duchess_depleted
            self._duchess_recharge_ms[:old_bsz] = old_duchess_recharge_ms
            self._duchess_prev_atk_ms[:old_bsz] = old_duchess_prev_atk_ms
            self._chef_delay_left_ms[:old_bsz] = old_chef_delay_left_ms
            self._chef_bar[:old_bsz] = old_chef_bar
            for idx in range(old_bsz):
                self._seen_proj_ids[idx] = old_seen_proj_ids[idx]

    def reset_slot(self, b: int) -> None:
        max_chg = self.registry.duchess_params["max_charges"]
        start_delay = self.registry.chef_params["start_delay_ms"]
        self._last_tick[b] = -1
        self._duchess_charges[b] = max_chg
        self._duchess_depleted[b] = 0.0
        self._duchess_recharge_ms[b] = 0.0
        self._duchess_prev_atk_ms[b] = 0
        self._chef_delay_left_ms[b] = start_delay
        self._chef_bar[b] = 0.0
        self._seen_proj_ids[b].clear()

    def snapshot_slot(self, slot_idx: int) -> dict[str, Any] | None:
        """Return a defensive copy of slot `slot_idx`'s tracked tower-troop state."""
        b = int(slot_idx)
        if b < 0 or b >= self._bsz or int(self._last_tick[b]) < 0:
            return None
        return {
            "last_tick": int(self._last_tick[b]),
            "duchess_charges": self._duchess_charges[b].copy(),
            "duchess_depleted": self._duchess_depleted[b].copy(),
            "duchess_recharge_ms": self._duchess_recharge_ms[b].copy(),
            "duchess_prev_atk_ms": self._duchess_prev_atk_ms[b].copy(),
            "chef_delay_left_ms": self._chef_delay_left_ms[b].copy(),
            "chef_bar": self._chef_bar[b].copy(),
            "seen_proj_ids": set(self._seen_proj_ids[b]),
        }

    def seed_slots(self, bsz: int, snapshot: dict[str, Any] | None) -> None:
        """Allocate `bsz` slots and seed every slot with `snapshot` (or reset if None)."""
        b_cnt = max(1, int(bsz))
        if b_cnt != self._bsz:
            self._alloc(b_cnt)
        if snapshot is None:
            for b in range(b_cnt):
                self.reset_slot(b)
            return
        self._last_tick[:] = int(snapshot["last_tick"])
        self._duchess_charges[:] = snapshot["duchess_charges"]
        self._duchess_depleted[:] = snapshot["duchess_depleted"]
        self._duchess_recharge_ms[:] = snapshot["duchess_recharge_ms"]
        self._duchess_prev_atk_ms[:] = snapshot["duchess_prev_atk_ms"]
        self._chef_delay_left_ms[:] = snapshot["chef_delay_left_ms"]
        self._chef_bar[:] = snapshot["chef_bar"]
        seen = snapshot["seen_proj_ids"]
        for b in range(b_cnt):
            self._seen_proj_ids[b] = set(seen)

    def extract_and_step(
        self,
        obs: np.ndarray,
        tower_tiles: list[tuple[int, int, slice, slice]],
        *,
        slot_ids: Sequence[int] | np.ndarray | None = None,
        exact_gauge_dropout_p: float = 0.0,
        gauge_mask_dropout_p: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract `v3.1` tower tensors from `(B, seat_ints)` FAIR observations."""
        bsz = int(obs.shape[0])
        if slot_ids is None:
            if bsz != self._bsz:
                self._alloc(bsz)
            slot_seq: list[int] | None = None
        else:
            slot_seq = [int(s) for s in slot_ids]
            if len(slot_seq) != bsz:
                raise ValueError(
                    f"slot_ids length ({len(slot_seq)}) must match obs batch size ({bsz})"
                )
            need = max(slot_seq, default=0) + 1
            if need > self._bsz:
                self._ensure_capacity(need)

        arch_ids = np.full((bsz, 2), ARCH_PRINCESS, dtype=np.int64)
        spec_stats = np.zeros((bsz, 2, TOWER_SPEC_STAT_DIM), dtype=np.float32)
        princess_dyn = np.zeros((bsz, 4, TOWER_PRINCESS_DYN_DIM), dtype=np.float32)
        king_dyn = np.zeros((bsz, 2, TOWER_KING_DYN_DIM), dtype=np.float32)
        tower_spatial = np.zeros(
            (bsz, TOWER_SPATIAL_CHANNELS, ARENA_ROWS, ARENA_COLS), dtype=np.float32
        )

        ent_start = self.schema.header_ints
        ent_ints = self.schema.entity_ints
        max_ent = self.schema.max_entities
        e = self._e
        ticks = obs[:, self._tick_idx].astype(np.int64)
        ent_counts = obs[:, self._ent_count_idx].astype(np.int64)
        half_w = 0.5 * self._width_units

        max_chg = self.registry.duchess_params["max_charges"]
        rech_time = max(1.0, self.registry.duchess_params["recharge_ms"])
        rech_inc = self.registry.duchess_params["recharge_inc"]

        chef_p = self.registry.chef_params
        chef_full = max(1.0, chef_p["contribution_needed"] * chef_p["bar_scale"])

        for b in range(bsz):
            sid = slot_seq[b] if slot_seq is not None else b
            cur_tick = int(ticks[b])
            prev_tick = int(self._last_tick[sid])
            if cur_tick <= 1 or prev_tick < 0 or cur_tick < prev_tick:
                self.reset_slot(sid)
                dt_ticks = 0
            else:
                dt_ticks = cur_tick - prev_tick
            dt_ms = float(dt_ticks * 50)
            self._last_tick[sid] = cur_tick

            n_ent = int(ent_counts[b])
            rows = (
                obs[b, ent_start : ent_start + min(n_ent, max_ent) * ent_ints].reshape(-1, ent_ints)
                if n_ent > 0
                else np.zeros((0, ent_ints), dtype=np.int32)
            )
            kinds = rows[:, e["kind"]] if len(rows) else np.empty(0, dtype=np.int32)
            sides = rows[:, e["side"]] if len(rows) else np.empty(0, dtype=np.int32)
            flags = rows[:, e["flags"]] if len(rows) else np.empty(0, dtype=np.int32)
            row_vids = rows[:, e["row"]] if len(rows) else np.empty(0, dtype=np.int32)
            e_ids = rows[:, e["id"]] if len(rows) else np.empty(0, dtype=np.int32)

            is_tower = kinds == self._kind_tower
            is_king = is_tower & ((flags & self._flag_king) != 0)
            is_princess = is_tower & (~is_king)
            tower_id_set = set(e_ids[is_tower].tolist()) if len(rows) else set()

            # Track projectile spawns for Duchess knives & Chef pancakes
            duchess_shots = [0, 0, 0, 0]
            chef_throws = [0, 0]
            if len(rows) and (self._duchess_proj_vid >= 0 or self._chef_pancake_vid >= 0):
                proj_idx = np.flatnonzero(kinds == self._kind_proj)
                for pi in proj_idx:
                    pid = int(e_ids[pi])
                    if pid in self._seen_proj_ids[sid]:
                        continue
                    self._seen_proj_ids[sid].add(pid)
                    pvid = int(row_vids[pi])
                    pside = int(sides[pi])
                    if pside not in (0, 1):
                        continue
                    if pvid == self._duchess_proj_vid:
                        lane = 0 if float(rows[pi, e["x"]]) < half_w else 1
                        duchess_shots[pside * 2 + lane] += 1
                    elif pvid == self._chef_pancake_vid:
                        chef_throws[pside] += 1

            # Determine side Princess archetype & dynamic slots [own_L, own_R, en_L, en_R]
            side_arch = [ARCH_UNKNOWN, ARCH_UNKNOWN]
            p_slot_present = [False, False, False, False]
            p_slot_attacking = [False, False, False, False]
            p_slot_hsp = [100.0, 100.0, 100.0, 100.0]

            for ti in np.flatnonzero(is_princess):
                side = int(sides[ti])
                if side not in (0, 1):
                    continue
                vid = int(row_vids[ti])
                arch = self._vid_to_arch.get(vid, ARCH_UNKNOWN)
                if arch != ARCH_UNKNOWN and side_arch[side] == ARCH_UNKNOWN:
                    side_arch[side] = arch
                lane = 0 if float(rows[ti, e["x"]]) < half_w else 1
                slot = side * 2 + lane
                p_slot_present[slot] = True
                fl = int(flags[ti])
                alive = 1.0 if (fl & self._flag_alive) else 0.0
                hp = max(0.0, float(rows[ti, e["hp"]]))
                mhp = max(1.0, float(rows[ti, e["max_hp"]]))
                hp_frac = float(np.clip(hp / mhp, 0.0, 1.0))
                log_mhp = float(np.log1p(max(0.0, float(rows[ti, e["max_hp"]]))) / 10.0)
                atk_ms = max(0, int(rows[ti, e["attack_ms"]]))
                load_ms = max(0, int(rows[ti, e["load_ms"]]))
                tgt = int(rows[ti, e["target"]])
                is_atk = (atk_ms > 0) or (load_ms > 0) or (tgt >= 0 and tgt not in tower_id_set)
                p_slot_attacking[slot] = is_atk and (alive > 0.5)
                hsp_val = max(0.0, float(rows[ti, e["hit_speed_percent"]]))
                p_slot_hsp[slot] = hsp_val if hsp_val > 0 else 100.0

                hit_sp_base = self.registry.arch_hit_speed_ms.get(arch, 800.0)
                load_base = self.registry.arch_load_ms.get(arch, 800.0)
                no_atk = 1.0 if (fl & self._flag_no_attack) else 0.0

                princess_dyn[b, slot, 0] = alive
                princess_dyn[b, slot, 1] = hp_frac
                princess_dyn[b, slot, 2] = log_mhp
                princess_dyn[b, slot, 3] = 1.0 if is_atk else 0.0
                princess_dyn[b, slot, 4] = float(np.clip(atk_ms / hit_sp_base, 0.0, 1.0))
                princess_dyn[b, slot, 5] = float(np.clip(load_ms / load_base, 0.0, 1.0))
                princess_dyn[b, slot, 6] = no_atk

                if arch == ARCH_DAGGER_DUCHESS and alive > 0.5:
                    # Also detect close-range zero-flight shots via attack_ms rising edge
                    prev_a = int(self._duchess_prev_atk_ms[sid, slot])
                    if duchess_shots[slot] > 0:
                        self._duchess_charges[sid, slot] = max(
                            0.0, self._duchess_charges[sid, slot] - float(duchess_shots[slot])
                        )
                    elif prev_a == 0 and atk_ms > 0:
                        self._duchess_charges[sid, slot] = max(
                            0.0, self._duchess_charges[sid, slot] - 1.0
                        )
                    self._duchess_prev_atk_ms[sid, slot] = atk_ms

                    # Empty calibration when F_NO_ATTACK is active without stun buff
                    stunned = False
                    bcnt = min(3, max(0, int(rows[ti, e["buff_count"]])))
                    for bi in range(bcnt):
                        if int(rows[ti, e[f"buff_{bi}"]]) in self._stun_buff_vids:
                            stunned = True
                            break
                    if (fl & self._flag_no_attack) and not stunned:
                        self._duchess_charges[sid, slot] = 0.0
                        self._duchess_depleted[sid, slot] = 1.0
                    elif not is_atk and self._duchess_charges[sid, slot] < max_chg and dt_ms > 0.0:
                        self._duchess_recharge_ms[sid, slot] += dt_ms * (p_slot_hsp[slot] / 100.0)
                        while (
                            self._duchess_recharge_ms[sid, slot] >= rech_time
                            and self._duchess_charges[sid, slot] < max_chg
                        ):
                            self._duchess_recharge_ms[sid, slot] -= rech_time
                            self._duchess_charges[sid, slot] = min(
                                max_chg, self._duchess_charges[sid, slot] + rech_inc
                            )
                        if self._duchess_charges[sid, slot] >= max_chg:
                            self._duchess_recharge_ms[sid, slot] = 0.0
                        if self._duchess_charges[sid, slot] >= 2.0:
                            self._duchess_depleted[sid, slot] = 0.0
                    if self._duchess_charges[sid, slot] <= 0.0:
                        self._duchess_depleted[sid, slot] = 1.0

                    princess_dyn[b, slot, 7] = 1.0  # res_known
                    princess_dyn[b, slot, 8] = 0.0  # res_is_exact (Tier-1 tracker)
                    princess_dyn[b, slot, 9] = float(
                        np.clip(self._duchess_charges[sid, slot] / max(1.0, max_chg), 0.0, 1.0)
                    )
                    princess_dyn[b, slot, 10] = self._duchess_depleted[sid, slot]
                    princess_dyn[b, slot, 11] = float(
                        np.clip(self._duchess_recharge_ms[sid, slot] / rech_time, 0.0, 1.0)
                    )

            # King towers & Chef cook timer
            for ki in np.flatnonzero(is_king):
                side = int(sides[ki])
                if side not in (0, 1):
                    continue
                vid = int(row_vids[ki])
                k_arch = self._vid_to_arch.get(vid, ARCH_UNKNOWN)
                if side_arch[side] == ARCH_UNKNOWN and k_arch != ARCH_UNKNOWN:
                    side_arch[side] = k_arch
                fl = int(flags[ki])
                alive = 1.0 if (fl & self._flag_alive) else 0.0
                hp = max(0.0, float(rows[ki, e["hp"]]))
                mhp = max(1.0, float(rows[ki, e["max_hp"]]))
                awake = 1.0 if (cur_tick >= 2 and (fl & self._flag_awake)) else 0.0
                king_dyn[b, side, 0] = alive
                king_dyn[b, side, 1] = float(np.clip(hp / mhp, 0.0, 1.0))
                mhp_raw = max(0.0, float(rows[ki, e["max_hp"]]))
                king_dyn[b, side, 2] = float(np.log1p(mhp_raw) / 10.0)
                king_dyn[b, side, 3] = awake

                if side_arch[side] == ARCH_ROYAL_CHEF and alive > 0.5:
                    if dt_ms > 0.0:
                        rem_ms = dt_ms
                        if self._chef_delay_left_ms[sid, side] > 0.0:
                            used = min(rem_ms, self._chef_delay_left_ms[sid, side])
                            self._chef_delay_left_ms[sid, side] -= used
                            rem_ms -= used
                        if rem_ms > 0.0:
                            # Substep in 50ms chunks matching ChefCooking.java
                            n_sub = max(1, int(round(rem_ms / 50.0)))
                            sub_sec = rem_ms / (1000.0 * float(n_sub))
                            rate = chef_p["contribution_baseline"]
                            for lane in (0, 1):
                                sl_idx = side * 2 + lane
                                if not p_slot_present[sl_idx] or princess_dyn[b, sl_idx, 0] < 0.5:
                                    rate += chef_p["contribution_destroyed"]
                                elif p_slot_attacking[sl_idx]:
                                    rate += chef_p["contribution_attacking"] * (
                                        p_slot_hsp[sl_idx] / 100.0
                                    )
                                else:
                                    rate += chef_p["contribution_idle"] * (
                                        p_slot_hsp[sl_idx] / 100.0
                                    )
                            self._chef_bar[sid, side] = min(
                                chef_full,
                                self._chef_bar[sid, side]
                                + rate * sub_sec * chef_p["bar_scale"] * n_sub,
                            )
                    if chef_throws[side] > 0:
                        self._chef_bar[sid, side] = max(
                            0.0, self._chef_bar[sid, side] - float(chef_throws[side]) * chef_full
                        )
                    sup_prog = float(np.clip(self._chef_bar[sid, side] / chef_full, 0.0, 1.0))
                    king_dyn[b, side, 4] = 1.0  # sup_known
                    king_dyn[b, side, 5] = 0.0  # sup_is_exact (Tier-1 tracker)
                    king_dyn[b, side, 6] = sup_prog
                    king_dyn[b, side, 7] = float(
                        np.clip(
                            self._chef_delay_left_ms[sid, side]
                            / max(1.0, chef_p["start_delay_ms"]),
                            0.0,
                            1.0,
                        )
                    )
                    king_dyn[b, side, 8] = 1.0 if sup_prog >= 0.999 else 0.0

            for side in (0, 1):
                if side_arch[side] == ARCH_UNKNOWN:
                    side_arch[side] = ARCH_PRINCESS
                arch_ids[b, side] = side_arch[side]
                spec_stats[b, side] = self.registry.spec_stats_for(side_arch[side])

            # Optional observability dropout for cross-simulator robustness
            if rng is not None and (exact_gauge_dropout_p > 0.0 or gauge_mask_dropout_p > 0.0):
                if gauge_mask_dropout_p > 0.0 and float(rng.random()) < gauge_mask_dropout_p:
                    princess_dyn[b, :, 7:12] = 0.0
                    king_dyn[b, :, 4:9] = 0.0
                elif exact_gauge_dropout_p > 0.0 and float(rng.random()) < exact_gauge_dropout_p:
                    princess_dyn[b, :, 8] = 0.0
                    king_dyn[b, :, 5] = 0.0

            # Paint lane-specific resource overlays onto tower tiles (Z2 equivariant!)
            for side, t_idx, r_sl, c_sl in tower_tiles:
                if t_idx in (0, 3):  # King
                    s_i = 0 if t_idx == 0 else 1
                    if king_dyn[b, s_i, 4] > 0.5:
                        tower_spatial[b, 2 + s_i, r_sl, c_sl] = king_dyn[b, s_i, 6]
                else:
                    p_slot = {1: 0, 2: 1, 4: 2, 5: 3}[t_idx]
                    if princess_dyn[b, p_slot, 7] > 0.5:
                        tower_spatial[b, side, r_sl, c_sl] = princess_dyn[b, p_slot, 9]

        return arch_ids, spec_stats, princess_dyn, king_dyn, tower_spatial
