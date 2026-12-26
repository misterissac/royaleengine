"""Auto-extractor of 24 normalized card/unit/spell stats from crforge game tables."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sim.jvm_utils import DEFAULT_TABLES_DIR

STAT_NAMES: tuple[str, ...] = (
    "elixir_cost",
    "dps",
    "hit_speed",
    "first_hit_delay",
    "attack_range",
    "sight_range",
    "move_speed",
    "mass_weight",
    "collision_radius",
    "splash_radius",
    "targets_air",
    "targets_ground",
    "targets_buildings_only",
    "is_air",
    "is_building",
    "is_spell",
    "crown_tower_dmg_ratio",
    "has_death_dmg",
    "has_knockback",
    "has_charge",
    "has_evo_special",
    "has_ability",
    "spawn_count",
    "deploy_time",
)
NUM_CARD_STATS = len(STAT_NAMES)  # 24

_EVO_OR_HERO_SUFFIX = re.compile(r"(_EV\d+|_hero|Hero)$")


def hero_or_evo_base_name(name: str) -> str:
    """Map an evolved/hero row name (e.g. `Firecracker_EV1`, `KnightHero`) to its base card."""
    if name == "BarbLogBarbarianHero":
        return "BarbLog"
    if name.endswith("_EV1"):
        return name[: -len("_EV1")]
    if name.endswith("_hero"):
        return name[: -len("_hero")]
    if name.endswith("Hero") and len(name) > 4:
        return name[:-4]
    return name


def build_is_eq_lut(vocab_names: Sequence[str] | None, n_vocab: int) -> np.ndarray:
    """Build bool LUT aligned to 1-based embedding IDs (`0` = pad, `i + 1` = vocab[i])."""
    n = max(1, int(n_vocab))
    lut = np.zeros(n, dtype=bool)
    if vocab_names is None:
        return lut
    for idx, name in enumerate(vocab_names):
        emb_id = idx + 1
        if emb_id >= n:
            break
        if hero_or_evo_base_name(str(name)) == "Earthquake":
            lut[emb_id] = True
    return lut


class CardStatsTable:
    """Pure-Python reader extracting normalized 24-dim stats directly from crforge tables."""

    def __init__(self, tables_dir: str | Path = DEFAULT_TABLES_DIR) -> None:
        self.tables_dir = Path(tables_dir).expanduser().resolve()
        if not self.tables_dir.is_dir():
            raise FileNotFoundError(f"crforge tables directory not found: {self.tables_dir}")

        self._tables: dict[str, dict[str, dict[str, Any]]] = {}
        for name in (
            "spells_characters",
            "spells_buildings",
            "spells_other",
            "spells_evolved",
            "spells_hero_form",
            "characters",
            "buildings",
            "projectiles",
            "area_effect_objects",
            "character_buffs",
            "character_abilities",
        ):
            path = self.tables_dir / f"{name}.json"
            if path.is_file():
                doc = json.loads(path.read_text(encoding="utf-8"))
                self._tables[name] = {
                    k: dict(v.get("columns", {})) for k, v in doc.get("rows", {}).items()
                }
            else:
                self._tables[name] = {}

        self._resolved_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._unit_to_spell: dict[str, tuple[str, dict[str, Any]]] = {}
        self._evo_cycle_need: dict[str, int] = {}
        self._build_reverse_indices()

    def _resolve_row(self, table: str, name: str, _depth: int = 0) -> dict[str, Any]:
        key = (table, name)
        if key in self._resolved_cache:
            return self._resolved_cache[key]
        rows = self._tables.get(table, {})
        raw = rows.get(name)
        if raw is None:
            return {}
        if _depth > 8:
            return dict(raw)

        merged: dict[str, Any] = {}
        base_ref = raw.get("Base")
        if isinstance(base_ref, str) and "." in base_ref:
            prefix, parent_name = base_ref.split(".", 1)
            parent_table = {
                "CHARACTER": "characters",
                "BUILDING": "buildings",
                "PROJECTILE": "projectiles",
                "AEO": "area_effect_objects",
                "BUFF": "character_buffs",
            }.get(prefix.upper(), table)
            merged.update(self._resolve_row(parent_table, parent_name, _depth + 1))

        for k, v in raw.items():
            if v is not None and v != "":
                merged[k] = v
        self._resolved_cache[key] = merged
        return merged

    def _build_reverse_indices(self) -> None:
        # Map base card -> DarkElixirCost from its EvolvedSpells list
        for tname in ("spells_characters", "spells_buildings", "spells_other"):
            for cname in self._tables[tname]:
                resolved = self._resolve_row(tname, cname)
                evo_list = resolved.get("EvolvedSpells") or []
                for evo_name in evo_list:
                    evo_cols = self._resolve_row("spells_evolved", str(evo_name))
                    need = evo_cols.get("DarkElixirCost")
                    if need:
                        self._evo_cycle_need[cname] = int(need)
                        break

        # Map summoned/linked unit/projectile/area row back to its parent spell card
        for tname in (
            "spells_characters",
            "spells_buildings",
            "spells_other",
            "spells_evolved",
            "spells_hero_form",
        ):
            for cname in self._tables[tname]:
                cols = self._resolve_row(tname, cname)
                for link_key in (
                    "SummonCharacter",
                    "SummonCharacterSecond",
                    "LinkedChampionCharacter",
                    "Projectile",
                    "AreaEffectObject",
                ):
                    target = cols.get(link_key)
                    if isinstance(target, str) and target and target not in self._unit_to_spell:
                        self._unit_to_spell[target] = (tname, cols)

    def _lookup_spell(self, name: str) -> tuple[str | None, dict[str, Any]]:
        for tname in (
            "spells_characters",
            "spells_buildings",
            "spells_other",
            "spells_evolved",
            "spells_hero_form",
        ):
            if name in self._tables[tname]:
                return tname, self._resolve_row(tname, name)
        return None, {}

    def _lookup_unit(self, name: str) -> tuple[str | None, dict[str, Any]]:
        for tname in ("characters", "buildings"):
            if name in self._tables[tname]:
                return tname, self._resolve_row(tname, name)
        return None, {}

    @staticmethod
    def _num(d: dict[str, Any], key: str, default: float = 0.0) -> float:
        val = d.get(key)
        if val is None or val == "":
            return default
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _flag(d: dict[str, Any], key: str) -> bool:
        val = d.get(key)
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return val != 0
        if isinstance(val, str):
            return val.lower() in ("true", "1", "yes")
        return False

    def _follow_projectile(self, proj_name: str, depth: int = 0) -> dict[str, Any]:
        if not proj_name or depth > 4:
            return {}
        p = self._resolve_row("projectiles", proj_name)
        if not p:
            return {}
        dmg = self._num(p, "Damage", 0.0)
        spawn = p.get("SpawnProjectile")
        if dmg <= 0.0 and isinstance(spawn, str) and spawn:
            child = self._follow_projectile(spawn, depth + 1)
            if child:
                merged = dict(p)
                for k, v in child.items():
                    if v not in (None, "", 0):
                        merged[k] = v
                spawn_mult = max(1.0, self._num(child, "SpawnCount", 1.0))
                if spawn_mult > 1.0 and self._num(child, "Damage", 0.0) > 0.0:
                    merged["Damage"] = self._num(child, "Damage", 0.0) * spawn_mult
                return merged
        return p

    @staticmethod
    def _crown_ratio_from_percent(pct: float) -> float:
        if pct == 0.0:
            return 1.0
        if pct < 0.0:
            return float(np.clip(1.0 + pct / 100.0, 0.0, 1.5))
        return float(np.clip(pct / 100.0, 0.0, 1.5))

    def stats_for_name(self, name: str) -> np.ndarray:
        """Compute normalized 24-dim float32 stat vector for any vocabulary card/entity name."""
        vec = np.zeros(NUM_CARD_STATS, dtype=np.float32)
        if not name or name == "unknown":
            return vec

        spell_table, spell = self._lookup_spell(name)
        unit_table, unit = self._lookup_unit(name)

        # If name is a summoned unit / hero form / projectile / area, check parent spell too
        parent_spell_table, parent_spell = self._unit_to_spell.get(name, (None, {}))
        eff_spell = spell if spell else parent_spell
        eff_spell_table = spell_table or parent_spell_table

        # If name is a card that summons a unit, resolve that unit
        if not unit and eff_spell:
            uname = eff_spell.get("SummonCharacter") or eff_spell.get("LinkedChampionCharacter")
            if isinstance(uname, str) and uname:
                unit_table, unit = self._lookup_unit(uname)

        # Fallback for Hero / Evo unit rows using base name if needed
        base_name = hero_or_evo_base_name(name)
        if not eff_spell and base_name != name:
            _, base_spell = self._lookup_spell(base_name)
            if base_spell:
                eff_spell = base_spell
                if not unit:
                    uname = base_spell.get("SummonCharacter")
                    if isinstance(uname, str) and uname:
                        unit_table, unit = self._lookup_unit(uname)

        proj_name = ""
        if unit and isinstance(unit.get("Projectile"), str):
            proj_name = unit["Projectile"]
        elif name in self._tables["projectiles"]:
            proj_name = name
        elif eff_spell and isinstance(eff_spell.get("Projectile"), str):
            proj_name = eff_spell["Projectile"]
        proj = self._follow_projectile(proj_name)

        area_name = ""
        if name in self._tables["area_effect_objects"]:
            area_name = name
        elif eff_spell and isinstance(eff_spell.get("AreaEffectObject"), str):
            area_name = eff_spell["AreaEffectObject"]
        elif unit and isinstance(unit.get("AreaEffectObject"), str):
            area_name = unit["AreaEffectObject"]
        area = self._resolve_row("area_effect_objects", area_name) if area_name else {}

        buff_name = area.get("Buff") if isinstance(area.get("Buff"), str) else ""
        buff = self._resolve_row("character_buffs", buff_name) if buff_name else {}

        # Determine card category flags
        is_building = bool(
            (unit_table == "buildings")
            or (unit and self._flag(unit, "IsBuilding"))
            or (eff_spell_table == "spells_buildings" and not proj_name and not area_name)
        )
        is_spell = bool(
            (not unit and (eff_spell_table == "spells_other" or bool(proj) or bool(area)))
            or (name in self._tables["projectiles"] and not unit)
            or (name in self._tables["area_effect_objects"] and not unit)
        )
        is_air = bool(unit and self._num(unit, "FlyingHeight", 0.0) > 0.0)

        # 0: elixir_cost
        mana = self._num(eff_spell, "ManaCost", 0.0)
        vec[0] = float(np.clip(mana / 10.0, 0.0, 1.0))

        # 1..4: dps, hit_speed, first_hit_delay, attack_range
        hit_speed_ms = self._num(unit, "HitSpeed", 0.0) if unit else 0.0
        load_ms = self._num(unit, "LoadTime", 0.0) if unit else 0.0
        atk_range = self._num(unit, "Range", 0.0) if unit else 0.0
        sight_range = self._num(unit, "SightRange", 0.0) if unit else 0.0

        dps = 0.0
        crown_ratio = 1.0
        if unit:
            dmg = self._num(unit, "Damage", 0.0)
            if dmg <= 0.0 and proj:
                dmg = self._num(proj, "Damage", 0.0)
            if dmg > 0.0 and hit_speed_ms > 0.0:
                dps = dmg / (hit_speed_ms / 1000.0)
            elif dmg > 0.0:
                dps = dmg
            pct = self._num(unit, "CrownTowerDamagePercent", 0.0)
            if pct == 0.0 and proj:
                pct = self._num(proj, "CrownTowerDamagePercent", 0.0)
            crown_ratio = self._crown_ratio_from_percent(pct)
        elif area or buff:
            life_ms = self._num(area, "LifeDuration", 1000.0)
            hit_ms = self._num(area, "HitSpeed", 0.0)
            if buff and isinstance(buff.get("Damage"), dict):
                bd = buff["Damage"]
                base_d = self._num(bd, "BaseDamage", 0.0)
                tower_d = self._num(bd, "TowerDamage", 0.0)
                freq_ms = max(100.0, self._num(buff, "HitFrequency", 1000.0))
                dps = base_d / (freq_ms / 1000.0)
                if base_d > 0.0:
                    crown_ratio = float(np.clip(tower_d / base_d, 0.0, 1.5))
            else:
                a_dmg = self._num(area, "Damage", 0.0)
                if a_dmg <= 0.0 and area.get("Projectile"):
                    ap = self._follow_projectile(str(area["Projectile"]))
                    a_dmg = self._num(ap, "Damage", 0.0)
                    pct = self._num(ap, "CrownTowerDamagePercent", 0.0)
                    crown_ratio = self._crown_ratio_from_percent(pct)
                else:
                    pct = self._num(area, "CrownTowerDamagePercent", 0.0)
                    crown_ratio = self._crown_ratio_from_percent(pct)
                if a_dmg > 0.0:
                    hits = max(1.0, life_ms / hit_ms) if hit_ms > 0.0 else 1.0
                    dps = (a_dmg * hits) / max(1.0, life_ms / 1000.0)
            if hit_speed_ms <= 0.0:
                hit_speed_ms = hit_ms or self._num(buff, "HitFrequency", 0.0)
        elif proj:
            p_dmg = self._num(proj, "Damage", 0.0)
            waves = max(1.0, self._num(eff_spell, "ProjectileWaves", 1.0))
            dps = p_dmg * waves
            crown_ratio = self._crown_ratio_from_percent(
                self._num(proj, "CrownTowerDamagePercent", 0.0)
            )
            if not self._flag(proj, "OnlyEnemies") and p_dmg == 0.0:
                crown_ratio = 0.0

        vec[1] = float(np.clip(dps / 400.0, 0.0, 2.0))
        vec[2] = float(np.clip(hit_speed_ms / 4000.0, 0.0, 1.5))
        vec[3] = float(np.clip(load_ms / 3000.0, 0.0, 1.5))
        vec[4] = float(np.clip(atk_range / 10000.0, 0.0, 1.5))
        vec[5] = float(np.clip(sight_range / 10000.0, 0.0, 1.5))

        # 6: move_speed
        speed = self._num(unit, "Speed", 0.0) if unit else 0.0
        if speed <= 0.0 and proj:
            speed = self._num(proj, "Speed", 0.0) / 10.0
        vec[6] = float(np.clip(speed / 120.0, 0.0, 1.5))

        # 7: mass_weight, 8: collision_radius
        vec[7] = float(np.clip(self._num(unit, "Mass", 0.0) / 20.0, 0.0, 1.5))
        vec[8] = float(np.clip(self._num(unit, "CollisionRadius", 0.0) / 1500.0, 0.0, 1.5))

        # 9: splash_radius
        splash = 0.0
        if unit:
            splash = self._num(unit, "AreaDamageRadius", 0.0)
        if splash <= 0.0 and proj:
            splash = max(
                self._num(proj, "Radius", 0.0),
                self._num(proj, "ProjectileRadius", 0.0),
            )
        if splash <= 0.0 and area:
            splash = self._num(area, "Radius", 0.0)
        if splash <= 0.0 and eff_spell:
            splash = self._num(eff_spell, "Radius", 0.0)
        vec[9] = float(np.clip(splash / 5000.0, 0.0, 1.5))

        # 10..12: targeting capabilities
        if unit:
            t_air = self._flag(unit, "AttacksAir")
            t_gnd = self._flag(unit, "AttacksGround")
            t_bld_only = self._flag(unit, "TargetOnlyBuildings")
        elif proj:
            t_air = self._flag(proj, "AoeToAir")
            t_gnd = self._flag(proj, "AoeToGround")
            t_bld_only = False
        elif area:
            flt = str(area.get("Filter", "")).lower()
            t_air = "air" in flt or ("ground" not in flt and bool(flt))
            t_gnd = "ground" in flt or ("air" not in flt and bool(flt))
            t_bld_only = "building" in flt and "character" not in flt
        else:
            t_air = t_gnd = t_bld_only = False

        vec[10] = 1.0 if t_air else 0.0
        vec[11] = 1.0 if t_gnd else 0.0
        vec[12] = 1.0 if t_bld_only else 0.0

        # 13..16: domain flags & crown tower ratio
        vec[13] = 1.0 if is_air else 0.0
        vec[14] = 1.0 if is_building else 0.0
        vec[15] = 1.0 if is_spell else 0.0
        vec[16] = float(crown_ratio)

        # 17..21: special mechanic tags
        has_death_dmg = bool(
            unit
            and (
                self._num(unit, "DeathDamage", 0.0) > 0.0
                or bool(unit.get("DeathSpawnCharacter"))
                or self._num(unit, "DeathSpawnCount", 0.0) > 0.0
            )
        )
        has_knockback = bool(
            (
                unit
                and (
                    self._num(unit, "Pushback", 0.0) > 0.0
                    or self._num(unit, "AttackPushBack", 0.0) > 0.0
                )
            )
            or (proj and self._num(proj, "Pushback", 0.0) > 0.0)
        )
        has_charge = bool(unit and self._num(unit, "ChargeRange", 0.0) > 0.0)
        has_evo_special = bool(
            "_EV" in name
            or (eff_spell_table == "spells_evolved")
            or (self._num(eff_spell, "DarkElixirCost", 0.0) > 0.0)
        )
        has_ability = bool(
            (unit and bool(unit.get("Ability")))
            or bool(eff_spell.get("HeroAbility"))
            or bool(eff_spell.get("LinkedChampionCharacter"))
            or eff_spell.get("CardForm") == "HeroForm"
            or name.endswith("Hero")
            or name in self._tables["character_abilities"]
        )
        vec[17] = 1.0 if has_death_dmg else 0.0
        vec[18] = 1.0 if has_knockback else 0.0
        vec[19] = 1.0 if has_charge else 0.0
        vec[20] = 1.0 if has_evo_special else 0.0
        vec[21] = 1.0 if has_ability else 0.0

        # 22: spawn_count, 23: deploy_time
        spawn_cnt = self._num(eff_spell, "SummonNumber", 0.0)
        if spawn_cnt <= 0.0 and (unit or is_spell):
            spawn_cnt = 1.0
        deploy_ms = self._num(unit, "DeployTime", 0.0) if unit else 0.0
        if deploy_ms <= 0.0:
            deploy_ms = self._num(eff_spell, "CustomDeployTime", 0.0)
        vec[22] = float(np.clip(spawn_cnt / 15.0, 0.0, 1.5))
        vec[23] = float(np.clip(deploy_ms / 3000.0, 0.0, 1.5))

        return np.nan_to_num(vec, nan=0.0, posinf=1.5, neginf=0.0).astype(np.float32)

    def build_vocab_matrix(self, vocab_names: Sequence[str]) -> np.ndarray:
        """Build `(len(vocab_names) + 1, 24)` float32 stat matrix (index 0 = zeros for none)."""
        mat = np.zeros((len(vocab_names) + 1, NUM_CARD_STATS), dtype=np.float32)
        for idx, name in enumerate(vocab_names):
            mat[idx + 1] = self.stats_for_name(name)
        return mat

    def evo_cycle_need_for_vocab(self, vocab_names: Sequence[str]) -> np.ndarray:
        """Return int32 array `(len(vocab_names) + 1,)` of DarkElixirCost per card (0 if none)."""
        out = np.zeros(len(vocab_names) + 1, dtype=np.int32)
        for idx, name in enumerate(vocab_names):
            need = self._evo_cycle_need.get(name, 0)
            if need <= 0:
                base = hero_or_evo_base_name(name)
                need = self._evo_cycle_need.get(base, 0)
            out[idx + 1] = need
        return out
