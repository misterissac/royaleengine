"""Clean-room adapter bridging crforge FAIR observations to FirstLight_CR / FL-Royale policies.

This module translates crforge seat observations (`Schema` v4 + `masks`) into FirstLight_CR's
versioned JSON contracts (`EpisodeConfigV1`, `ObservationV1`, `ActionV1`) and communicates with
`serve_policy.py` over a separate subprocess stdin/stdout pipe so no FirstLight_CR Python code or
weights are imported into RoyaleEngine core modules.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from crforge_env.schema import Schema

from sim.deck_pool import SLOT_EVOLUTION, SLOT_HERO

DEFAULT_FIRSTLIGHT_DIR = Path(__file__).resolve().parent.parent / "third_party" / "FirstLight_CR"
DEFAULT_EVERLIGHT_CHECKPOINT = (
    DEFAULT_FIRSTLIGHT_DIR / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
)
_BATCH_SERVER_SCRIPT = Path(__file__).resolve().parent / "fl_batch_server.py"
_KAGGLE_FIRSTLIGHT_CANDIDATES = (
    Path("/kaggle/working/firstlight_everlight_v15"),
    Path("/kaggle/input/firstlight-everlight-v15"),
    Path("/kaggle/input/datasets/izyghk/firstlight-everlight-v15"),
)


def resolve_firstlight_paths(
    firstlight_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> tuple[Path, Path]:
    """Locate FirstLight_CR root and Everlight checkpoint across local and Kaggle layouts."""
    root_cand: Path | None = None
    if firstlight_dir:
        p = Path(firstlight_dir).expanduser().resolve()
        if p.is_dir():
            root_cand = p
    if root_cand is None and os.environ.get("FIRSTLIGHT_DIR"):
        p = Path(os.environ["FIRSTLIGHT_DIR"]).expanduser().resolve()
        if p.is_dir():
            root_cand = p
    if root_cand is None:
        for cand in _KAGGLE_FIRSTLIGHT_CANDIDATES:
            if (cand / "native_runner").is_dir():
                root_cand = cand
                break
    if root_cand is None:
        root_cand = DEFAULT_FIRSTLIGHT_DIR

    ckpt_cand: Path | None = None
    if checkpoint:
        p = Path(checkpoint).expanduser().resolve()
        if p.is_file():
            ckpt_cand = p
    if ckpt_cand is None and os.environ.get("EVERLIGHT_CHECKPOINT"):
        p = Path(os.environ["EVERLIGHT_CHECKPOINT"]).expanduser().resolve()
        if p.is_file():
            ckpt_cand = p
    if ckpt_cand is None:
        for base in (root_cand, *_KAGGLE_FIRSTLIGHT_CANDIDATES, DEFAULT_FIRSTLIGHT_DIR):
            for rel in (
                Path("checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt"),
                Path("v15-general-il100-kl5e-2-v80.pt"),
            ):
                cand = base / rel
                if cand.is_file():
                    ckpt_cand = cand.resolve()
                    break
            if ckpt_cand is not None:
                break
    if ckpt_cand is None:
        ckpt_cand = DEFAULT_EVERLIGHT_CHECKPOINT
    return root_cand.resolve(), ckpt_cand.resolve()

TOWER_TROOP_NAME_TO_ID: dict[str, int] = {
    "King_PrincessTowers": 159_000_000,
    "King_CannonTowers": 159_000_001,
    "King_KnifeTowers": 159_000_002,
    "King_ChefTowers": 159_000_004,
}
PRINCESS_TOWER_TROOP_ID = 159_000_000

# Positive provenance tags required by FirstLight_CR StrictContractMixin when optional runtime
# blocks are populated.
_NATIVE_DERIVED = "native_derived"
_SEMANTIC_PROVENANCE_VERSION = "semantic-provenance.v1"
_POSITIVE_PLAYER_PROVENANCE = {
    "version": _SEMANTIC_PROVENANCE_VERSION,
    "field_evidence": {
        "ability_runtime_states": _NATIVE_DERIVED,
        "evolution_runtime_states": _NATIVE_DERIVED,
    },
}
_POSITIVE_EVOLUTION_PROVENANCE = {
    "version": _SEMANTIC_PROVENANCE_VERSION,
    "field_evidence": {
        "deck_slot": _NATIVE_DERIVED,
        "phase": _NATIVE_DERIVED,
        "base_form_id": _NATIVE_DERIVED,
        "current_form_id": _NATIVE_DERIVED,
        "next_form_id": _NATIVE_DERIVED,
        "cycle_required": _NATIVE_DERIVED,
        "cycle_remaining": _NATIVE_DERIVED,
        "ready": _NATIVE_DERIVED,
        "active": _NATIVE_DERIVED,
        "deployments_in_cycle": _NATIVE_DERIVED,
    },
}
_POSITIVE_ABILITY_PROVENANCE = {
    "version": _SEMANTIC_PROVENANCE_VERSION,
    "field_evidence": {
        "source_entity": _NATIVE_DERIVED,
        "phase": _NATIVE_DERIVED,
        "elixir_cost": _NATIVE_DERIVED,
        "cooldown_ms": _NATIVE_DERIVED,
        "remaining_cooldown_ms": _NATIVE_DERIVED,
        "charges": _NATIVE_DERIVED,
        "available": _NATIVE_DERIVED,
        "cast_started_tick": "unknown",
        "active_until_tick": "unknown",
        "target_entity": "unknown",
        "target_position": "unknown",
    },
}
_POSITIVE_PROJECTILE_PROVENANCE = {
    "version": _SEMANTIC_PROVENANCE_VERSION,
    "field_evidence": {
        "phase": _NATIVE_DERIVED,
        "source_entity": "unknown",
        "source_card_id": "unknown",
        "target_entity": "unknown",
        "target_position": "unknown",
        "spawn_tick": "unknown",
        "expected_impact_tick": "unknown",
        "impact_tick": "unknown",
        "velocity": "unknown",
        "damage": "unknown",
        "radius_tiles": "unknown",
        "homing": "unknown",
        "deflected": "unknown",
        "drag_stage": "unknown",
    },
}
_POSITIVE_ENTITY_PROJECTILE_PROVENANCE = {
    "version": _SEMANTIC_PROVENANCE_VERSION,
    "field_evidence": {
        "shield_state": "unknown",
        "effect_states": "unknown",
        "attack_state": "unknown",
        "projectile_state": _NATIVE_DERIVED,
        "visibility_state": "unknown",
        "ability_states": "unknown",
        "evolution_state": "unknown",
    },
}


@dataclass(frozen=True)
class FirstLightCardMeta:
    """Static metadata for one competitive card in FirstLight_CR's 15.535.13 catalog."""

    card_id: int
    name: str
    kind: str
    elixir_cost: float
    form_availability: int
    ability_ids: tuple[str, ...]
    evolution_cycle_required: int | None
    evolution_form_id: str | None
    building_footprint: tuple[int, int] | None


@dataclass(frozen=True)
class FirstLightAbilityMeta:
    """Static metadata for a Champion / Hero ability in FirstLight_CR."""

    ability_id: str
    source_card_id: int
    elixir_cost: float
    cooldown_ms: int
    charges: int


class FirstLightCatalogIndex:
    """Loads FirstLight_CR's static JSON tables without importing FirstLight_CR Python code."""

    def __init__(self, firstlight_dir: str | Path | None = None) -> None:
        if firstlight_dir is None:
            self.root, _ = resolve_firstlight_paths()
        else:
            self.root = Path(firstlight_dir).expanduser().resolve()
        comp = self.root / "native_runner" / "data" / "competitive"
        if not comp.is_dir():
            raise FileNotFoundError(f"FirstLight_CR competitive data directory not found: {comp}")

        def _load_comp_json(stem: str) -> Any:
            raw_json = comp / f"{stem}.json"
            if raw_json.is_file():
                return json.loads(raw_json.read_text(encoding="utf-8"))
            gz_json = comp / f"{stem}.json.gz"
            if gz_json.is_file():
                return json.loads(gzip.decompress(gz_json.read_bytes()))
            raise FileNotFoundError(
                f"FirstLight_CR competitive data file not found: {raw_json} or {gz_json}"
            )

        support = _load_comp_json("card_support")
        specs_doc = _load_comp_json("card_specs")
        proj_doc = _load_comp_json("projectiles")
        catalogs_doc = _load_comp_json("model_catalogs")

        support_by_id = {int(row["card_id"]): row for row in support["supported_cards"]}
        footprints: dict[int, tuple[int, int]] = {
            27_000_000: (3, 3),  # Cannon
            27_000_001: (3, 3),  # GoblinHut
            27_000_002: (3, 3),  # Mortar
            27_000_003: (3, 3),  # InfernoTower
            27_000_004: (3, 3),  # BombTower
            27_000_005: (3, 3),  # BarbarianHut
            27_000_006: (2, 2),  # Tesla
            27_000_007: (3, 3),  # Elixir Collector
            27_000_008: (3, 3),  # Xbow
            27_000_009: (3, 3),  # Tombstone
            27_000_012: (3, 3),  # GoblinCage
        }

        self.cards_by_name: dict[str, FirstLightCardMeta] = {}
        self.cards_by_id: dict[int, FirstLightCardMeta] = {}
        for spec in specs_doc["specs"]:
            cid = int(spec["card_id"])
            if cid not in support_by_id:
                continue
            sup = support_by_id[cid]
            evo = spec.get("evolution")
            meta = FirstLightCardMeta(
                card_id=cid,
                name=str(spec["name"]),
                kind=str(spec["kind"]),
                elixir_cost=float(spec["elixir_cost"]),
                form_availability=int(sup["form_availability"]),
                ability_ids=tuple(str(a) for a in spec.get("ability_ids", ())),
                evolution_cycle_required=(
                    int(evo["cycle_required"])
                    if isinstance(evo, dict) and evo.get("cycle_required") is not None
                    else None
                ),
                evolution_form_id=(
                    str(evo["evolution_form_id"])
                    if isinstance(evo, dict) and evo.get("evolution_form_id")
                    else None
                ),
                building_footprint=footprints.get(cid),
            )
            self.cards_by_name[meta.name] = meta
            self.cards_by_id[cid] = meta

        self.abilities_by_id: dict[str, FirstLightAbilityMeta] = {}
        self.ability_unit_to_card_id: dict[str, int] = {}
        for ab in specs_doc.get("abilities", ()):
            aid = str(ab["ability_id"])
            src_cid = int(ab["source_card_id"])
            self.abilities_by_id[aid] = FirstLightAbilityMeta(
                ability_id=aid,
                source_card_id=src_cid,
                elixir_cost=float(ab.get("elixir_cost") or 1.0),
                cooldown_ms=int(ab.get("cooldown_ms") or 0),
                charges=int(ab.get("charges") or 1),
            )
            if src_cid in self.cards_by_id:
                self.ability_unit_to_card_id[self.cards_by_id[src_cid].name] = src_cid
            for rec in ab.get("source_records", ()):
                rec_str = str(rec)
                if "#" not in rec_str:
                    continue
                suffix = rec_str.split("#", 1)[1]
                if "." not in suffix:
                    continue
                prefix, row_name = suffix.split(".", 1)
                if prefix in ("EXT", "CHARACTER", "BUILDING", "SPELL_HERO"):
                    self.ability_unit_to_card_id[row_name] = src_cid

        eac = catalogs_doc["catalogs"]["entity_archetype_catalog"]
        self.char_global_by_form: dict[str, int] = {
            str(form_id): int(gid) for gid, form_id in eac["character_global_ids"]
        }
        self.proj_global_by_name: dict[str, int] = {}
        for p in proj_doc.get("projectiles", ()):
            nid = str(p.get("node_id", ""))
            if nid.startswith("PROJECTILE."):
                self.proj_global_by_name[nid.split(".", 1)[1]] = int(p["projectile_global_id"])
        self.area_global_by_name: dict[str, int] = {}
        for key, node_id in zip(eac["archetype_keys"], eac["archetype_node_ids"], strict=True):
            if str(key).startswith("area:") and str(node_id).startswith("AEO."):
                self.area_global_by_name[str(node_id).split(".", 1)[1]] = int(
                    str(key).split(":", 1)[1]
                )

        # Known 17.456 -> 15.535 naming aliases for shared combat units/areas
        self.entity_aliases: dict[str, str] = {
            "GoblinHut": "GoblinHut_Rework",
            "Cannon_EV1_barrage_aeo_JULIO": "Cannon_EV1_barrage_aeo_fast",
        }

    def card_id(self, crforge_name: str) -> int:
        if crforge_name not in self.cards_by_name:
            raise KeyError(
                f"Card {crforge_name!r} is missing from FirstLight_CR competitive catalog"
            )
        return self.cards_by_name[crforge_name].card_id

    def ability_card_id(self, unit_row_name: str) -> int | None:
        """Resolve a crforge Champion or Hero unit row name to its base FirstLight card ID."""
        if unit_row_name in self.ability_unit_to_card_id:
            return self.ability_unit_to_card_id[unit_row_name]
        if unit_row_name in self.cards_by_name:
            return self.cards_by_name[unit_row_name].card_id
        for suffix in ("Hero", "_hero", "_EV1"):
            stripped = unit_row_name.removesuffix(suffix)
            if stripped in self.cards_by_name:
                return self.cards_by_name[stripped].card_id
        return None

    def form_availability_for_deck(self, cards: Sequence[str], slots: Sequence[int]) -> list[int]:
        """Compute FirstLight_CR deck form_availability bits matching crforge deck slots."""
        out: list[int] = []
        for card_name, slot_flag in zip(cards, slots, strict=True):
            meta = self.cards_by_name[card_name]
            bits = 0
            if slot_flag & SLOT_EVOLUTION and (meta.form_availability & 0x1):
                bits |= 0x1
            # Champions natively carry abilities when kind == "hero"; also honor explicit SLOT_HERO.
            if ((slot_flag & SLOT_HERO) or meta.kind == "hero") and (meta.form_availability & 0x2):
                bits |= 0x2
            out.append(bits)
        return out

    def resolve_entity_global_id(self, row_name: str, kind_name: str) -> int | None:
        """Resolve a crforge vocabulary entity row name to a FirstLight_CR runtime global ID."""
        lookup = self.entity_aliases.get(row_name, row_name)
        if kind_name == "projectile":
            return self.proj_global_by_name.get(lookup)
        if kind_name == "area":
            return self.area_global_by_name.get(lookup)
        return (
            self.char_global_by_form.get(lookup)
            or self.area_global_by_name.get(lookup)
            or self.proj_global_by_name.get(lookup)
        )


@dataclass
class AdapterStats:
    """Counters tracking adapter fidelity and legality enforcement."""

    decisions: int = 0
    non_wait_actions: int = 0
    snapped_actions: int = 0
    rejected_actions: int = 0
    unmapped_entities_skipped: int = 0


class CrforgeToFirstLightAdapter:
    """Translates crforge seat observations & masks into FirstLight_CR FAIR V1 JSON contracts."""

    def __init__(
        self,
        catalog: FirstLightCatalogIndex,
        schema: Schema,
        vocab_names: Sequence[str],
        *,
        seat: int,
        own_deck: Sequence[str],
        own_slots: Sequence[int],
        enemy_deck: Sequence[str] | None = None,
        enemy_slots: Sequence[int] | None = None,
        own_tower_troop: str = "King_PrincessTowers",
        enemy_tower_troop: str = "King_PrincessTowers",
        episode_id: str = "royaleengine-ep0",
        seed: int = 1,
    ) -> None:
        if seat not in (0, 1):
            raise ValueError(f"seat must be 0 or 1, got {seat}")
        self.catalog = catalog
        self.schema = schema
        self.vocab_names = tuple(vocab_names)
        self.vocab_id_by_name = {name: i for i, name in enumerate(self.vocab_names)}
        self.seat = seat
        self.own_deck = tuple(own_deck)
        self.own_slots = tuple(own_slots)
        self.enemy_deck = tuple(enemy_deck) if enemy_deck is not None else ()
        self.enemy_slots = tuple(enemy_slots) if enemy_slots is not None else ()
        self.own_tower_troop_id = TOWER_TROOP_NAME_TO_ID.get(
            own_tower_troop, PRINCESS_TOWER_TROOP_ID
        )
        self.enemy_tower_troop_id = TOWER_TROOP_NAME_TO_ID.get(
            enemy_tower_troop, PRINCESS_TOWER_TROOP_ID
        )
        self.episode_id = episode_id
        self.seed = int(seed)
        self.stats = AdapterStats()
        self.unmapped_entity_names: set[str] = set()
        self._kind_name_by_code = {code: name for name, code in schema.kinds.items()}

    def build_episode_config(self) -> dict[str, Any]:
        """Build FirstLight_CR EpisodeConfigV1 JSON dict."""
        own_ids = [self.catalog.card_id(c) for c in self.own_deck]
        own_avail = self.catalog.form_availability_for_deck(self.own_deck, self.own_slots)
        if self.enemy_deck:
            enemy_ids = [self.catalog.card_id(c) for c in self.enemy_deck]
            enemy_avail = self.catalog.form_availability_for_deck(self.enemy_deck, self.enemy_slots)
        else:
            enemy_ids = list(own_ids)
            enemy_avail = [0] * 8

        deck0, deck1 = (own_ids, enemy_ids) if self.seat == 0 else (enemy_ids, own_ids)
        avail0, avail1 = (own_avail, enemy_avail) if self.seat == 0 else (enemy_avail, own_avail)
        return {
            "version": "episode-config.v1",
            "ruleset_id": "crforge-17.456.261206-ladder-lv11",
            "deck0": deck0,
            "deck1": deck1,
            "seed": self.seed,
            "observation_tier": "fair",
            "tick_ms": 50,
            "decision_hz": 20.0 / float(self.schema.metadata.get("decision_ticks", 5)),
            "event_driven_decisions": False,
            "tags": {
                "deck0_form_availability": avail0,
                "deck1_form_availability": avail1,
            },
        }

    def initial_elixir(self, seat_obs: np.ndarray) -> dict[str, float]:
        """Return initial elixir mapping expected by FirstLight_CR serve_policy `start` op."""
        scale = float(self.schema.scales.get("elixir_scale", 10_000))
        own_e = float(self.schema.field(seat_obs, "elixir")) / scale
        return {"0": own_e, "1": own_e}

    def _seat_pos_to_native(self, x: float, y: float) -> list[float]:
        """Map crforge seat-frame world coordinates into FirstLight_CR native coordinates."""
        if self.seat == 0:
            return [float(x), float(y)]
        return [float(self.schema.width_units - x), float(self.schema.height_units - y)]

    def _card_id_from_vocab(self, vocab_id: int) -> int | None:
        if vocab_id < 0 or vocab_id >= len(self.vocab_names):
            return None
        name = self.vocab_names[vocab_id]
        meta = self.catalog.cards_by_name.get(name)
        return meta.card_id if meta is not None else None

    def _ability_card_id_from_vocab(self, vocab_id: int) -> int | None:
        if vocab_id < 0 or vocab_id >= len(self.vocab_names):
            return None
        return self.catalog.ability_card_id(self.vocab_names[vocab_id])

    def _resolve_crforge_row(self, row_id: int, kind_code: int) -> tuple[str, str, int | None]:
        if row_id < 0 or row_id >= len(self.vocab_names):
            return ("unknown", "unknown", None)
        row_name = self.vocab_names[row_id]
        kind_name = self._kind_name_by_code.get(kind_code, "character")
        gid = self.catalog.resolve_entity_global_id(row_name, kind_name)
        return row_name, kind_name, gid

    def _placement_rows_native(self, seat_mask: np.ndarray, slot: int) -> list[list[bool]]:
        """Convert crforge 1D mask slice for `slot` into [32][18] native row-major booleans."""
        n_tiles = self.schema.cols * self.schema.rows
        start = 1 + slot * n_tiles
        grid = (
            seat_mask[start : start + n_tiles]
            .astype(bool)
            .reshape(self.schema.rows, self.schema.cols)
        )
        if self.seat == 1:
            grid = grid[::-1, ::-1]
        return grid.tolist()

    def build_observation(self, seat_obs: np.ndarray, seat_mask: np.ndarray) -> dict[str, Any]:
        """Build a FAIR FirstLight_CR ObservationV1 JSON dict strictly from actor-visible state."""
        s = self.schema
        tick = int(s.field(seat_obs, "tick"))
        time_ms = int(s.field(seat_obs, "time_ms"))
        section_left_ms = int(s.field(seat_obs, "section_left_ms"))
        overtime = bool(int(s.field(seat_obs, "overtime")))
        full_bar_ms = max(1, int(s.field(seat_obs, "full_bar_ms")))
        elixir_mult = 3.0 if full_bar_ms <= 10_000 else (2.0 if full_bar_ms <= 18_000 else 1.0)
        elixir_scale = float(s.scales.get("elixir_scale", 10_000))
        raw_elixir = min(10.0, max(0.0, float(s.field(seat_obs, "elixir")) / elixir_scale))
        reserved_elixir = min(
            10.0, max(0.0, float(s.field(seat_obs, "elixir_reserved")) / elixir_scale)
        )
        effective_elixir = max(0.0, raw_elixir - reserved_elixir)

        hand_vocab = [int(x) for x in s.field(seat_obs, "hand_card")]
        hand_costs = [float(x) / elixir_scale for x in s.field(seat_obs, "hand_cost")]
        hand_forms = [int(x) for x in s.field(seat_obs, "hand_form")]
        hand_pending = [int(x) for x in s.field(seat_obs, "hand_pending")]
        next_vocab = int(s.field(seat_obs, "next_card"))

        hand_ids: list[int] = []
        hand_slot_by_card: dict[str, int] = {}
        hand_runtime_by_slot: dict[str, dict[str, Any]] = {}
        for slot, vid in enumerate(hand_vocab):
            cid = self._card_id_from_vocab(vid)
            if cid is None:
                continue
            hand_ids.append(cid)
            hand_slot_by_card[str(cid)] = slot
            hand_runtime_by_slot[str(slot)] = {"form_code": int(hand_forms[slot])}

        deck_vocab = [int(x) for x in s.field(seat_obs, "deck")]
        deck_evo = [int(x) for x in s.field(seat_obs, "deck_evolution")]
        deck_ids: list[int] = []
        evo_states: list[dict[str, Any]] = []
        for idx, vid in enumerate(deck_vocab):
            cid = self._card_id_from_vocab(vid)
            if cid is None:
                continue
            deck_ids.append(cid)
            meta = self.catalog.cards_by_id[cid]
            if (self.own_slots[idx] & SLOT_EVOLUTION) and meta.evolution_cycle_required is not None:
                done = int(deck_evo[idx])
                req = int(meta.evolution_cycle_required)
                rem = max(0, req - done)
                ready = rem == 0
                evo_states.append(
                    {
                        "version": "evolution-runtime-state.v1",
                        "card_id": cid,
                        "deck_slot": idx,
                        "phase": "ready" if ready else ("cycling" if done > 0 else "base"),
                        "base_form_id": meta.name,
                        "current_form_id": meta.evolution_form_id if ready else meta.name,
                        "next_form_id": meta.evolution_form_id or meta.name,
                        "cycle_required": req,
                        "cycle_remaining": rem,
                        "ready": ready,
                        "active": False,
                        "deployments_in_cycle": done,
                        "provenance": _POSITIVE_EVOLUTION_PROVENANCE,
                    }
                )

        # Actor ability runtime states & legal ability_sources
        ab_champs = [int(x) for x in s.field(seat_obs, "ability_champion")]
        ab_units = [int(x) for x in s.field(seat_obs, "ability_unit")]
        ab_cds = [int(x) for x in s.field(seat_obs, "ability_cooldown_ms")]
        ab_charges = [int(x) for x in s.field(seat_obs, "ability_charges")]
        ability_runtime_states: list[dict[str, Any]] = []
        legal_ability_sources: list[int] = []
        for k in range(s.ability_slots):
            uid = int(ab_units[k])
            if uid < 0:
                continue
            cid = self._ability_card_id_from_vocab(ab_champs[k])
            if cid is None:
                continue
            meta = self.catalog.cards_by_id[cid]
            if not meta.ability_ids:
                continue
            ab_id = meta.ability_ids[0]
            ab_meta = self.catalog.abilities_by_id.get(ab_id)
            cost = ab_meta.elixir_cost if ab_meta else 1.0
            is_open = bool(seat_mask[s.ability(k)])
            if is_open:
                legal_ability_sources.append(uid)
            ability_runtime_states.append(
                {
                    "version": "ability-runtime-state.v1",
                    "ability_id": ab_id,
                    "source_entity": uid,
                    "phase": "ready" if is_open else "unavailable",
                    "elixir_cost": cost,
                    "cooldown_ms": ab_meta.cooldown_ms if ab_meta else 0,
                    "remaining_cooldown_ms": max(0, int(ab_cds[k])),
                    "charges": max(0, int(ab_charges[k])),
                    "available": is_open,
                    "attributes": {"source_card_id": cid, "controller_slot": k},
                    "provenance": _POSITIVE_ABILITY_PROVENANCE,
                }
            )

        # Parse towers and combat entities from crforge seat observation rows
        cols = s.columns(seat_obs)
        towers_list: list[dict[str, Any]] = []
        entities_list: list[dict[str, Any]] = []
        n_ents = len(cols["id"])
        for i in range(n_ents):
            eid = int(cols["id"][i])
            if eid < 0:
                continue
            side_rel = int(cols["side"][i])  # 0 = own, 1 = enemy in seat frame
            owner = (
                (self.seat if side_rel == 0 else (1 - self.seat)) if side_rel in (0, 1) else None
            )
            x = float(cols["x"][i])
            y = float(cols["y"][i])
            pos = self._seat_pos_to_native(x, y)
            hp = float(cols["hp"][i])
            max_hp = float(cols["max_hp"][i])
            shield = max(0.0, float(cols["shield"][i])) if int(cols["shield"][i]) >= 0 else 0.0
            kind_code = int(cols["kind"][i])
            row_id = int(cols["row"][i])

            if kind_code == s.kinds["tower"]:
                if owner is None:
                    continue
                row_name = self.vocab_names[row_id] if 0 <= row_id < len(self.vocab_names) else ""
                is_king = "King" in row_name or (abs(x - 9000.0) < 1500.0)
                if is_king:
                    t_kind = "king"
                    tt_id = (
                        self.own_tower_troop_id if owner == self.seat else self.enemy_tower_troop_id
                    )
                    tt_id = tt_id if tt_id == 159_000_004 else None
                else:
                    # FirstLight_CR princess_left/right uses native frame (seat 0 left is x<9000)
                    native_x = pos[0]
                    t_kind = "princess_left" if native_x < 9000.0 else "princess_right"
                    tt_id = (
                        self.own_tower_troop_id if owner == self.seat else self.enemy_tower_troop_id
                    )
                    if tt_id == 159_000_004:
                        tt_id = PRINCESS_TOWER_TROOP_ID
                towers_list.append(
                    {
                        "entity_id": eid,
                        "owner": owner,
                        "tower_kind": t_kind,
                        "position": pos,
                        "hitpoints": max(0.0, hp),
                        "max_hitpoints": max(1.0, max_hp),
                        "tower_troop_id": tt_id,
                        "shield": shield,
                        "active": hp > 0.0,
                    }
                )
                continue

            row_name, kind_name, gid = self._resolve_crforge_row(row_id, kind_code)
            if gid is None:
                self.unmapped_entity_names.add(row_name)
                self.stats.unmapped_entities_skipped += 1
                continue

            fl_kind = (
                "projectile"
                if kind_name == "projectile"
                else ("area" if kind_name == "area" else "troop")
            )
            if (
                row_name in self.catalog.cards_by_name
                and self.catalog.cards_by_name[row_name].kind == "building"
            ):
                fl_kind = "building"
            elif (
                row_name.removesuffix("_EV1") in self.catalog.cards_by_name
                and self.catalog.cards_by_name[row_name.removesuffix("_EV1")].kind == "hero"
            ):
                fl_kind = "hero"

            base_name = row_name.removesuffix("_EV1").removesuffix("_hero").removesuffix("Hero")
            ent_card_id = (
                self.catalog.cards_by_name[base_name].card_id
                if base_name in self.catalog.cards_by_name
                else self.catalog.ability_unit_to_card_id.get(row_name)
            )
            ent_dict: dict[str, Any] = {
                "entity_id": eid,
                "owner": owner,
                "card_id": ent_card_id,
                "entity_kind": fl_kind,
                "position": pos,
                "native_data_global_id": gid,
            }
            if hp >= 0:
                ent_dict["hitpoints"] = float(hp)
            if max_hp > 0:
                ent_dict["max_hitpoints"] = float(max_hp)
            if shield > 0:
                ent_dict["shield"] = float(shield)
            if kind_name == "projectile":
                ent_dict["projectile_state"] = {
                    "version": "projectile-state.v1",
                    "projectile_id": row_name,
                    "phase": "in_flight",
                    "attributes": {"native_projectile_data_global_id": gid},
                    "provenance": _POSITIVE_PROJECTILE_PROVENANCE,
                }
                ent_dict["runtime_provenance"] = _POSITIVE_ENTITY_PROJECTILE_PROVENANCE
            entities_list.append(ent_dict)

        # Enemy revealed cards strictly from `enemy_seen`
        enemy_seen_vocab = [int(x) for x in s.field(seat_obs, "enemy_seen") if int(x) >= 0]
        enemy_revealed = []
        for vid in enemy_seen_vocab:
            cid = self._card_id_from_vocab(vid)
            if cid is not None and cid not in enemy_revealed:
                enemy_revealed.append(cid)

        # Actor-only pending actions
        pending_count = int(s.field(seat_obs, "pending_count"))
        p_cards = [int(x) for x in s.field(seat_obs, "pending_card")]
        p_xs = [int(x) for x in s.field(seat_obs, "pending_x")]
        p_ys = [int(x) for x in s.field(seat_obs, "pending_y")]
        p_ticks = [int(x) for x in s.field(seat_obs, "pending_ticks")]
        pending_actions: list[dict[str, Any]] = []
        tile_units = float(s.tile_units)
        for pi in range(min(pending_count, len(p_cards))):
            cid = self._card_id_from_vocab(p_cards[pi])
            if cid is None or cid not in hand_slot_by_card:
                continue
            gx = min(s.cols - 1, max(0, int(p_xs[pi] // tile_units)))
            gy = min(s.rows - 1, max(0, int(p_ys[pi] // tile_units)))
            if self.seat == 1:
                gx, gy = s.cols - 1 - gx, s.rows - 1 - gy
            rem_ticks = max(0, p_ticks[pi])
            pending_actions.append(
                {
                    "action": {
                        "version": "action.v1",
                        "owner": self.seat,
                        "kind": "play_card",
                        "hand_slot": hand_slot_by_card[str(cid)],
                        "card_id": cid,
                        "target_kind": "grid",
                        "target_grid": [gx, gy],
                    },
                    "requested_tick": max(0, tick - max(0, s.play_delay_ticks - rem_ticks)),
                    "expected_execution_tick": tick + rem_ticks,
                }
            )

        # Action mask per hand slot
        hand_slots_legal = [False, False, False, False]
        placement_masks: dict[str, Any] = {}
        n_tiles = s.cols * s.rows
        for slot in range(4):
            if slot >= len(hand_vocab) or hand_pending[slot]:
                continue
            cid = self._card_id_from_vocab(hand_vocab[slot])
            if cid is None:
                continue
            start = 1 + slot * n_tiles
            has_tile = bool(seat_mask[start : start + n_tiles].any())
            if not has_tile:
                continue
            hand_slots_legal[slot] = True
            meta = self.catalog.cards_by_id[cid]
            pm_entry: dict[str, Any] = {
                "row_major": self._placement_rows_native(seat_mask, slot),
                "source_native_hand_slot": slot,
                "effective_cost": float(hand_costs[slot]),
                "form_code": int(hand_forms[slot]),
            }
            if meta.building_footprint is not None:
                fw = int(meta.building_footprint[0])
                fh = int(meta.building_footprint[1])
                pm_entry["footprint_width_tiles"] = fw
                pm_entry["footprint_height_tiles"] = fh
                pm_entry["model_subcell_offset"] = [
                    0.5 if fw % 2 == 0 else 0.0,
                    0.5 if fh % 2 == 0 else 0.0,
                ]
            placement_masks[str(slot)] = pm_entry

        queue_vocab = [int(x) for x in s.field(seat_obs, "queue")]
        cycle_ids: list[int] = []
        hand_set = set(hand_ids)
        for vid in queue_vocab:
            cid = self._card_id_from_vocab(vid)
            if cid is not None and cid not in hand_set and cid not in cycle_ids:
                cycle_ids.append(cid)
        for cid in deck_ids:
            if cid not in hand_set and cid not in cycle_ids:
                cycle_ids.append(cid)

        own_player: dict[str, Any] = {
            "owner": self.seat,
            "crowns": int(s.field(seat_obs, "crowns")),
            "elixir_exact": raw_elixir,
            "elixir_visible": raw_elixir,
            "hand": hand_ids,
            "next_card": self._card_id_from_vocab(next_vocab),
            "deck": deck_ids,
            "cycle": cycle_ids,
            "private_state_visible": True,
            "evolution_runtime_states": evo_states,
            "ability_runtime_states": ability_runtime_states,
            "runtime_provenance": _POSITIVE_PLAYER_PROVENANCE,
            "metadata": {
                "hand_slot_by_card": hand_slot_by_card,
                "hand_runtime_by_slot": hand_runtime_by_slot,
            },
        }
        enemy_player: dict[str, Any] = {
            "owner": 1 - self.seat,
            "crowns": int(s.field(seat_obs, "crowns_enemy")),
            "revealed_cards": enemy_revealed,
            "private_state_visible": False,
        }
        players = [own_player, enemy_player] if self.seat == 0 else [enemy_player, own_player]

        result_code = int(s.field(seat_obs, "result"))
        ended = result_code != s.results["running"]
        terminal: dict[str, Any] = {"ended": ended}
        if ended:
            terminal["terminal_tick"] = tick
            if result_code == s.results["won"]:
                terminal["winner"] = self.seat
                terminal["result_by_owner"] = [1.0, -1.0] if self.seat == 0 else [-1.0, 1.0]
            elif result_code == s.results["lost"]:
                terminal["winner"] = 1 - self.seat
                terminal["result_by_owner"] = [-1.0, 1.0] if self.seat == 0 else [1.0, -1.0]
            else:
                terminal["result_by_owner"] = [0.0, 0.0]

        return {
            "version": "observation.v1",
            "tier": "fair",
            "tick": tick,
            "owner": self.seat,
            "episode_id": self.episode_id,
            "phase": "overtime" if overtime else "normal",
            "time": {
                "elapsed_ms": time_ms,
                "remaining_ms": max(0, section_left_ms),
                "elixir_multiplier": elixir_mult,
                "tick_ms": 50,
            },
            "players": players,
            "towers": towers_list,
            "entities": entities_list,
            "pending_actions": pending_actions,
            "action_mask": {
                "kinds": {
                    "wait": True,
                    "play_card": any(hand_slots_legal),
                    "activate_ability": bool(legal_ability_sources),
                },
                "hand_slots": hand_slots_legal,
                "placement_masks": placement_masks,
                "ability_sources": legal_ability_sources,
                "reasons": {
                    "effective_elixir": effective_elixir,
                    "reserved_elixir": reserved_elixir,
                },
            },
            "terminal": terminal,
        }

    def action_to_crforge(
        self,
        actions: Sequence[Mapping[str, Any]],
        seat_obs: np.ndarray,
        seat_mask: np.ndarray,
        *,
        nearest_legal_fallback: bool = True,
    ) -> int:
        """Convert FirstLight_CR ActionV1 response list to one legal crforge action int."""
        self.stats.decisions += 1
        s = self.schema
        for act in actions:
            kind = str(act.get("kind", "wait"))
            if kind == "wait":
                continue
            if kind == "activate_ability":
                src = act.get("source_entity")
                ab_units = [int(x) for x in s.field(seat_obs, "ability_unit")]
                for k, uid in enumerate(ab_units):
                    if src is not None and int(src) == uid and seat_mask[s.ability(k)]:
                        self.stats.non_wait_actions += 1
                        return s.ability(k)
                self.stats.rejected_actions += 1
                return s.wait
            if kind == "play_card":
                slot = act.get("hand_slot")
                grid = act.get("target_grid")
                if slot is None or grid is None:
                    self.stats.rejected_actions += 1
                    return s.wait
                sl = int(slot)
                gx, gy = int(grid[0]), int(grid[1])
                col, row = (gx, gy) if self.seat == 0 else (s.cols - 1 - gx, s.rows - 1 - gy)
                if 0 <= sl < s.hand_slots and 0 <= col < s.cols and 0 <= row < s.rows:
                    cand = s.play(sl, col, row)
                    if seat_mask[cand]:
                        self.stats.non_wait_actions += 1
                        return cand
                    if nearest_legal_fallback:
                        n_tiles = s.cols * s.rows
                        start = 1 + sl * n_tiles
                        open_offsets = np.flatnonzero(seat_mask[start : start + n_tiles])
                        if len(open_offsets) > 0:
                            ys, xs = np.divmod(open_offsets, s.cols)
                            dist2 = (xs - col) ** 2 + (ys - row) ** 2
                            best = int(open_offsets[int(np.argmin(dist2))])
                            self.stats.non_wait_actions += 1
                            self.stats.snapped_actions += 1
                            return start + best
                self.stats.rejected_actions += 1
                return s.wait
        return s.wait


_DDP_EXACT_ENV_KEYS = frozenset(
    {
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "ROLE_NAME",
        "MASTER_ADDR",
        "MASTER_PORT",
        "LOCAL_ADDR",
    }
)
_DDP_ENV_PREFIXES = (
    "NCCL_",
    "TORCH_NCCL_",
    "TORCHELASTIC_",
    "TORCH_DISTRIBUTED_",
    "GLOO_",
    "C10D_",
)
_TPU_EXACT_ENV_KEYS = frozenset({"PJRT_DEVICE"})
_TPU_ENV_PREFIXES = ("XRT_", "TPU_", "XLA_", "LIBTPU_")


def _build_clean_firstlight_env(firstlight_dir: Path, *, device: str) -> dict[str, str]:
    """Return a subprocess environment free of DDP/NCCL/TorchElastic (and CPU TPU) variables."""
    is_cpu = str(device).strip().lower() == "cpu"
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _DDP_EXACT_ENV_KEYS
        and not k.startswith(_DDP_ENV_PREFIXES)
        and (
            not is_cpu
            or (k not in _TPU_EXACT_ENV_KEYS and not k.startswith(_TPU_ENV_PREFIXES))
        )
    }
    env["PYTHONPATH"] = str(firstlight_dir)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if is_cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _resolve_python_executable(python_executable: str | Path | None) -> str:
    """Resolve an executable path with non-empty dirname while keeping venv symlinks intact."""
    raw = str(python_executable or sys.executable)
    if not os.path.dirname(raw):
        found = shutil.which(raw)
        if found:
            raw = found
    return os.path.abspath(raw)


def _read_stderr_tail(stderr_file: Any | None, max_chars: int = 4096) -> str:
    """Read the trailing characters from a temporary stderr log file."""
    if stderr_file is None:
        return ""
    try:
        stderr_file.flush()
        stderr_file.seek(0)
        text = stderr_file.read()
        return text[-max_chars:] if len(text) > max_chars else text
    except Exception:
        return ""


def _close_stderr_file(stderr_file: Any | None) -> None:
    if stderr_file is not None:
        try:
            stderr_file.close()
        except Exception:
            pass


class FirstLightPolicyOpponent:
    """Subprocess policy runner wrapping FirstLight_CR's serve_policy.py over JSON lines."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        firstlight_dir: str | Path | None = None,
        python_executable: str | Path | None = None,
        device: str = "cpu",
        sample: bool = False,
    ) -> None:
        if checkpoint is None or firstlight_dir is None:
            fl_root, ckpt_path = resolve_firstlight_paths(firstlight_dir, checkpoint)
            self.checkpoint = (
                Path(checkpoint).expanduser().resolve() if checkpoint is not None else ckpt_path
            )
            self.firstlight_dir = (
                Path(firstlight_dir).expanduser().resolve()
                if firstlight_dir is not None
                else fl_root
            )
        else:
            self.checkpoint = Path(checkpoint).expanduser().resolve()
            self.firstlight_dir = Path(firstlight_dir).expanduser().resolve()
        self.python_executable = _resolve_python_executable(python_executable)
        self.device = device
        self.sample = sample
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file: Any | None = None
        self.inference_ms_history: list[float] = []
        self.first_decision_tick = 90

    def start_process(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        _close_stderr_file(self._stderr_file)
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        cmd = [
            self.python_executable,
            "-m",
            "native_runner.training.v4.serve_policy",
            "--checkpoint",
            str(self.checkpoint),
            "--device",
            self.device,
        ]
        if self.sample:
            cmd.append("--sample")
        env = _build_clean_firstlight_env(self.firstlight_dir, device=self.device)
        self._proc = subprocess.Popen(
            cmd,
            cwd=None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            encoding="utf-8",
            env=env,
            close_fds=False,
        )

    def _rpc(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("serve_policy process is not running")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = _read_stderr_tail(self._stderr_file)
            raise RuntimeError(f"serve_policy exited unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"serve_policy error: {resp.get('error')}")
        return resp

    def start_episode(
        self, adapter: CrforgeToFirstLightAdapter, seat_obs: np.ndarray, seat_mask: np.ndarray
    ) -> dict[str, Any]:
        self.start_process()
        return self._rpc(
            {
                "op": "start",
                "episode": adapter.build_episode_config(),
                "observation": adapter.build_observation(seat_obs, seat_mask),
                "initial_elixir": adapter.initial_elixir(seat_obs),
            }
        )

    def step_action(
        self, adapter: CrforgeToFirstLightAdapter, seat_obs: np.ndarray, seat_mask: np.ndarray
    ) -> int:
        obs_dict = adapter.build_observation(seat_obs, seat_mask)
        if int(obs_dict["tick"]) < self.first_decision_tick:
            self._rpc({"op": "observe", "observation": obs_dict})
            return adapter.schema.wait
        resp = self._rpc({"op": "act", "observation": obs_dict})
        if "inference_ms" in resp:
            self.inference_ms_history.append(float(resp["inference_ms"]))
        return adapter.action_to_crforge(resp.get("actions", ()), seat_obs, seat_mask)

    def end_episode(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._rpc({"op": "end"})
            except Exception:
                pass

    def close(self) -> None:
        if self._proc is not None:
            try:
                self.end_episode()
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None
                _close_stderr_file(self._stderr_file)
                self._stderr_file = None

    def __enter__(self) -> FirstLightPolicyOpponent:
        self.start_process()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class FirstLightBatchedPolicyOpponent:
    """Multi-session GPU-batched subprocess runner wrapping `teachers/fl_batch_server.py`."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        firstlight_dir: str | Path | None = None,
        python_executable: str | Path | None = None,
        device: str = "cpu",
        sample: bool = False,
        fp16: bool | None = None,
    ) -> None:
        fl_root, ckpt_path = resolve_firstlight_paths(firstlight_dir, checkpoint)
        self.firstlight_dir = fl_root
        self.checkpoint = ckpt_path
        self.python_executable = _resolve_python_executable(python_executable)
        self.device = str(device)
        self.sample = bool(sample)
        self.fp16 = (self.device.startswith("cuda")) if fp16 is None else bool(fp16)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file: Any | None = None
        self.inference_ms_history: list[float] = []
        self.first_decision_tick = 90
        self._active_sessions: set[str] = set()

    def start_process(self, *, wait_ready: bool = False) -> None:
        if self._proc is not None and self._proc.poll() is None:
            if wait_ready:
                self.ping()
            return
        _close_stderr_file(self._stderr_file)
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        cmd = [
            self.python_executable,
            str(_BATCH_SERVER_SCRIPT),
            "--checkpoint",
            str(self.checkpoint),
            "--device",
            self.device,
            "--firstlight-dir",
            str(self.firstlight_dir),
        ]
        if self.sample:
            cmd.append("--sample")
        if self.fp16 and self.device.startswith("cuda"):
            cmd.append("--fp16")
        env = _build_clean_firstlight_env(self.firstlight_dir, device=self.device)
        self._proc = subprocess.Popen(
            cmd,
            cwd=None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            encoding="utf-8",
            env=env,
            close_fds=False,
        )
        if wait_ready:
            self.ping()

    def ping(self) -> dict[str, Any]:
        """Synchronously verify the batch server has loaded its checkpoint and is ready."""
        return self._rpc({"op": "ping"})

    def _rpc(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("fl_batch_server process is not running")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = _read_stderr_tail(self._stderr_file)
            raise RuntimeError(f"fl_batch_server exited unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"fl_batch_server error: {resp.get('error')}")
        return resp

    def start_session(
        self,
        session_id: str,
        adapter: CrforgeToFirstLightAdapter,
        seat_obs: np.ndarray,
        seat_mask: np.ndarray,
    ) -> dict[str, Any]:
        self.start_process()
        resp = self._rpc(
            {
                "op": "start",
                "session_id": str(session_id),
                "episode": adapter.build_episode_config(),
                "observation": adapter.build_observation(seat_obs, seat_mask),
                "initial_elixir": adapter.initial_elixir(seat_obs),
            }
        )
        self._active_sessions.add(str(session_id))
        return resp

    def end_session(self, session_id: str) -> None:
        sid = str(session_id)
        if sid not in self._active_sessions:
            return
        self._active_sessions.discard(sid)
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._rpc({"op": "end", "session_id": sid})
            except Exception:
                pass

    def step_batch(
        self,
        items: Sequence[tuple[str, CrforgeToFirstLightAdapter, np.ndarray, np.ndarray]],
        *,
        sample: bool | None = None,
    ) -> list[int]:
        """Step multiple active Everlight sessions in a single batched GPU/CPU forward pass."""
        if not items:
            return []
        self.start_process()
        rpc_items: list[dict[str, Any]] = []
        for sid, adapter, seat_obs, seat_mask in items:
            obs_dict = adapter.build_observation(seat_obs, seat_mask)
            mode = "observe" if int(obs_dict["tick"]) < self.first_decision_tick else "act"
            rpc_items.append(
                {
                    "session_id": str(sid),
                    "observation": obs_dict,
                    "mode": mode,
                }
            )
        payload: dict[str, Any] = {"op": "act_batch", "items": rpc_items}
        if sample is not None:
            payload["sample"] = bool(sample)
        resp = self._rpc(payload)
        if "inference_ms" in resp:
            self.inference_ms_history.append(float(resp["inference_ms"]))
        results = resp.get("results") or []
        out_actions: list[int] = []
        for (_, adapter, seat_obs, seat_mask), res in zip(items, results, strict=True):
            acts = res.get("actions") or ()
            if not acts:
                adapter.stats.decisions += 1
                out_actions.append(adapter.schema.wait)
            else:
                out_actions.append(adapter.action_to_crforge(acts, seat_obs, seat_mask))
        return out_actions

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    try:
                        self._rpc({"op": "end"})
                    except Exception:
                        pass
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None
                self._active_sessions.clear()
                _close_stderr_file(self._stderr_file)
                self._stderr_file = None

    def __enter__(self) -> FirstLightBatchedPolicyOpponent:
        self.start_process()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
