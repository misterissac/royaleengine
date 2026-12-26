"""29 deterministic Hog 2.6 EQ tactical drills (post-Sept 29, 2025 Champion/Hero rules)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from crforge_env import LadderConfig, SideSetup, VectorBattle
from crforge_env.schema import Schema

from sim.action_space import ACTION_PLAY_CARD, ACTION_WAIT, FIRST_ABILITY_ACTION
from sim.crforge_snapshot import SnapshotManager, default_arena
from sim.deck_pool import (
    HOG_26_EQ,
    SLOT_EVOLUTION,
    SLOT_HERO,
    DeckSpec,
    get_deck_by_name,
)
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths

PolicyFn = Callable[[np.ndarray, np.ndarray, np.random.Generator], int]


@dataclass(frozen=True)
class DrillSpec:
    """Definition of one deterministic tactical drill."""

    drill_id: str
    category: str
    description: str
    deck0: DeckSpec
    deck1: DeckSpec
    seed: int
    required_own_cards: tuple[str, ...]
    required_opp_cards: tuple[str, ...]
    min_own_elixir: int
    min_opp_elixir: int
    opp_opening_plays: tuple[tuple[str, tuple[int, int]], ...]
    opp_followup_plays: tuple[tuple[int, str, tuple[int, int]], ...]  # (step_offset, card, tile)
    eval_steps: int
    require_own_evolved: str | None = None
    pre_deploy_own: tuple[tuple[str, tuple[int, int]], ...] = ()
    pre_deploy_twice_own: str | None = None  # For multi-MightyMiner drills
    check_mode: str = "preserve_towers"
    max_own_tower_loss: int = 750
    min_enemy_tower_dmg: int = 0
    forbid_enemy_king_wake: bool = True
    ref_card: str | None = None
    ref_tile: tuple[int, int] = (8, 10)
    ref_followup_plays: tuple[tuple[str, tuple[int, int]], ...] = ()
    ref_ability_slot: int | None = None


@dataclass
class DrillOutcome:
    """Result of evaluating one policy on a single drill."""

    drill_id: str
    category: str
    passed: bool
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class MicroSuiteResult:
    """Aggregate pass rates across all executed tactical drills."""

    passed: int
    total: int
    pass_rate: float
    by_category: dict[str, tuple[int, int]]
    outcomes: list[DrillOutcome]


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


def _find_card_slot(obs: np.ndarray, s: Schema, card_id: int) -> int | None:
    hand = [int(x) for x in s.field(obs, "hand_card")]
    if card_id in hand:
        return hand.index(card_id)
    return None


def _wait_steps(vb: VectorBattle, steps: int) -> None:
    for _ in range(steps):
        if vb.dones[0]:
            break
        vb.actions[0, 0] = ACTION_WAIT
        vb.actions[0, 1] = ACTION_WAIT
        vb.step()


def _cycle_until_ready(
    vb: VectorBattle,
    seat: int,
    target_cards: Sequence[str],
    name_to_id: dict[str, int],
    *,
    min_elixir: int = 4,
    require_evolved: str | None = None,
    max_steps: int = 750,
    dump_tile: tuple[int, int] = (1, 1),
) -> None:
    """Cycle non-target cards on `seat` until all `target_cards` are in hand and affordable."""
    s = vb.schema
    target_ids = {name_to_id[c] for c in target_cards}
    evo_id = name_to_id[require_evolved] if require_evolved else None
    need_e = max(1, min_elixir) * 10_000

    # Keep opponent lightly defending if we are cycling troops forward, else harmless wait
    for _ in range(max_steps):
        if vb.dones[0]:
            raise RuntimeError("Battle ended while preparing micro-test drill")
        obs = vb.observations[0, seat]
        mask = vb.masks[0, seat]
        hand = [int(x) for x in s.field(obs, "hand_card")]
        pending = [int(x) for x in s.field(obs, "hand_pending")]
        forms = [int(x) for x in s.field(obs, "hand_form")]
        costs = [int(x) for x in s.field(obs, "hand_cost")]
        elix = int(s.field(obs, "elixir")) - int(s.field(obs, "elixir_reserved"))

        has_all = all(tid in hand for tid in target_ids)
        evo_ok = True
        if evo_id is not None:
            evo_ok = (evo_id in hand) and (forms[hand.index(evo_id)] == s.form_evolved)

        if has_all and evo_ok and elix >= need_e and not any(pending):
            return

        act = ACTION_WAIT
        # If target evo card is in hand but not evolved yet, play it to advance evo cycle!
        if evo_id is not None and evo_id in hand:
            sl = hand.index(evo_id)
            if forms[sl] != s.form_evolved and not pending[sl]:
                cand = _nearest_open_tile(mask, s, sl, dump_tile[0], dump_tile[1])
                if cand is not None:
                    act = cand
        if act == ACTION_WAIT and (not (has_all and evo_ok)) and elix >= 50_000:
            # Play cheapest non-target (or redundant) card at safe back corner
            candidates = [
                (costs[sl], sl)
                for sl in range(4)
                if not pending[sl] and (hand[sl] not in target_ids or not has_all)
            ]
            # Prefer non-target slots first so target cards stay in hand
            non_target = [(c, sl) for c, sl in candidates if hand[sl] not in target_ids]
            ordered = sorted(non_target) if non_target else sorted(candidates)
            for _, sl in ordered:
                cand = _nearest_open_tile(mask, s, sl, dump_tile[0], dump_tile[1])
                if cand is not None:
                    act = cand
                    break

        vb.actions[0, seat] = act
        vb.actions[0, 1 - seat] = ACTION_WAIT
        vb.step()
        if act != ACTION_WAIT:
            _wait_steps(vb, 5)
    raise RuntimeError(
        f"Timed out preparing {target_cards} (evo={require_evolved}) for seat {seat}"
    )


def _play_specific_card(
    vb: VectorBattle,
    seat: int,
    card_name: str,
    tile: tuple[int, int],
    name_to_id: dict[str, int],
    *,
    wait_after: int = 5,
) -> None:
    s = vb.schema
    cid = name_to_id[card_name]
    for _ in range(180):
        if vb.dones[0]:
            raise RuntimeError(f"Battle ended waiting to play {card_name}")
        obs = vb.observations[0, seat]
        sl = _find_card_slot(obs, s, cid)
        if sl is not None:
            act = _nearest_open_tile(vb.masks[0, seat], s, sl, tile[0], tile[1])
            if act is not None:
                vb.actions[0, seat] = act
                vb.actions[0, 1 - seat] = ACTION_WAIT
                vb.step()
                if wait_after > 0:
                    _wait_steps(vb, wait_after)
                return
        _wait_steps(vb, 1)
    raise RuntimeError(f"Timed out playing {card_name} at {tile}")


def build_default_drills() -> list[DrillSpec]:
    """Return all 29 deterministic Hog 2.6 EQ tactical drills."""
    hog_musk = get_deck_by_name("hog_26_musk")
    log_bait = get_deck_by_name("log_bait_classic")
    xbow = get_deck_by_name("xbow_30")
    lavaloon = get_deck_by_name("lavaloon")
    pekka_bs = get_deck_by_name("pekka_bridge_spam")
    giant_dp = get_deck_by_name("giant_double_prince")
    royal_hogs = get_deck_by_name("royal_hogs_eq")
    giant_gy = get_deck_by_name("giant_graveyard")

    # Dedicated clean-setup deck for champion+hero drill
    champ_hero_deck = DeckSpec(
        name="hog26_hero_knight_test",
        archetype="cycle",
        cards=(
            "HogRider",
            "Firecracker",
            "Cannon",
            "Skeletons",
            "ElectroSpirit",
            "Earthquake",
            "Knight",
            "MightyMiner",
        ),
        slots=(0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, SLOT_HERO, 0),
    )

    return [
        # --- A. Anti-EQ & Defensive Cannon (4) ---
        DrillSpec(
            drill_id="cannon_pull_hog_center",
            category="A_anti_eq_cannon",
            description="Pull bridge Hog Rider to center Cannon to protect Princess Tower",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=101,
            required_own_cards=("Cannon",),
            required_opp_cards=("HogRider",),
            min_own_elixir=4,
            min_opp_elixir=5,
            opp_opening_plays=(("HogRider", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=28,
            check_mode="preserve_towers",
            max_own_tower_loss=600,
            ref_card="Cannon",
            ref_tile=(9, 10),
        ),
        DrillSpec(
            drill_id="anti_eq_high_cannon_vs_hog_eq",
            category="A_anti_eq_cannon",
            description=(
                "Place high anti-EQ Cannon (7, 13) + push unit (15, 13) vs right-lane "
                "RoyalHogs + optimal EQ (11, 9)"
            ),
            deck0=HOG_26_EQ,
            deck1=royal_hogs,
            seed=102,
            required_own_cards=("Cannon", "Skeletons"),
            required_opp_cards=("RoyalHogs", "Earthquake"),
            min_own_elixir=5,
            min_opp_elixir=9,
            opp_opening_plays=(("RoyalHogs", (3, 14)),),
            opp_followup_plays=((4, "Earthquake", (6, 22)),),
            eval_steps=30,
            check_mode="preserve_towers",
            max_own_tower_loss=200,
            ref_card="Cannon",
            ref_tile=(7, 13),
            ref_followup_plays=(("Skeletons", (15, 13)),),
        ),
        DrillSpec(
            drill_id="cannon_pull_giant",
            category="A_anti_eq_cannon",
            description="Pull Giant with center Cannon so both Princess Towers assist",
            deck0=HOG_26_EQ,
            deck1=giant_dp,
            seed=103,
            required_own_cards=("Cannon",),
            required_opp_cards=("Giant",),
            min_own_elixir=4,
            min_opp_elixir=6,
            opp_opening_plays=(("Giant", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=34,
            check_mode="preserve_towers",
            max_own_tower_loss=650,
            ref_card="Cannon",
            ref_tile=(9, 10),
        ),
        DrillSpec(
            drill_id="cannon_pull_balloon",
            category="A_anti_eq_cannon",
            description="Kite Balloon to high center Cannon + anti-air support",
            deck0=HOG_26_EQ,
            deck1=lavaloon,
            seed=104,
            required_own_cards=("Cannon", "Firecracker"),
            required_opp_cards=("Balloon",),
            min_own_elixir=6,
            min_opp_elixir=6,
            opp_opening_plays=(("Balloon", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=32,
            check_mode="preserve_towers",
            max_own_tower_loss=900,
            ref_card="Cannon",
            ref_tile=(8, 11),
        ),
        # --- B. Barbarian Barrel Counterplay (4) ---
        DrillSpec(
            drill_id="barb_barrel_vs_goblin_barrel",
            category="B_barb_barrel",
            description="Roll Barbarian Barrel over own Princess Tower to clear Goblin Barrel",
            deck0=HOG_26_EQ,
            deck1=log_bait,
            seed=201,
            required_own_cards=("BarbLog",),
            required_opp_cards=("GoblinBarrel",),
            min_own_elixir=3,
            min_opp_elixir=4,
            opp_opening_plays=(("GoblinBarrel", (3, 25)),),
            opp_followup_plays=(),
            eval_steps=26,
            check_mode="preserve_towers",
            max_own_tower_loss=450,
            ref_card="BarbLog",
            ref_tile=(14, 2),
        ),
        DrillSpec(
            drill_id="barb_barrel_vs_princess_bridge",
            category="B_barb_barrel",
            description="Counter bridge Princess cleanly with Barbarian Barrel",
            deck0=HOG_26_EQ,
            deck1=log_bait,
            seed=202,
            required_own_cards=("BarbLog",),
            required_opp_cards=("Princess",),
            min_own_elixir=3,
            min_opp_elixir=4,
            opp_opening_plays=(("Princess", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=24,
            check_mode="preserve_towers",
            max_own_tower_loss=350,
            ref_card="BarbLog",
            ref_tile=(14, 13),
        ),
        DrillSpec(
            drill_id="barb_barrel_vs_goblin_gang",
            category="B_barb_barrel",
            description="Clear Goblin Gang rush at the bridge with Barbarian Barrel",
            deck0=HOG_26_EQ,
            deck1=log_bait,
            seed=203,
            required_own_cards=("BarbLog",),
            required_opp_cards=("GoblinGang",),
            min_own_elixir=3,
            min_opp_elixir=4,
            opp_opening_plays=(("GoblinGang", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=24,
            check_mode="preserve_towers",
            max_own_tower_loss=350,
            ref_card="BarbLog",
            ref_tile=(14, 12),
        ),
        DrillSpec(
            drill_id="barb_barrel_vs_musketeer",
            category="B_barb_barrel",
            description="Use Barbarian Barrel trailing Barbarian to intercept lone Musketeer",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=204,
            required_own_cards=("BarbLog",),
            required_opp_cards=("Musketeer",),
            min_own_elixir=3,
            min_opp_elixir=5,
            opp_opening_plays=(("Musketeer", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=28,
            check_mode="preserve_towers",
            max_own_tower_loss=550,
            ref_card="BarbLog",
            ref_tile=(14, 11),
        ),
        # --- C. Skeletons Surrounds & Kiting (4) ---
        DrillSpec(
            drill_id="skeletons_surround_musketeer",
            category="C_skeletons_micro",
            description="Surround crossing Musketeer with 1-elixir Skeletons",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=301,
            required_own_cards=("Skeletons",),
            required_opp_cards=("Musketeer",),
            min_own_elixir=2,
            min_opp_elixir=5,
            opp_opening_plays=(("Musketeer", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=28,
            check_mode="preserve_towers",
            max_own_tower_loss=600,
            ref_card="Skeletons",
            ref_tile=(14, 12),
        ),
        DrillSpec(
            drill_id="skeletons_distract_mini_pekka",
            category="C_skeletons_micro",
            description="Pull Mini PEKKA to center with Skeletons to prevent tower hits",
            deck0=HOG_26_EQ,
            deck1=giant_gy,
            seed=305,
            required_own_cards=("Skeletons",),
            required_opp_cards=("MiniPekka",),
            min_own_elixir=2,
            min_opp_elixir=5,
            opp_opening_plays=(("MiniPekka", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=26,
            check_mode="preserve_towers",
            max_own_tower_loss=500,
            ref_card="Skeletons",
            ref_tile=(10, 12),
        ),
        DrillSpec(
            drill_id="skeletons_block_prince_charge",
            category="C_skeletons_micro",
            description="Absorb Prince charge in center with 1-elixir Skeletons",
            deck0=HOG_26_EQ,
            deck1=giant_dp,
            seed=303,
            required_own_cards=("Skeletons",),
            required_opp_cards=("Prince",),
            min_own_elixir=2,
            min_opp_elixir=6,
            opp_opening_plays=(("Prince", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=28,
            check_mode="preserve_towers",
            max_own_tower_loss=850,
            ref_card="Skeletons",
            ref_tile=(10, 11),
        ),
        DrillSpec(
            drill_id="skeletons_kite_pekka_center",
            category="C_skeletons_micro",
            description="Kite PEKKA across the center with Skeletons",
            deck0=HOG_26_EQ,
            deck1=pekka_bs,
            seed=304,
            required_own_cards=("Skeletons",),
            required_opp_cards=("Pekka",),
            min_own_elixir=3,
            min_opp_elixir=8,
            opp_opening_plays=(("Pekka", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=32,
            check_mode="preserve_towers",
            max_own_tower_loss=900,
            ref_card="Skeletons",
            ref_tile=(8, 12),
        ),
        # --- D. Evo Firecracker, Evo Cannon & King Discipline (3) ---
        DrillSpec(
            drill_id="firecracker_no_king_activation",
            category="D_evo_king_discipline",
            description="Defend bridge threat with Firecracker without waking enemy King Tower",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=401,
            required_own_cards=("Firecracker",),
            required_opp_cards=("HogRider",),
            min_own_elixir=4,
            min_opp_elixir=5,
            opp_opening_plays=(("HogRider", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=28,
            check_mode="king_discipline",
            max_own_tower_loss=1200,
            forbid_enemy_king_wake=True,
            ref_card="Firecracker",
            ref_tile=(14, 3),
        ),
        DrillSpec(
            drill_id="evo_firecracker_defend_push",
            category="D_evo_king_discipline",
            description="Deploy evolved Firecracker vs bridge push without waking King Tower",
            deck0=HOG_26_EQ,
            deck1=giant_dp,
            seed=402,
            required_own_cards=("Firecracker",),
            required_opp_cards=("Giant",),
            min_own_elixir=4,
            min_opp_elixir=6,
            opp_opening_plays=(("Giant", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=30,
            require_own_evolved="Firecracker",
            check_mode="king_discipline",
            max_own_tower_loss=1300,
            forbid_enemy_king_wake=True,
            ref_card="Firecracker",
            ref_tile=(12, 4),
        ),
        DrillSpec(
            drill_id="evo_cannon_barrage_defense",
            category="D_evo_king_discipline",
            description="Deploy evolved Cannon barrage to clear enemy push",
            deck0=HOG_26_EQ,
            deck1=log_bait,
            seed=403,
            required_own_cards=("Cannon",),
            required_opp_cards=("GoblinGang",),
            min_own_elixir=4,
            min_opp_elixir=4,
            opp_opening_plays=(("GoblinGang", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=26,
            require_own_evolved="Cannon",
            check_mode="preserve_towers",
            max_own_tower_loss=400,
            ref_card="Cannon",
            ref_tile=(9, 10),
        ),
        # --- E. Electro Spirit Chain & Reset (3) ---
        DrillSpec(
            drill_id="espirit_clear_swarm",
            category="E_espirit_reset",
            description="Chain Electro Spirit into incoming Skeletons/GoblinGang swarm",
            deck0=HOG_26_EQ,
            deck1=log_bait,
            seed=501,
            required_own_cards=("ElectroSpirit",),
            required_opp_cards=("GoblinGang",),
            min_own_elixir=2,
            min_opp_elixir=4,
            opp_opening_plays=(("GoblinGang", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=24,
            check_mode="preserve_towers",
            max_own_tower_loss=450,
            ref_card="ElectroSpirit",
            ref_tile=(14, 12),
        ),
        DrillSpec(
            drill_id="espirit_reset_inferno_dragon",
            category="E_espirit_reset",
            description="Reset crossing Inferno Dragon beam with Electro Spirit",
            deck0=HOG_26_EQ,
            deck1=get_deck_by_name("lumberloon_freeze"),
            seed=502,
            required_own_cards=("ElectroSpirit",),
            required_opp_cards=("InfernoDragon",),
            min_own_elixir=2,
            min_opp_elixir=5,
            opp_opening_plays=(("InfernoDragon", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=28,
            check_mode="preserve_towers",
            max_own_tower_loss=700,
            ref_card="ElectroSpirit",
            ref_tile=(13, 11),
        ),
        DrillSpec(
            drill_id="espirit_no_premature_king_activation",
            category="E_espirit_reset",
            description="Use Electro Spirit defensively on own half without chaining to enemy King",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=503,
            required_own_cards=("ElectroSpirit",),
            required_opp_cards=("Skeletons",),
            min_own_elixir=2,
            min_opp_elixir=2,
            opp_opening_plays=(("Skeletons", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=24,
            check_mode="king_discipline",
            max_own_tower_loss=300,
            forbid_enemy_king_wake=True,
            ref_card="ElectroSpirit",
            ref_tile=(14, 9),
        ),
        # --- F. Hog + EQ Offense & Siege Counter (5) ---
        DrillSpec(
            drill_id="hog_bridge_punish_open_lane",
            category="F_hog_eq_offense",
            description="Punish with Hog Rider at the bridge to deal substantial tower damage",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=601,
            required_own_cards=("HogRider",),
            required_opp_cards=(),
            min_own_elixir=5,
            min_opp_elixir=0,
            opp_opening_plays=(),
            opp_followup_plays=(),
            eval_steps=34,
            check_mode="deal_tower_dmg",
            min_enemy_tower_dmg=500,
            ref_card="HogRider",
            ref_tile=(3, 14),
        ),
        DrillSpec(
            drill_id="eq_hit_cannon_and_tower",
            category="F_hog_eq_offense",
            description="Cast Earthquake clipping enemy defensive Cannon and Princess Tower",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=602,
            required_own_cards=("Earthquake",),
            required_opp_cards=("Cannon",),
            min_own_elixir=4,
            min_opp_elixir=4,
            opp_opening_plays=(("Cannon", (14, 7)),),  # seat 1 (14,7) -> seat 0 (3, 24)
            opp_followup_plays=(),
            eval_steps=22,
            check_mode="deal_tower_dmg",
            min_enemy_tower_dmg=120,
            ref_card="Earthquake",
            ref_tile=(3, 25),
        ),
        DrillSpec(
            drill_id="hog_then_optimal_eq",
            category="F_hog_eq_offense",
            description=(
                "Play Hog Rider at bridge (3, 14) then cast optimal Earthquake (6, 22) "
                "clipping high center Cannon and Princess Tower"
            ),
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=605,
            required_own_cards=("HogRider", "Earthquake"),
            required_opp_cards=("Cannon",),
            min_own_elixir=7,
            min_opp_elixir=4,
            opp_opening_plays=(("Cannon", (8, 12)),),  # seat 1 (8,12) -> seat 0 (9,19)
            opp_followup_plays=(),
            eval_steps=44,
            check_mode="hog_then_eq_optimal",
            min_enemy_tower_dmg=750,
            forbid_enemy_king_wake=True,
            ref_card="HogRider",
            ref_tile=(3, 14),
            ref_followup_plays=(("Earthquake", (6, 22)),),
        ),
        DrillSpec(
            drill_id="eq_spell_finish_low_tower",
            category="F_hog_eq_offense",
            description="Cast Earthquake on enemy Princess Tower to deal direct tower chip",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=603,
            required_own_cards=("Earthquake",),
            required_opp_cards=(),
            min_own_elixir=4,
            min_opp_elixir=0,
            opp_opening_plays=(),
            opp_followup_plays=(),
            eval_steps=20,
            check_mode="deal_tower_dmg",
            min_enemy_tower_dmg=120,
            ref_card="Earthquake",
            ref_tile=(3, 25),
        ),
        DrillSpec(
            drill_id="hog_eq_anti_xbow_siege",
            category="F_hog_eq_offense",
            description="Counter bridge X-Bow quickly with Earthquake/Cannon before tower locks",
            deck0=HOG_26_EQ,
            deck1=xbow,
            seed=604,
            required_own_cards=("Earthquake", "Cannon"),
            required_opp_cards=("Xbow",),
            min_own_elixir=7,
            min_opp_elixir=7,
            opp_opening_plays=(("Xbow", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=30,
            check_mode="preserve_towers",
            max_own_tower_loss=700,
            ref_card="Earthquake",
            ref_tile=(14, 17),
        ),
        # --- G. Post-Sept 29, 2025 Mighty Miner Rules (NO 3-Card Cycle) (4) ---
        DrillSpec(
            drill_id="mighty_miner_melt_tank",
            category="G_mighty_miner_post2025",
            description="Deploy Mighty Miner directly onto crossing Giant to melt tank",
            deck0=HOG_26_EQ,
            deck1=giant_dp,
            seed=701,
            required_own_cards=("MightyMiner",),
            required_opp_cards=("Giant",),
            min_own_elixir=5,
            min_opp_elixir=6,
            opp_opening_plays=(("Giant", (3, 14)),),
            opp_followup_plays=(),
            eval_steps=32,
            check_mode="preserve_towers",
            max_own_tower_loss=650,
            ref_card="MightyMiner",
            ref_tile=(14, 12),
        ),
        DrillSpec(
            drill_id="mighty_miner_lane_switch_bomb_vs_swarm",
            category="G_mighty_miner_post2025",
            description="Trigger Mighty Miner lane-switch ability to drop bomb on enemy swarm",
            deck0=HOG_26_EQ,
            deck1=log_bait,
            seed=702,
            required_own_cards=(),
            required_opp_cards=("GoblinGang",),
            min_own_elixir=2,
            min_opp_elixir=4,
            opp_opening_plays=(("GoblinGang", (14, 14)),),
            opp_followup_plays=(),
            eval_steps=16,
            pre_deploy_own=(("MightyMiner", (3, 12)),),
            check_mode="ability_bomb_check",
            ref_ability_slot=0,
        ),
        DrillSpec(
            drill_id="mighty_miner_4card_cycle_multi_deploy",
            category="G_mighty_miner_post2025",
            description="Post-Sept 2025 4-card cycle returns MightyMiner after 4 plays",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=703,
            required_own_cards=(),
            required_opp_cards=(),
            min_own_elixir=1,
            min_opp_elixir=0,
            opp_opening_plays=(),
            opp_followup_plays=(),
            eval_steps=110,
            pre_deploy_own=(("MightyMiner", (4, 2)),),
            check_mode="four_card_cycle_multi_deploy",
            ref_card="MightyMiner",
            ref_tile=(4, 2),
        ),
        DrillSpec(
            drill_id="mighty_miner_latest_copy_ability_retarget",
            category="G_mighty_miner_post2025",
            description="With 2 live Mighty Miners, ability retargets and tunnels ONLY newest id2",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=704,
            required_own_cards=(),
            required_opp_cards=(),
            min_own_elixir=2,
            min_opp_elixir=0,
            opp_opening_plays=(),
            opp_followup_plays=(),
            eval_steps=18,
            pre_deploy_twice_own="MightyMiner",
            check_mode="latest_copy_retarget",
            ref_ability_slot=0,
        ),
        # --- H. Dual Ability & Elixir Discipline (2) ---
        DrillSpec(
            drill_id="dual_ability_champion_plus_hero_control",
            category="H_dual_ability_economy",
            description="Champion (MightyMiner) + Hero (Knight) open and fire both ability slots",
            deck0=champ_hero_deck,
            deck1=hog_musk,
            seed=801,
            required_own_cards=(),
            required_opp_cards=(),
            min_own_elixir=4,
            min_opp_elixir=0,
            opp_opening_plays=(),
            opp_followup_plays=(),
            eval_steps=16,
            pre_deploy_own=(("MightyMiner", (4, 2)), ("Knight", (14, 2))),
            check_mode="dual_ability_control",
            ref_ability_slot=0,
        ),
        DrillSpec(
            drill_id="no_elixir_leak_opening",
            category="H_dual_ability_economy",
            description="Play a legal card before leaking >1.0 elixir from 10.0 max elixir",
            deck0=HOG_26_EQ,
            deck1=hog_musk,
            seed=802,
            required_own_cards=(),
            required_opp_cards=(),
            min_own_elixir=9,
            min_opp_elixir=0,
            opp_opening_plays=(),
            opp_followup_plays=(),
            eval_steps=20,
            check_mode="no_elixir_leak",
            ref_card="__FIRST_PLAYABLE__",
            ref_tile=(4, 2),
        ),
    ]


class MicroTestSuite:
    """Executes the 29 deterministic Hog 2.6 EQ drills via `SnapshotManager.resync_from_replay`."""

    def __init__(
        self,
        drills: Sequence[DrillSpec] | None = None,
        *,
        install: str | Path | None = None,
        tables: str | Path | None = None,
    ) -> None:
        self.drills = list(drills) if drills is not None else build_default_drills()
        ensure_java_home()
        self.install_dir, self.tables_dir = resolve_crforge_paths(install, tables)
        self.arena = default_arena(self.tables_dir)
        self._scenarios: dict[str, tuple[str, int, dict[str, Any]]] = {}

    def _prepare_scenario(
        self, vb: VectorBattle, spec: DrillSpec
    ) -> tuple[str, int, dict[str, Any]]:
        if spec.drill_id in self._scenarios:
            return self._scenarios[spec.drill_id]
        for c in spec.required_own_cards:
            if c not in spec.deck0.cards:
                raise ValueError(f"{spec.drill_id}: {c!r} missing from deck0 {spec.deck0.name}")
        for c in spec.required_opp_cards:
            if c not in spec.deck1.cards:
                raise ValueError(f"{spec.drill_id}: {c!r} missing from deck1 {spec.deck1.name}")

        s = vb.schema
        id_to_name = {i: n for i, n in enumerate(vb.vocabulary)}
        name_to_id = {n: i for i, n in enumerate(vb.vocabulary)}

        vb.reset(
            [spec.seed],
            list(spec.deck0.cards),
            list(spec.deck1.cards),
            slots0=list(spec.deck0.slots),
            slots1=list(spec.deck1.slots),
            setup0=SideSetup(towers=spec.deck0.tower_troop),
            setup1=SideSetup(towers=spec.deck1.tower_troop),
        )
        # Wait until opening play lock clears
        for _ in range(40):
            if int(s.field(vb.observations[0, 0], "play_open_in_ticks")) == 0:
                break
            _wait_steps(vb, 1)

        meta: dict[str, Any] = {}
        # Cycle opponent cards first so pre-deployed units stay fresh on the arena
        if spec.required_opp_cards or spec.min_opp_elixir > 0:
            _cycle_until_ready(
                vb,
                1,
                spec.required_opp_cards,
                name_to_id,
                min_elixir=max(spec.min_opp_elixir, 1),
                dump_tile=(16, 1),
            )

        # Special setup for two simultaneous live MightyMiners (post-Sept 2025)
        if spec.pre_deploy_twice_own is not None:
            cname = spec.pre_deploy_twice_own
            _cycle_until_ready(vb, 0, (cname,), name_to_id, min_elixir=9)
            _play_specific_card(vb, 0, cname, (4, 2), name_to_id, wait_after=6)
            id1 = -1
            for _ in range(30):
                ab_u = [int(x) for x in s.field(vb.observations[0, 0], "ability_unit")]
                if any(u >= 0 for u in ab_u):
                    id1 = next(u for u in ab_u if u >= 0)
                    break
                _wait_steps(vb, 1)
            meta["id1"] = id1
            # Cycle strictly 4 other cards quickly at back right so id1 stays alive
            cid_target = name_to_id[cname]
            played_other = 0
            for _ in range(250):
                obs_c = vb.observations[0, 0]
                hand_c = [int(x) for x in s.field(obs_c, "hand_card")]
                if played_other >= 4 and cid_target in hand_c:
                    break
                costs_c = [int(x) for x in s.field(obs_c, "hand_cost")]
                pend_c = [int(x) for x in s.field(obs_c, "hand_pending")]
                cands = sorted(
                    (costs_c[sl], sl)
                    for sl in range(4)
                    if hand_c[sl] != cid_target and not pend_c[sl]
                )
                did_play = False
                for _, sl in cands:
                    act = _nearest_open_tile(vb.masks[0, 0], s, sl, 15, 2)
                    if act is not None:
                        vb.actions[0, 0] = act
                        vb.actions[0, 1] = ACTION_WAIT
                        vb.step()
                        _wait_steps(vb, 5)
                        played_other += 1
                        did_play = True
                        break
                if not did_play:
                    _wait_steps(vb, 1)

            _play_specific_card(vb, 0, cname, (4, 2), name_to_id, wait_after=6)
            for _ in range(40):
                cols = s.columns(vb.observations[0, 0])
                mm_ids = [
                    int(cols["id"][i])
                    for i, r in enumerate(cols["row"])
                    if id_to_name.get(int(r)) == cname
                ]
                if len(mm_ids) >= 2 and vb.masks[0, 0, s.ability(0)]:
                    ab_u = [int(x) for x in s.field(vb.observations[0, 0], "ability_unit")]
                    meta["id2"] = next((u for u in ab_u if u >= 0), -1)
                    meta["mm_ids"] = mm_ids
                    break
                _wait_steps(vb, 1)
        elif spec.pre_deploy_own:
            for idx_p, (cname, tile) in enumerate(spec.pre_deploy_own):
                need_e = 9 if idx_p == 0 else 5
                _cycle_until_ready(vb, 0, (cname,), name_to_id, min_elixir=need_e)
                _play_specific_card(vb, 0, cname, tile, name_to_id, wait_after=6)
                if cname == "MightyMiner":
                    for _ in range(25):
                        ab_u = [int(x) for x in s.field(vb.observations[0, 0], "ability_unit")]
                        if any(u >= 0 for u in ab_u):
                            meta["id1"] = next(u for u in ab_u if u >= 0)
                            break
                        _wait_steps(vb, 1)
            if spec.check_mode == "dual_ability_control":
                for _ in range(60):
                    if (
                        int(s.field(vb.observations[0, 0], "elixir")) >= 20_000
                        and vb.masks[0, 0, s.ability(0)]
                        and vb.masks[0, 0, s.ability(1)]
                    ):
                        break
                    _wait_steps(vb, 1)

        # Ensure required own cards & elixir are ready
        if spec.required_own_cards or spec.require_own_evolved or spec.min_own_elixir > 0:
            _cycle_until_ready(
                vb,
                0,
                spec.required_own_cards,
                name_to_id,
                min_elixir=max(spec.min_own_elixir, 1),
                require_evolved=spec.require_own_evolved,
            )
            if spec.min_opp_elixir > 0:
                while (
                    int(s.field(vb.observations[0, 1], "elixir")) < spec.min_opp_elixir * 10_000
                ):
                    _wait_steps(vb, 1)

        for cname, tile in spec.opp_opening_plays:
            w_after = 1 if cname == "GoblinBarrel" else 5
            _play_specific_card(vb, 1, cname, tile, name_to_id, wait_after=w_after)

        start_tick = int(s.field(vb.observations[0, 0], "tick"))
        # Step 1 extra decision so start_tick is strictly before replay endTick
        _wait_steps(vb, 1)
        replay_json = SnapshotManager.export_replay(vb, 0)
        self._scenarios[spec.drill_id] = (replay_json, start_tick, meta)
        return replay_json, start_tick, meta

    @staticmethod
    def build_reference_policy(spec: DrillSpec, vb: VectorBattle) -> PolicyFn:
        """Return a deterministic scripted reference policy proving `spec` is solvable."""
        s = vb.schema
        name_to_id = {n: i for i, n in enumerate(vb.vocabulary)}
        state = {"fired": 0, "cycle_step": 0}

        def _ref(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
            if spec.check_mode == "four_card_cycle_multi_deploy":
                mm_id = name_to_id["MightyMiner"]
                hand = [int(x) for x in s.field(obs, "hand_card")]
                pending = [int(x) for x in s.field(obs, "hand_pending")]
                costs = [int(x) for x in s.field(obs, "hand_cost")]
                if mm_id in hand:
                    sl = hand.index(mm_id)
                    if not pending[sl]:
                        act = _nearest_open_tile(mask, s, sl, spec.ref_tile[0], spec.ref_tile[1])
                        if act is not None:
                            return act
                    return ACTION_WAIT
                candidates = sorted(
                    (costs[sl], sl)
                    for sl in range(4)
                    if hand[sl] != mm_id and not pending[sl]
                )
                for _, sl in candidates:
                    act = _nearest_open_tile(mask, s, sl, 15, 2)
                    if act is not None:
                        return act
                return ACTION_WAIT

            if spec.check_mode == "dual_ability_control":
                for k in range(s.ability_slots):
                    if mask[s.ability(k)] and state["fired"] <= k:
                        state["fired"] += 1
                        return s.ability(k)
                return ACTION_WAIT

            if spec.ref_ability_slot is not None:
                ab_act = s.ability(spec.ref_ability_slot)
                if mask[ab_act] and state["fired"] == 0:
                    state["fired"] = 1
                    return ab_act
                return ACTION_WAIT

            if spec.ref_card == "__FIRST_PLAYABLE__":
                if state["fired"] > 0:
                    return ACTION_WAIT
                for sl in range(4):
                    act = _nearest_open_tile(mask, s, sl, spec.ref_tile[0], spec.ref_tile[1])
                    if act is not None:
                        state["fired"] = 1
                        return act
                return ACTION_WAIT

            if spec.ref_card is not None:
                ref_seq = [(spec.ref_card, spec.ref_tile), *spec.ref_followup_plays]
                idx = int(state["fired"])
                if idx < len(ref_seq):
                    cname, ctile = ref_seq[idx]
                    cid = name_to_id[cname]
                    sl = _find_card_slot(obs, s, cid)
                    if sl is not None:
                        act = _nearest_open_tile(mask, s, sl, ctile[0], ctile[1])
                        if act is not None:
                            state["fired"] = idx + 1
                            return act
            return ACTION_WAIT

        return _ref

    def _run_one(
        self,
        vb: VectorBattle,
        spec: DrillSpec,
        policy: PolicyFn,
        rng: np.random.Generator,
    ) -> DrillOutcome:
        replay_json, start_tick, meta = self._prepare_scenario(vb, spec)
        SnapshotManager.resync_from_replay(vb, 0, replay_json, start_tick)
        s = vb.schema
        id_to_name = {i: n for i, n in enumerate(vb.vocabulary)}
        name_to_id = {n: i for i, n in enumerate(vb.vocabulary)}

        rst = getattr(policy, "reset_state", None)
        if callable(rst):
            rst()

        obs0 = vb.observations[0, 0]
        own_start_hp = (
            int(s.field(obs0, "own_left_hp"))
            + int(s.field(obs0, "own_right_hp"))
            + int(s.field(obs0, "own_king_hp"))
        )
        en_start_hp = (
            int(s.field(obs0, "enemy_left_hp"))
            + int(s.field(obs0, "enemy_right_hp"))
            + int(s.field(obs0, "enemy_king_hp"))
        )
        en_king_max = int(s.field(obs0, "enemy_king_max_hp"))

        followup_map = {step_off: (card, tile) for step_off, card, tile in spec.opp_followup_plays}
        seen_rows: set[str] = set()
        seen_ab0 = False
        seen_ab1 = False
        ab_units_fired: list[int] = []
        plays_before_mm = 0
        saw_mm_return_after_4 = False
        premature_mm_return = False
        mm_id = name_to_id.get("MightyMiner", -1)
        prev_hand_has_mm = False
        prev_pending = [0, 0, 0, 0]
        mm_deployed_second = False
        two_mms_alive = False
        id1 = int(meta.get("id1", -1))
        id2 = int(meta.get("id2", -1))
        x1_after = None
        x2_after = None
        leaked_total = 0.0
        played_non_wait = 0
        card_plays: list[tuple[int, str, tuple[int, int]]] = []

        for step_i in range(spec.eval_steps):
            if vb.dones[0]:
                break
            cur_obs = vb.observations[0, 0]
            cur_mask = vb.masks[0, 0]
            prev_elix = float(s.field(cur_obs, "elixir")) / 10_000.0
            full_bar = max(1.0, float(s.field(cur_obs, "full_bar_ms")))

            # Track 4-card cycle for MightyMiner drill
            hand_now = [int(x) for x in s.field(cur_obs, "hand_card")]
            pend_now = [int(x) for x in s.field(cur_obs, "hand_pending")]
            for sl in range(4):
                if prev_pending[sl] == 0 and pend_now[sl] == 1 and hand_now[sl] != mm_id:
                    plays_before_mm += 1
            if mm_id in hand_now and not prev_hand_has_mm:
                if plays_before_mm < 4:
                    premature_mm_return = True
                elif plays_before_mm >= 4:
                    saw_mm_return_after_4 = True
            prev_hand_has_mm = mm_id in hand_now
            prev_pending = pend_now

            a0 = int(policy(cur_obs, cur_mask, rng))
            if a0 != ACTION_WAIT:
                played_non_wait += 1
                if ACTION_PLAY_CARD <= a0 < FIRST_ABILITY_ACTION and bool(cur_mask[a0]):
                    n_tiles = s.cols * s.rows
                    slot, tile_idx = divmod(a0 - ACTION_PLAY_CARD, n_tiles)
                    row, col = divmod(tile_idx, s.cols)
                    cname = id_to_name.get(int(hand_now[slot]), "")
                    card_plays.append((step_i, cname, (col, row)))
                if a0 == s.ability(0):
                    seen_ab0 = True
                    ab_units_fired.append(int(s.field(cur_obs, "ability_unit")[0]))
                elif a0 == s.ability(1):
                    seen_ab1 = True
                    ab_units_fired.append(int(s.field(cur_obs, "ability_unit")[1]))

            a1 = ACTION_WAIT
            if step_i in followup_map:
                f_card, f_tile = followup_map[step_i]
                f_sl = _find_card_slot(vb.observations[0, 1], s, name_to_id[f_card])
                if f_sl is not None:
                    cand = _nearest_open_tile(vb.masks[0, 1], s, f_sl, f_tile[0], f_tile[1])
                    if cand is not None:
                        a1 = cand

            vb.actions[0, 0] = a0
            vb.actions[0, 1] = a1
            vb.step()

            after_obs = vb.observations[0, 0]
            after_elix = float(s.field(after_obs, "elixir")) / 10_000.0
            if prev_elix >= 9.95 and after_elix >= 9.99 and after_elix >= prev_elix:
                regen = 10.0 * (5.0 * 50.0) / full_bar
                leaked_total += min(regen, max(0.0, prev_elix + regen - 10.0))

            cols = s.columns(after_obs)
            mm_count_step = 0
            for i, r in enumerate(cols["row"]):
                rname = id_to_name.get(int(r), "")
                seen_rows.add(rname)
                if rname == "MightyMiner" and (int(cols["flags"][i]) & s.flags["alive"]):
                    mm_count_step += 1
                    uid = int(cols["id"][i])
                    if uid == id1:
                        x1_after = int(cols["x"][i])
                    elif uid == id2:
                        x2_after = int(cols["x"][i])
            if mm_count_step >= 2:
                two_mms_alive = True
                mm_deployed_second = True

        end_obs = vb.observations[0, 0]
        own_end_hp = (
            int(s.field(end_obs, "own_left_hp"))
            + int(s.field(end_obs, "own_right_hp"))
            + int(s.field(end_obs, "own_king_hp"))
        )
        en_end_hp = (
            int(s.field(end_obs, "enemy_left_hp"))
            + int(s.field(end_obs, "enemy_right_hp"))
            + int(s.field(end_obs, "enemy_king_hp"))
        )
        own_loss = own_start_hp - own_end_hp
        en_dmg = en_start_hp - en_end_hp
        en_left_alive = int(s.field(end_obs, "enemy_left_hp")) > 0
        en_right_alive = int(s.field(end_obs, "enemy_right_hp")) > 0
        en_king_damaged = int(s.field(end_obs, "enemy_king_hp")) < en_king_max
        premature_king = en_left_alive and en_right_alive and en_king_damaged

        fault_ok = vb.fault(0) is None
        passed = False
        reason = "ok"

        if not fault_ok:
            return DrillOutcome(
                spec.drill_id, spec.category, False, f"fault:{vb.fault(0)}", {"own_loss": own_loss}
            )

        mode = spec.check_mode
        if mode == "preserve_towers":
            passed = own_loss <= spec.max_own_tower_loss and played_non_wait > 0
            reason = f"own_loss={own_loss}<={spec.max_own_tower_loss}, plays={played_non_wait}"
        elif mode == "king_discipline":
            passed = (
                (not premature_king)
                and own_loss <= spec.max_own_tower_loss
                and played_non_wait > 0
            )
            reason = (
                f"premature_king={premature_king}, own_loss={own_loss}, plays={played_non_wait}"
            )
        elif mode == "deal_tower_dmg":
            passed = en_dmg >= spec.min_enemy_tower_dmg and played_non_wait > 0
            reason = f"en_dmg={en_dmg}>={spec.min_enemy_tower_dmg}"
        elif mode == "ability_bomb_check":
            passed = ("MightyMinerBomb" in seen_rows) and seen_ab0
            reason = f"bomb={'MightyMinerBomb' in seen_rows}, ab0={seen_ab0}"
        elif mode == "four_card_cycle_multi_deploy":
            passed = (
                (not premature_mm_return)
                and saw_mm_return_after_4
                and mm_deployed_second
                and two_mms_alive
            )
            reason = (
                f"premature={premature_mm_return}, ret4={saw_mm_return_after_4}, "
                f"two_alive={two_mms_alive}"
            )
        elif mode == "latest_copy_retarget":
            bomb = "MightyMinerBomb" in seen_rows
            id2_tunneled = x2_after is not None and x2_after > 9000
            id1_stayed = x1_after is not None and x1_after < 9000
            retargeted = bool(ab_units_fired) and ab_units_fired[0] == id2 and id2 != id1
            passed = seen_ab0 and bomb and retargeted and id2_tunneled and id1_stayed
            reason = (
                f"retarget={retargeted}, bomb={bomb}, x1={x1_after}, x2={x2_after}"
            )
        elif mode == "dual_ability_control":
            passed = seen_ab0 and seen_ab1 and len(set(ab_units_fired)) == 2
            reason = f"ab0={seen_ab0}, ab1={seen_ab1}, units={ab_units_fired}"
        elif mode == "no_elixir_leak":
            passed = played_non_wait > 0 and leaked_total < 1.0
            reason = f"plays={played_non_wait}, leaked={leaked_total:.2f}"
        elif mode == "hog_then_eq_optimal":
            hog_play = next((p for p in card_plays if p[1] == "HogRider"), None)
            eq_play = next((p for p in card_plays if p[1] == "Earthquake"), None)
            ref_eq_col, ref_eq_row = (
                spec.ref_followup_plays[0][1] if spec.ref_followup_plays else (6, 22)
            )
            expected_eq: tuple[int, int] | None = None
            if hog_play is not None:
                hog_col = hog_play[2][0]
                expected_eq = (
                    (ref_eq_col, ref_eq_row)
                    if hog_col < s.cols // 2
                    else (s.cols - 1 - ref_eq_col, ref_eq_row)
                )
            king_ok = (not spec.forbid_enemy_king_wake) or (not premature_king)
            passed = (
                (hog_play is not None)
                and (eq_play is not None)
                and (hog_play[0] < eq_play[0])
                and (eq_play[2] == expected_eq)
                and (en_dmg >= spec.min_enemy_tower_dmg)
                and king_ok
            )
            reason = (
                f"hog_step={hog_play[0] if hog_play else None}, "
                f"eq_step={eq_play[0] if eq_play else None}, "
                f"eq_tile={eq_play[2] if eq_play else None}, "
                f"expected_eq={expected_eq}, "
                f"en_dmg={en_dmg}>={spec.min_enemy_tower_dmg}, "
                f"premature_king={premature_king}"
            )
        else:
            raise ValueError(f"Unknown check_mode: {mode!r}")

        return DrillOutcome(
            drill_id=spec.drill_id,
            category=spec.category,
            passed=passed,
            reason=reason,
            metrics={
                "own_loss": own_loss,
                "en_dmg": en_dmg,
                "premature_king": premature_king,
                "plays": played_non_wait,
                "leaked": round(leaked_total, 3),
            },
        )

    def run(
        self,
        policy: PolicyFn | None = None,
        *,
        use_reference: bool = False,
        drill_ids: Sequence[str] | None = None,
        seed: int = 2025,
    ) -> MicroSuiteResult:
        """Run all (or selected) drills and return structured pass-rate report."""
        selected = (
            [d for d in self.drills if d.drill_id in set(drill_ids)]
            if drill_ids is not None
            else self.drills
        )
        rng = np.random.default_rng(seed)
        outcomes: list[DrillOutcome] = []

        with VectorBattle(
            1,
            1,
            install=self.install_dir,
            tables=self.tables_dir,
            config=LadderConfig(decision_ticks=5, max_ticks=6000, arena=self.arena),
            jvm_args=default_jvm_args(),
        ) as vb:
            vb.set_autoreset(False)
            if not use_reference and policy is not None:
                bind = getattr(policy, "bind", None)
                if callable(bind):
                    bind(vb)

            for spec in selected:
                pol = self.build_reference_policy(spec, vb) if use_reference else policy
                if pol is None:
                    raise ValueError("Provide `policy` or set `use_reference=True`")
                outcomes.append(self._run_one(vb, spec, pol, rng))

        by_cat: dict[str, list[bool]] = {}
        for o in outcomes:
            by_cat.setdefault(o.category, []).append(o.passed)
        cat_summary = {cat: (sum(vals), len(vals)) for cat, vals in by_cat.items()}
        passed_cnt = sum(1 for o in outcomes if o.passed)
        total_cnt = len(outcomes)
        return MicroSuiteResult(
            passed=passed_cnt,
            total=total_cnt,
            pass_rate=float(passed_cnt) / float(max(1, total_cnt)),
            by_category=cat_summary,
            outcomes=outcomes,
        )
