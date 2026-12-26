"""Validated deck definitions, slot flags, and supported tower troops for RoyaleEngine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from crforge_env import LadderConfig, SideSetup, VectorBattle

from .jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths

SLOT_NORMAL = 0
SLOT_EVOLUTION = 1
SLOT_HERO = 2


@dataclass(frozen=True)
class DeckSpec:
    """A validated Clash Royale deck definition using exact crforge table row names."""

    name: str
    archetype: str
    cards: tuple[str, ...]
    slots: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
    tower_troop: str = "King_PrincessTowers"

    def __post_init__(self) -> None:
        if len(self.cards) != 8:
            raise ValueError(f"{self.name}: expected 8 cards, got {len(self.cards)}")
        if len(self.slots) != 8:
            raise ValueError(f"{self.name}: expected 8 slot flags, got {len(self.slots)}")


SUPPORTED_TOWER_TROOPS: tuple[str, ...] = (
    "King_PrincessTowers",
    "King_CannonTowers",
    "King_KnifeTowers",
    "King_ChefTowers",
)

HOG_26_EQ = DeckSpec(
    name="hog_26_eq",
    archetype="cycle",
    cards=(
        "HogRider",
        "Firecracker",
        "Cannon",
        "Skeletons",
        "ElectroSpirit",
        "Earthquake",
        "BarbLog",
        "MightyMiner",
    ),
    slots=(0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, 0, 0),
    tower_troop="King_PrincessTowers",
)

META_OPPONENT_DECKS: tuple[DeckSpec, ...] = (
    DeckSpec(
        name="hog_26_musk",
        archetype="cycle",
        cards=(
            "HogRider",
            "Musketeer",
            "Cannon",
            "Skeletons",
            "IceSpirits",
            "IceGolemite",
            "Fireball",
            "Log",
        ),
        slots=(0, 0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="xbow_30",
        archetype="siege",
        cards=(
            "Xbow",
            "Tesla",
            "Archer",
            "Knight",
            "Skeletons",
            "ElectroSpirit",
            "Fireball",
            "Log",
        ),
        slots=(0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="log_bait_classic",
        archetype="bait",
        cards=(
            "GoblinBarrel",
            "Princess",
            "GoblinGang",
            "Knight",
            "InfernoTower",
            "IceSpirits",
            "Rocket",
            "Log",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, SLOT_EVOLUTION, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="miner_poison",
        archetype="cycle",
        cards=(
            "Miner",
            "Poison",
            "Wallbreakers",
            "Knight",
            "BombTower",
            "Bats",
            "SpearGoblins",
            "Log",
        ),
        slots=(0, 0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="royal_hogs_eq",
        archetype="cycle",
        cards=(
            "RoyalHogs",
            "ArcherQueen",
            "Cannon",
            "Earthquake",
            "RoyalDelivery",
            "Skeletons",
            "IceSpirits",
            "Log",
        ),
        slots=(0, 0, SLOT_EVOLUTION, 0, 0, SLOT_EVOLUTION, 0, 0),
    ),
    DeckSpec(
        name="golem_beatdown",
        archetype="beatdown",
        cards=(
            "Golem",
            "DarkWitch",
            "BabyDragon",
            "RageBarbarian",
            "Bomber",
            "Tornado",
            "Lightning",
            "BarbLog",
        ),
        slots=(0, 0, 0, 0, SLOT_EVOLUTION, 0, 0, 0),
    ),
    DeckSpec(
        name="lavaloon",
        archetype="beatdown",
        cards=(
            "LavaHound",
            "Balloon",
            "SkeletonDragons",
            "Minions",
            "Barbarians",
            "Tombstone",
            "Fireball",
            "Zap",
        ),
        slots=(0, 0, 0, 0, SLOT_EVOLUTION, 0, 0, SLOT_EVOLUTION),
    ),
    DeckSpec(
        name="pekka_bridge_spam",
        archetype="bridge_spam",
        cards=(
            "Pekka",
            "BattleRam",
            "Ghost",
            "Assassin",
            "ElectroWizard",
            "EliteArcher",
            "Poison",
            "Zap",
        ),
        slots=(SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="splashyard",
        archetype="control",
        cards=(
            "Graveyard",
            "BabyDragon",
            "IceWizard",
            "Knight",
            "Tombstone",
            "BarbLog",
            "Poison",
            "Tornado",
        ),
        slots=(0, 0, 0, SLOT_EVOLUTION, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="royal_giant",
        archetype="control",
        cards=(
            "RoyalGiant",
            "Fisherman",
            "Hunter",
            "Ghost",
            "Skeletons",
            "ElectroSpirit",
            "Fireball",
            "Log",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, 0, SLOT_EVOLUTION, 0, 0, 0),
    ),
    DeckSpec(
        name="mortar_bait",
        archetype="siege",
        cards=(
            "Mortar",
            "Miner",
            "SkeletonBalloon",
            "GoblinGang",
            "SpearGoblins",
            "Bats",
            "Fireball",
            "Log",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, 0, 0, SLOT_EVOLUTION, 0, 0),
    ),
    DeckSpec(
        name="goblin_giant_sparky",
        archetype="beatdown",
        cards=(
            "GoblinGiant",
            "ZapMachine",
            "MiniPekka",
            "DarkPrince",
            "MegaMinion",
            "ElectroWizard",
            "Rage",
            "Zap",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, 0, 0, 0, 0, SLOT_EVOLUTION),
    ),
    DeckSpec(
        name="egiant_control",
        archetype="beatdown",
        cards=(
            "ElectroGiant",
            "Bowler",
            "BabyDragon",
            "Tornado",
            "Lightning",
            "BarbLog",
            "Bomber",
            "Cannon",
        ),
        slots=(0, 0, 0, 0, 0, 0, SLOT_EVOLUTION, SLOT_EVOLUTION),
    ),
    DeckSpec(
        name="drill_cycle",
        archetype="cycle",
        cards=(
            "GoblinDrill",
            "Poison",
            "Knight",
            "Tesla",
            "Skeletons",
            "IceSpirits",
            "Bomber",
            "Log",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, SLOT_EVOLUTION, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="balloon_cycle",
        archetype="cycle",
        cards=(
            "Balloon",
            "Miner",
            "Musketeer",
            "IceGolemite",
            "Skeletons",
            "BombTower",
            "Snowball",
            "BarbLog",
        ),
        slots=(0, 0, 0, 0, SLOT_EVOLUTION, 0, SLOT_EVOLUTION, 0),
    ),
    DeckSpec(
        name="mk_ram_rider",
        archetype="bridge_spam",
        cards=(
            "MegaKnight",
            "RamRider",
            "Assassin",
            "Ghost",
            "ElectroWizard",
            "Archer",
            "Zap",
            "Fireball",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, 0, 0, SLOT_EVOLUTION, 0, 0),
    ),
    DeckSpec(
        name="giant_double_prince",
        archetype="beatdown",
        cards=(
            "Giant",
            "Prince",
            "DarkPrince",
            "MegaMinion",
            "ElectroWizard",
            "Miner",
            "Fireball",
            "Zap",
        ),
        slots=(0, 0, 0, 0, 0, 0, 0, SLOT_EVOLUTION),
    ),
    DeckSpec(
        name="giant_graveyard",
        archetype="control",
        cards=("Giant", "Graveyard", "Witch", "MiniPekka", "Bowler", "Arrows", "Snowball", "Bats"),
        slots=(0, 0, 0, 0, 0, 0, 0, SLOT_EVOLUTION),
    ),
    DeckSpec(
        name="recruits_fireball_bait",
        archetype="split_lane",
        cards=(
            "RoyalRecruits",
            "RoyalHogs",
            "MovingCannon",
            "MiniSparkys",
            "GoblinCage",
            "BarbLog",
            "Fireball",
            "Arrows",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, 0, SLOT_EVOLUTION, 0, 0, 0),
    ),
    DeckSpec(
        name="giant_skeleton_clone",
        archetype="beatdown",
        cards=(
            "GiantSkeleton",
            "Clone",
            "SkeletonBalloon",
            "WitchMother",
            "Cannon",
            "Bats",
            "Arrows",
            "Tornado",
        ),
        slots=(0, 0, 0, 0, 0, SLOT_EVOLUTION, 0, 0),
    ),
    DeckSpec(
        name="egolem_battle_healer",
        archetype="beatdown",
        cards=(
            "ElixirGolem",
            "BattleHealer",
            "ElectroDragon",
            "RageBarbarian",
            "SkeletonKing",
            "Tornado",
            "Arrows",
            "Rage",
        ),
        slots=(0, 0, SLOT_EVOLUTION, 0, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="lumberloon_freeze",
        archetype="beatdown",
        cards=(
            "Balloon",
            "RageBarbarian",
            "BabyDragon",
            "Bowler",
            "ElectroDragon",
            "InfernoDragon",
            "Tornado",
            "Freeze",
        ),
        slots=(0, 0, 0, 0, SLOT_EVOLUTION, 0, 0, 0),
    ),
    DeckSpec(
        name="miner_wb_magic_archer",
        archetype="cycle",
        cards=(
            "Miner",
            "Wallbreakers",
            "EliteArcher",
            "Valkyrie",
            "BombTower",
            "SpearGoblins",
            "Tornado",
            "Log",
        ),
        slots=(0, SLOT_EVOLUTION, 0, SLOT_EVOLUTION, 0, 0, 0, 0),
    ),
    DeckSpec(
        name="3m_pump_bait",
        archetype="split_lane",
        cards=(
            "ThreeMusketeers",
            "Elixir Collector",
            "BattleRam",
            "IceGolemite",
            "Ghost",
            "Assassin",
            "Barbarians",
            "Zap",
        ),
        slots=(0, 0, SLOT_EVOLUTION, 0, 0, 0, SLOT_EVOLUTION, 0),
    ),
    DeckSpec(
        name="prince_log_bait",
        archetype="bait",
        cards=(
            "GoblinBarrel",
            "Princess",
            "Prince",
            "BlowdartGoblin",
            "GoblinGang",
            "Rascals",
            "Rocket",
            "Log",
        ),
        slots=(SLOT_EVOLUTION, 0, 0, 0, 0, 0, 0, 0),
    ),
)


def get_deck_by_name(name: str) -> DeckSpec:
    """Look up Hog 2.6 EQ or one of the meta opponent decks by name."""
    if name == HOG_26_EQ.name:
        return HOG_26_EQ
    for deck in META_OPPONENT_DECKS:
        if deck.name == name:
            return deck
    raise KeyError(f"Unknown deck: {name!r}")


def sample_meta_deck(
    rng: np.random.Generator,
    deck_ema_wr: Mapping[str, float] | None,
    *,
    mode: str = "uniform",
    pfsp_power: float = 1.0,
    pfsp_floor: float = 0.25,
    deck_weight_multipliers: Mapping[str, float] | None = None,
    focus_min_wr: float = 0.0,
    decks: Sequence[DeckSpec] = META_OPPONENT_DECKS,
) -> DeckSpec:
    """Sample a Meta opponent deck under `uniform`, `pfsp`, or `stratified_30_40_30`."""
    if not decks:
        raise ValueError("decks must be non-empty")
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("uniform", "pfsp", "stratified_30_40_30"):
        raise ValueError(f"Unknown meta deck sampling mode: {mode!r}")
    if mode_norm == "uniform" or not deck_ema_wr:
        return decks[int(rng.integers(len(decks)))]

    raw_wrs = np.asarray(
        [float(deck_ema_wr.get(d.name, 0.5)) for d in decks],
        dtype=np.float64,
    )
    wrs = np.clip(raw_wrs, 0.05, 0.95)
    power = float(pfsp_power)
    floor = max(1e-4, float(pfsp_floor))
    min_focus_wr = max(0.0, float(focus_min_wr))
    if deck_weight_multipliers:
        mult_list: list[float] = []
        for idx, d in enumerate(decks):
            m_val = max(0.05, float(deck_weight_multipliers.get(d.name, 1.0)))
            if min_focus_wr > 0.0 and m_val > 1.0 and raw_wrs[idx] <= min_focus_wr:
                m_val = 1.0
            mult_list.append(m_val)
        mults = np.asarray(mult_list, dtype=np.float64)
    else:
        mults = np.ones(len(decks), dtype=np.float64)

    if mode_norm == "pfsp":
        weights = ((1.0 - wrs) ** power + floor) * mults
        weights /= weights.sum()
        return decks[int(rng.choice(len(decks), p=weights))]

    # stratified_30_40_30: 30% uniform focus/maintenance, 40% loss-weighted, 30% hard bottom-third
    u = float(rng.random())
    if u < 0.30:
        return decks[int(rng.integers(len(decks)))]
    if u < 0.70:
        weights = ((1.0 - wrs) ** power + floor) * mults
        weights /= weights.sum()
        return decks[int(rng.choice(len(decks), p=weights))]
    k_hard = max(1, len(decks) // 3)
    tie_noise = rng.random(len(decks)) * 1e-6
    if min_focus_wr > 0.0:
        hard_order = np.lexsort((wrs + tie_noise, raw_wrs <= min_focus_wr))
    else:
        hard_order = np.argsort(wrs + tie_noise)
    pick_idx = int(hard_order[int(rng.integers(k_hard))])
    return decks[pick_idx]


def validate_all_decks(
    decks: Sequence[DeckSpec] = (HOG_26_EQ, *META_OPPONENT_DECKS),
    tower_troops: Sequence[str] = SUPPORTED_TOWER_TROOPS,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> dict[str, bool]:
    """Verify every DeckSpec and tower troop resets cleanly inside crforge VectorBattle."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    results: dict[str, bool] = {}
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(max_ticks=200),
        jvm_args=default_jvm_args(),
    ) as vb:
        for deck in decks:
            vb.reset(
                [1],
                list(HOG_26_EQ.cards),
                list(deck.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(deck.slots),
                setup0=SideSetup(towers=HOG_26_EQ.tower_troop),
                setup1=SideSetup(towers=deck.tower_troop),
            )
            results[deck.name] = vb.fault(0) is None
        for tower in tower_troops:
            vb.reset(
                [7],
                list(HOG_26_EQ.cards),
                list(HOG_26_EQ.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(HOG_26_EQ.slots),
                setup0=SideSetup(towers=tower),
                setup1=SideSetup(towers=tower),
            )
            results[f"tower:{tower}"] = vb.fault(0) is None
    return results
