"""Tests for clean-room SearchTeacher (depths 0, 1, 2, multi-deck, dual abilities)."""

from __future__ import annotations

import numpy as np
import pytest
from crforge_env import LadderConfig, SideSetup, VectorBattle, random_opponent

from features.card_stats import CardStatsTable
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, SLOT_EVOLUTION, SLOT_HERO, DeckSpec
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.search_teacher import SearchTeacher


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def test_search_teacher_depths_and_dual_ability_decks(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    dual_deck = DeckSpec(
        name="dual_champ_hero",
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

    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        rng = np.random.default_rng(101)
        for opp in (META_OPPONENT_DECKS[0], META_OPPONENT_DECKS[4], META_OPPONENT_DECKS[6]):
            vb.reset(
                [55],
                list(dual_deck.cards),
                list(opp.cards),
                slots0=list(dual_deck.slots),
                slots1=list(opp.slots),
                setup0=SideSetup(towers=dual_deck.tower_troop),
                setup1=SideSetup(towers=opp.tower_troop),
            )
            for _ in range(30):
                vb.actions[0, 0] = vb.schema.wait
                vb.actions[0, 1] = vb.schema.wait
                vb.step()

            for depth in (0, 1, 2):
                teacher = SearchTeacher(
                    depth=depth, card_stats=stats, install=inst, tables=tbl
                ).bind(vb)
                act = teacher.act(vb, 0, 0, rng)
                assert vb.masks[0, 0, act], f"Illegal action {act} at depth {depth}"
                assert vb.fault(0) is None
                teacher.close()


def test_search_teacher_d0_beats_random(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    rng = np.random.default_rng(77)
    wins = 0
    episodes = 4

    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.set_autoreset(False)
        teacher = SearchTeacher(depth=0, card_stats=stats, install=inst, tables=tbl).bind(vb)
        for ep in range(episodes):
            opp = META_OPPONENT_DECKS[ep % 4]
            vb.reset(
                [1000 + ep],
                list(HOG_26_EQ.cards),
                list(opp.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(opp.slots),
            )
            while not vb.dones[0]:
                vb.actions[0, 0] = teacher(vb.observations[0, 0], vb.masks[0, 0], rng)
                vb.actions[0, 1] = random_opponent(vb.observations[0, 1], vb.masks[0, 1], rng)
                vb.step()
                assert vb.fault(0) is None
            if int(vb.infos[0, vb.schema.info["winner"]]) == 0:
                wins += 1
        teacher.close()

    assert wins >= 3, f"Expected SearchTeacher(depth=0) to dominate random, won {wins}/{episodes}"


def test_search_teacher_d0_hog_gating_and_gated_ability(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    rng = np.random.default_rng(123)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        teacher = SearchTeacher(depth=0, card_stats=stats).bind(vb)
        vb.reset(
            [7],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        # At 4.0..4.9 elixir with equal opp elixir and no support, don't blindly slam HogRider;
        # once elixir >= 5.0 with no threats/buildings, HogRider is proposed in [3.5, 4.2].
        hog_id = vb.card_id("HogRider")
        checked_low = False
        checked_high = False
        for _ in range(45):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
            obs = vb.observations[0, 0]
            mask = vb.masks[0, 0]
            elix = int(s.field(obs, "elixir"))
            hand = [int(x) for x in s.field(obs, "hand_card")]
            if hog_id in hand and int(s.field(obs, "play_open_in_ticks")) == 0:
                hog_sl = hand.index(hog_id)
                if teacher._slot_has_open(mask, s, hog_sl):
                    cands = teacher.propose_candidates(obs, mask, rng)
                    top_act, top_score = cands[0]
                    if 40_000 <= elix < 50_000 and not checked_low:
                        assert top_act == s.wait
                        checked_low = True
                    elif elix >= 50_000:
                        assert 1 + hog_sl * 576 <= top_act < 1 + (hog_sl + 1) * 576
                        assert 3.5 <= top_score <= 4.2
                        checked_high = True
                        break
        assert checked_high

        # Verify gated ability does NOT beat WAIT when MightyMiner is healthy and alone on own half
        mm_id = vb.card_id("MightyMiner")
        for _ in range(80):
            obs = vb.observations[0, 0]
            mask = vb.masks[0, 0]
            hand = [int(x) for x in s.field(obs, "hand_card")]
            if mm_id in hand and int(s.field(obs, "elixir")) >= 50_000:
                mm_sl = hand.index(mm_id)
                act = s.play(mm_sl, 4, 2)
                if mask[act]:
                    vb.actions[0, 0] = act
                    vb.actions[0, 1] = s.wait
                    vb.step()
                    for _ in range(25):
                        vb.actions[0, 0] = s.wait
                        vb.actions[0, 1] = s.wait
                        vb.step()
                        if vb.masks[0, 0, s.ability(0)]:
                            cands = teacher.propose_candidates(
                                vb.observations[0, 0], vb.masks[0, 0], rng
                            )
                            ab_scores = dict(cands)
                            if s.ability(0) in ab_scores:
                                assert ab_scores[s.ability(0)] < ab_scores.get(s.wait, 0.05)
                            break
                    break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        teacher.close()


def test_search_teacher_aoe_spell_facts_and_eq_tower_finish(crforge_paths) -> None:
    from eval.micro_tests import MicroTestSuite

    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        teacher = SearchTeacher(depth=0, card_stats=stats, install=inst, tables=tbl).bind(vb)
        eq_id = vb.card_id("Earthquake")
        po_id = vb.card_id("Poison")
        eq_fact = teacher.spell_facts.get(eq_id)
        po_fact = teacher.spell_facts.get(po_id)
        assert eq_fact is not None and eq_fact.tower_damage >= 120 and not eq_fact.hits_air
        assert po_fact is not None and po_fact.tower_damage > 0
        teacher.close()

    suite = MicroTestSuite(install=inst, tables=tbl)
    teacher = SearchTeacher(depth=0, card_stats=stats, install=inst, tables=tbl)
    try:
        res = suite.run(teacher, drill_ids=["eq_spell_finish_low_tower"])
    finally:
        teacher.close()
    assert res.passed == 1, f"eq_spell_finish_low_tower failed: {res.outcomes}"

