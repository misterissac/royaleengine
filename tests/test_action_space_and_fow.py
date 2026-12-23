"""Tests for FactorizedActionSpace, OpponentBeliefTracker (4-card cycle), Delay, and Env."""

from __future__ import annotations

import numpy as np
import pytest
from crforge_env import LadderConfig, VectorBattle

from sim.action_space import (
    ACTION_ABILITY_0,
    ACTION_ABILITY_1,
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    FIRST_ABILITY_ACTION,
    TOTAL_ACTIONS,
    FactorizedActionSpace,
)
from sim.crforge_env import CrforgeVecEnv, EnvConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, SLOT_EVOLUTION, SLOT_HERO, DeckSpec
from sim.delay_wrapper import (
    EXTRA_PENDING_COL_IDX,
    EXTRA_PENDING_DIM,
    EXTRA_PENDING_ROW_IDX,
    EXTRA_PENDING_SLOT_START,
    EXTRA_PENDING_TICKS_IDX,
    EXTRA_PENDING_TYPE_START,
    EXTRA_PENDING_VALID_IDX,
    DelayWrapperConfig,
    ExtraDelayBuffer,
)
from sim.fog_of_war import CYCLE_LENGTH, OpponentBeliefTracker, SelfCycleTracker
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def test_factorized_action_roundtrip_and_dual_abilities(crforge_paths) -> None:
    inst, tbl = crforge_paths
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        space = FactorizedActionSpace.from_schema(s)
        assert space.total_actions == TOTAL_ACTIONS == 2307
        assert space.encode(ACTION_WAIT) == s.wait
        assert space.encode(ACTION_ABILITY_0) == s.ability(0) == FIRST_ABILITY_ACTION
        assert space.encode(ACTION_ABILITY_1) == s.ability(1) == FIRST_ABILITY_ACTION + 1

        for slot in range(4):
            for col in (0, 8, 17):
                for row in (0, 14, 31):
                    tile = space.col_row_to_tile(col, row)
                    act = space.encode(ACTION_PLAY_CARD, slot, tile)
                    assert act == s.play(slot, col, row)
                    t2, sl2, tl2 = space.decode(act)
                    assert (t2, sl2, tl2) == (ACTION_PLAY_CARD, slot, tile)
                    assert space.tile_to_col_row(tl2) == (col, row)

        # Batch encode/decode round-trip
        acts = np.array([0, 1, 577, 2304, 2305, 2306], dtype=np.int32)
        t, sl, tl = space.decode_batch(acts)
        assert np.array_equal(space.encode_batch(t, sl, tl), acts)

        # Factorized masks with dual abilities open
        raw = np.zeros((2, TOTAL_ACTIONS), dtype=np.uint8)
        raw[:, 0] = 1
        raw[0, s.play(2, 3, 14)] = 1
        raw[0, s.ability(0)] = 1
        raw[1, s.ability(1)] = 1
        fm = space.factorize_masks(raw)
        assert list(fm.type_mask[0]) == [True, True, True, False]
        assert list(fm.type_mask[1]) == [True, False, False, True]
        assert list(fm.slot_mask[0]) == [False, False, True, False]
        assert not fm.slot_mask[1].any()

        # When raw[..., 0] == 0 and a non-wait action is legal, ACTION_WAIT must be False;
        # when all non-wait actions are blocked, ACTION_WAIT falls back to True.
        raw_force = np.zeros((2, TOTAL_ACTIONS), dtype=np.uint8)
        raw_force[0, s.play(1, 3, 14)] = 1
        fm_force = space.factorize_masks(raw_force)
        assert not bool(fm_force.type_mask[0, ACTION_WAIT])
        assert bool(fm_force.type_mask[0, ACTION_PLAY_CARD])
        assert bool(fm_force.type_mask[1, ACTION_WAIT])
        assert not bool(fm_force.type_mask[1, ACTION_PLAY_CARD])

        # Pending ability_command_ticks masks ABILITY_0 / ABILITY_1 cleanly & falls back to WAIT
        raw_ab = np.zeros((2, TOTAL_ACTIONS), dtype=np.uint8)
        raw_ab[:, 0] = 1
        raw_ab[:, s.ability(0)] = 1
        raw_ab[1, s.ability(1)] = 1
        fm_ab = space.factorize_masks(
            raw_ab, ability_command_ticks=np.array([[10, 0], [0, 5]], dtype=np.int32)
        )
        assert list(fm_ab.type_mask[0]) == [True, False, False, False]
        assert list(fm_ab.type_mask[1]) == [True, False, True, False]

        # When ability is the only non-wait action and gets masked by pending cmd, WAIT stays True
        raw_ab_only = np.zeros((1, TOTAL_ACTIONS), dtype=np.uint8)
        raw_ab_only[0, s.ability(0)] = 1
        fm_ab_only = space.factorize_masks(
            raw_ab_only, ability_command_ticks=np.array([[12, 0]], dtype=np.int32)
        )
        assert list(fm_ab_only.type_mask[0]) == [True, False, False, False]


def test_fow_four_card_cycle_with_live_mighty_miner(crforge_paths) -> None:
    """Verify OpponentBeliefTracker enforces universal 4-card cycle (post-Sept 2025, no 3-cycle)
    even while MightyMiner is alive on the arena, and ignores hidden opponent state."""
    assert CYCLE_LENGTH == 4
    inst, tbl = crforge_paths
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        name_to_id = {n: i for i, n in enumerate(vb.vocabulary)}
        mm_id = name_to_id["MightyMiner"]
        tracker = OpponentBeliefTracker(s)

        champ_hero = DeckSpec(
            name="hog_mm_vs_opp",
            archetype="cycle",
            cards=HOG_26_EQ.cards,
            slots=(0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, SLOT_HERO, 0),
        )
        vb.reset(
            [123],
            list(HOG_26_EQ.cards),
            list(champ_hero.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )

        # Wait for opening lock and find MightyMiner on seat 1
        def _wait(n: int) -> None:
            for _ in range(n):
                vb.actions[0, 0] = s.wait
                vb.actions[0, 1] = s.wait
                vb.step()

        # Cycle seat 1 until MightyMiner is in hand and affordable, then play it
        for _ in range(300):
            obs1 = vb.observations[0, 1]
            hand1 = [int(x) for x in s.field(obs1, "hand_card")]
            if mm_id in hand1 and int(s.field(obs1, "elixir")) >= 50_000:
                sl = hand1.index(mm_id)
                act = s.play(sl, 4, 2)
                if vb.masks[0, 1, act]:
                    vb.actions[0, 0] = s.wait
                    vb.actions[0, 1] = act
                    vb.step()
                    _wait(6)
                    break
            elif int(s.field(obs1, "elixir")) >= 50_000:
                for sl in range(4):
                    if hand1[sl] != mm_id:
                        n_t = s.cols * s.rows
                        open_t = np.flatnonzero(vb.masks[0, 1, 1 + sl * n_t : 1 + (sl + 1) * n_t])
                        if len(open_t) > 0:
                            vb.actions[0, 0] = s.wait
                            vb.actions[0, 1] = int(1 + sl * n_t + open_t[0])
                            vb.step()
                            _wait(6)
                            break
            _wait(1)

        # Verify Seat 0 belief sees MightyMiner in enemy_seen and tracks 4-card cycle
        belief0 = tracker.extract_batch(vb.observations[0, 0])
        seen_list = [int(x) - 1 for x in belief0.seen_ids[0] if x > 0]
        assert mm_id in seen_list
        mm_seen_pos = [int(x) - 1 for x in belief0.seen_ids[0]].index(mm_id)
        # Right after MightyMiner is played, 0 other plays since -> 4 cards until hand, not in hand
        assert belief0.per_seen_features[0, mm_seen_pos, 1] == 0.0
        assert belief0.per_seen_features[0, mm_seen_pos, 2] == pytest.approx(1.0)  # 4 / 4

        # Have seat 1 play 3 other cards -> MUST STILL BE 0 (NOT back in hand under 3-card cycle!)
        played_other = 0
        for _ in range(250):
            if played_other == 3:
                break
            obs1 = vb.observations[0, 1]
            hand1 = [int(x) for x in s.field(obs1, "hand_card")]
            pend1 = [int(x) for x in s.field(obs1, "hand_pending")]
            costs1 = [int(x) for x in s.field(obs1, "hand_cost")]
            cands = sorted(
                (costs1[sl], sl) for sl in range(4) if hand1[sl] != mm_id and not pend1[sl]
            )
            stepped = False
            for _, sl in cands:
                act = s.play(sl, 15, 2)
                if vb.masks[0, 1, act]:
                    vb.actions[0, 0] = s.wait
                    vb.actions[0, 1] = act
                    vb.step()
                    _wait(6)
                    played_other += 1
                    stepped = True
                    break
            if not stepped:
                _wait(1)
        assert played_other == 3

        belief3 = tracker.extract_batch(vb.observations[0, 0])
        # After 3 other plays: cards_until_hand == 1/4 = 0.25, likely_in_hand == 0.0
        assert belief3.per_seen_features[0, mm_seen_pos, 1] == 0.0
        assert belief3.per_seen_features[0, mm_seen_pos, 2] == pytest.approx(0.25)

        # Play 4th other card -> now MightyMiner is back in hand (likely_in_hand == 1.0, 0/4)
        for _ in range(120):
            obs1 = vb.observations[0, 1]
            hand1 = [int(x) for x in s.field(obs1, "hand_card")]
            pend1 = [int(x) for x in s.field(obs1, "hand_pending")]
            costs1 = [int(x) for x in s.field(obs1, "hand_cost")]
            cands = sorted(
                (costs1[sl], sl) for sl in range(4) if hand1[sl] != mm_id and not pend1[sl]
            )
            played_4th = False
            for _, sl in cands:
                act = s.play(sl, 15, 2)
                if vb.masks[0, 1, act]:
                    vb.actions[0, 0] = s.wait
                    vb.actions[0, 1] = act
                    vb.step()
                    _wait(6)
                    played_4th = True
                    break
            if played_4th:
                break
            _wait(1)

        belief4 = tracker.extract_batch(vb.observations[0, 0])
        assert belief4.per_seen_features[0, mm_seen_pos, 1] == 1.0
        assert belief4.per_seen_features[0, mm_seen_pos, 2] == 0.0


def test_extra_delay_buffer_and_vec_env_invariants() -> None:
    cfg = DelayWrapperConfig(enabled=True, min_ticks=5, max_ticks=10, decision_ticks=5)
    buf = ExtraDelayBuffer(num_envs=1, config=cfg, seed=99)
    masks = np.ones((1, 2, TOTAL_ACTIONS), dtype=bool)
    act = buf.action_space.encode(ACTION_PLAY_CARD, 1, 100)
    out0 = buf.step(np.array([[act, 0]], dtype=np.int32), masks)
    assert out0[0, 0] == ACTION_WAIT  # queued on first step
    feat = buf.pending_features()
    assert feat.shape == (1, 2, EXTRA_PENDING_DIM)
    assert EXTRA_PENDING_DIM == 12
    assert feat[0, 0, EXTRA_PENDING_VALID_IDX] == 1.0
    assert list(feat[0, 0, EXTRA_PENDING_TYPE_START : EXTRA_PENDING_TYPE_START + 4]) == [
        0.0,
        1.0,
        0.0,
        0.0,
    ]
    assert list(feat[0, 0, EXTRA_PENDING_SLOT_START : EXTRA_PENDING_SLOT_START + 4]) == [
        0.0,
        1.0,
        0.0,
        0.0,
    ]
    assert feat[0, 0, EXTRA_PENDING_COL_IDX] > 0.0
    assert feat[0, 0, EXTRA_PENDING_ROW_IDX] > 0.0
    assert feat[0, 0, EXTRA_PENDING_TICKS_IDX] > 0.0
    assert feat[0, 1, EXTRA_PENDING_VALID_IDX] == 0.0

    # Step until emitted
    emitted = 0
    for _ in range(3):
        out = buf.step(np.array([[0, 0]], dtype=np.int32), masks)
        if out[0, 0] == act:
            emitted += 1
    assert emitted == 1
    assert buf.pending_features()[0, 0, 0] == 0.0

    # Verify one-hot slot encoding across all 4 slots and zeroed slot one-hot for ability actions
    for sl in range(4):
        sl_act = buf.action_space.encode(ACTION_PLAY_CARD, sl, 50)
        buf.step(np.array([[sl_act, 0]], dtype=np.int32), masks)
        f_sl = buf.pending_features()[0, 0]
        expected_slot = [1.0 if i == sl else 0.0 for i in range(4)]
        assert list(f_sl[EXTRA_PENDING_SLOT_START : EXTRA_PENDING_SLOT_START + 4]) == expected_slot
        buf.reset_all()
    buf.step(np.array([[FIRST_ABILITY_ACTION, 0]], dtype=np.int32), masks)
    f_ab = buf.pending_features()[0, 0]
    assert list(f_ab[EXTRA_PENDING_TYPE_START : EXTRA_PENDING_TYPE_START + 4]) == [
        0.0,
        0.0,
        1.0,
        0.0,
    ]
    assert list(f_ab[EXTRA_PENDING_SLOT_START : EXTRA_PENDING_SLOT_START + 4]) == [
        0.0,
        0.0,
        0.0,
        0.0,
    ]

    # CrforgeVecEnv leak & stall safeguard test (fixed 5-tick cadence)
    env_cfg = EnvConfig(
        num_envs=2,
        threads=1,
        decision_ticks=5,
        fast_chain_ticks=0,
        max_ticks=600,
        inactivity_limit_seconds=2.0,  # 8 steps at 250ms
        inactivity_mode="force_action",
    )
    with CrforgeVecEnv(env_cfg) as env:
        env.reset_from_pool(seed=7, own_deck=HOG_26_EQ, opp_decks=META_OPPONENT_DECKS[:2])
        saw_leak = False
        saw_stall = False
        saw_forced = False
        for _ in range(80):
            res = env.step(np.zeros((2, 2), dtype=np.int32))
            if np.any(res.elixir_leaked > 0):
                saw_leak = True
            if np.any(res.inactivity_stall):
                saw_stall = True
            if np.any(res.forced_action):
                saw_forced = True
        assert saw_leak
        assert saw_stall
        assert saw_forced


def test_fast_chain_intra_decision_card_sequencing() -> None:
    """Verify 1-tick (50 ms) fast-chain sequencing plays Firecracker -> Skeletons in order."""
    env_cfg = EnvConfig(
        num_envs=1,
        threads=1,
        decision_ticks=5,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=1200,
        inactivity_mode="none",
    )
    with CrforgeVecEnv(env_cfg) as env:
        assert env.fast_chain_enabled
        assert env.vb_decision_ticks == 1
        env.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        s = env.schema
        name_to_id = {n: i for i, n in enumerate(env.vocab_names)}
        fc_id = name_to_id["Firecracker"]
        sk_id = name_to_id["Skeletons"]

        # Cycle non-(FC, Sk) cards until both Firecracker and Skeletons are in hand & affordable
        for _ in range(400):
            o = env.observations[0, 0]
            m = env.masks[0, 0]
            hand = [int(x) for x in s.field(o, "hand_card")]
            elix = int(s.field(o, "elixir"))
            if (
                fc_id in hand
                and sk_id in hand
                and elix >= 50_000
                and int(s.field(o, "play_open_in_ticks")) == 0
            ):
                break
            act = 0
            if elix >= 60_000:
                for sl, cid in enumerate(hand):
                    if cid not in (fc_id, sk_id):
                        open_t = np.flatnonzero(m[1 + sl * 576 : 1 + (sl + 1) * 576])
                        if len(open_t) > 0:
                            act = int(1 + sl * 576 + open_t[len(open_t) // 4])
                            break
            res = env.step(np.array([[act, 0]], dtype=np.int32))
            assert res.dt_ticks == 1

        o = env.observations[0, 0]
        hand = [int(x) for x in s.field(o, "hand_card")]
        assert fc_id in hand and sk_id in hand
        fc_slot = hand.index(fc_id)
        sk_slot = hand.index(sk_id)
        fc_tiles = np.flatnonzero(env.masks[0, 0, 1 + fc_slot * 576 : 1 + (fc_slot + 1) * 576])
        sk_tiles = np.flatnonzero(env.masks[0, 0, 1 + sk_slot * 576 : 1 + (sk_slot + 1) * 576])
        assert len(fc_tiles) > 0 and len(sk_tiles) > 0

        # Tick T: play Firecracker; Tick T+1 (50 ms later, same 250 ms macro window): play Skeletons
        act_fc = int(1 + fc_slot * 576 + fc_tiles[len(fc_tiles) // 3])
        res1 = env.step(np.array([[act_fc, 0]], dtype=np.int32))
        assert res1.faults[0] == 0
        assert int(s.field(res1.observations[0, 0], "pending_count")) == 1
        sk_legal_2 = env.masks[0, 0, 1 + sk_slot * 576 : 1 + (sk_slot + 1) * 576]
        assert sk_legal_2.any()

        act_sk = int(1 + sk_slot * 576 + sk_legal_2.nonzero()[0][0])
        res2 = env.step(np.array([[act_sk, 0]], dtype=np.int32))
        assert res2.faults[0] == 0
        assert int(s.field(res2.observations[0, 0], "pending_count")) == 2
        p_cards = [int(x) for x in s.field(res2.observations[0, 0], "pending_card")]
        p_ticks = [int(x) for x in s.field(res2.observations[0, 0], "pending_ticks")]
        assert p_cards[:2] == [fc_id, sk_id]
        assert p_ticks[1] - p_ticks[0] == 1  # exactly 1 tick (50 ms) apart

        # Step 45 ticks so both deploy & enter cycle queue; Firecracker must precede Skeletons
        for _ in range(45):
            env.step(np.zeros((1, 2), dtype=np.int32))
        queue = [int(x) for x in s.field(env.observations[0, 0], "queue")]
        assert fc_id in queue and sk_id in queue
        assert queue.index(fc_id) < queue.index(sk_id)
        info = env.vb.info(0)
        assert int(info["illegal_0"]) == 0
        assert int(info["fault"]) == 0


def test_reset_from_pool_covers_all_meta_decks() -> None:
    """Round-robin pool reset covers all 25 meta opponent decks when num_envs >= 25."""
    env_cfg = EnvConfig(num_envs=len(META_OPPONENT_DECKS), threads=2, decision_ticks=5)
    with CrforgeVecEnv(env_cfg) as env:
        obs, _, own_seats = env.reset_from_pool(
            seed=11, own_deck=HOG_26_EQ, opp_decks=META_OPPONENT_DECKS, swap_seats_odd=True
        )
        deck_idx = np.asarray(env.schema.header["deck"], dtype=np.int64)
        opp_decks_seen = set()
        for i in range(len(META_OPPONENT_DECKS)):
            opp_s = 1 - int(own_seats[i])
            cards_set = frozenset(env.vocab_names[int(cid)] for cid in obs[i, opp_s, deck_idx])
            opp_decks_seen.add(cards_set)
        expected = {frozenset(d.cards) for d in META_OPPONENT_DECKS}
        assert opp_decks_seen == expected


def test_force_opening_play_alternates_and_tiebreaker_finishes_without_truncation() -> None:
    """Verify alternating forced openings (threat + cycle fallback) and native OT tiebreaker."""
    env_cfg = EnvConfig(
        num_envs=2,
        threads=1,
        decision_ticks=5,
        fast_chain_ticks=0,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        opening_trigger_elixir=9.5,
        opening_cycle_max_cost=3,
    )
    cycle_first_deck = [
        "Skeletons",
        "ElectroSpirit",
        "IceSpirits",
        "Bats",
        "Cannon",
        "Clone",
        "Mirror",
        "HogRider",
    ]
    with CrforgeVecEnv(env_cfg) as env:
        s = env.schema
        name_to_id = {n: i for i, n in enumerate(env.vocab_names)}
        cannon_id = name_to_id["Cannon"]
        hog_id = name_to_id["HogRider"]
        eq_id = name_to_id["Earthquake"]

        # 1. Starter balances (own_seat=i%2, starter=(i//2)%2) and flips every reset
        obs, masks = env.reset([3, 3], cycle_first_deck, list(HOG_26_EQ.cards))
        s0_ep0 = env.opening_starter.copy()
        assert list(s0_ep0) == [0, 0]
        assert not np.any(env.opening_done)
        # Non-starter has only WAIT legal at start
        for i in range(2):
            ns = 1 - int(s0_ep0[i])
            assert masks[i, ns, 0] == 1 and not np.any(masks[i, ns, 1:])

        # Seed 3 puts Cannon in initial hand with no HogRider -> must cycle cheap cards toward Hog
        hand0 = [int(obs[0, 0, s.header["hand_card"][0] + sl]) for sl in range(4)]
        assert cannon_id in hand0 and hog_id not in hand0
        saw_cycle = False
        for _ in range(5):
            while (
                float(obs[0, 0, s.header["elixir"][0]]) / 10_000.0 < 9.5
                or int(obs[0, 0, s.header["pending_count"][0]]) > 0
                or int(obs[0, 0, s.header["play_open_in_ticks"][0]]) > 0
            ):
                res = env.step(np.zeros((2, 2), dtype=np.int32))
                obs, masks = res.observations, res.masks
            assert masks[0, 0, 0] == 0  # WAIT disabled once >= 9.5 elixir
            if not saw_cycle:
                # Within [9.50, 9.79] buffer, passing ACTION_WAIT must NOT hijack/force
                assert float(obs[0, 0, s.header["elixir"][0]]) / 10_000.0 < 9.75
                res_wait = env.step(np.zeros((2, 2), dtype=np.int32))
                obs, masks = res_wait.observations, res_wait.masks
                assert not bool(res_wait.forced_action[0, 0])
                assert not bool(env.opening_done[0])
                assert masks[0, 0, 0] == 0
            cur_hand = [int(obs[0, 0, s.header["hand_card"][0] + sl]) for sl in range(4)]
            if cannon_id in cur_hand:
                cannon_sl = cur_hand.index(cannon_id)
                assert not np.any(masks[0, 0, 1 + cannon_sl * 576 : 1 + (cannon_sl + 1) * 576])
            if hog_id in cur_hand:
                hog_sl = cur_hand.index(hog_id)
                hog_tiles = np.flatnonzero(masks[0, 0, 1 + hog_sl * 576 : 1 + (hog_sl + 1) * 576])
                act_open = int(1 + hog_sl * 576 + hog_tiles[0])
                res_open = env.step(np.array([[act_open, 0], [0, 0]], dtype=np.int32))
                assert not bool(res_open.forced_action[0, 0])
                assert bool(env.opening_done[0])
                assert np.any(res_open.masks[0, 1, 1:])  # Non-starter unlocked after opening threat
                break
            cycle_act = int(np.flatnonzero(masks[0, 0])[0])
            res_cyc = env.step(np.array([[cycle_act, 0], [0, 0]], dtype=np.int32))
            obs, masks = res_cyc.observations, res_cyc.masks
            assert not bool(res_cyc.forced_action[0, 0])
            assert not bool(env.opening_done[0])
            saw_cycle = True
        assert saw_cycle and bool(env.opening_done[0])

        # Second reset flips starters ([1, 1]); verify wait-ignoring bot gets forced at >= 9.80
        obs2, masks2 = env.reset([11, 11], list(HOG_26_EQ.cards), list(HOG_26_EQ.cards))
        assert list(env.opening_starter) == [1, 1]
        saw_bot_forced = False
        for _ in range(80):
            res2 = env.step(np.zeros((2, 2), dtype=np.int32))
            if bool(res2.forced_action[0, 1]):
                saw_bot_forced = True
                assert bool(env.opening_done[0])
                break
            elix01 = float(res2.observations[0, 1, s.header["elixir"][0]]) / 10_000.0
            assert elix01 < 9.95
        assert saw_bot_forced

        # 2. Verify max_ticks=None + Earthquake runs past tick 6000 to native tiebreaker win
        obs, masks = env.reset([1, 1], list(HOG_26_EQ.cards), list(HOG_26_EQ.cards))
        assert list(env.opening_starter) == [0, 0]
        # Env 1 has starter=0 (eq_first): verify Earthquake tiles hit Princess and ElectroSpirit
        # stays masked before 9.5 elixir because Earthquake is already a threat in hand
        hand_eq = [int(obs[1, 0, s.header["hand_card"][0] + sl]) for sl in range(4)]
        eq_sl = hand_eq.index(eq_id)
        es_id = name_to_id["ElectroSpirit"]
        while int(s.field(obs[1, 0], "play_open_in_ticks")) > 0:
            res = env.step(np.zeros((2, 2), dtype=np.int32))
            obs, masks = res.observations, res.masks
        assert es_id in hand_eq
        es_sl = hand_eq.index(es_id)
        assert float(obs[1, 0, s.header["elixir"][0]]) / 10_000.0 < 9.5
        assert not np.any(masks[1, 0, 1 + es_sl * 576 : 1 + (es_sl + 1) * 576])
        assert masks[1, 0, 0] == 1
        eq_tiles = np.flatnonzero(masks[1, 0, 1 + eq_sl * 576 : 1 + (eq_sl + 1) * 576])
        assert len(eq_tiles) > 0
        for tl in eq_tiles:
            r_tl, _ = divmod(int(tl), 18)
            assert 22 <= r_tl <= 29
        act_eq = int(1 + eq_sl * 576 + eq_tiles[0])
        res = env.step(np.array([[0, 0], [act_eq, 0]], dtype=np.int32))
        assert bool(env.opening_done[1])

        # Wait through regulation + OT until env 1 finishes via tiebreaker (no 6000-tick truncation)
        done_res = None
        for _ in range(1400):
            res = env.step(np.zeros((2, 2), dtype=np.int32))
            if bool(res.dones[1]):
                done_res = res
                break
        assert done_res is not None
        assert not bool(done_res.truncated[1])
        assert int(done_res.infos[1, s.info["winner"]]) == 0
        assert float(done_res.rewards[1, 0]) == pytest.approx(1.0)
        assert float(done_res.rewards[1, 1]) == pytest.approx(-1.0)
        assert int(s.field(done_res.observations[1, 0], "tick")) > 6000


def test_self_cycle_tracker_fow_starting_invisibility_and_4card_cycle(crforge_paths) -> None:
    """Verify SelfCycleTracker tracks 4-card cycle strictly from FoW-legal state."""
    from features.card_stats import CardStatsTable
    from features.encoder import SELF_CYCLE_META_DIM, ObsEncoder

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
        s = vb.schema
        name_to_id = {n: i for i, n in enumerate(vb.vocabulary)}
        mm_id = name_to_id["MightyMiner"]
        tracker = SelfCycleTracker(s)
        enc = ObsEncoder(s, vb.vocabulary, stats)

        vb.reset(
            [123],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )

        # Tick 0: 4 in hand (cuh=0), 1 next (cuh=1), 3 hidden queue cards (cuh=-1, pos_known=0)
        obs0 = vb.observations[0, 0].copy()
        sc0 = tracker.extract_and_step(obs0, stream_ids=[0])
        deck0 = [int(x) for x in s.field(obs0, "deck")]
        hand0 = [int(x) for x in s.field(obs0, "hand_card")]
        next0 = int(s.field(obs0, "next_card"))
        cuh_by_cid0 = {deck0[j]: int(sc0.cards_until_hand[0, j]) for j in range(8)}
        feat_by_cid0 = {deck0[j]: sc0.per_card_features[0, j] for j in range(8)}

        for cid in hand0:
            assert cuh_by_cid0[cid] == 0
            assert feat_by_cid0[cid][0] == 1.0  # pos_known
            assert feat_by_cid0[cid][1] == 1.0  # in_hand
            assert feat_by_cid0[cid][2] == 0.0  # is_next
        assert cuh_by_cid0[next0] == 1
        assert feat_by_cid0[next0][0] == 1.0
        assert feat_by_cid0[next0][1] == 0.0
        assert feat_by_cid0[next0][2] == 1.0
        assert feat_by_cid0[next0][3] == pytest.approx(0.25)

        hidden_init = [c for c in deck0 if c not in hand0 and c != next0]
        assert len(hidden_init) == 3
        for cid in hidden_init:
            assert cuh_by_cid0[cid] == -1
            assert list(feat_by_cid0[cid][:4]) == [0.0, 0.0, 0.0, 0.0]

        # Strict FoW invariance: corrupting/shuffling H_QUEUE changes ZERO outputs
        obs0_corrupt = obs0.copy()
        q_idx = np.asarray(s.header["queue"], dtype=np.int64)
        obs0_corrupt[q_idx] = obs0_corrupt[q_idx][::-1]
        enc_clean = enc.encode_batch(obs0, vb.masks[0, 0], stream_ids=[0])
        enc_corrupt = enc.encode_batch(obs0_corrupt, vb.masks[0, 0], stream_ids=[0])
        assert enc_clean.self_cycle_meta.shape == (1, 8, SELF_CYCLE_META_DIM)
        assert np.array_equal(enc_clean.self_cycle_ids, enc_corrupt.self_cycle_ids)
        assert np.array_equal(enc_clean.self_cycle_meta, enc_corrupt.self_cycle_meta)
        assert np.array_equal(enc_clean.queue_ids, enc_corrupt.queue_ids)
        assert np.array_equal(enc_clean.global_scalars, enc_corrupt.global_scalars)

        # Unknown cards have zeroed one-hot vector [6:11] in ObsEncoder
        for j, cid in enumerate(deck0):
            if cid in hidden_init:
                assert np.all(enc_clean.self_cycle_meta[0, j, 6:11] == 0.0)

        def _wait(n: int) -> None:
            for _ in range(n):
                vb.actions[0, 0] = s.wait
                vb.actions[0, 1] = s.wait
                vb.step()
                tracker.extract_and_step(vb.observations[0, 0], stream_ids=[0])
                tracker.extract_and_step(vb.observations[0, 1], stream_ids=[1])

        def _play_card_and_refill(
            prefer_cid: int | None = None, exclude: set[int] | None = None
        ) -> int:
            excl = exclude or set()
            for _ in range(300):
                o0 = vb.observations[0, 0]
                hand = [int(x) for x in s.field(o0, "hand_card")]
                pend = [int(x) for x in s.field(o0, "hand_pending")]
                costs = [int(x) for x in s.field(o0, "hand_cost")]
                cands: list[int] = []
                if prefer_cid is not None and prefer_cid in hand:
                    cands.append(hand.index(prefer_cid))
                else:
                    cands = [
                        sl
                        for _, sl in sorted((costs[sl], sl) for sl in range(4))
                        if hand[sl] >= 0 and hand[sl] not in excl and pend[sl] == 0
                    ]
                for sl in cands:
                    n_t = s.cols * s.rows
                    open_t = np.flatnonzero(vb.masks[0, 0, 1 + sl * n_t : 1 + (sl + 1) * n_t])
                    if len(open_t) > 0:
                        played_cid = hand[sl]
                        vb.actions[0, 0] = int(1 + sl * n_t + open_t[0])
                        vb.actions[0, 1] = s.wait
                        vb.step()
                        tracker.extract_and_step(vb.observations[0, 0], stream_ids=[0])
                        tracker.extract_and_step(vb.observations[0, 1], stream_ids=[1])
                        # Step until played_cid has left hand and slot has refilled
                        for _ in range(30):
                            _wait(1)
                            cur_h = [int(x) for x in s.field(vb.observations[0, 0], "hand_card")]
                            if played_cid not in cur_h and all(c >= 0 for c in cur_h):
                                return played_cid
                _wait(1)
            raise AssertionError("Failed to play a card and refill")

        def _cuh_map() -> dict[int, int]:
            o0 = vb.observations[0, 0]
            sc = tracker.extract_and_step(o0, stream_ids=[0])
            d = [int(x) for x in s.field(o0, "deck")]
            return {d[j]: int(sc.cards_until_hand[0, j]) for j in range(8)}

        # Wait until start cooldown opens
        while int(s.field(vb.observations[0, 0], "play_open_in_ticks")) > 0:
            _wait(1)

        # Cycle until MightyMiner is in hand, then track its full 4-card cycle
        for _ in range(8):
            cur_h = [int(x) for x in s.field(vb.observations[0, 0], "hand_card")]
            if mm_id in cur_h:
                break
            _play_card_and_refill()

        # Reset episode and test fresh starting-hand invisibility -> 4-card cycle!
        vb.reset(
            [456],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        sc_fresh = tracker.extract_and_step(vb.observations[0, 0], stream_ids=[0])
        assert int(np.sum(sc_fresh.cards_until_hand[0] == -1)) == 3  # Reset restored 3 unknowns!

        while int(s.field(vb.observations[0, 0], "play_open_in_ticks")) > 0:
            _wait(1)

        # Play 1: cuh=4, 2 remaining initial cards still unknown (-1)
        c1 = _play_card_and_refill()
        m1 = _cuh_map()
        assert m1[c1] == 4
        assert sum(1 for v in m1.values() if v == -1) == 2

        # Play 2: c1 -> 3, c2 -> 4, last remaining initial card deduced to 2 (0 unknowns!)
        c2 = _play_card_and_refill(exclude={c1})
        m2 = _cuh_map()
        assert m2[c1] == 3
        assert m2[c2] == 4
        assert sum(1 for v in m2.values() if v == -1) == 0
        assert sorted(v for v in m2.values() if v > 0) == [1, 2, 3, 4]

        # Play 3: c1 -> 2, c2 -> 3, c3 -> 4
        c3 = _play_card_and_refill(exclude={c1, c2})
        m3 = _cuh_map()
        assert m3[c1] == 2
        assert m3[c2] == 3
        assert m3[c3] == 4

        # Play 4: c1 -> 1 (next card out of hand!), c2 -> 2, c3 -> 3, c4 -> 4
        c4 = _play_card_and_refill(exclude={c1, c2, c3})
        m4 = _cuh_map()
        assert m4[c1] == 1
        assert int(s.field(vb.observations[0, 0], "next_card")) == c1
        assert m4[c2] == 2
        assert m4[c3] == 3
        assert m4[c4] == 4

        # Play 5: c1 -> 0 (back in hand!)
        c5 = _play_card_and_refill(exclude={c1, c2, c3, c4})
        m5 = _cuh_map()
        assert m5[c1] == 0
        assert c1 in [int(x) for x in s.field(vb.observations[0, 0], "hand_card")]
        assert m5[c2] == 1
        assert m5[c3] == 2
        assert m5[c4] == 3
        assert m5[c5] == 4

        # Multi-stream isolation: seat 1 tracker remained clean / independent of seat 0 plays
        sc_s1 = tracker.extract_and_step(vb.observations[0, 1], stream_ids=[1])
        assert int(np.sum(sc_s1.cards_until_hand[0] == -1)) == 3

        # Mid-refill empty hand slot (EMPTY = -1) after back-to-back plays
        saw_empty = False
        for _ in range(200):
            o0 = vb.observations[0, 0]
            elix = int(s.field(o0, "elixir"))
            costs = [int(x) for x in s.field(o0, "hand_cost")]
            pend = [int(x) for x in s.field(o0, "hand_pending")]
            cheap = [
                sl
                for _, sl in sorted((costs[sl], sl) for sl in range(4))
                if costs[sl] <= 3 and pend[sl] == 0
            ]
            if elix >= 70_000 and len(cheap) >= 2:
                n_t = s.cols * s.rows
                sl_a, sl_b = cheap[0], cheap[1]
                ta = np.flatnonzero(vb.masks[0, 0, 1 + sl_a * n_t : 1 + (sl_a + 1) * n_t])
                tb = np.flatnonzero(vb.masks[0, 0, 1 + sl_b * n_t : 1 + (sl_b + 1) * n_t])
                if len(ta) > 0 and len(tb) > 0:
                    vb.actions[0, 0] = int(1 + sl_a * n_t + ta[0])
                    vb.actions[0, 1] = s.wait
                    vb.step()
                    tracker.extract_and_step(vb.observations[0, 0], stream_ids=[0])
                    vb.actions[0, 0] = int(1 + sl_b * n_t + tb[0])
                    vb.actions[0, 1] = s.wait
                    vb.step()
                    tracker.extract_and_step(vb.observations[0, 0], stream_ids=[0])
                    for _ in range(20):
                        _wait(1)
                        o_mid = vb.observations[0, 0]
                        h_mid = [int(x) for x in s.field(o_mid, "hand_card")]
                        if any(c < 0 for c in h_mid):
                            saw_empty = True
                            sc_mid = tracker.extract_and_step(o_mid, stream_ids=[0])
                            d_mid = [int(x) for x in s.field(o_mid, "deck")]
                            nxt_mid = int(s.field(o_mid, "next_card"))
                            nxt_j = d_mid.index(nxt_mid)
                            assert int(sc_mid.cards_until_hand[0, nxt_j]) == 0
                            assert sc_mid.per_card_features[0, nxt_j, 1] == 0.0  # in_hand=0
                            assert sc_mid.per_card_features[0, nxt_j, 2] == 1.0  # is_next=1
                    break
            _wait(1)
        assert saw_empty
