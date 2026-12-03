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
from sim.delay_wrapper import DelayWrapperConfig, ExtraDelayBuffer
from sim.fog_of_war import CYCLE_LENGTH, OpponentBeliefTracker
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
    assert feat[0, 0, 0] == 1.0  # has_extra_pending
    assert feat[0, 1, 0] == 0.0

    # Step until emitted
    emitted = 0
    for _ in range(3):
        out = buf.step(np.array([[0, 0]], dtype=np.int32), masks)
        if out[0, 0] == act:
            emitted += 1
    assert emitted == 1
    assert buf.pending_features()[0, 0, 0] == 0.0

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
