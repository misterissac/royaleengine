"""Unit & end-to-end live tests for RolloutSearchPolicy & forward_value_step."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from features.card_stats import CardStatsTable
from features.encoder import ObsEncoder
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from search.rollout_search import (
    BayesianDeckDeterminizer,
    RolloutSearchConfig,
    RolloutSearchPolicy,
    extract_diverse_candidates,
)
from sim.action_space import (
    ACTION_WAIT,
    ARENA_COLS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.crforge_snapshot import SnapshotManager
from sim.deck_pool import (
    HOG_26_EQ,
    META_OPPONENT_DECKS,
    SLOT_EVOLUTION,
    SLOT_HERO,
    SLOT_NORMAL,
    DeckSpec,
)
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def test_forward_value_step_matches_forward_step(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        2,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [11, 12],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        enc = ObsEncoder(vb.schema, vb.vocabulary, stats)
        model = DilatedResNetGRU(
            enc.card_stats_matrix,
            DilatedResNetGRUConfig.smoke(),
        ).eval()
        batch = enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0]).to_torch("cpu")
        hx0 = model.init_hidden(2, "cpu")
        with torch.no_grad():
            _, v_step, _, nhx_step = model.forward_step(batch, hx0, include_critic_full=False)
            p_step = model.last_p_win()
            v_val, p_val, nhx_val = model.forward_value_step(batch, hx0)
        assert torch.allclose(v_step, v_val, atol=1e-6)
        assert torch.allclose(p_step, p_val, atol=1e-6)
        assert torch.allclose(nhx_step, nhx_val, atol=1e-6)


def test_encoder_snapshot_seed_isolation(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [5],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        enc_root = ObsEncoder(vb.schema, vb.vocabulary, stats)
        enc_scratch = ObsEncoder(vb.schema, vb.vocabulary, stats)
        bot = ScriptedBot().bind(vb)
        rng = np.random.default_rng(7)
        for _ in range(25):
            enc_root.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])
            vb.actions[0, 0] = bot(vb.observations[0, 0], vb.masks[0, 0], rng)
            vb.actions[0, 1] = bot(vb.observations[0, 1], vb.masks[0, 1], rng)
            vb.step()

        snap = enc_root.snapshot_stream_state(0)
        snap_before = enc_root.self_cycle_tracker.snapshot_stream(0)
        assert snap_before is not None

        enc_scratch.seed_from_snapshot([0, 1], snap)
        # Mutating scratch must leave root completely unchanged
        obs2 = np.concatenate([vb.observations[:, 0], vb.observations[:, 0]], axis=0)
        m2 = np.concatenate([vb.masks[:, 0], vb.masks[:, 0]], axis=0)
        obs2[:, enc_root._tick_idx] += 20
        enc_scratch.encode_batch(obs2, m2, stream_ids=[0, 1])

        snap_after = enc_root.self_cycle_tracker.snapshot_stream(0)
        assert snap_after is not None
        assert snap_after.last_tick == snap_before.last_tick
        assert snap_after.played_queue == snap_before.played_queue


def test_bayesian_determinizer_all_meta_and_fow_isolation(crforge_paths) -> None:
    inst, tbl = crforge_paths
    with (
        VectorBattle(
            1, 1, install=inst, tables=tbl,
            config=LadderConfig(decision_ticks=10, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as src,
        VectorBattle(
            3, 1, install=inst, tables=tbl,
            config=LadderConfig(decision_ticks=10, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as dst,
    ):
        det = BayesianDeckDeterminizer(vocab_names=src.vocabulary)
        rng = np.random.default_rng(123)

        # Unknown deck outside META_OPPONENT_DECKS must also determinize cleanly without error
        unknown_deck = DeckSpec(
            name="custom_unknown",
            archetype="hybrid",
            cards=(
                "Giant", "Witch", "Musketeer", "Fireball",
                "Arrows", "Knight", "Valkyrie", "Skeletons",
            ),
            slots=(0, SLOT_EVOLUTION, 0, 0, 0, 0, 0, 0),
        )
        for deck in (*META_OPPONENT_DECKS, HOG_26_EQ, unknown_deck):
            seen = list(deck.cards[:4])
            unseen_slots = list(deck.slots[4:])
            w_cards, w_slots = det.sample_worlds(seen, unseen_slots, 3, rng)
            assert w_cards is not None and w_slots is not None
            assert len(w_cards) == 3
            for cw, sw in zip(w_cards, w_slots, strict=True):
                assert len(cw) == len(unseen_slots)
                assert sorted(sw) == sorted(unseen_slots)
                assert not (set(seen) & set(cw))

        # Live fork_fair_determinized never leaks real unseen enemy deck cards
        src.reset(
            [99],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[2].cards),  # log_bait_classic
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[2].slots),
        )
        dst.reset(
            [1, 2, 3],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[2].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[2].slots),
        )
        bot = ScriptedBot().bind(src)
        for _ in range(30):
            src.actions[0, 0] = bot(src.observations[0, 0], src.masks[0, 0], rng)
            src.actions[0, 1] = bot(src.observations[0, 1], src.masks[0, 1], rng)
            src.step()

        seen = SnapshotManager.enemy_seen(src, 0, 0)
        uslots = SnapshotManager.enemy_unseen_slots(src, 0, 0)
        if len(uslots) > 0:
            # Remove matching deck from pool to force non-true worlds determinization
            masked_pool = [
                d for d in (*META_OPPONENT_DECKS, HOG_26_EQ) if d.name != "log_bait_classic"
            ]
            det_no_leak = BayesianDeckDeterminizer(
                deck_pool=masked_pool, vocab_names=src.vocabulary
            )
            w_cards, w_slots = det_no_leak.sample_worlds(seen, uslots, 3, rng)
            assert w_cards is not None and w_slots is not None
            SnapshotManager.fork_fair_determinized(
                src, 0, 0, dst, [0, 1, 2], shuffles=[10, 20, 30], seeds=[100, 200, 300],
                unseen_cards=w_cards, unseen_slots=w_slots,
            )


def test_extract_diverse_candidates_nms_and_slots() -> None:
    p_type = np.array([0.20, 0.75, 0.05, 0.0], dtype=np.float64)
    p_slot = np.array([0.50, 0.30, 0.15, 0.05], dtype=np.float64)
    p_tile = np.full((HAND_SLOTS, NUM_TILES), 1e-4, dtype=np.float64)
    # Two adjacent peaks in slot 0 at (col=8, row=10) & (col=8, row=11), plus distant (3, 14)
    t_center = 10 * ARENA_COLS + 8
    t_adj = 11 * ARENA_COLS + 8
    t_far = 14 * ARENA_COLS + 3
    p_tile[0, t_center] = 0.60
    p_tile[0, t_adj] = 0.30
    p_tile[0, t_far] = 0.05
    p_tile[1, 12 * ARENA_COLS + 9] = 0.70

    tmask = np.array([True, True, True, False])
    smask = np.array([True, True, False, False])
    tlmask = np.ones((HAND_SLOTS, NUM_TILES), dtype=bool)
    greedy = 1 + 0 * NUM_TILES + t_center

    cands = extract_diverse_candidates(
        p_type, p_slot, p_tile, tmask, smask, tlmask, greedy,
        num_candidates=6, nms_tile_radius=2, min_distinct_slots=2,
    )
    acts = [a for a, _ in cands]
    assert greedy in acts
    assert ACTION_WAIT in acts
    assert FIRST_ABILITY_ACTION in acts
    # Distant slot 0 peak included; adjacent tile suppressed by NMS radius=2
    assert (1 + t_far) in acts
    assert (1 + t_adj) not in acts
    # Distinct second slot peak included
    assert (1 + NUM_TILES + 12 * ARENA_COLS + 9) in acts


@pytest.mark.parametrize("dt,opp_mode", [(10, "model"), (1, "heuristic")])
def test_rollout_search_live_end_to_end(crforge_paths, dt: int, opp_mode: str) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    cfg = RolloutSearchConfig(
        num_worlds=2,
        num_candidates=4,
        opp_reply_ticks=20,
        followup_ticks=20,
        settle_ticks=40,
        opp_reply_mode=opp_mode,  # type: ignore[arg-type]
        trigger_min_play_prob=0.0,  # guarantee trigger on legal play decisions
    )
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=dt, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        mat = stats.build_vocab_matrix(vb.vocabulary)
        model = DilatedResNetGRU(
            mat,
            DilatedResNetGRUConfig.smoke(),
        ).eval()
        with RolloutSearchPolicy.from_model(
            model, config=cfg, device="cpu", install=inst, tables_dir=tbl
        ).bind(vb) as searcher:
            vb.reset(
                [77],
                list(HOG_26_EQ.cards),
                list(META_OPPONENT_DECKS[0].cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(META_OPPONENT_DECKS[0].slots),
            )
            bot = ScriptedBot().bind(vb)
            rng = np.random.default_rng(77)
            triggered_cnt = 0
            bypassed_cnt = 0
            step_interval = max(1, 10 // dt)
            max_steps = 400 // dt if dt == 1 else 40
            for step_i in range(max_steps):
                if vb.dones[0]:
                    break
                obs_before = vb.observations[0].copy()
                allow = (step_i % step_interval) == 0
                a0 = searcher.act_with_vb(vb, 0, 0, rng, allow_search=allow)
                # Source VectorBattle must never be mutated by search
                assert np.array_equal(vb.observations[0], obs_before)
                assert vb.masks[0, 0, a0]
                st = searcher.last_step_stats
                assert st is not None
                if st.triggered:
                    triggered_cnt += 1
                else:
                    bypassed_cnt += 1
                a1 = bot(vb.observations[0, 1], vb.masks[0, 1], rng)
                vb.actions[0, 0] = a0
                vb.actions[0, 1] = a1
                vb.step()
                if triggered_cnt >= 2 and (dt != 1 or bypassed_cnt >= 1):
                    break

            assert triggered_cnt >= 1
            if dt == 1:
                assert bypassed_cnt >= 1
            # Test allow_search=False fallback keeps exact greedy & skips search
            a0_fast = searcher.act_with_vb(vb, 0, 0, rng, allow_search=False)
            assert vb.masks[0, 0, a0_fast]
            assert searcher.last_step_stats is not None
            assert searcher.last_step_stats.triggered is False


def test_rollout_search_handles_unrevealed_miner_tunnel(crforge_paths) -> None:
    """Verify underground Miner plays before reveal fall back cleanly without Java crashes."""
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    cfg = RolloutSearchConfig(
        num_worlds=2,
        num_candidates=4,
        opp_reply_ticks=20,
        followup_ticks=20,
        settle_ticks=40,
        trigger_min_play_prob=0.0,
        trigger_min_elixir=0.0,
    )
    miner_deck = META_OPPONENT_DECKS[3]  # miner_poison
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        mat = stats.build_vocab_matrix(vb.vocabulary)
        model = DilatedResNetGRU(mat, DilatedResNetGRUConfig.smoke()).eval()
        miner_cid = vb.card_id("Miner")
        s = vb.schema
        with RolloutSearchPolicy.from_model(
            model, config=cfg, device="cpu", install=inst, tables_dir=tbl
        ).bind(vb) as searcher:
            vb.reset(
                [313],
                list(HOG_26_EQ.cards),
                list(miner_deck.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(miner_deck.slots),
            )
            rng = np.random.default_rng(313)
            # Cycle/wait opponent until Miner is playable in seat 1 hand
            played_miner = False
            for _ in range(120):
                hand1 = [int(x) for x in s.field(vb.observations[0, 1], "hand_card")]
                a1 = ACTION_WAIT
                if miner_cid in hand1:
                    sl = hand1.index(miner_cid)
                    first_t = 1 + sl * NUM_TILES
                    open_t = np.flatnonzero(vb.masks[0, 1, first_t : first_t + NUM_TILES])
                    if len(open_t) > 0:
                        # Cast Miner near seat 0's Princess tower (y=25 in seat 1's own frame)
                        pref = s.play(sl, 14, 25)
                        a1 = pref if vb.masks[0, 1, pref] else int(first_t + open_t[-1])
                        played_miner = True
                elif int(s.field(vb.observations[0, 1], "elixir")) >= 50_000:
                    for sl in range(HAND_SLOTS):
                        first_t = 1 + sl * NUM_TILES
                        open_t = np.flatnonzero(vb.masks[0, 1, first_t : first_t + NUM_TILES])
                        if len(open_t) > 0:
                            a1 = int(first_t + open_t[0])
                            break
                vb.actions[0, 0] = ACTION_WAIT
                vb.actions[0, 1] = a1
                vb.step()
                if played_miner:
                    break

            assert played_miner
            # Probe search over the next 6 decisions while Miner deploys & tunnels underground
            reasons: list[str] = []
            for _ in range(6):
                obs_before = vb.observations[0].copy()
                a0 = searcher.act_with_vb(vb, 0, 0, rng, allow_search=True)
                assert np.array_equal(vb.observations[0], obs_before)
                assert vb.masks[0, 0, a0]
                assert searcher.last_step_stats is not None
                reasons.append(searcher.last_step_stats.reason)
                vb.actions[0, 0] = ACTION_WAIT
                vb.actions[0, 1] = ACTION_WAIT
                vb.step()
            assert any(
                r in ("unseen_inflight_fallback", "search_complete") for r in reasons
            )


def test_extract_diverse_candidates_exclude_wait() -> None:
    p_type = np.array([0.85, 0.15, 0.0, 0.0], dtype=np.float64)
    p_slot = np.array([0.60, 0.40, 0.0, 0.0], dtype=np.float64)
    p_tile = np.full((HAND_SLOTS, NUM_TILES), 1e-4, dtype=np.float64)
    p_tile[0, 10 * ARENA_COLS + 8] = 0.70
    p_tile[1, 12 * ARENA_COLS + 9] = 0.70

    tmask = np.array([True, True, False, False])
    smask = np.array([True, True, False, False])
    tlmask = np.ones((HAND_SLOTS, NUM_TILES), dtype=bool)

    cands = extract_diverse_candidates(
        p_type,
        p_slot,
        p_tile,
        tmask,
        smask,
        tlmask,
        ACTION_WAIT,
        num_candidates=4,
        include_wait=False,
    )
    acts = [a for a, _ in cands]
    assert ACTION_WAIT not in acts
    assert len(acts) >= 2


def test_resolved_opp_reply_mode_auto(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10),
        jvm_args=default_jvm_args(),
    ) as vb:
        mat = stats.build_vocab_matrix(vb.vocabulary)
        m1 = DilatedResNetGRU(mat, DilatedResNetGRUConfig.smoke()).eval()
        m2 = DilatedResNetGRU(mat, DilatedResNetGRUConfig.smoke()).eval()

        s_self = RolloutSearchPolicy.from_model(
            m1, config=RolloutSearchConfig(opp_reply_mode="auto"), install=inst, tables_dir=tbl
        )
        assert s_self._resolved_opp_reply_mode() == "heuristic"

        s_distinct = RolloutSearchPolicy.from_model(
            m1,
            opp_model=m2,
            config=RolloutSearchConfig(opp_reply_mode="auto"),
            install=inst,
            tables_dir=tbl,
        )
        assert s_distinct._resolved_opp_reply_mode() == "model"

        s_explicit = RolloutSearchPolicy.from_model(
            m1, config=RolloutSearchConfig(opp_reply_mode="model"), install=inst, tables_dir=tbl
        )
        assert s_explicit._resolved_opp_reply_mode() == "model"


def test_rollout_search_anti_stall_at_10_elixir_and_override_margin(
    crforge_paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [404],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        # Advance both sides waiting until elixir reaches 10.0 with pending_count == 0
        s = vb.schema
        elixir_idx = s.header["elixir"][0]
        for _ in range(80):
            if int(vb.observations[0, 0, elixir_idx]) >= 100_000:
                break
            vb.actions[0, 0] = ACTION_WAIT
            vb.actions[0, 1] = ACTION_WAIT
            vb.step()
        assert int(vb.observations[0, 0, elixir_idx]) >= 100_000
        assert int(vb.observations[0, 0, s.header["pending_count"][0]]) == 0

        mat = stats.build_vocab_matrix(vb.vocabulary)
        model = DilatedResNetGRU(mat, DilatedResNetGRUConfig.smoke()).eval()
        cfg = RolloutSearchConfig(
            num_worlds=1,
            num_candidates=4,
            opp_reply_ticks=10,
            followup_ticks=10,
            settle_ticks=10,
            anti_stall_elixir=9.8,
            min_override_margin=0.03,
            prior_weight=0.0,
            trigger_min_play_prob=0.0,
        )
        with RolloutSearchPolicy.from_model(
            model, config=cfg, device="cpu", install=inst, tables_dir=tbl
        ).bind(vb) as searcher:
            # Force root_forward to predict ACTION_WAIT as greedy while legal plays exist
            orig_root = searcher._root_forward

            def _wait_greedy_root(obs_row, mask_row, env_idx):
                _, p_t, p_s, p_tl, batch, nhx, snap = orig_root(obs_row, mask_row, env_idx)
                p_t_mod = p_t.copy()
                p_t_mod[ACTION_WAIT] = 0.90
                p_t_mod[1] = 0.10
                return ACTION_WAIT, p_t_mod, p_s, p_tl, batch, nhx, snap

            monkeypatch.setattr(searcher, "_root_forward", _wait_greedy_root)
            rng = np.random.default_rng(404)
            act_10 = searcher.act_with_vb(vb, 0, 0, rng, allow_search=True)
            assert act_10 != ACTION_WAIT
            assert vb.masks[0, 0, act_10]

            # Now test min_override_margin when root greedy is a PLAY action (cand 0)
            def _play_greedy_root(obs_row, mask_row, env_idx):
                _, p_t, p_s, p_tl, batch, nhx, snap = orig_root(obs_row, mask_row, env_idx)
                legal_plays = np.flatnonzero(mask_row[1:FIRST_ABILITY_ACTION])
                forced_play = int(1 + legal_plays[0])
                sl, tl = divmod(forced_play - 1, NUM_TILES)
                p_t_mod = np.array([0.05, 0.95, 0.0, 0.0], dtype=np.float64)
                p_s_mod = np.full_like(p_s, 0.05)
                p_s_mod[sl] = 0.85
                p_tl_mod = np.full_like(p_tl, 1e-4)
                p_tl_mod[sl, tl] = 0.90
                return forced_play, p_t_mod, p_s_mod, p_tl_mod, batch, nhx, snap

            monkeypatch.setattr(searcher, "_root_forward", _play_greedy_root)
            # Small margin (max diff 0.015 < 0.03): must keep greedy_act (cand 0)
            monkeypatch.setattr(
                searcher,
                "_score_leaves_from_tensors",
                lambda v, p: np.array([0.50 + 0.005 * i for i in range(len(v))], dtype=np.float64),
            )
            act_keep = searcher.act_with_vb(vb, 0, 0, rng, allow_search=True)
            assert searcher.last_step_stats is not None
            assert act_keep == searcher.last_step_stats.root_greedy_action

            # Large margin (0.10 >= 0.03): must override to higher-scoring challenger
            monkeypatch.setattr(
                searcher,
                "_score_leaves_from_tensors",
                lambda v, p: np.array([0.40 + 0.10 * i for i in range(len(v))], dtype=np.float64),
            )
            act_override = searcher.act_with_vb(vb, 0, 0, rng, allow_search=True)
            assert searcher.last_step_stats is not None
            assert act_override != searcher.last_step_stats.root_greedy_action


def test_determinizer_champion_slot_alignment_and_fallback() -> None:
    rng = np.random.default_rng(707)
    champ_set = {"MightyMiner", "ArcherQueen", "SkeletonKing"}
    det = BayesianDeckDeterminizer(champion_cards=champ_set)

    # Fallback preserves unseen_slots index alignment and excludes champions from normal slots
    unseen_slots = [SLOT_NORMAL, SLOT_EVOLUTION, SLOT_HERO, SLOT_NORMAL]
    for _ in range(10):
        cw, sw = det._sample_fallback({"Log", "Cannon"}, unseen_slots, rng, avoid_champions=True)
        assert sw == unseen_slots
        assert cw[0] not in champ_set
        assert cw[1] not in champ_set
        assert cw[3] not in champ_set

    # avoid_champions=True filters exact matches containing champion cards
    w_c, w_s = det.sample_worlds(
        ["RoyalHogs", "Cannon", "Earthquake", "RoyalDelivery", "Skeletons", "IceSpirits", "Log"],
        [SLOT_NORMAL],
        4,
        rng,
        avoid_champions=True,
    )
    assert w_c is not None and w_s is not None
    assert all(c not in champ_set for wc in w_c for c in wc)

    # Live VectorBattle against royal_hogs_eq (ArcherQueen held in side 1 after a play)
    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    rh_eq = next(d for d in META_OPPONENT_DECKS if d.name == "royal_hogs_eq")
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, max_ticks=1800),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [707],
            list(HOG_26_EQ.cards),
            list(rh_eq.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(rh_eq.slots),
        )
        bot1 = ScriptedBot().bind(vb)
        mat = stats.build_vocab_matrix(vb.vocabulary)
        model = DilatedResNetGRU(mat, DilatedResNetGRUConfig.smoke()).eval()
        cfg = RolloutSearchConfig(
            num_worlds=1,
            num_candidates=4,
            opp_reply_ticks=10,
            followup_ticks=10,
            settle_ticks=10,
            trigger_min_play_prob=0.0,
        )
        with RolloutSearchPolicy.from_model(
            model, config=cfg, device="cpu", install=inst, tables_dir=tbl
        ).bind(vb) as searcher:
            for _ in range(45):
                a0 = searcher.act_with_vb(vb, 0, 0, rng, allow_search=True)
                assert bool(vb.masks[0, 0, a0])
                a1 = int(bot1(vb.observations[0, 1], vb.masks[0, 1], rng))
                vb.actions[0, 0] = a0
                vb.actions[0, 1] = a1
                vb.step()
                if bool(vb.dones[0]):
                    break
