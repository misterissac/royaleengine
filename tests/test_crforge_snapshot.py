"""Tests for SnapshotManager: fork determinism, FoW isolation, lookahead, and replay resync."""

from __future__ import annotations

import numpy as np
import pytest
from crforge_env import LadderConfig, VectorBattle

from sim.crforge_snapshot import SnapshotManager, default_arena
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def test_exact_fork_determinism_and_source_isolation(crforge_paths) -> None:
    inst, tbl = crforge_paths
    rng = np.random.default_rng(101)
    with (
        VectorBattle(
            1,
            1,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=5, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as src,
        VectorBattle(
            2,
            1,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=5, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as dst,
    ):
        opp = META_OPPONENT_DECKS[0]
        src.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )
        dst.reset(
            [1, 2],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )

        # Advance 40 decisions with active plays
        for _ in range(40):
            for seat in (0, 1):
                open_a = np.flatnonzero(src.masks[0, seat])
                src.actions[0, seat] = (
                    int(rng.choice(open_a[1:]))
                    if len(open_a) > 1 and rng.random() < 0.25
                    else src.schema.wait
                )
            src.step()

        SnapshotManager.fork_exact(src, 0, dst, [0, 1])
        assert np.array_equal(dst.observations[0], src.observations[0])
        assert np.array_equal(dst.observations[1], src.observations[0])
        assert np.array_equal(dst.masks[0], src.masks[0])

        # Step src and dst[0] identically while dst[1] diverges -> dst[0]==src, dst[1]!=src
        diverged = False
        for _ in range(25):
            a0 = int(rng.choice(np.flatnonzero(src.masks[0, 0])))
            a1 = int(rng.choice(np.flatnonzero(src.masks[0, 1])))
            src.actions[0, 0] = a0
            src.actions[0, 1] = a1
            dst.actions[0, 0] = a0
            dst.actions[0, 1] = a1

            open_alt = np.flatnonzero(dst.masks[1, 0])
            alt_a0 = int(open_alt[-1]) if int(open_alt[-1]) != a0 else src.schema.wait
            dst.actions[1, 0] = alt_a0
            dst.actions[1, 1] = a1
            if alt_a0 != a0:
                diverged = True

            src.step()
            dst.step()
            assert np.array_equal(dst.observations[0], src.observations[0])
            assert np.array_equal(dst.masks[0], src.masks[0])
            assert np.array_equal(dst.rewards[0], src.rewards[0])

        assert diverged
        assert not np.array_equal(dst.observations[1, 0], src.observations[0, 0])


def test_fair_determinized_fork_and_lookahead(crforge_paths) -> None:
    inst, tbl = crforge_paths
    rng = np.random.default_rng(202)
    with (
        VectorBattle(
            1,
            1,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=5, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as src,
        VectorBattle(
            3,
            2,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=5, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as dst,
    ):
        opp = META_OPPONENT_DECKS[1]
        src.reset(
            [7],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )
        dst.reset(
            [7, 8, 9],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )

        for _ in range(50):
            for seat in (0, 1):
                open_a = np.flatnonzero(src.masks[0, seat])
                src.actions[0, seat] = (
                    int(rng.choice(open_a[1:]))
                    if len(open_a) > 1 and rng.random() < 0.2
                    else src.schema.wait
                )
            src.step()

        # Wait a few steps if needed until seat 0 has open card plays
        for _ in range(30):
            open_plays = np.flatnonzero(src.masks[0, 0, 1 : src.schema.first_ability]) + 1
            if len(open_plays) > 0:
                break
            src.actions[0, 0] = src.schema.wait
            src.actions[0, 1] = src.schema.wait
            src.step()

        src_obs_before = src.observations[0].copy()
        unseen_slots = SnapshotManager.enemy_unseen_slots(src, 0, 0)
        seen = SnapshotManager.enemy_seen(src, 0, 0)
        assert len(seen) + len(unseen_slots) == 8

        SnapshotManager.fork_fair_determinized(
            src,
            0,
            seat=0,
            target_vec=dst,
            target_indices=[0, 1, 2],
            shuffles=[11, 22, 33],
            seeds=[101, 202, 303],
        )
        # Source must stay completely untouched
        assert np.array_equal(src.observations[0], src_obs_before)

        # Lookahead from src with WAIT vs an open play action
        open_plays = np.flatnonzero(src.masks[0, 0, 1 : src.schema.first_ability]) + 1
        assert len(open_plays) > 0
        cand_actions = [src.schema.wait, int(open_plays[0]), int(open_plays[len(open_plays) // 2])]
        obs_la, info_la = SnapshotManager.batched_lookahead(
            src,
            indices=[0] * len(cand_actions),
            seats=[0] * len(cand_actions),
            actions=cand_actions,
            horizon_ticks=25,
            reseed=999,
        )
        assert obs_la.shape == (len(cand_actions), src.schema.seat_ints)
        assert info_la.shape == (len(cand_actions), src.schema.info_ints)
        assert np.all(info_la[:, src.schema.info["fault"]] == 0)
        assert not np.array_equal(obs_la[0], obs_la[1])
        assert np.array_equal(src.observations[0], src_obs_before)


def test_replay_export_and_resync(crforge_paths) -> None:
    inst, tbl = crforge_paths
    arena = default_arena(tbl)
    rng = np.random.default_rng(303)
    cfg = LadderConfig(decision_ticks=5, max_ticks=6000, arena=arena)
    with VectorBattle(
        2, 1, install=inst, tables=tbl, config=cfg, jvm_args=default_jvm_args()
    ) as vb:
        opp = META_OPPONENT_DECKS[2]
        vb.reset(
            [55, 56],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )
        snap_obs = None
        snap_tick = 0
        for step in range(45):
            for seat in (0, 1):
                open_a = np.flatnonzero(vb.masks[0, seat])
                vb.actions[0, seat] = (
                    int(rng.choice(open_a[1:]))
                    if len(open_a) > 1 and rng.random() < 0.25
                    else vb.schema.wait
                )
            vb.actions[1, 0] = vb.schema.wait
            vb.actions[1, 1] = vb.schema.wait
            vb.step()
            if step == 24:
                snap_tick = int(vb.infos[0, vb.schema.info["tick"]])
                snap_obs = vb.observations[0].copy()

        replay = SnapshotManager.export_replay(vb, 0)
        SnapshotManager.resync_from_replay(vb, 1, replay, snap_tick)
        assert np.array_equal(vb.observations[1], snap_obs)
