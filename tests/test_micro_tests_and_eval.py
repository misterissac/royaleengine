"""Tests for 28 deterministic micro-tests, replay export, gauntlet, and OCI eval daemon."""

from __future__ import annotations

import json

import numpy as np
import pytest
from crforge_env import LadderConfig, ScriptedBot, VectorBattle, random_opponent, wait_opponent

from eval.gauntlet import EloTracker, PolicyWrapper, run_gauntlet
from eval.micro_tests import MicroTestSuite
from eval.replay_export import record_match_replay
from features.card_stats import CardStatsTable
from infra.checkpoint_sync import CheckpointSyncer, LocalBackend
from infra.oci_eval_daemon import OciEvalDaemon
from models.dilated_resnet_gru import DilatedResNetGRUConfig
from sim.crforge_snapshot import SnapshotManager, default_arena
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from training.ppo_learner import PPOConfig, RecurrentPPOLearner


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def test_all_28_micro_tests_deterministic_and_discriminating() -> None:
    suite = MicroTestSuite()
    assert len(suite.drills) == 28

    ref1 = suite.run(use_reference=True)
    assert ref1.passed == 28 and ref1.total == 28, [
        (o.drill_id, o.reason) for o in ref1.outcomes if not o.passed
    ]

    # Second run reuses cached replay scenarios -> bit-identical deterministic outcomes
    ref2 = suite.run(use_reference=True)
    assert [(o.drill_id, o.passed, o.metrics) for o in ref1.outcomes] == [
        (o.drill_id, o.passed, o.metrics) for o in ref2.outcomes
    ]

    # Passive wait baseline must fail all tactical drills
    wait_res = suite.run(wait_opponent)
    assert wait_res.passed == 0, [o.drill_id for o in wait_res.outcomes if o.passed]


def test_replay_export_gauntlet_and_oci_daemon_end_to_end(tmp_path, crforge_paths) -> None:
    inst, tbl = crforge_paths
    train_dir = tmp_path / "train"
    remote_dir = tmp_path / "remote"
    eval_dir = tmp_path / "eval"

    # 1. Train 2 tiny PPO updates and sync checkpoint to local store
    cfg = PPOConfig(
        out_dir=str(train_dir),
        sync_local_dir=str(remote_dir),
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=2,
        num_minibatches=2,
        update_epochs=1,
        save_every_updates=1,
        sync_interval_minutes=0.01,
        model=DilatedResNetGRUConfig.smoke(),
    )
    with RecurrentPPOLearner(cfg) as learner:
        learner.train()
    ckpt_path = train_dir / "latest.pt"
    assert ckpt_path.is_file()

    # 2. Replay export with PolicyWrapper (captures win_prob_seat0 from V_obs)
    pol_wrap = PolicyWrapper.from_checkpoint(ckpt_path, device="cpu", deterministic=True)
    rep_res = record_match_replay(
        pol_wrap,
        ScriptedBot(),
        deck0=HOG_26_EQ,
        deck1=META_OPPONENT_DECKS[0],
        seed=42,
        out_prefix=tmp_path / "replays" / "smoke",
        max_steps=60,
    )
    assert rep_res.replay_path.is_file()
    assert rep_res.analysis_path.is_file()
    analysis = json.loads(rep_res.analysis_path.read_text(encoding="utf-8"))
    assert len(analysis["timeline"]) == rep_res.decisions
    assert all(0.0 <= row["win_prob_seat0"] <= 1.0 for row in analysis["timeline"])

    # Verify exported replay.json loads cleanly via SnapshotManager.resync_from_replay
    replay_doc = json.loads(rep_res.replay_path.read_text(encoding="utf-8"))
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, arena=default_arena(tbl)),
        jvm_args=default_jvm_args(),
    ) as vb:
        mid_tick = max(5, (rep_res.ticks // 10) * 5)
        SnapshotManager.resync_from_replay(vb, 0, replay_doc, mid_tick)
        assert int(vb.schema.field(vb.observations[0, 0], "tick")) == mid_tick

    # 3. Gauntlet + EloTracker
    _ = CardStatsTable(tbl)
    g_res = run_gauntlet(
        ScriptedBot(),
        {"random": random_opponent},
        episodes_per_opponent=2,
        max_ticks=1200,
    )
    assert g_res.total_episodes == 2
    assert np.isfinite(g_res.elo)
    assert EloTracker().estimate_elo(g_res.matchups) > 0.0

    # 4. OCI Eval Daemon end-to-end once-run against local CheckpointSyncer
    syncer = CheckpointSyncer(LocalBackend(remote_dir))
    daemon = OciEvalDaemon(
        syncer,
        out_dir=eval_dir,
        episodes_per_opponent=2,
        run_micro_tests=True,
        export_sample_replay=True,
        quantize_int8=False,
    )
    rec = daemon.evaluate_once()
    assert rec is not None
    assert (eval_dir / "elo_history.jsonl").is_file()
    assert (eval_dir / "elo_leaderboard.json").is_file()
    assert daemon.evaluate_once() is None  # Already evaluated step is skipped cleanly
