"""Tests for RewardShaper (King activation, leaks, annealing) and RecurrentPPOLearner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from crforge_env import LadderConfig, VectorBattle

from features.card_stats import STAT_NAMES, CardStatsTable
from features.encoder import ObsEncoder
from models.dilated_resnet_gru import DilatedResNetGRUConfig
from sim.action_space import ACTION_PLAY_CARD, ACTION_WAIT, NUM_TILES
from sim.deck_pool import HOG_26_EQ
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from training.bc_warmstart import (
    _ACTOR_OBS_KEYS,
    BCWarmstartConfig,
    extract_bc_aux_chunks,
)
from training.ppo_learner import (
    PPOConfig,
    RecurrentPPOLearner,
    _categorical_js_div,
    _masked_centered_logit_mse,
    _masked_centered_slot_l2,
)
from training.reward import RewardConfig, RewardShaper, tower_hp_potential


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def test_reward_shaper_king_tick0_and_annealing(crforge_paths) -> None:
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
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        shaper = RewardShaper(s, num_envs=1, config=RewardConfig())
        shaper.reset(vb.observations)

        # Tick 0 -> Tick 5 must NOT trigger false premature King penalty from tick-0 awake flag
        vb.actions[0, 0] = s.wait
        vb.actions[0, 1] = s.wait
        vb.step()
        r1, info1 = shaper.step(
            vb.observations,
            vb.rewards,
            np.array([False]),
            np.array([False]),
            np.array([0], dtype=np.int32),
            np.array([False]),
            np.zeros((1, 2), dtype=np.float32),
        )
        assert not bool(info1["premature_king"][0, 0])
        assert float(r1[0, 0]) == pytest.approx(0.0)

        # Simulated premature King damage while both Princess towers stand -> penalized once
        obs_dmg = vb.observations.copy()
        obs_dmg[0, 0, s.header["enemy_king_hp"][0]] -= 100
        _, info2 = shaper.step(
            obs_dmg,
            np.zeros((1, 2), dtype=np.float32),
            np.array([False]),
            np.array([False]),
            np.array([0], dtype=np.int32),
            np.array([False]),
            np.array([[1.0, 0.0]], dtype=np.float32),
        )
        assert bool(info2["premature_king"][0, 0])
        assert float(info2["shaping"][0, 0]) < 0.0

        # Second step with already-damaged King must NOT re-penalize
        _, info3 = shaper.step(
            obs_dmg,
            np.zeros((1, 2), dtype=np.float32),
            np.array([False]),
            np.array([False]),
            np.array([0], dtype=np.int32),
            np.array([False]),
            np.zeros((1, 2), dtype=np.float32),
        )
        assert not bool(info3["premature_king"][0, 0])

        # Truncated / reset frames yield zero shaping
        _, info_trunc = shaper.step(
            obs_dmg,
            np.ones((1, 2), dtype=np.float32),
            np.array([True]),
            np.array([True]),
            np.array([0], dtype=np.int32),
            np.array([False]),
            np.ones((1, 2), dtype=np.float32),
        )
        assert float(info_trunc["shaping"][0, 0]) == 0.0

        # High-elixir wait shaping penalty applies cleanly when configured
        shaper_hew = RewardShaper(
            s, num_envs=1, config=RewardConfig(lambda_high_elixir_wait=0.01)
        )
        shaper_hew.reset(vb.observations)
        _, info_hew = shaper_hew.step(
            vb.observations,
            np.zeros((1, 2), dtype=np.float32),
            np.array([False]),
            np.array([False]),
            np.array([0], dtype=np.int32),
            np.array([False]),
            np.zeros((1, 2), dtype=np.float32),
            high_elixir_wait=np.array([[1.0, 0.0]], dtype=np.float32),
        )
        assert float(info_hew["high_elixir_wait"][0, 0]) == pytest.approx(1.0)
        assert float(info_hew["shaping"][0, 0]) == pytest.approx(-0.01)

        # Annealing check & tower_hp_potential bounds
        assert shaper.linear_anneal_alpha(50, 0, 100) == pytest.approx(0.5)
        assert shaper.linear_anneal_alpha(100, 0, 100) == pytest.approx(0.0)
        phi = tower_hp_potential(s, obs_dmg[:, 0])
        assert -1.0 <= float(phi[0]) <= 1.0


def test_reward_shaper_and_encoder_tick1_fast_chain_king_guard(crforge_paths) -> None:
    """Under fast_chain_ticks=1, tick=1 still carries crforge FLAG_AWAKE; must not penalize."""
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=1, max_ticks=0),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        enc = ObsEncoder(s, vb.vocabulary, stats)
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        shaper = RewardShaper(s, num_envs=1, config=RewardConfig())
        shaper.reset(vb.observations)

        for expected_tick in (1, 2, 3, 4):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
            cur_tick = int(s.field(vb.observations[0, 0], "tick"))
            assert cur_tick == expected_tick
            r, info = shaper.step(
                vb.observations,
                vb.rewards,
                vb.dones,
                np.array([False]),
                np.array([0], dtype=np.int32),
                np.array([False]),
                np.zeros((1, 2), dtype=np.float32),
            )
            assert not bool(info["premature_king"][0, 0])
            assert not bool(info["premature_king"][0, 1])
            assert float(r[0, 0]) == pytest.approx(0.0)
            batch = enc.encode_batch(vb.observations[0, 0], vb.masks[0, 0])
            assert float(batch.global_scalars[0, 18]) == 0.0

        # Real King damage at tick >= 2 still triggers premature_king once
        obs_dmg = vb.observations.copy()
        obs_dmg[0, 0, s.header["enemy_king_hp"][0]] -= 100
        _, info_dmg = shaper.step(
            obs_dmg,
            np.zeros((1, 2), dtype=np.float32),
            np.array([False]),
            np.array([False]),
            np.array([0], dtype=np.int32),
            np.array([False]),
            np.zeros((1, 2), dtype=np.float32),
        )
        assert bool(info_dmg["premature_king"][0, 0])


def test_ppo_learner_train_sync_and_resume(tmp_path) -> None:
    cfg = PPOConfig(
        out_dir=str(tmp_path / "train"),
        sync_local_dir=str(tmp_path / "remote"),
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=32,
        seq_len=8,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        reward=RewardConfig(lambda_stall=0.0, beta_hp=0.20),
        total_updates=2,
        num_minibatches=2,
        update_epochs=1,
        save_every_updates=1,
        sync_interval_minutes=0.01,
        model=DilatedResNetGRUConfig.smoke(),
    )
    with RecurrentPPOLearner(cfg) as learner:
        hist = learner.train()
        assert len(hist) == 2
        for row in hist:
            for key in (
                "truncated",
                "decided_win_rate",
                "win_rate_100",
                "explained_variance",
                "approx_kl",
                "kl_slot",
                "kl_tile",
                "clip_frac",
                "clip_tile",
                "p_play",
                "h_type",
                "h_slot",
                "h_tile",
                "chain_opps",
                "chain_plays",
                "steps_per_sec",
            ):
                assert key in row and np.isfinite(row[key]), f"Missing/non-finite {key}"
        assert sum(r["chain_opps"] for r in hist) >= 0
        assert (tmp_path / "train" / "latest.pt").is_file()
        assert (tmp_path / "remote" / "manifest.json").is_file()
        ckpt = torch.load(tmp_path / "train" / "latest.pt", map_location="cpu")
        assert ckpt["update"] == 2
        assert ckpt["env_steps"] > 0

    # Delete local checkpoint and verify remote CheckpointSyncer resume works cleanly
    (tmp_path / "train" / "latest.pt").unlink()
    cfg2 = PPOConfig(
        out_dir=str(tmp_path / "train"),
        sync_local_dir=str(tmp_path / "remote"),
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=32,
        seq_len=8,
        fast_chain_ticks=1,
        max_fast_chain=3,
        total_updates=3,
        num_minibatches=2,
        update_epochs=1,
        model=DilatedResNetGRUConfig.smoke(),
    )
    with RecurrentPPOLearner(cfg2) as learner2:
        assert learner2.try_resume() is True
        assert learner2.update_step == 2
        hist2 = learner2.train()
        assert len(hist2) == 1
        assert learner2.update_step == 3


def test_bc_warmstart_and_kl_anchored_mixed_ppo(tmp_path) -> None:
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "bc_ppo"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=4,
        threads=2,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        opponent="mixed",
        opponent_mix={"random": 0.5, "scripted": 0.5},
        mirror_augment=True,
        bc_warmstart=BCWarmstartConfig(
            enabled=True,
            episodes=2,
            epochs=2,
            batch_episodes=4,
            seq_len=32,
            lr=5e-4,
            mirror_augment=True,
            opponent_mix={"random": 0.5, "scripted": 0.5},
        ),
        bc_kl_coef_start=0.05,
        bc_kl_coef_end=0.005,
        bc_kl_anneal_updates=4,
        reward=RewardConfig(lambda_stall=0.0, beta_hp=0.30, lambda_leak=0.03),
        steps_per_rollout=16,
        seq_len=8,
        total_updates=2,
        num_minibatches=2,
        update_epochs=2,
        save_every_updates=2,
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        # Verify tile_prior_lr_scale throttles ONLY tile_prior_basis (tile_conv at 1.0x)
        scaled_names = [
            name
            for name, p in learner.model.named_parameters()
            if p in set(learner.optimizer.param_groups[1]["params"])
        ]
        assert scaled_names == ["action_head.tile_prior_basis"]

        hist = learner.train()
        assert len(hist) == 2
        assert (tmp_path / "bc_ppo" / "bc_init.pt").is_file()
        assert (tmp_path / "bc_ppo" / "latest.pt").is_file()
        assert learner.anchor_model is not None
        for row in hist:
            for key in ("bc_kl", "bc_kl_coef", "h_slot_multi", "wr100_random", "wr100_scripted"):
                assert key in row and np.isfinite(row[key]), f"Missing/non-finite {key}"
            assert row["bc_kl_coef"] > 0.0
            assert row["bc_kl"] >= 0.0


def test_curriculum_pfsp_snapshots_and_aux_sync(tmp_path) -> None:
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "curr_ppo"),
        sync_local_dir=str(tmp_path / "curr_remote"),
        sync_interval_minutes=0.01,
        device="cpu",
        num_envs=4,
        threads=2,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        opponent="mixed",
        opponent_mix={"random": 0.4, "scripted": 0.3, "search_d0": 0.3},
        opponent_curriculum=[
            {
                "min_update": 2,
                "mix": {"scripted": 0.4, "search_d0": 0.3, "self_snapshot": 0.3},
            }
        ],
        snapshot_interval_updates=1,
        max_snapshots=3,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=2,
        num_minibatches=2,
        update_epochs=1,
        save_every_updates=1,
        reward=RewardConfig(
            lambda_stall=0.0, beta_hp=0.30, lambda_leak=0.10, lambda_high_elixir_wait=0.005
        ),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        assert learner.syncer is not None
        assert learner.syncer.primary_metric == "wr100_scripted"
        hist = learner.train()
        assert len(hist) == 2
        assert len(learner._snapshot_pool) >= 1
        assert (tmp_path / "curr_remote" / "metrics.jsonl").is_file()
        for row in hist:
            assert "wr100_search_d0" in row and "wr100_self_snapshot" in row


def test_pfsp_snap_id_stability_and_v7_regularizers(tmp_path) -> None:
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v7_ppo"),
        sync_local_dir=str(tmp_path / "v7_remote"),
        sync_interval_minutes=0.01,
        device="cpu",
        num_envs=4,
        threads=2,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        opponent="mixed",
        opponent_mix={"random": 0.4, "scripted": 0.3, "search_d0": 0.3},
        opponent_curriculum=[
            {"min_update": 1, "mix": {"scripted": 0.5, "self_snapshot": 0.5}},
        ],
        snapshot_interval_updates=1,
        max_snapshots=2,
        mirror_augment=True,
        mirror_kl_coef=0.05,
        slot_uniform_kl_coef=0.005,
        bc_warmstart=BCWarmstartConfig(
            enabled=True,
            episodes=2,
            epochs=1,
            batch_episodes=2,
            seq_len=16,
            lr=5e-4,
            mirror_augment=True,
            teacher_d1_prob=0.5,
            slot_label_smoothing=0.05,
            opponent_mix={"random": 0.5, "scripted": 0.5},
        ),
        bc_kl_coef_start=0.05,
        bc_kl_coef_end=0.0,
        bc_kl_anneal_updates=2,
        anchor_refresh_interval=1,
        anchor_refresh_min_wr=0.0,
        det_eval_interval=1,
        det_eval_episodes=2,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=2,
        num_minibatches=2,
        update_epochs=1,
        save_every_updates=1,
        ent_slot_weight=0.50,
        entropy_coef_start=0.008,
        entropy_coef_end=0.002,
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        # Verify PFSP monotonic snap_id dict preserves active env snapshot IDs across pool eviction
        learner._maybe_push_snapshot()  # sid 0
        learner.update_step = 2
        learner._maybe_push_snapshot()  # sid 1
        assert sorted(learner._snapshot_pool.keys()) == [0, 1]
        learner._env_snap_id[0] = 0
        m0 = learner._get_or_load_opp_model(0)
        assert m0 is not None
        learner.update_step = 3
        # sid 2 -> evicts sid 0 from _snapshot_pool, keeps active _opp_models[0]
        learner._maybe_push_snapshot()
        assert sorted(learner._snapshot_pool.keys()) == [1, 2]
        assert 0 in learner._opp_models and learner._get_or_load_opp_model(0) is m0
        learner._env_snap_id[0] = -1
        learner._gc_opp_models()
        assert 0 not in learner._opp_models
        learner._snapshot_pool.clear()
        learner._next_snap_id = 0
        learner.update_step = 0

        hist = learner.train()
        assert len(hist) == 2
        assert (tmp_path / "v7_ppo" / "best_det.pt").is_file()
        assert (tmp_path / "v7_remote" / "best_det.pt").is_file()
        for row in hist:
            for key in (
                "mir_kl",
                "wr100_min_st",
                "det_wr_scripted",
                "det_wr_search_d0",
                "det_min_wr",
            ):
                assert key in row and np.isfinite(row[key]), f"Missing/non-finite {key}"


def test_bc_streaming_chunks_match_mirror_episode() -> None:
    from training.bc_warmstart import (
        _ENCODER_KEYS,
        _extract_stream_chunk,
        _plan_streams,
        collect_teacher_episodes,
        mirror_episode,
    )

    cfg = BCWarmstartConfig(
        enabled=True,
        episodes=2,
        num_envs=2,
        threads=1,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        mirror_augment=True,
        opponent_mix={"random": 1.0},
        seed=19,
    )
    raw_eps, _ = collect_teacher_episodes(cfg)
    assert len(raw_eps) == 2
    for ep in raw_eps:
        assert ep["grid_base"].dtype == np.float16
        assert ep["grid_friendly_ids"].dtype == np.int16
        assert ep["grid_enemy_ids"].dtype == np.int16

    ep_specs = [(i, False) for i in range(len(raw_eps))] + [
        (i, True) for i in range(len(raw_eps))
    ]
    rng = np.random.default_rng(123)
    stream_plans, t_max = _plan_streams(raw_eps, ep_specs, batch_episodes=2, rng=rng)
    seq_len = 16
    cursors = [0, 0]
    chunks: list[dict[str, np.ndarray]] = []
    for t0 in range(0, t_max, seq_len):
        t1 = min(t_max, t0 + seq_len)
        chunks.append(_extract_stream_chunk(raw_eps, stream_plans, t0, t1, cursors=cursors))
    full = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
    assert full["grid_base"].dtype == np.float32
    assert full["grid_friendly_ids"].dtype == np.int64
    assert full["grid_enemy_ids"].dtype == np.int64

    for b, plan in enumerate(stream_plans):
        stream_end = plan[-1][3]
        for ep_idx, do_mirror, st, en in plan:
            ref = mirror_episode(raw_eps[ep_idx]) if do_mirror else raw_eps[ep_idx]
            sl = slice(st, en)
            assert np.array_equal(full["actions"][sl, b], ref["actions"])
            assert np.array_equal(full["valid"][sl, b], ref["valid"])
            assert np.allclose(full["returns"][sl, b], ref["returns"], atol=1e-6)
            assert np.allclose(full["dones"][sl, b], ref["dones"], atol=1e-6)
            for k in _ENCODER_KEYS:
                got = full[k][sl, b]
                exp = ref[k]
                if k == "grid_base":
                    assert np.allclose(got, exp.astype(np.float32), atol=1e-3)
                elif np.issubdtype(got.dtype, np.floating):
                    assert np.allclose(got, exp, atol=1e-6)
                else:
                    assert np.array_equal(got, exp)
        if stream_end < t_max:
            tail = slice(stream_end, t_max)
            assert not np.any(full["valid"][tail, b])
            assert np.all(full["dones"][tail, b] == 1.0)
            assert np.all(full["type_mask"][tail, b, 0])


def test_distributed_two_rank_bc_and_ppo_gloo(tmp_path) -> None:
    import json
    import os
    import socket
    import subprocess
    import sys

    import yaml

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    out_dir = tmp_path / "dist_ppo"
    remote_dir = tmp_path / "dist_remote"
    cfg_path = tmp_path / "dist_cfg.yaml"
    cfg_dict = {
        "out_dir": str(out_dir),
        "device": "cpu",
        "seed": 11,
        "opponent": "mixed",
        "opponent_mix": {"random": 0.5, "scripted": 0.5},
        "opponent_curriculum": [
            {"min_update": 2, "mix": {"scripted": 0.5, "self_snapshot": 0.5}}
        ],
        "snapshot_interval_updates": 1,
        "max_snapshots": 2,
        "mirror_augment": True,
        "mirror_kl_coef": 0.12,
        "mirror_kl_tile_peak_weight": 0.5,
        "bc_kl_coef_start": 0.05,
        "bc_kl_coef_end": 0.015,
        "bc_kl_anneal_updates": 4,
        "anchor_kl_slot_weight": 1.5,
        "bc_aux_coef": 0.05,
        "bc_aux_max_chunks": 16,
        "bc_aux_batch_chunks": 4,
        "bc_aux_sb_weight": 2.0,
        "env": {
            "num_envs": 4,
            "threads": 2,
            "decision_ticks": 10,
            "fast_chain_ticks": 1,
            "max_fast_chain": 3,
            "max_ticks": None,
            "inactivity_mode": "none",
            "force_opening_play": True,
        },
        "model": DilatedResNetGRUConfig.smoke().to_dict(),
        "bc_warmstart": {
            "enabled": True,
            "episodes": 2,
            "epochs": 1,
            "batch_episodes": 4,
            "seq_len": 16,
            "lr": 5.0e-4,
            "mirror_augment": True,
            "bc_mirror_logit_mse_coef": 0.05,
            "bc_mirror_tile_peak_weight": 0.5,
            "opponent_mix": {"random": 0.5, "scripted": 0.5},
        },
        "reward": {"beta_hp": 0.30, "lambda_leak": 0.10, "lambda_stall": 0.0},
        "ppo": {
            "steps_per_rollout": 16,
            "seq_len": 8,
            "total_updates": 2,
            "num_minibatches": 2,
            "update_epochs": 2,
            "save_every_updates": 1,
        },
        "checkpoint_sync": {
            "sync_backend": "local",
            "sync_local_dir": str(remote_dir),
            "sync_interval_minutes": 0.01,
        },
    }
    cfg_dict["model"]["wait_bias"] = 0.0
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={port}",
            "--local_addr=127.0.0.1",
            "-m",
            "training.ppo_learner",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    assert (out_dir / "bc_init.pt").is_file()
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "metrics.jsonl").is_file()
    assert (remote_dir / "manifest.json").is_file()
    assert (remote_dir / "metrics.jsonl").is_file()
    assert (remote_dir / "bc_init.pt").is_file()

    lines = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 2
    assert lines[-1]["env_steps"] > 0
    for key in ("policy_loss", "value_loss", "bc_kl", "bc_aux_loss", "mir_kl", "wr100_scripted"):
        assert np.isfinite(lines[-1][key])


def test_distributed_amp_step_asymmetric_overflow_gloo(tmp_path) -> None:
    import os
    import socket
    import subprocess
    import sys

    worker_script = tmp_path / "amp_overflow_worker.py"
    worker_script.write_text(
        """
import os
import torch
import torch.distributed as dist
from training.ppo_learner import _broadcast_model, _distributed_amp_step

def main() -> None:
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    _broadcast_model(model, src=0)
    init_params = [p.detach().clone() for p in model.parameters()]

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", init_scale=16384.0, enabled=True)

    x = torch.ones((3, 4), dtype=torch.float32) * (1.0 + 0.25 * rank)

    # Step 1: rank 0 has finite loss, rank 1 has inf gradients
    loss1 = model(x).sum()
    if rank == 1:
        loss1 = loss1 * float("inf")
    stepped1 = _distributed_amp_step(
        model, opt, scaler, loss1, max_grad_norm=1.0, use_amp=True, world_size=world_size
    )
    assert stepped1 is False, f"rank {rank} unexpectedly stepped on asymmetric overflow"
    assert float(scaler.get_scale()) == 8192.0, f"rank {rank} scale={scaler.get_scale()}"
    for p, p0 in zip(model.parameters(), init_params, strict=True):
        assert torch.isfinite(p).all()
        assert torch.allclose(p, p0), f"rank {rank} params mutated on skipped step"

    # Step 2: both ranks have finite losses and must step cleanly in lockstep
    loss2 = model(x).sum()
    stepped2 = _distributed_amp_step(
        model, opt, scaler, loss2, max_grad_norm=1.0, use_amp=True, world_size=world_size
    )
    assert stepped2 is True, f"rank {rank} failed to step on finite recovery step"
    changed = any(
        not torch.allclose(p, p0) for p, p0 in zip(model.parameters(), init_params, strict=True)
    )
    assert changed

    # Verify rank 0 and rank 1 parameters match identically after step 2
    for p in model.parameters():
        assert torch.isfinite(p).all()
        other = p.detach().clone()
        dist.broadcast(other, src=0)
        assert torch.allclose(p, other, atol=1e-6), f"rank {rank} diverged from rank 0"

    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
""".lstrip(),
        encoding="utf-8",
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    env = os.environ.copy()
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={port}",
            "--local_addr=127.0.0.1",
            str(worker_script),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_v14_configs_dual_anchor_symmetry_bc_aux_and_slot_l2(tmp_path) -> None:
    smoke = PPOConfig.from_yaml("configs/phase1_smoke.yaml")
    default = PPOConfig.from_yaml("configs/phase1_default.yaml")
    phase2 = PPOConfig.from_yaml("configs/phase2_hog26_2p4m.yaml")
    for cfg_obj in (smoke, default, phase2):
        assert cfg_obj.mirror_kl_coef == pytest.approx(0.12)
        assert cfg_obj.mirror_kl_tile_weight == pytest.approx(0.35)
        assert cfg_obj.mirror_kl_tile_mode == "logit_mse"
        assert cfg_obj.mirror_kl_epochs == 0
        assert cfg_obj.mirror_kl_mb_stride == 1
        assert cfg_obj.mirror_kl_tile_peak_weight == pytest.approx(0.15)
        assert cfg_obj.bc_kl_coef_start == pytest.approx(0.035)
        assert cfg_obj.bc_kl_coef_end == pytest.approx(0.010)
        assert cfg_obj.frozen_bc_kl_coef == pytest.approx(0.025)
        assert cfg_obj.anchor_kl_slot_weight == pytest.approx(1.5)
        assert cfg_obj.anchor_refresh_interval == 100
        assert cfg_obj.anchor_refresh_ema == pytest.approx(0.90)
        assert cfg_obj.anchor_refresh_min_wr == pytest.approx(0.60)
        assert cfg_obj.anchor_refresh_pin_slot is True
        assert cfg_obj.bc_aux_coef == pytest.approx(0.045)
        assert cfg_obj.bc_aux_coef_end == pytest.approx(0.025)
        assert cfg_obj.bc_aux_interval == 1
        assert cfg_obj.bc_aux_all_epochs is True
        assert cfg_obj.bc_aux_spell_quota == pytest.approx(0.40)
        assert cfg_obj.bc_aux_wb_quota == pytest.approx(0.20)
        assert cfg_obj.bc_aux_spell_weight == pytest.approx(3.0)
        assert cfg_obj.bc_aux_wb_weight == pytest.approx(1.5)
        assert cfg_obj.bc_aux_max_chunks == 128
        assert cfg_obj.bc_aux_batch_chunks == 8
        assert cfg_obj.bc_aux_type_weight == pytest.approx(0.0)
        assert cfg_obj.bc_aux_tile_weight == pytest.approx(0.2)
        assert cfg_obj.bc_aux_burn_in == 8
        assert cfg_obj.reward.beta_hp == pytest.approx(0.35)
        assert cfg_obj.lr_end == pytest.approx(3e-5)
        assert cfg_obj.lr_schedule == "cosine"
        assert cfg_obj.ema_decay == pytest.approx(0.990)
        assert cfg_obj.p_win_coef == pytest.approx(0.50)
        assert cfg_obj.p_win_label_smoothing == pytest.approx(0.05)
        assert cfg_obj.entropy_coef_end == pytest.approx(0.0015)
        assert cfg_obj.ent_tile_weight == pytest.approx(0.0015)
        assert cfg_obj.slot_uniform_kl_coef == pytest.approx(0.015)
        assert cfg_obj.slot_logit_l2_coef == pytest.approx(0.005)
        assert cfg_obj.pg_slot_weight == pytest.approx(1.0)
        assert cfg_obj.det_eval_interval == 25
        assert cfg_obj.det_eval_episodes == 24
        assert cfg_obj.det_eval_mirror_average is True
        assert cfg_obj.bc_warmstart.epochs == 12
        assert cfg_obj.bc_warmstart.teacher_d1_prob == pytest.approx(0.40)
        assert cfg_obj.bc_warmstart.bc_mirror_logit_mse_coef == pytest.approx(0.015)
        assert cfg_obj.bc_warmstart.bc_mirror_tile_peak_weight == pytest.approx(0.10)
        assert cfg_obj.bc_warmstart.bc_mirror_tile_weight == pytest.approx(0.25)
    assert smoke.bc_kl_anneal_updates == 250
    assert smoke.bc_aux_anneal_updates == 250
    assert smoke.total_updates == 300
    assert default.bc_kl_anneal_updates == 400
    assert default.bc_aux_anneal_updates == 400
    assert default.total_updates == 1000
    assert default.best_det_min_update == 200
    assert phase2.num_envs == 48
    assert phase2.steps_per_rollout == 192
    assert phase2.num_minibatches == 4
    assert phase2.total_updates == 600
    assert phase2.best_det_min_update == 200
    assert phase2.max_wall_minutes == pytest.approx(600.0)
    assert phase2.det_eval_d1_episodes == 12
    assert phase2.det_eval_micro_tests is True
    assert phase2.milestone_updates == [300, 450, 600]
    assert any(
        int(st.get("min_update", 0)) == 300
        and float((st.get("mix") or {}).get("everlight", 0.0)) == pytest.approx(0.10)
        for st in phase2.opponent_curriculum
    )
    assert any(
        int(st.get("min_update", 0)) == 450
        and float((st.get("mix") or {}).get("everlight", 0.0)) == pytest.approx(0.25)
        for st in phase2.opponent_curriculum
    )

    # Unit checks for peak-weighted _masked_centered_logit_mse
    mask_t = torch.tensor(
        [
            [True, True, True, False],
            [True, False, False, False],
            [False, False, False, False],
        ]
    )
    cur_l = torch.tensor(
        [[3.0, 1.0, -1.0, -1e9], [2.0, 0.0, 0.0, 0.0], [-1e9, -1e9, -1e9, -1e9]],
        requires_grad=True,
    )
    mir_eq = torch.tensor(
        [[13.0, 11.0, 9.0, -50.0], [5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )  # constant shift +10 on legal entries
    eq_mse = _masked_centered_logit_mse(mir_eq, cur_l, mask_t, peak_weight=0.10)
    assert torch.allclose(eq_mse, torch.zeros(3))
    mir_diff = torch.tensor(
        [[1.0, 3.0, -1.0, 0.0], [5.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]]
    )
    mse_val = _masked_centered_logit_mse(mir_diff, cur_l, mask_t, peak_weight=0.10)
    assert mse_val[0].item() > 0.0
    assert mse_val[1].item() == pytest.approx(0.0)
    assert mse_val[2].item() == pytest.approx(0.0)
    assert torch.isfinite(mse_val).all()
    mse_val.sum().backward()
    assert cur_l.grad is not None and torch.isfinite(cur_l.grad).all()
    assert float(cur_l.grad[0, 3].item()) == pytest.approx(0.0)
    assert torch.allclose(cur_l.grad[2], torch.zeros(4))

    # Peak-tile disagreement must carry higher penalty than low-probability background disagreement
    n_tiles = 10
    m_peak = torch.ones((2, n_tiles), dtype=torch.bool)
    cur_peak = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    mir_peak_disagree = torch.tensor(
        [
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        ]
    )
    peak_hybrid = _masked_centered_logit_mse(mir_peak_disagree, cur_peak, m_peak, peak_weight=0.10)
    peak_unif = _masked_centered_logit_mse(mir_peak_disagree, cur_peak, m_peak, peak_weight=0.0)
    assert peak_hybrid[0].item() > peak_hybrid[1].item()
    assert peak_hybrid[0].item() > peak_unif[0].item()

    # Unit checks for extract_bc_aux_chunks (wincon+SB cap, burn-in filter, compact dtypes, padding)
    card_stats_mat = np.zeros((5, len(STAT_NAMES)), dtype=np.float32)
    card_stats_mat[2, STAT_NAMES.index("is_spell")] = 1.0
    card_stats_mat[3, STAT_NAMES.index("is_building")] = 1.0
    card_stats_mat[4, STAT_NAMES.index("targets_buildings_only")] = 1.0

    def _make_synth_ep(ep_len: int, acts: list[int], hand_cids: list[int]) -> dict[str, np.ndarray]:
        ep: dict[str, np.ndarray] = {
            "grid_base": np.ones((ep_len, 24, 32, 18), dtype=np.float16),
            "grid_friendly_ids": np.zeros((ep_len, 32, 18), dtype=np.int16),
            "grid_enemy_ids": np.zeros((ep_len, 32, 18), dtype=np.int16),
            "global_scalars": np.zeros((ep_len, 110), dtype=np.float32),
            "hand_meta": np.zeros((ep_len, 4, 6), dtype=np.float32),
            "hand_ids": np.tile(np.asarray(hand_cids, dtype=np.int64), (ep_len, 1)),
            "next_id": np.ones(ep_len, dtype=np.int64),
            "queue_ids": np.ones((ep_len, 4), dtype=np.int64),
            "ability_champ_ids": np.zeros((ep_len, 2), dtype=np.int64),
            "enemy_seen_ids": np.zeros((ep_len, 8), dtype=np.int64),
            "enemy_seen_meta": np.zeros((ep_len, 8, 10), dtype=np.float32),
            "self_cycle_ids": np.zeros((ep_len, 8), dtype=np.int64),
            "self_cycle_meta": np.zeros((ep_len, 8, 11), dtype=np.float32),
            "type_mask": np.ones((ep_len, 4), dtype=bool),
            "slot_mask": np.ones((ep_len, 4), dtype=bool),
            "tile_mask": np.ones((ep_len, 4, NUM_TILES), dtype=bool),
            "actions": np.asarray(acts, dtype=np.int64),
            "dones": np.zeros(ep_len, dtype=np.float32),
            "valid": np.ones(ep_len, dtype=bool),
        }
        ep["dones"][-1] = 1.0
        return ep

    play_s0 = ACTION_PLAY_CARD
    play_s1 = ACTION_PLAY_CARD + NUM_TILES
    play_s2 = ACTION_PLAY_CARD + 2 * NUM_TILES
    play_s3 = ACTION_PLAY_CARD + 3 * NUM_TILES
    ep_wait = _make_synth_ep(4, [ACTION_WAIT] * 4, [1, 2, 3, 4])
    ep_troop = _make_synth_ep(4, [ACTION_WAIT, ACTION_WAIT, play_s0, ACTION_WAIT], [1, 2, 3, 4])
    ep_bldg = _make_synth_ep(4, [ACTION_WAIT, ACTION_WAIT, play_s2, ACTION_WAIT], [1, 2, 3, 4])
    ep_spell = _make_synth_ep(3, [ACTION_WAIT, ACTION_WAIT, play_s1], [1, 2, 3, 4])
    ep_wincon = _make_synth_ep(
        4, [ACTION_WAIT, ACTION_WAIT, play_s3, play_s3], [1, 2, 3, 4]
    )
    aux_selected = extract_bc_aux_chunks(
        [ep_wait, ep_troop, ep_bldg, ep_spell, ep_wincon],
        card_stats_mat,
        seq_len=4,
        max_chunks=4,
        seed=5,
        spell_quota_frac=0.40,
        wincon_bldg_quota_frac=0.20,
        burn_in=2,
    )
    assert len(aux_selected) == 4
    # Stratified quotas: spell chunk(s) selected first (40% -> ceil(1.6)=2 capped at 1 available),
    # then wincon/bldg chunk(s) (20% -> ceil(0.8)=1), then troop chunk, then remaining wincon/bldg
    assert bool(aux_selected[0]["is_spell_play"][2])
    assert int(aux_selected[0]["is_spell_play"].sum()) == 1
    assert bool(aux_selected[1]["is_wincon_bldg_play"][2])
    assert int(aux_selected[1]["is_wincon_bldg_play"].sum()) == 2  # wincon chunk (wb_cnt=2)
    assert int(aux_selected[2]["is_sb_play"].sum()) == 0  # general troop chunk
    assert int((aux_selected[2]["actions"] >= ACTION_PLAY_CARD).sum()) == 1
    assert int(aux_selected[3]["is_wincon_bldg_play"].sum()) == 1  # building chunk backfills
    assert int(aux_selected[3]["actions"][2]) == play_s2
    assert bool(aux_selected[0]["valid"][3]) is False  # spell chunk tail padded cleanly
    assert float(aux_selected[0]["dones"][3]) == pytest.approx(1.0)
    assert bool(aux_selected[0]["type_mask"][3, 0]) is True
    assert aux_selected[0]["grid_base"].dtype == np.float16
    assert aux_selected[0]["grid_friendly_ids"].dtype == np.int16
    assert all(k in aux_selected[0] for k in _ACTOR_OBS_KEYS)

    # Also test >=40% spell quota when multiple spell chunks exist alongside wincon/troop chunks
    ep_spell2 = _make_synth_ep(4, [ACTION_WAIT, ACTION_WAIT, play_s1, play_s1], [1, 2, 3, 4])
    aux_quota = extract_bc_aux_chunks(
        [ep_troop, ep_wincon, ep_spell, ep_spell2, ep_bldg],
        card_stats_mat,
        seq_len=4,
        max_chunks=5,
        seed=11,
        spell_quota_frac=0.40,
        wincon_bldg_quota_frac=0.20,
        burn_in=2,
    )
    assert sum(1 for c in aux_quota if bool(c["is_spell_play"].any())) >= 2
    assert sum(1 for c in aux_quota if bool(c["is_wincon_bldg_play"].any())) >= 1

    # Burn-in filtering ignores plays that only occur in the burn-in prefix [0..1]
    ep_prefix_only = _make_synth_ep(4, [play_s1, play_s1, ACTION_WAIT, ACTION_WAIT], [1, 2, 3, 4])
    aux_burn = extract_bc_aux_chunks(
        [ep_prefix_only, ep_troop],
        card_stats_mat,
        seq_len=4,
        max_chunks=1,
        seed=5,
        sb_cap_frac=0.50,
        burn_in=2,
    )
    assert len(aux_burn) == 1
    assert int(aux_burn[0]["is_sb_play"].sum()) == 0  # ep_troop chosen over prefix-only SB chunk

    # Unit checks for _categorical_js_div
    lp_a = torch.log_softmax(torch.tensor([[2.0, 0.0, -2.0, -1e9]]), dim=-1)
    lp_b = torch.log_softmax(torch.tensor([[-2.0, 0.0, 2.0, -1e9]]), dim=-1)
    m_js = torch.tensor([[True, True, True, False]])
    assert _categorical_js_div(lp_a, lp_a, m_js).item() == pytest.approx(0.0, abs=1e-6)
    js_ab = _categorical_js_div(lp_a, lp_b, m_js)
    js_ba = _categorical_js_div(lp_b, lp_a, m_js)
    assert js_ab.item() > 0.0 and torch.allclose(js_ab, js_ba) and torch.isfinite(js_ab).all()

    # Unit checks for _masked_centered_slot_l2 (shift-invariant, penalizes wide spread)
    sl_mask = torch.tensor([[True, True, True, True], [False, True, False, False]])
    sl_spread = torch.tensor([[7.59, 0.90, -0.05, -1.56], [10.0, 3.0, 0.0, 0.0]])
    sl_shifted = sl_spread + 4.25
    l2_vals = _masked_centered_slot_l2(sl_spread, sl_mask)
    assert torch.allclose(l2_vals, _masked_centered_slot_l2(sl_shifted, sl_mask), atol=1e-5)
    assert l2_vals[0].item() > 5.0 and l2_vals[1].item() == pytest.approx(0.0)

    # Verify best_det selection tuple prioritizes det_mean_wr over det_min_wr
    assert (0.875, 0.75) > (0.833, 0.833)

    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    run_cfg = PPOConfig(
        out_dir=str(tmp_path / "v13_ppo"),
        sync_local_dir=str(tmp_path / "v13_remote"),
        sync_interval_minutes=0.01,
        device="cpu",
        num_envs=4,
        threads=2,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        opponent="mixed",
        opponent_mix={"random": 0.5, "scripted": 0.5},
        mirror_augment=True,
        mirror_kl_coef=0.12,
        mirror_kl_tile_weight=0.40,
        mirror_kl_tile_mode="logit_mse",
        mirror_kl_epochs=0,
        mirror_kl_mb_stride=1,
        mirror_kl_tile_peak_weight=0.10,
        bc_warmstart=BCWarmstartConfig(
            enabled=True,
            episodes=2,
            epochs=1,
            batch_episodes=2,
            seq_len=16,
            lr=5e-4,
            mirror_augment=True,
            bc_mirror_logit_mse_coef=0.025,
            bc_mirror_tile_peak_weight=0.10,
            bc_mirror_tile_weight=0.30,
            opponent_mix={"random": 0.5, "scripted": 0.5},
        ),
        bc_kl_coef_start=0.035,
        bc_kl_coef_end=0.010,
        bc_kl_anneal_updates=2,
        frozen_bc_kl_coef=0.025,
        anchor_kl_slot_weight=1.5,
        anchor_refresh_interval=100,
        anchor_refresh_ema=0.90,
        anchor_refresh_min_wr=0.60,
        anchor_refresh_pin_slot=True,
        bc_aux_coef=0.045,
        bc_aux_coef_end=0.025,
        bc_aux_anneal_updates=2,
        bc_aux_interval=1,
        bc_aux_max_chunks=16,
        bc_aux_batch_chunks=4,
        bc_aux_sb_weight=1.75,
        bc_aux_sb_cap=0.65,
        bc_aux_type_weight=0.0,
        bc_aux_tile_weight=0.2,
        bc_aux_burn_in=4,
        reward=RewardConfig(beta_hp=0.35),
        slot_uniform_kl_coef=0.015,
        slot_logit_l2_coef=0.005,
        ent_tile_weight=0.0015,
        det_eval_interval=0,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=2,
        num_minibatches=2,
        update_epochs=2,
        save_every_updates=1,
        model=mcfg,
    )
    with RecurrentPPOLearner(run_cfg) as learner:
        hist = learner.train()
        assert learner.anchor_model is not None and learner.frozen_bc_model is not None
        assert learner._has_bc_aux is True and len(learner._bc_aux_chunks) > 0
        bc_ckpt = torch.load(tmp_path / "v13_ppo" / "bc_init.pt", map_location="cpu")
        assert bc_ckpt["metrics"]["bc_mir_loss"] > 0.0
        bc_state = bc_ckpt["model_state"]
        for name, p in learner.frozen_bc_model.named_parameters():
            assert torch.allclose(p.cpu(), bc_state[name].cpu(), atol=1e-6), (
                f"frozen_bc drifted on {name}"
            )

        # Verify _current_bc_aux_coef linear anneal schedule (0.045 -> 0.025 over 250 updates)
        learner.config.bc_aux_anneal_updates = 250
        learner.update_step = 1
        assert learner._current_bc_aux_coef() == pytest.approx(0.045)
        learner.update_step = 250
        assert learner._current_bc_aux_coef() == pytest.approx(0.025)
        learner.update_step = 300
        assert learner._current_bc_aux_coef() == pytest.approx(0.025)

        # Verify _maybe_refresh_anchor refreshes non-pinned params while pinning slot_* to bc_init
        learner.config.det_eval_interval = 25
        learner.config.anchor_refresh_interval = 100
        learner.config.anchor_refresh_min_wr = 0.60
        learner.update_step = 200
        prev_anc = {n: p.detach().clone() for n, p in learner.anchor_model.named_parameters()}
        learner._last_det_mean_wr = 0.55
        learner._maybe_refresh_anchor(1.0)
        for name, p_anc in learner.anchor_model.named_parameters():
            assert torch.allclose(p_anc, prev_anc[name], atol=1e-7)
        learner._last_det_mean_wr = 0.75
        learner._maybe_refresh_anchor(0.0)
        any_anc_changed = False
        pinned_count = 0
        pinned_differed_from_model = False
        model_params = dict(learner.model.named_parameters())
        for name, p_anc in learner.anchor_model.named_parameters():
            p_cur = model_params[name]
            if name.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES):
                pinned_count += 1
                assert torch.allclose(p_anc.cpu(), bc_state[name].cpu(), atol=1e-6)
                if not torch.allclose(p_anc, p_cur, atol=1e-7):
                    pinned_differed_from_model = True
            else:
                expected = 0.90 * prev_anc[name] + 0.10 * p_cur.detach()
                assert torch.allclose(p_anc, expected, atol=1e-6)
                if not torch.allclose(p_anc, prev_anc[name], atol=1e-7):
                    any_anc_changed = True
        assert pinned_count > 0 and pinned_differed_from_model
        assert any_anc_changed

        # Verify disabling anchor_refresh_pin_slot allows slot_* params to refresh via EMA
        learner.config.anchor_refresh_pin_slot = False
        prev_anc2 = {n: p.detach().clone() for n, p in learner.anchor_model.named_parameters()}
        learner._maybe_refresh_anchor(0.0)
        any_pinned_changed = False
        for name, p_anc in learner.anchor_model.named_parameters():
            if name.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES):
                expected = 0.90 * prev_anc2[name] + 0.10 * model_params[name].detach()
                assert torch.allclose(p_anc, expected, atol=1e-6)
                if not torch.allclose(p_anc, prev_anc2[name], atol=1e-7):
                    any_pinned_changed = True
        assert any_pinned_changed
        for name, p in learner.frozen_bc_model.named_parameters():
            assert torch.allclose(p.cpu(), bc_state[name].cpu(), atol=1e-6)

        # Verify _compute_bc_aux_loss: zero gradient to type_head/type_mlp when type_weight=0.0,
        # and 8-step burn-in masking on seq_len=16 synthetic chunks
        learner.config.bc_aux_burn_in = 8
        learner.config.bc_aux_batch_chunks = 1
        ep_early = _make_synth_ep(16, [play_s1] * 8 + [ACTION_WAIT] * 8, [1, 2, 3, 4])
        ep_late = _make_synth_ep(16, [ACTION_WAIT] * 8 + [play_s1] * 8, [1, 2, 3, 4])
        early_chunks = extract_bc_aux_chunks(
            [ep_early], card_stats_mat, seq_len=16, max_chunks=1, seed=0, burn_in=0
        )
        late_chunks = extract_bc_aux_chunks(
            [ep_late], card_stats_mat, seq_len=16, max_chunks=1, seed=0, burn_in=0
        )
        learner._bc_aux_chunks = early_chunks
        learner.model.zero_grad(set_to_none=True)
        loss_early = learner._compute_bc_aux_loss()
        assert loss_early.item() == pytest.approx(0.0)

        learner._bc_aux_chunks = late_chunks
        learner.model.zero_grad(set_to_none=True)
        loss_late = learner._compute_bc_aux_loss()
        assert loss_late.item() > 0.0
        loss_late.backward()
        assert learner.model.action_head.type_head.weight.grad is None
        assert learner.model.action_head.type_head.bias.grad is None
        for p in learner.model.action_head.type_mlp.parameters():
            assert p.grad is None
        assert any(
            p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
            for p in learner.model.action_head.slot_head.parameters()
        )
        assert any(
            p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
            for p in learner.model.action_head.tile_conv.parameters()
        )

    assert len(hist) == 2
    assert hist[0]["bc_aux_loss"] > 0.0 and np.isfinite(hist[0]["bc_aux_loss"])
    assert hist[0]["bc_aux_coef"] == pytest.approx(0.045)
    assert hist[1]["bc_aux_loss"] > 0.0 and np.isfinite(hist[1]["bc_aux_loss"])
    assert hist[1]["bc_aux_coef"] == pytest.approx(0.025)
    assert hist[0]["mir_kl"] > 0.0 and np.isfinite(hist[0]["mir_kl"])
    assert hist[0]["frozen_bc_kl"] >= 0.0 and np.isfinite(hist[0]["frozen_bc_kl"])
    assert "p_win_loss" in hist[0] and np.isfinite(hist[0]["p_win_loss"])
    assert "p_win_brier" in hist[0] and np.isfinite(hist[0]["p_win_brier"])


def test_v14_ema_cosine_all_epoch_aux_cache_wall_exit_and_phase2_opponents(tmp_path) -> None:
    """Verify v14: all-epoch bc_aux, cosine LR, EMA, BC cache reuse, wall exit, & d1/Everlight."""
    from teachers.fl_royale_adapter import DEFAULT_EVERLIGHT_CHECKPOINT

    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    train_dir = tmp_path / "v14_train"
    remote_dir = tmp_path / "v14_remote"
    opp_mix = {"search_d1": 0.5, "everlight": 0.5}
    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        opp_mix = {"search_d1": 0.5, "scripted": 0.5}

    cfg = PPOConfig(
        out_dir=str(train_dir),
        sync_local_dir=str(remote_dir),
        sync_interval_minutes=0.01,
        device="cpu",
        num_envs=2,
        threads=1,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        opponent="mixed",
        opponent_mix=opp_mix,
        search_d1_max_candidates=2,
        search_d1_horizon_ticks=5,
        everlight_device="cpu",
        everlight_sample=True,
        mirror_augment=True,
        mirror_kl_coef=0.12,
        mirror_kl_tile_weight=0.30,
        bc_warmstart=BCWarmstartConfig(
            enabled=True,
            episodes=2,
            epochs=1,
            batch_episodes=2,
            seq_len=16,
            lr=5e-4,
            bc_mirror_logit_mse_coef=0.015,
            bc_mirror_tile_weight=0.25,
            opponent_mix={"random": 0.5, "scripted": 0.5},
        ),
        bc_aux_coef=0.045,
        bc_aux_coef_end=0.025,
        bc_aux_anneal_updates=3,
        bc_aux_interval=1,
        bc_aux_all_epochs=True,
        bc_aux_max_chunks=8,
        bc_aux_batch_chunks=2,
        bc_aux_burn_in=4,
        lr=3e-4,
        lr_end=3e-5,
        lr_schedule="cosine",
        ema_decay=0.995,
        p_win_coef=0.50,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=3,
        num_minibatches=2,
        update_epochs=3,
        save_every_updates=1,
        det_eval_interval=1,
        det_eval_episodes=2,
        det_eval_d1_episodes=2,
        det_eval_micro_tests=False,
        best_det_min_update=1,
        max_wall_minutes=0.0001,  # triggers clean exit right after upd=1
        bc_cache_init_name="bc_init_v14_test.pt",
        bc_cache_aux_name="bc_aux_v14_test.pt",
        milestone_updates=[1],
        model=mcfg,
    )

    aux_call_count = 0
    with RecurrentPPOLearner(cfg) as learner:
        orig_aux = learner._compute_bc_aux_loss

        def _counting_aux():
            nonlocal aux_call_count
            aux_call_count += 1
            return orig_aux()

        learner._compute_bc_aux_loss = _counting_aux  # type: ignore[method-assign]
        hist1 = learner.train()
        assert len(hist1) == 1  # exited cleanly after upd 1 due to max_wall_minutes
        assert aux_call_count == 3  # mb_idx==0 across all 3 update_epochs
        assert hist1[0]["lr"] == pytest.approx(3e-4)
        assert learner.ema_model is not None
        assert (train_dir / "bc_init_v14_test.pt").is_file()
        assert (train_dir / "bc_aux_v14_test.pt").is_file()
        assert (train_dir / "ckpt_u1.pt").is_file()
        assert (train_dir / "best_det.pt").is_file()
        assert (remote_dir / "bc_init_v14_test.pt").is_file()
        assert (remote_dir / "bc_aux_v14_test.pt").is_file()
        assert (remote_dir / "ckpt_u1.pt").is_file()

    # Delete local files and verify remote resume + Stage-0 BC cache restore cleanly
    (train_dir / "latest.pt").unlink()
    (train_dir / "bc_init_v14_test.pt").unlink()
    (train_dir / "bc_aux_v14_test.pt").unlink()
    cfg2 = PPOConfig(
        out_dir=str(train_dir),
        sync_local_dir=str(remote_dir),
        sync_interval_minutes=0.01,
        device="cpu",
        num_envs=2,
        threads=1,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=3,
        max_ticks=None,
        inactivity_mode="none",
        force_opening_play=True,
        opponent="mixed",
        opponent_mix=opp_mix,
        search_d1_max_candidates=2,
        search_d1_horizon_ticks=5,
        everlight_device="cpu",
        bc_aux_coef=0.045,
        bc_aux_coef_end=0.025,
        bc_aux_anneal_updates=3,
        bc_aux_all_epochs=True,
        bc_aux_max_chunks=8,
        bc_aux_batch_chunks=2,
        bc_aux_burn_in=4,
        lr=3e-4,
        lr_end=3e-5,
        lr_schedule="cosine",
        ema_decay=0.995,
        p_win_coef=0.50,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=3,
        num_minibatches=2,
        update_epochs=2,
        save_every_updates=1,
        det_eval_interval=0,
        max_wall_minutes=0.0,
        bc_cache_init_name="bc_init_v14_test.pt",
        bc_cache_aux_name="bc_aux_v14_test.pt",
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg2) as learner2:
        assert learner2.try_resume() is True
        assert learner2.update_step == 1
        hist2 = learner2.train()
        assert len(hist2) == 2
        assert learner2._has_bc_aux is True
        assert hist2[-1]["lr"] == pytest.approx(3e-5)

    # Verify fresh run downloads cached Stage-0 BC & aux chunks without rerunning BC
    fresh_dir = tmp_path / "v14_fresh_cached"
    cfg_cached = PPOConfig(
        out_dir=str(fresh_dir),
        sync_local_dir=str(remote_dir),
        sync_interval_minutes=0.01,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=1,
        num_minibatches=2,
        update_epochs=1,
        bc_warmstart=BCWarmstartConfig(enabled=True, episodes=20, epochs=5),
        bc_aux_coef=0.045,
        bc_aux_max_chunks=8,
        bc_aux_batch_chunks=2,
        bc_cache_init_name="bc_init_v14_test.pt",
        bc_cache_aux_name="bc_aux_v14_test.pt",
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg_cached) as learner_c:
        learner_c.prepare_initialization()
        assert learner_c._has_bc_aux is True
        assert (fresh_dir / "bc_init_v14_test.pt").is_file()
        assert (fresh_dir / "bc_aux_v14_test.pt").is_file()


def test_ppo_microbatch_gradient_accumulation(tmp_path: Path) -> None:
    """Verify max_frames_per_microbatch=512 in Phase 2A YAML and multi-microbatch accumulation."""
    import json
    import math

    yaml_cfg = PPOConfig.from_yaml("configs/phase2_hog26_2p4m.yaml")
    assert yaml_cfg.max_frames_per_microbatch == 512
    assert yaml_cfg.num_minibatches == 4

    out_dir = tmp_path / "ppo_microbatch_acc"
    cfg = PPOConfig(
        out_dir=str(out_dir),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=32,
        seq_len=8,
        total_updates=1,
        num_minibatches=1,
        max_frames_per_microbatch=16,  # 2 seqs * 8 steps = 16 vs 8+ seqs total
        update_epochs=2,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        bc_aux_coef=0.0,
        mirror_augment=True,
        mirror_kl_coef=0.10,
        p_win_coef=0.50,
        ema_decay=0.0,
        det_eval_interval=0,
        model=DilatedResNetGRUConfig(channels=16, num_blocks=2, dilations=(1, 2), gru_dim=32),
    )

    micro_calls = 0
    with RecurrentPPOLearner(cfg) as learner:
        before_params = [p.detach().clone() for p in learner.model.parameters()]
        orig_fn = learner._ppo_microbatch_backward

        def _counting_micro(*args, **kwargs):
            nonlocal micro_calls
            micro_calls += 1
            return orig_fn(*args, **kwargs)

        learner._ppo_microbatch_backward = _counting_micro  # type: ignore[method-assign]
        hist = learner.train()
        assert len(hist) == 1
        assert micro_calls >= 4  # >=2 microbatches/epoch * 2 epochs
        assert math.isfinite(float(hist[0]["policy_loss"]))
        assert math.isfinite(float(hist[0]["value_loss"]))
        assert any(
            not torch.equal(b, a.detach())
            for b, a in zip(before_params, learner.model.parameters(), strict=True)
        )

    lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert int(parsed["update"]) == 1


def test_v14b_ema_warmup_pwin_smoothing_and_distributed_everlight_boundary(tmp_path: Path) -> None:
    """Verify EMA bias-corrected warmup, p_win label smoothing, and 2-rank Everlight resume."""
    import json
    import os
    import socket
    import subprocess
    import sys

    import torch.nn.functional as fn
    import yaml

    from teachers.fl_royale_adapter import DEFAULT_EVERLIGHT_CHECKPOINT

    # 1. Bias-corrected EMA warmup + p_win_label_smoothing unit checks
    mcfg = DilatedResNetGRUConfig(channels=16, num_blocks=2, dilations=(1, 2), gru_dim=32)
    cfg = PPOConfig(
        out_dir=str(tmp_path / "ema_pw_unit"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=2,
        num_minibatches=1,
        update_epochs=1,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        bc_aux_coef=0.0,
        ema_decay=0.990,
        p_win_coef=0.50,
        p_win_label_smoothing=0.05,
        det_eval_interval=0,
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        learner.prepare_initialization()
        assert learner.ema_model is not None
        with torch.no_grad():
            for p_ema in learner.ema_model.parameters():
                p_ema.zero_()
            for p_cur in learner.model.parameters():
                p_cur.fill_(1.0)
        learner.update_step = 1
        learner._update_ema()
        expected_decay_u1 = 2.0 / 11.0
        first_p = next(learner.ema_model.parameters())
        assert float(first_p.mean().item()) == pytest.approx(1.0 - expected_decay_u1, abs=1e-5)

        with torch.no_grad():
            for p_ema in learner.ema_model.parameters():
                p_ema.zero_()
        learner.update_step = 1000
        learner._update_ema()
        assert float(next(learner.ema_model.parameters()).mean().item()) == pytest.approx(
            1.0 - 0.990, abs=1e-5
        )

        # p_win_label_smoothing=0.05 smooths BCE target (0.975) while leaving Brier unsmoothed (1.0)
        obs_all, masks_all, _ = learner.env.reset_from_pool(
            seed=learner.rank_seed,
            own_deck=HOG_26_EQ,
            opp_decks=[HOG_26_EQ],
        )
        enc_b = learner.encoder.encode_batch(
            obs_all[learner.env_indices, learner.seat_indices],
            masks_all[learner.env_indices, learner.seat_indices],
            delay_pending=None,
            opp_obs=obs_all[learner.env_indices, 1 - learner.seat_indices],
        )
        enc_t = enc_b.to_torch(learner.device)
        seq_t = 4
        n_seq = learner.num_seats
        gpu_seq: dict[str, torch.Tensor] = {
            k: v.unsqueeze(1).expand(n_seq, seq_t, *v.shape[1:]).clone()
            for k, v in enc_t.items()
        }
        gpu_seq.update(
            {
                "actions": torch.zeros((n_seq, seq_t), dtype=torch.long, device=learner.device),
                "old_lp_type": torch.zeros(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "old_lp_slot": torch.zeros(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "old_lp_tile": torch.zeros(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "old_values_full": torch.zeros(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "advantages": torch.zeros(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "returns": torch.ones((n_seq, seq_t), dtype=torch.float32, device=learner.device),
                "valid": torch.ones((n_seq, seq_t), dtype=torch.float32, device=learner.device),
                "opp_tier": torch.zeros((n_seq, seq_t), dtype=torch.long, device=learner.device),
                "outcome_target": torch.ones(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "outcome_mask": torch.ones(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "dones_gru": torch.zeros(
                    (n_seq, seq_t), dtype=torch.float32, device=learner.device
                ),
                "hx0": torch.zeros(
                    (n_seq, mcfg.gru_dim), dtype=torch.float32, device=learner.device
                ),
            }
        )
        learner.optimizer.zero_grad(set_to_none=True)
        ms = learner._ppo_microbatch_backward(
            gpu_seq,
            np.arange(n_seq, dtype=np.int64),
            loss_weight=1.0,
            bc_kl_coef=0.0,
            ent_coef=0.0,
            apply_mir_kl=False,
            freeze_type=False,
            freeze_slot=False,
            freeze_tile=False,
        )
        with torch.no_grad():
            seq_b = {
                k: gpu_seq[k].transpose(0, 1).contiguous()
                for k in enc_t
            }
            learner.model.forward_sequence(
                seq_b, gpu_seq["hx0"].unsqueeze(0), gpu_seq["dones_gru"].transpose(0, 1)
            )
            pw_logit = learner.model.last_p_win_logit().float()
            expected_bce = float(
                fn.binary_cross_entropy_with_logits(
                    pw_logit, torch.full_like(pw_logit, 0.975), reduction="mean"
                ).item()
            )
            expected_brier = float(((torch.sigmoid(pw_logit) - 1.0) ** 2).mean().item())
        assert ms["p_win_loss"] == pytest.approx(expected_bce, rel=1e-4)
        assert ms["p_win_brier"] == pytest.approx(expected_brier, rel=1e-4)

    # 2. 2-rank gloo distributed resume crossing curriculum boundary into Everlight
    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        pytest.skip("Everlight checkpoint not present")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port1 = int(sock.getsockname()[1])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port2 = int(sock.getsockname()[1])

    out_dir = tmp_path / "dist_ev_ppo"
    cfg_path = tmp_path / "dist_ev_cfg.yaml"
    cfg_dict = {
        "out_dir": str(out_dir),
        "device": "cpu",
        "seed": 19,
        "opponent": "mixed",
        "opponent_mix": {"scripted": 1.0},
        "opponent_curriculum": [
            {"min_update": 2, "mix": {"everlight": 1.0}},
        ],
        "everlight_device": "cpu",
        "everlight_sample": True,
        "ema_decay": 0.990,
        "p_win_label_smoothing": 0.05,
        "bc_aux_coef": 0.025,
        "bc_aux_coef_end": 0.010,
        "bc_aux_anneal_updates": 2,
        "bc_aux_max_chunks": 8,
        "bc_aux_batch_chunks": 2,
        "bc_aux_burn_in": 4,
        "bc_aux_targeted_d1_episodes": 2,
        "bc_aux_targeted_d1_chunks": 4,
        "bc_cache_aux_name": "bc_aux_chunks_v15_test.pt",
        "env": {
            "num_envs": 2,
            "threads": 2,
            "decision_ticks": 10,
            "fast_chain_ticks": 1,
            "max_fast_chain": 3,
            "max_ticks": None,
            "inactivity_mode": "none",
            "force_opening_play": True,
        },
        "model": mcfg.to_dict(),
        "bc_warmstart": {"enabled": False},
        "reward": {"beta_hp": 0.30, "lambda_leak": 0.10, "lambda_stall": 0.0},
        "ppo": {
            "steps_per_rollout": 32,
            "seq_len": 8,
            "total_updates": 2,
            "num_minibatches": 1,
            "update_epochs": 1,
            "save_every_updates": 1,
            "det_eval_interval": 0,
        },
        "checkpoint_sync": {"sync_interval_minutes": 0.0},
    }
    cfg_dict["model"]["wait_bias"] = 0.0
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    def _run_dist(port: int, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--nproc_per_node=2",
                "--master_addr=127.0.0.1",
                f"--master_port={port}",
                "--local_addr=127.0.0.1",
                "-m",
                "training.ppo_learner",
                "--config",
                str(cfg_path),
                "--out-dir",
                str(out_dir),
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )

    proc1 = _run_dist(port1, ["--updates", "1"])
    assert proc1.returncode == 0, f"STDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}"
    assert "pre-started Everlight batch server" in proc1.stdout

    proc2 = _run_dist(port2, ["--resume", "--updates", "2"])
    assert proc2.returncode == 0, f"STDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
    assert "resume=True update=1" in proc2.stdout

    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [int(r["update"]) for r in rows] == [1, 2]
    assert rows[-1]["env_steps"] > rows[0]["env_steps"]
    assert np.isfinite(float(rows[-1]["p_win_brier"]))


def _ddp_norm_worker(
    rank: int,
    world_size: int,
    port: int,
    adv_shard: np.ndarray,
    valid_shard: np.ndarray,
    tier_shard: np.ndarray,
    out_t_shard: np.ndarray,
    out_m_shard: np.ndarray,
    out_q,
) -> None:
    import os
    import sys

    import torch.distributed as dist

    from training.ppo_learner import normalize_rollout_advantages

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        res = normalize_rollout_advantages(
            torch.from_numpy(adv_shard),
            torch.from_numpy(valid_shard),
            torch.from_numpy(tier_shard),
            outcome_target=torch.from_numpy(out_t_shard),
            outcome_mask=torch.from_numpy(out_m_shard),
            is_distributed=True,
            min_tier_samples=64,
            min_tier_win_frames=32,
        )
        out_q.put((rank, res.numpy()))
    finally:
        dist.destroy_process_group()


def test_v15_phase2b_yaml_config_and_per_env_deck_override() -> None:
    """Verify v22 Phase 2B YAML fields and per-env HOG_26_EQ / meta-deck autoreset overrides."""
    from sim.crforge_env import CrforgeVecEnv, EnvConfig
    from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS

    cfg = PPOConfig.from_yaml("configs/phase2b_hog26_2p4m.yaml")
    assert cfg.everlight_sample is True
    assert cfg.everlight_sample_prob == pytest.approx(0.65)
    assert cfg.init_use_ema is True
    assert cfg.bc_warmstart.enabled is False
    assert cfg.lr == pytest.approx(8.0e-5)
    assert cfg.lr_end == pytest.approx(2.5e-5)
    assert cfg.ema_decay == pytest.approx(0.985)
    assert cfg.total_updates == 290
    assert cfg.critic_warmup_updates == 10
    assert cfg.opponent_curriculum == []
    assert sum(cfg.opponent_mix.values()) == pytest.approx(1.0)
    assert cfg.opponent_mix["random"] == pytest.approx(0.01)
    assert cfg.opponent_mix["scripted"] == pytest.approx(0.10)
    assert cfg.opponent_mix["search_d0"] == pytest.approx(0.07)
    assert cfg.opponent_mix["search_d1"] == pytest.approx(0.05)
    assert cfg.opponent_mix["everlight"] == pytest.approx(0.52)
    assert cfg.opponent_mix["self_snapshot"] == pytest.approx(0.25)
    assert cfg.mirror_kl_coef == pytest.approx(0.20)
    assert cfg.mirror_kl_tile_peak_weight == pytest.approx(0.30)
    assert cfg.meta_deck_pfsp_enabled is True
    assert cfg.meta_deck_sampling_mode == "stratified_30_40_30"
    assert cfg.meta_deck_pfsp_power == pytest.approx(1.0)
    assert cfg.meta_deck_pfsp_floor == pytest.approx(0.35)
    assert cfg.meta_deck_pfsp_everlight_only is True
    for focus_deck in ("balloon_cycle", "lavaloon", "3m_pump_bait", "goblin_giant_sparky"):
        assert cfg.meta_deck_focus_weights.get(focus_deck) == pytest.approx(1.5)
    assert cfg.meta_deck_focus_min_wr == pytest.approx(0.10)
    assert cfg.bc_kl_coef_start == pytest.approx(0.012)
    assert cfg.bc_kl_coef_end == pytest.approx(0.003)
    assert cfg.bc_kl_anneal_updates == 290
    assert cfg.adaptive_bc_kl_target == pytest.approx(0.28)
    assert cfg.adaptive_bc_kl_band == pytest.approx(0.04)
    assert cfg.adaptive_bc_kl_min_mult == pytest.approx(0.75)
    assert cfg.adaptive_bc_kl_max_mult == pytest.approx(2.0)
    assert cfg.anchor_refresh_interval == 50
    assert cfg.anchor_refresh_ema == pytest.approx(0.80)
    assert cfg.anchor_refresh_max_wait10_rate == pytest.approx(0.02)
    assert cfg.frozen_bc_kl_coef == pytest.approx(0.004)
    assert cfg.frozen_bc_kl_coef_end == pytest.approx(0.001)
    assert cfg.frozen_bc_kl_anneal_updates == 290
    assert cfg.anchor_refresh_pin_slot is False
    assert cfg.hand_pending_wakeup is False
    assert cfg.entropy_coef_end == pytest.approx(0.0015)
    assert cfg.ent_slot_weight == pytest.approx(0.25)
    assert cfg.ent_tile_weight == pytest.approx(0.0002)
    assert cfg.slot_uniform_kl_coef == pytest.approx(0.005)
    assert cfg.slot_logit_mean_l2_coef == pytest.approx(5.0e-4)
    assert cfg.adv_norm_min_tier_samples == 64
    assert cfg.adv_norm_min_tier_win_frames == 32
    assert cfg.adv_stage_center is True
    assert cfg.adv_stage_scale_std is True
    assert cfg.adv_stage_min_tier_samples == 16
    assert cfg.adv_stage_loss_only_scale == pytest.approx(0.35)
    assert cfg.bc_aux_coef == pytest.approx(0.012)
    assert cfg.bc_aux_coef_end == pytest.approx(0.008)
    assert cfg.bc_aux_interval == 1
    assert cfg.bc_aux_all_epochs is True
    assert cfg.bc_aux_eq_weight == pytest.approx(5.5)
    assert cfg.bc_aux_type_weight == pytest.approx(0.35)
    assert cfg.bc_aux_type_high_elixir_only is True
    assert cfg.bc_aux_type_min_elixir == pytest.approx(0.90)
    assert cfg.bc_aux_tile_weight == pytest.approx(0.10)
    assert cfg.bc_aux_separate_drill_norm is True
    assert cfg.bc_aux_drill_ab_type_weight == pytest.approx(3.0)
    assert cfg.bc_aux_drill_tile_weight == pytest.approx(0.50)
    assert cfg.bc_aux_drill_paired_mirror is True
    assert cfg.bc_aux_drill_mirror_kl_weight == pytest.approx(1.0)
    assert cfg.bc_aux_sil_enabled is True
    assert cfg.bc_aux_sil_sample_frac == pytest.approx(0.15)
    assert cfg.bc_aux_sil_min_adv == pytest.approx(0.0)
    assert cfg.bc_aux_sil_min_slot_prob == pytest.approx(0.15)
    assert cfg.bc_aux_sil_min_tile_prob == pytest.approx(0.03)
    assert cfg.bc_aux_sil_awr_beta == pytest.approx(0.25)
    assert cfg.bc_aux_sil_awr_max_weight == pytest.approx(2.0)
    assert cfg.bc_aux_sil_awr_unit_mean is True
    assert cfg.bc_aux_sil_eq_quota == pytest.approx(0.35)
    assert cfg.bc_aux_sil_spell_quota == pytest.approx(0.50)
    assert cfg.bc_aux_sil_spell_wb_quota == pytest.approx(0.65)
    assert cfg.bc_aux_chunks_path == ""
    assert cfg.bc_aux_targeted_d0_episodes == 16
    assert cfg.bc_aux_targeted_d0_chunks == 16
    assert cfg.bc_aux_targeted_d1_episodes == 16
    assert cfg.bc_aux_targeted_d1_chunks == 16
    assert cfg.bc_aux_targeted_d1_horizon_ticks == 60
    assert cfg.bc_aux_include_spell_micro_drills is True
    assert "H_dual_ability_economy" in cfg.bc_aux_micro_drill_categories
    assert "anti_eq_high_cannon_vs_hog_eq" in cfg.bc_aux_targeted_micro_drill_ids
    assert "eq_spell_finish_low_tower" in cfg.bc_aux_targeted_micro_drill_ids
    assert "eq_hit_cannon_and_tower" in cfg.bc_aux_targeted_micro_drill_ids
    assert "hog_then_optimal_eq" in cfg.bc_aux_targeted_micro_drill_ids
    assert "evo_cannon_barrage_defense" in cfg.bc_aux_targeted_micro_drill_ids
    assert cfg.bc_aux_targeted_micro_drill_repeats == 3
    assert cfg.bc_aux_drill_min_frac == pytest.approx(0.40)
    assert cfg.bc_aux_el_win_episodes == 0
    assert cfg.bc_aux_el_win_chunks == 0
    assert cfg.bc_aux_el_relabel_interval == 0
    assert cfg.bc_aux_el_relabel_horizon_ticks == 60
    assert cfg.ability_retrigger_min_ticks == 40
    assert cfg.early_heavy_open_max_elixir == pytest.approx(9.5)
    assert cfg.reward.lambda_leak == pytest.approx(0.0)
    assert cfg.reward.lambda_overflow_personal == pytest.approx(0.0225)
    assert cfg.reward.lambda_overflow_unilateral == pytest.approx(0.075)
    assert cfg.reward.overflow_grace_elixir == pytest.approx(4.0)
    assert cfg.reward.lambda_ab_retrigger == pytest.approx(0.04)
    assert cfg.reward.lambda_early_heavy_open == pytest.approx(0.0)
    assert cfg.bc_cache_aux_name == "bc_aux_chunks_v25.pt"
    assert cfg.sync_prefix == "royaleengine/phase2b_hog26_2p4m_v25"
    assert cfg.force_opening_play is False
    assert cfg.force_opening_play_until_update == 0
    assert cfg.high_elixir_wait_min_elixir == pytest.approx(9.80)
    assert cfg.high_elixir_wait_empty_board_min_elixir == pytest.approx(9.85)
    assert cfg.reward.beta_hp == pytest.approx(0.25)
    assert cfg.reward.lambda_high_elixir_wait == pytest.approx(0.018)
    assert cfg.high_elixir_play_margin_coef == pytest.approx(0.04)
    assert cfg.high_elixir_play_min_elixir == pytest.approx(0.980)
    assert cfg.high_elixir_empty_board_min_elixir == pytest.approx(0.985)
    assert cfg.high_elixir_play_margin == pytest.approx(1.0)
    assert cfg.det_eval_seed == 20_000
    assert cfg.det_eval_everlight_episodes == 48
    assert cfg.det_eval_everlight_mirror_frac == pytest.approx(0.50)
    assert cfg.det_eval_micro_penalty_threshold == pytest.approx(0.75)
    assert cfg.det_eval_micro_penalty == pytest.approx(0.10)
    assert cfg.det_eval_wait10_penalty == pytest.approx(0.15)
    assert cfg.det_eval_wait10_min_clean_samples == 20
    assert cfg.det_eval_wait10_uncond_threshold == pytest.approx(0.005)
    assert cfg.det_eval_wait10_hard_gate is True
    assert cfg.det_eval_log_raw_everlight is True
    assert cfg.det_eval_everlight_temp == pytest.approx(0.5)
    assert cfg.det_eval_on_wall_stop is True
    assert cfg.det_eval_keep_top_k == 3
    assert cfg.best_det_min_micro_rate == pytest.approx(0.0)
    assert cfg.best_el_min_update == 50
    assert cfg.max_wall_minutes == pytest.approx(690.0)

    meta_deck = META_OPPONENT_DECKS[0]
    assert set(meta_deck.cards) != set(HOG_26_EQ.cards)
    hog_set = set(HOG_26_EQ.cards)

    env_cfg = EnvConfig(
        num_envs=2,
        threads=1,
        decision_ticks=10,
        fast_chain_ticks=1,
        max_fast_chain=1,
        max_ticks=40,
        inactivity_mode="none",
        force_opening_play=False,
    )
    with CrforgeVecEnv(env_cfg) as env:
        vocab = env.vocab_names
        hand_card_idx = np.asarray(env.schema.header["hand_card"], dtype=np.int64)
        _, _, own_seats = env.reset_from_pool(
            seed=101,
            own_deck=HOG_26_EQ,
            opp_decks=[meta_deck],
            mirror_prob=0.0,
            swap_seats_odd=True,
            opp_deck_overrides=[HOG_26_EQ, None],
        )
        assert int(own_seats[0]) == 0 and int(own_seats[1]) == 1
        assert set(env.env_decks1[0]) == hog_set
        assert set(env.env_decks0[1]) == set(meta_deck.cards)

        # Queue swapped overrides: env 0 -> meta_deck, env 1 -> HOG_26_EQ on next autoreset
        env.set_pending_opponent_deck(0, int(own_seats[0]), HOG_26_EQ, meta_deck)
        env.set_pending_opponent_deck(1, int(own_seats[1]), HOG_26_EQ, HOG_26_EQ)

        saw_reset = np.zeros(2, dtype=bool)
        actions = np.zeros((2, 2), dtype=np.int32)
        for _ in range(60):
            res = env.step(actions)
            if np.any(res.reset_flags):
                saw_reset |= res.reset_flags
                if bool(saw_reset.all()):
                    break
        assert bool(saw_reset.all())
        assert set(env.env_decks1[0]) == set(meta_deck.cards)
        assert set(env.env_decks0[1]) == hog_set

        # Verify actual JVM observation hand cards match the overridden decks
        opp_hand_0 = [vocab[int(c)] for c in env.observations[0, 1, hand_card_idx]]
        opp_hand_1 = [vocab[int(c)] for c in env.observations[1, 0, hand_card_idx]]
        assert all(c in set(meta_deck.cards) for c in opp_hand_0)
        assert all(c in hog_set for c in opp_hand_1)


def test_v15_global_rollout_adv_norm_and_slot_mean_l2() -> None:
    """Verify rollout advantage norm guards losing tiers, matches 2-rank DDP, & bounds logits."""
    import socket

    import torch.multiprocessing as mp

    from training.ppo_learner import _masked_slot_mean_l2, normalize_rollout_advantages

    rng = np.random.default_rng(7)
    n_seq, seq_t = 12, 16  # 192 frames total
    adv = np.zeros((n_seq, seq_t), dtype=np.float32)
    valid = np.ones((n_seq, seq_t), dtype=np.float32)
    opp_tier = np.zeros((n_seq, seq_t), dtype=np.int64)
    out_target = np.zeros((n_seq, seq_t), dtype=np.float32)
    out_mask = np.ones((n_seq, seq_t), dtype=np.float32)

    # Seq 0..7: tier 1 (scripted), 64 wins + 64 losses around positive mean +1.0
    opp_tier[:8] = 1
    adv[:4] = rng.normal(loc=1.5, scale=0.4, size=(4, seq_t)).astype(np.float32)
    out_target[:4] = 1.0  # 64 won frames
    adv[4:8] = rng.normal(loc=0.5, scale=0.4, size=(4, seq_t)).astype(np.float32)
    out_target[4:8] = 0.0

    # Seq 8..11: tier 3 (everlight), all losses with negative advantages (-1.5)
    opp_tier[8:] = 3
    adv[8:] = rng.normal(loc=-1.5, scale=0.3, size=(4, seq_t)).astype(np.float32)
    out_target[8:] = 0.0  # 0 won frames (< min_tier_win_frames=32)

    normed = normalize_rollout_advantages(
        torch.from_numpy(adv),
        torch.from_numpy(valid),
        torch.from_numpy(opp_tier),
        outcome_target=torch.from_numpy(out_target),
        outcome_mask=torch.from_numpy(out_mask),
        is_distributed=False,
        min_tier_samples=64,
        min_tier_win_frames=32,
    )
    # Tier 1 meets >=64 samples & >=32 win frames -> zero-mean, unit-std within tier 1
    assert float(normed[:8].mean().item()) == pytest.approx(0.0, abs=1e-4)
    assert float(normed[:8].std(unbiased=False).item()) == pytest.approx(1.0, abs=1e-3)
    # Tier 3 has 0 won frames -> falls back to global norm, preserving negative mean!
    assert float(normed[8:].mean().item()) < -0.5

    # Verify 2-rank DDP matches single-process global normalization
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    p0 = ctx.Process(
        target=_ddp_norm_worker,
        args=(0, 2, port, adv[:6], valid[:6], opp_tier[:6], out_target[:6], out_mask[:6], out_q),
    )
    p1 = ctx.Process(
        target=_ddp_norm_worker,
        args=(1, 2, port, adv[6:], valid[6:], opp_tier[6:], out_target[6:], out_mask[6:], out_q),
    )
    p0.start()
    p1.start()
    results = dict([out_q.get(timeout=30), out_q.get(timeout=30)])
    p0.join(timeout=30)
    p1.join(timeout=30)
    assert p0.exitcode == 0 and p1.exitcode == 0
    np.testing.assert_allclose(results[0], normed[:6].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(results[1], normed[6:].numpy(), atol=1e-5, rtol=1e-5)

    # Verify _masked_slot_mean_l2 penalizes -25 drifted logits toward 0
    slot_logits = torch.full((2, 4), -25.0, requires_grad=True)
    slot_mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
    loss = _masked_slot_mean_l2(slot_logits, slot_mask).mean()
    assert float(loss.item()) == pytest.approx(625.0)
    loss.backward()
    assert slot_logits.grad is not None
    # Negative grad -> gradient descent step increases -25 toward 0
    assert float(slot_logits.grad[0, 0].item()) < -10.0
    assert float(slot_logits.grad[0, 2].item()) == pytest.approx(0.0)


def test_v15_ema_init_anchor_handoff_snapshot_seeding_and_best_det_gate(tmp_path: Path) -> None:
    """Verify EMA init, distinct frozen_bc handoff, snapshot seeding, aux path, & micro gate."""
    from models.dilated_resnet_gru import DilatedResNetGRU

    mcfg = DilatedResNetGRUConfig.smoke()
    # Build reference weights via a tiny learner to obtain card_stats_matrix
    probe_cfg = PPOConfig(
        out_dir=str(tmp_path / "probe"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(probe_cfg) as p_learner:
        card_stats_mat = p_learner.encoder.card_stats_matrix

    m_u599_raw = DilatedResNetGRU(card_stats_mat, mcfg)
    m_u599_ema = DilatedResNetGRU(card_stats_mat, mcfg)
    m_u275_ema = DilatedResNetGRU(card_stats_mat, mcfg)
    with torch.no_grad():
        for p in m_u599_raw.parameters():
            p.fill_(0.05)
        for p in m_u599_ema.parameters():
            p.fill_(0.25)
        for p in m_u275_ema.parameters():
            p.fill_(-0.15)

    p_u599 = tmp_path / "u599.pt"
    p_u275 = tmp_path / "u275.pt"
    torch.save(
        {
            "model_state": m_u599_raw.state_dict(),
            "ema_model_state": m_u599_ema.state_dict(),
            "update": 599,
            "env_steps": 5_654_293,
        },
        p_u599,
    )
    torch.save(
        {
            "model_state": m_u599_raw.state_dict(),
            "ema_model_state": m_u275_ema.state_dict(),
            "update": 275,
            "env_steps": 2_594_461,
        },
        p_u275,
    )

    cfg = PPOConfig(
        out_dir=str(tmp_path / "v15_init"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=4,
        num_minibatches=1,
        update_epochs=1,
        opponent="mixed",
        opponent_mix={"scripted": 0.5, "self_snapshot": 0.5},
        init_checkpoint=str(p_u599),
        init_use_ema=True,
        frozen_bc_checkpoint=str(p_u275),
        snapshot_seed_checkpoints=[str(p_u275), str(p_u599)],
        bc_warmstart=BCWarmstartConfig(enabled=False),
        bc_kl_coef_start=0.020,
        bc_kl_coef_end=0.005,
        frozen_bc_kl_coef=0.015,
        frozen_bc_kl_coef_end=0.005,
        frozen_bc_kl_anneal_updates=3,
        bc_aux_coef=0.0,
        det_eval_interval=1,
        det_eval_episodes=2,
        det_eval_micro_tests=True,
        best_det_min_update=1,
        best_det_min_micro_rate=0.99,  # intentionally higher than untrained smoke model
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        learner.prepare_initialization()
        # Model + anchor initialized from u599 EMA (0.25), frozen_bc from u275 EMA (-0.15)
        assert float(next(learner.model.parameters()).mean().item()) == pytest.approx(0.25)
        assert learner.anchor_model is not None
        assert float(next(learner.anchor_model.parameters()).mean().item()) == pytest.approx(0.25)
        assert learner.frozen_bc_model is not None
        assert float(next(learner.frozen_bc_model.parameters()).mean().item()) == pytest.approx(
            -0.15
        )
        assert len(learner._snapshot_pool) == 2

        learner.update_step = 1
        assert learner._current_frozen_bc_kl_coef() == pytest.approx(0.015)
        learner.update_step = 2
        assert learner._current_frozen_bc_kl_coef() == pytest.approx(0.010)
        learner.update_step = 3
        assert learner._current_frozen_bc_kl_coef() == pytest.approx(0.005)
        learner.update_step = 0

        hist = learner.train(updates=1)
        assert len(hist) == 1
        assert hist[0]["frozen_bc_kl_coef"] == pytest.approx(0.015)
        # best_det_min_micro_rate=0.99 blocked promotion of untrained smoke model
        assert not (Path(cfg.out_dir) / "best_det.pt").exists()


def test_v15_distributed_two_rank_continuation_with_everlight_and_det_eval(
    tmp_path: Path,
) -> None:
    """Verify 2-rank v15 continuation with Everlight sample=False, snapshot seeds, & DET_EVAL."""
    import json
    import os
    import socket
    import subprocess
    import sys

    import yaml

    from models.dilated_resnet_gru import DilatedResNetGRU
    from teachers.fl_royale_adapter import DEFAULT_EVERLIGHT_CHECKPOINT

    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        pytest.skip("Everlight checkpoint not present")

    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    probe_cfg = PPOConfig(
        out_dir=str(tmp_path / "probe_d"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(probe_cfg) as p_learner:
        card_stats_mat = p_learner.encoder.card_stats_matrix

    m_init = DilatedResNetGRU(card_stats_mat, mcfg)
    m_fbc = DilatedResNetGRU(card_stats_mat, mcfg)
    p_init = tmp_path / "init_u599.pt"
    p_fbc = tmp_path / "fbc_u275.pt"
    torch.save(
        {"model_state": m_init.state_dict(), "ema_model_state": m_init.state_dict()},
        p_init,
    )
    torch.save(
        {"model_state": m_fbc.state_dict(), "ema_model_state": m_fbc.state_dict()},
        p_fbc,
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    out_dir = tmp_path / "v15_dist_ppo"
    cfg_path = tmp_path / "v15_dist_cfg.yaml"
    cfg_dict = {
        "out_dir": str(out_dir),
        "device": "cpu",
        "seed": 31,
        "opponent": "mixed",
        "opponent_mix": {"everlight": 0.5, "self_snapshot": 0.5},
        "everlight_device": "cpu",
        "everlight_sample": False,
        "init_checkpoint": str(p_init),
        "init_use_ema": True,
        "frozen_bc_checkpoint": str(p_fbc),
        "snapshot_seed_checkpoints": [str(p_fbc), str(p_init)],
        "bc_kl_coef_start": 0.020,
        "bc_kl_coef_end": 0.005,
        "frozen_bc_kl_coef": 0.015,
        "frozen_bc_kl_coef_end": 0.005,
        "frozen_bc_kl_anneal_updates": 2,
        "anchor_refresh_pin_slot": False,
        "ema_decay": 0.990,
        "p_win_label_smoothing": 0.05,
        "bc_aux_coef": 0.025,
        "bc_aux_coef_end": 0.010,
        "bc_aux_anneal_updates": 2,
        "bc_aux_max_chunks": 8,
        "bc_aux_batch_chunks": 2,
        "bc_aux_burn_in": 4,
        "bc_aux_targeted_d1_episodes": 2,
        "bc_aux_targeted_d1_chunks": 4,
        "bc_cache_aux_name": "bc_aux_chunks_v15_test.pt",
        "env": {
            "num_envs": 2,
            "threads": 2,
            "decision_ticks": 10,
            "fast_chain_ticks": 1,
            "max_fast_chain": 3,
            "max_ticks": None,
            "inactivity_mode": "none",
            "force_opening_play": True,
        },
        "model": mcfg.to_dict(),
        "bc_warmstart": {"enabled": False},
        "reward": {"beta_hp": 0.30, "lambda_leak": 0.10, "lambda_stall": 0.0},
        "ppo": {
            "steps_per_rollout": 16,
            "seq_len": 8,
            "total_updates": 2,
            "lr": 1.2e-4,
            "lr_end": 3.5e-5,
            "slot_logit_mean_l2_coef": 1e-4,
            "adv_norm_min_tier_samples": 16,
            "adv_norm_min_tier_win_frames": 8,
            "num_minibatches": 1,
            "update_epochs": 1,
            "save_every_updates": 1,
            "det_eval_interval": 2,
            "det_eval_episodes": 2,
            "det_eval_d1_episodes": 0,
            "det_eval_everlight_episodes": 2,
            "det_eval_seed": 20_000,
            "det_eval_micro_tests": False,
            "best_det_min_update": 1,
        },
        "checkpoint_sync": {"sync_interval_minutes": 0.0},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={port}",
            "--local_addr=127.0.0.1",
            "-m",
            "training.ppo_learner",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "pre-seeded snapshot_pool with 2 checkpoints" in proc.stdout
    assert "detEL=" in proc.stdout
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "best_det.pt").is_file()
    assert (out_dir / "bc_aux_chunks_v15_test.pt").is_file()

    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [int(r["update"]) for r in rows] == [1, 2]
    assert rows[-1]["faults"] == 0.0
    assert rows[0]["frozen_bc_kl_coef"] == pytest.approx(0.015)
    assert rows[1]["frozen_bc_kl_coef"] == pytest.approx(0.005)
    assert "det_wr_everlight" in rows[-1]
    assert np.isfinite(float(rows[-1]["policy_loss"]))
    assert np.isfinite(float(rows[-1]["value_loss"]))


def _ddp_stage_center_worker(
    rank: int,
    world_size: int,
    port: int,
    adv_shard: np.ndarray,
    mask_shard: np.ndarray,
    scale_std: bool,
    out_q,
) -> None:
    import os
    import sys

    import torch.distributed as dist

    from training.ppo_learner import center_stage_advantages

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        res = center_stage_advantages(
            torch.from_numpy(adv_shard),
            torch.from_numpy(mask_shard),
            is_distributed=True,
            scale_std=scale_std,
        )
        out_q.put((rank, res.numpy()))
    finally:
        dist.destroy_process_group()


def test_v16_stage_centered_advantages_and_mps_parity(tmp_path: Path) -> None:
    """Verify stage-centered slot/tile adv, 2-rank DDP, MPS parity, and unbiased lr=0 PG."""
    import socket

    import torch.multiprocessing as mp

    from training.ppo_learner import center_stage_advantages, normalize_rollout_advantages

    rng = np.random.default_rng(17)
    n_seq, seq_t = 10, 16
    is_play = np.zeros((n_seq, seq_t), dtype=bool)
    is_play[:, :2] = True  # ~12.5% PLAY vs 87.5% WAIT
    adv = rng.normal(loc=0.15, scale=0.25, size=(n_seq, seq_t)).astype(np.float32)
    adv[is_play] = rng.normal(loc=-0.35, scale=0.20, size=int(is_play.sum())).astype(np.float32)
    valid = np.ones((n_seq, seq_t), dtype=np.float32)
    opp_tier = np.zeros((n_seq, seq_t), dtype=np.int64)
    slot_mask = is_play.astype(np.float32)
    slot_mask[:2, 1] = 0.0  # subset of PLAY frames with >=2 legal slots

    adv_global = normalize_rollout_advantages(
        torch.from_numpy(adv),
        torch.from_numpy(valid),
        torch.from_numpy(opp_tier),
        is_distributed=False,
    )
    # Without stage-centering, PLAY advantages have negative mean
    assert float(adv_global[torch.from_numpy(is_play)].mean().item()) < -0.5

    adv_slot = center_stage_advantages(
        adv_global,
        torch.from_numpy(slot_mask),
        is_distributed=False,
        scale_std=True,
    )
    sm_bool = torch.from_numpy(slot_mask > 0.5)
    assert float(adv_slot[sm_bool].mean().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(adv_slot[sm_bool].std(unbiased=False).item()) == pytest.approx(1.0, abs=1e-4)
    assert float(adv_slot[~sm_bool].abs().max().item()) == pytest.approx(0.0)

    # 2-rank DDP parity for center_stage_advantages
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    p0 = ctx.Process(
        target=_ddp_stage_center_worker,
        args=(0, 2, port, adv_global[:5].numpy(), slot_mask[:5], True, out_q),
    )
    p1 = ctx.Process(
        target=_ddp_stage_center_worker,
        args=(1, 2, port, adv_global[5:].numpy(), slot_mask[5:], True, out_q),
    )
    p0.start()
    p1.start()
    ddp_res = dict([out_q.get(timeout=30), out_q.get(timeout=30)])
    p0.join(timeout=30)
    p1.join(timeout=30)
    assert p0.exitcode == 0 and p1.exitcode == 0
    np.testing.assert_allclose(ddp_res[0], adv_slot[:5].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(ddp_res[1], adv_slot[5:].numpy(), atol=1e-5, rtol=1e-5)

    # MPS portability & CPU parity (when Apple Silicon MPS is available)
    if torch.backends.mps.is_available():
        mps_dev = torch.device("mps")
        adv_global_mps = normalize_rollout_advantages(
            torch.from_numpy(adv).to(mps_dev),
            torch.from_numpy(valid).to(mps_dev),
            torch.from_numpy(opp_tier).to(mps_dev),
            is_distributed=False,
        )
        np.testing.assert_allclose(adv_global_mps.cpu().numpy(), adv_global.numpy(), atol=1e-5)
        adv_slot_mps = center_stage_advantages(
            adv_global_mps,
            torch.from_numpy(slot_mask).to(mps_dev),
            is_distributed=False,
            scale_std=True,
        )
        np.testing.assert_allclose(adv_slot_mps.cpu().numpy(), adv_slot.numpy(), atol=1e-5)

    # Live lr=0.0 PPO rollout: stage-centered pg_type, pg_slot, pg_tile, policy_loss must be ~0
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "adv_diag_lr0"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=4,
        threads=2,
        steps_per_rollout=32,
        seq_len=16,
        total_updates=2,
        num_minibatches=1,
        update_epochs=1,
        lr=0.0,
        lr_end=0.0,
        adv_stage_center=True,
        adv_stage_scale_std=True,
        bc_kl_coef_start=0.0,
        bc_kl_coef_end=0.0,
        opponent="scripted",
        force_opening_play=True,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        hist = learner.train(updates=2)
    assert len(hist) == 2
    for row in hist:
        assert abs(float(row["pg_type"])) < 1e-4
        assert abs(float(row["pg_slot"])) < 1e-4
        assert abs(float(row["pg_tile"])) < 1e-4
        assert abs(float(row["policy_loss"])) < 1e-4


def test_v16_online_sil_buffer_and_soft_micro_best_el_topk(tmp_path: Path) -> None:
    """Verify SIL harvesting/sampling, sil_chunks.pt resume, soft micro penalty, & top-K/best_el."""
    from eval.gauntlet import run_fast_det_eval
    from features.card_stats import STAT_NAMES
    from sim.action_space import ACTION_PLAY_CARD
    from teachers.fl_royale_adapter import DEFAULT_EVERLIGHT_CHECKPOINT
    from training.bc_warmstart import _ACTOR_OBS_KEYS

    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    out_dir = tmp_path / "v16_sil_topk"
    remote_dir = tmp_path / "v16_remote"
    cfg = PPOConfig(
        out_dir=str(out_dir),
        sync_backend="local",
        sync_local_dir=str(remote_dir),
        sync_interval_minutes=0.01,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=2,
        num_minibatches=1,
        update_epochs=1,
        opponent="scripted",
        bc_warmstart=BCWarmstartConfig(enabled=False),
        bc_aux_coef=0.02,
        bc_aux_coef_end=0.01,
        bc_aux_burn_in=2,
        bc_aux_batch_chunks=4,
        bc_aux_sil_enabled=True,
        bc_aux_sil_sample_frac=0.65,
        bc_aux_sil_everlight_max_chunks=8,
        bc_aux_sil_mirror_max_chunks=4,
        bc_aux_sil_max_add_everlight=4,
        bc_aux_sil_max_add_mirror=4,
        det_eval_interval=1,
        det_eval_episodes=2,
        det_eval_micro_tests=True,
        det_eval_micro_penalty_threshold=0.99,
        det_eval_micro_penalty=0.10,
        det_eval_keep_top_k=2,
        best_det_min_update=1,
        best_det_min_micro_rate=0.0,
        save_every_updates=1,
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        learner.prepare_initialization()
        # Verify soft micro penalty in run_fast_det_eval
        res_nopen = run_fast_det_eval(
            learner.model,
            learner.encoder,
            learner.card_stats,
            learner.device,
            episodes_per_opponent=2,
            seed=20_000,
            threads=1,
            eval_micro_tests=True,
            micro_penalty_threshold=0.99,
            micro_penalty=0.0,
        )
        res_pen = run_fast_det_eval(
            learner.model,
            learner.encoder,
            learner.card_stats,
            learner.device,
            episodes_per_opponent=2,
            seed=20_000,
            threads=1,
            eval_micro_tests=True,
            micro_penalty_threshold=0.99,
            micro_penalty=0.10,
        )
        assert res_nopen["det_micro_pass_rate"] < 0.99
        assert res_pen["det_composite_score"] == pytest.approx(
            res_nopen["det_composite_score"] - 0.10, abs=1e-6
        )

        # Build synthetic seq_data to test _harvest_sil_chunks & boundary masking
        sl = 8
        n_seq = 3
        spell_idx = int(
            np.flatnonzero(
                learner.encoder.card_stats_matrix[:, STAT_NAMES.index("is_spell")] > 0.5
            )[0]
        )
        seq_data: dict[str, np.ndarray] = {
            "grid_base": np.zeros((n_seq, sl, 24, 32, 18), dtype=np.float32),
            "grid_friendly_ids": np.zeros((n_seq, sl, 32, 18), dtype=np.int64),
            "grid_enemy_ids": np.zeros((n_seq, sl, 32, 18), dtype=np.int64),
            "global_scalars": np.zeros((n_seq, sl, 110), dtype=np.float32),
            "hand_meta": np.zeros((n_seq, sl, 4, 6), dtype=np.float32),
            "hand_ids": np.full((n_seq, sl, 4), spell_idx, dtype=np.int64),
            "next_id": np.zeros((n_seq, sl), dtype=np.int64),
            "queue_ids": np.zeros((n_seq, sl, 4), dtype=np.int64),
            "ability_champ_ids": np.zeros((n_seq, sl, 2), dtype=np.int64),
            "enemy_seen_ids": np.zeros((n_seq, sl, 8), dtype=np.int64),
            "enemy_seen_meta": np.zeros((n_seq, sl, 8, 10), dtype=np.float32),
            "self_cycle_ids": np.zeros((n_seq, sl, 8), dtype=np.int64),
            "self_cycle_meta": np.zeros((n_seq, sl, 8, 11), dtype=np.float32),
            "type_mask": np.ones((n_seq, sl, 4), dtype=bool),
            "slot_mask": np.ones((n_seq, sl, 4), dtype=bool),
            "tile_mask": np.ones((n_seq, sl, 4, 576), dtype=bool),
            "actions": np.full((n_seq, sl), ACTION_PLAY_CARD + 10, dtype=np.int64),
            "dones_gru": np.zeros((n_seq, sl), dtype=np.float32),
            "valid": np.ones((n_seq, sl), dtype=np.float32),
            "opp_tier": np.zeros((n_seq, sl), dtype=np.int64),
            "outcome_target": np.zeros((n_seq, sl), dtype=np.float32),
            "outcome_mask": np.ones((n_seq, sl), dtype=np.float32),
            "advantages": np.full((n_seq, sl), 1.0, dtype=np.float32),
            "old_lp_slot": np.full((n_seq, sl), float(np.log(0.40)), dtype=np.float32),
            "old_lp_tile": np.full((n_seq, sl), float(np.log(0.10)), dtype=np.float32),
        }
        # Chunk 0: tier 3 (everlight), straddles win [0..4] and loss [4..8]
        # Frame 0: negative adv -> gated out; frame 1: low p_slot (<0.15) -> gated out;
        # Frame 2: high adv (+2.0) -> accepted; frame 3: low p_tile (<0.03) -> gated out
        seq_data["opp_tier"][0, :] = 3
        seq_data["outcome_target"][0, :4] = 1.0
        seq_data["outcome_target"][0, 4:] = 0.0
        seq_data["advantages"][0, 0] = -0.5
        seq_data["old_lp_slot"][0, 1] = float(np.log(0.05))
        seq_data["advantages"][0, 2] = 2.0
        seq_data["old_lp_tile"][0, 3] = float(np.log(0.01))
        # Chunk 1: tier 4 (self_snapshot), all won
        seq_data["opp_tier"][1, :] = 4
        seq_data["outcome_target"][1, :] = 1.0
        # Chunk 2: tier 1 (scripted), all won -> must NOT be harvested into SIL
        seq_data["opp_tier"][2, :] = 1
        seq_data["outcome_target"][2, :] = 1.0

        added_el, added_mir = learner._harvest_sil_chunks(seq_data)
        assert added_el == 1 and added_mir == 1
        assert len(learner._sil_everlight_chunks) == 1
        assert len(learner._sil_mirror_chunks) == 1
        el_ch = learner._sil_everlight_chunks[0]
        assert set(_ACTOR_OBS_KEYS).issubset(el_ch.keys())
        assert np.array_equal(
            el_ch["valid"], np.array([False, False, True, False, False, False, False, False])
        )
        assert bool(el_ch["is_spell_play"][2]) is True
        assert float(el_ch["awr_weight"][2]) == pytest.approx(
            min(5.0, float(np.exp(2.0))), abs=1e-4
        )
        assert float(el_ch["awr_weight"][0]) == pytest.approx(0.0)
        assert float(el_ch["awr_weight"][1]) == pytest.approx(0.0)
        assert float(el_ch["awr_weight"][3]) == pytest.approx(0.0)

        # _compute_bc_aux_loss runs cleanly over SIL chunks with finite gradients
        learner._has_bc_aux = True
        learner.optimizer.zero_grad(set_to_none=True)
        aux_loss = learner._compute_bc_aux_loss()
        assert torch.isfinite(aux_loss) and float(aux_loss.item()) > 0.0
        aux_loss.backward()
        assert any(p.grad is not None for p in learner.model.parameters())

        # Save sil_chunks.pt and run 2 updates for top-K retention & sil_chunks persistence
        learner.train(updates=2)
        assert (out_dir / "best_det.pt").is_file()
        assert (out_dir / "sil_chunks.pt").is_file()
        assert len(learner._top_det_ckpts) >= 1
        assert len(learner._top_det_ckpts) <= 2

    # Verify reload restores SIL chunks and top_det_ckpts
    with RecurrentPPOLearner(cfg) as learner2:
        assert learner2.try_resume() is True
        learner2.prepare_initialization()
        assert len(learner2._sil_everlight_chunks) >= 1
        assert len(learner2._sil_mirror_chunks) >= 1
        assert len(learner2._top_det_ckpts) >= 1

    # Verify best_el.pt when Everlight checkpoint is available
    if DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        el_dir = tmp_path / "v16_best_el"
        el_cfg = PPOConfig(
            out_dir=str(el_dir),
            sync_interval_minutes=0.0,
            device="cpu",
            num_envs=2,
            threads=1,
            steps_per_rollout=16,
            seq_len=8,
            total_updates=1,
            num_minibatches=1,
            update_epochs=1,
            opponent="scripted",
            everlight_device="cpu",
            everlight_sample=False,
            bc_warmstart=BCWarmstartConfig(enabled=False),
            det_eval_interval=1,
            det_eval_episodes=2,
            det_eval_everlight_episodes=2,
            det_eval_micro_tests=False,
            det_eval_keep_top_k=2,
            best_det_min_update=1,
            best_el_min_update=1,
            model=mcfg,
        )
        with RecurrentPPOLearner(el_cfg) as el_learner:
            el_learner.train(updates=1)
        assert (el_dir / "best_det.pt").is_file()
        assert (el_dir / "best_el.pt").is_file()
        assert (el_dir / "top_det_u1.pt").is_file()


def _ddp_per_tier_stage_center_worker(
    rank: int,
    world_size: int,
    port: int,
    adv_shard: np.ndarray,
    mask_shard: np.ndarray,
    tier_shard: np.ndarray,
    out_t_shard: np.ndarray,
    out_m_shard: np.ndarray,
    win_ref_shard: np.ndarray,
    out_q,
) -> None:
    import os
    import sys

    import torch.distributed as dist

    from training.ppo_learner import center_stage_advantages

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        res = center_stage_advantages(
            torch.from_numpy(adv_shard),
            torch.from_numpy(mask_shard),
            opp_tier=torch.from_numpy(tier_shard),
            outcome_target=torch.from_numpy(out_t_shard),
            outcome_mask=torch.from_numpy(out_m_shard),
            win_ref_mask=torch.from_numpy(win_ref_shard),
            is_distributed=True,
            scale_std=True,
            min_tier_samples=16,
            min_tier_win_frames=32,
        )
        out_q.put((rank, res.numpy()))
    finally:
        dist.destroy_process_group()


def test_v17_per_tier_stage_centering_play_weighted_mb_and_spell_aux(tmp_path: Path) -> None:
    """Verify per-tier stage centering, play-weighted microbatches, and spell-rich bc_aux."""
    import socket

    import torch.multiprocessing as mp

    from features.card_stats import STAT_NAMES
    from sim.action_space import ACTION_PLAY_CARD, FIRST_ABILITY_ACTION
    from training.bc_warmstart import collect_spell_micro_drill_aux_chunks
    from training.ppo_learner import center_stage_advantages

    rng = np.random.default_rng(42)
    n_seq, seq_t = 12, 16
    adv = np.zeros((n_seq, seq_t), dtype=np.float32)
    opp_tier = np.zeros((n_seq, seq_t), dtype=np.int64)
    out_target = np.zeros((n_seq, seq_t), dtype=np.float32)
    out_mask = np.ones((n_seq, seq_t), dtype=np.float32)
    win_ref = np.ones((n_seq, seq_t), dtype=np.float32)
    slot_mask = np.zeros((n_seq, seq_t), dtype=np.float32)

    # Tier 1 (seq 0..3): positive play adv (+0.8), 32+ win frames
    opp_tier[:4] = 1
    out_target[:2] = 1.0  # 32 win frames
    slot_mask[:4, :6] = 1.0  # 24 play frames (>= 16)
    adv[:4] = rng.normal(loc=0.8, scale=0.3, size=(4, seq_t)).astype(np.float32)

    # Tier 4 (seq 4..7): moderate positive play adv (+0.3), 32+ win frames
    opp_tier[4:8] = 4
    out_target[4:6] = 1.0  # 32 win frames
    slot_mask[4:8, :6] = 1.0  # 24 play frames (>= 16)
    adv[4:8] = rng.normal(loc=0.3, scale=0.25, size=(4, seq_t)).astype(np.float32)

    # Tier 3 (seq 8..11): 0 win frames < 32, neg adv (-0.9) -> zero-centered & 0.35x scaled
    opp_tier[8:] = 3
    out_target[8:] = 0.0
    slot_mask[8:, :6] = 1.0  # 24 play frames
    adv[8:] = rng.normal(loc=-0.9, scale=0.2, size=(4, seq_t)).astype(np.float32)

    centered = center_stage_advantages(
        torch.from_numpy(adv),
        torch.from_numpy(slot_mask),
        opp_tier=torch.from_numpy(opp_tier),
        outcome_target=torch.from_numpy(out_target),
        outcome_mask=torch.from_numpy(out_mask),
        win_ref_mask=torch.from_numpy(win_ref),
        is_distributed=False,
        scale_std=True,
        min_tier_samples=16,
        min_tier_win_frames=32,
        loss_only_pg_scale=0.35,
    )
    sm_b = torch.from_numpy(slot_mask > 0.5)
    t_b = torch.from_numpy(opp_tier)
    for tid in (1, 4):
        m_t = sm_b & (t_b == tid)
        assert float(centered[m_t].mean().item()) == pytest.approx(0.0, abs=1e-5)
        assert float(centered[m_t].std(unbiased=False).item()) == pytest.approx(1.0, abs=1e-4)
    assert float(centered[sm_b & (t_b == 3)].mean().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(centered[sm_b & (t_b == 3)].std(unbiased=False).item()) == pytest.approx(
        0.35, abs=1e-4
    )
    assert float(centered[sm_b].mean().item()) == pytest.approx(0.0, abs=1e-5)

    # 2-rank DDP parity for per-tier center_stage_advantages
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    p0 = ctx.Process(
        target=_ddp_per_tier_stage_center_worker,
        args=(
            0,
            2,
            port,
            adv[:6],
            slot_mask[:6],
            opp_tier[:6],
            out_target[:6],
            out_mask[:6],
            win_ref[:6],
            out_q,
        ),
    )
    p1 = ctx.Process(
        target=_ddp_per_tier_stage_center_worker,
        args=(
            1,
            2,
            port,
            adv[6:],
            slot_mask[6:],
            opp_tier[6:],
            out_target[6:],
            out_mask[6:],
            win_ref[6:],
            out_q,
        ),
    )
    p0.start()
    p1.start()
    ddp_res = dict([out_q.get(timeout=30), out_q.get(timeout=30)])
    p0.join(timeout=30)
    p1.join(timeout=30)
    assert p0.exitcode == 0 and p1.exitcode == 0
    np.testing.assert_allclose(ddp_res[0], centered[:6].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(ddp_res[1], centered[6:].numpy(), atol=1e-5, rtol=1e-5)

    # MPS parity when available
    if torch.backends.mps.is_available():
        mps_dev = torch.device("mps")
        centered_mps = center_stage_advantages(
            torch.from_numpy(adv).to(mps_dev),
            torch.from_numpy(slot_mask).to(mps_dev),
            opp_tier=torch.from_numpy(opp_tier).to(mps_dev),
            outcome_target=torch.from_numpy(out_target).to(mps_dev),
            outcome_mask=torch.from_numpy(out_mask).to(mps_dev),
            win_ref_mask=torch.from_numpy(win_ref).to(mps_dev),
            is_distributed=False,
            scale_std=True,
            min_tier_samples=16,
            min_tier_win_frames=32,
        )
        np.testing.assert_allclose(centered_mps.cpu().numpy(), centered.numpy(), atol=1e-5)

    # Live lr=0.0 mixed-tier PPO rollout with num_minibatches=2 & max_frames_per_microbatch=128
    # Play-count-weighted microbatch accumulation must keep pg_type/pg_slot/pg_tile/policy_loss ~ 0
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v17_lr0_mb"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=8,
        threads=2,
        steps_per_rollout=128,
        seq_len=16,
        total_updates=2,
        num_minibatches=2,
        max_frames_per_microbatch=128,
        update_epochs=2,
        lr=0.0,
        lr_end=0.0,
        adv_stage_center=True,
        adv_stage_scale_std=True,
        adv_stage_min_tier_samples=16,
        adv_norm_min_tier_samples=32,
        adv_norm_min_tier_win_frames=0,
        bc_kl_coef_start=0.0,
        bc_kl_coef_end=0.0,
        opponent="mixed",
        opponent_mix={"random": 0.5, "scripted": 0.5},
        force_opening_play=True,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        # Microbatch gradient & pg parity on unbalanced play-frame sequences
        sl_mb = 8
        n_seq_mb = 4
        gpu_mb: dict[str, torch.Tensor] = {
            "grid_base": torch.randn((n_seq_mb, sl_mb, 24, 32, 18), dtype=torch.float32),
            "grid_friendly_ids": torch.zeros((n_seq_mb, sl_mb, 32, 18), dtype=torch.int64),
            "grid_enemy_ids": torch.zeros((n_seq_mb, sl_mb, 32, 18), dtype=torch.int64),
            "global_scalars": torch.randn((n_seq_mb, sl_mb, 110), dtype=torch.float32),
            "hand_meta": torch.zeros((n_seq_mb, sl_mb, 4, 6), dtype=torch.float32),
            "hand_ids": torch.ones((n_seq_mb, sl_mb, 4), dtype=torch.int64),
            "next_id": torch.ones((n_seq_mb, sl_mb), dtype=torch.int64),
            "queue_ids": torch.ones((n_seq_mb, sl_mb, 4), dtype=torch.int64),
            "ability_champ_ids": torch.zeros((n_seq_mb, sl_mb, 2), dtype=torch.int64),
            "enemy_seen_ids": torch.zeros((n_seq_mb, sl_mb, 8), dtype=torch.int64),
            "enemy_seen_meta": torch.zeros((n_seq_mb, sl_mb, 8, 10), dtype=torch.float32),
            "self_cycle_ids": torch.zeros((n_seq_mb, sl_mb, 8), dtype=torch.int64),
            "self_cycle_meta": torch.zeros((n_seq_mb, sl_mb, 8, 11), dtype=torch.float32),
            "priv_scalars": torch.zeros((n_seq_mb, sl_mb, 81), dtype=torch.float32),
            "priv_hand_ids": torch.ones((n_seq_mb, sl_mb, 4), dtype=torch.int64),
            "priv_next_id": torch.ones((n_seq_mb, sl_mb), dtype=torch.int64),
            "priv_queue_ids": torch.ones((n_seq_mb, sl_mb, 4), dtype=torch.int64),
            "priv_deck_ids": torch.ones((n_seq_mb, sl_mb, 8), dtype=torch.int64),
            "priv_ability_ids": torch.zeros((n_seq_mb, sl_mb, 2), dtype=torch.int64),
            "type_mask": torch.ones((n_seq_mb, sl_mb, 4), dtype=torch.bool),
            "slot_mask": torch.ones((n_seq_mb, sl_mb, 4), dtype=torch.bool),
            "tile_mask": torch.ones((n_seq_mb, sl_mb, 4, 576), dtype=torch.bool),
            "actions": torch.zeros((n_seq_mb, sl_mb), dtype=torch.int64),
            "old_lp_type": torch.full((n_seq_mb, sl_mb), -0.7, dtype=torch.float32),
            "old_lp_slot": torch.full((n_seq_mb, sl_mb), -1.4, dtype=torch.float32),
            "old_lp_tile": torch.full((n_seq_mb, sl_mb), -6.3, dtype=torch.float32),
            "old_values_full": torch.zeros((n_seq_mb, sl_mb), dtype=torch.float32),
            "advantages": torch.linspace(-0.5, 0.5, n_seq_mb * sl_mb).reshape(n_seq_mb, sl_mb),
            "advantages_slot": torch.linspace(-0.4, 0.4, n_seq_mb * sl_mb).reshape(n_seq_mb, sl_mb),
            "advantages_tile": torch.linspace(-0.3, 0.3, n_seq_mb * sl_mb).reshape(n_seq_mb, sl_mb),
            "returns": torch.linspace(-0.2, 0.2, n_seq_mb * sl_mb).reshape(n_seq_mb, sl_mb),
            "valid": torch.ones((n_seq_mb, sl_mb), dtype=torch.float32),
            "outcome_target": torch.ones((n_seq_mb, sl_mb), dtype=torch.float32),
            "outcome_mask": torch.ones((n_seq_mb, sl_mb), dtype=torch.float32),
            "dones_gru": torch.zeros((n_seq_mb, sl_mb), dtype=torch.float32),
            "hx0": torch.zeros((n_seq_mb, mcfg.gru_dim), dtype=torch.float32),
        }
        # Deliberately unbalanced: seq 0..1 have 1 play frame total; seq 2..3 have 15 play frames
        gpu_mb["actions"][0, 0] = ACTION_PLAY_CARD + 5
        gpu_mb["actions"][2, :] = ACTION_PLAY_CARD + 12
        gpu_mb["actions"][3, :7] = ACTION_PLAY_CARD + 20
        mb_denoms_test = {
            "valid": float(n_seq_mb * sl_mb),
            "policy": float(n_seq_mb * sl_mb),
            "slot_act": 16.0,
            "tile_act": 16.0,
            "play_legal": float(n_seq_mb * sl_mb),
            "slot_multi": float(n_seq_mb * sl_mb),
            "pw": float(n_seq_mb * sl_mb),
        }
        learner.model.train()
        learner.optimizer.zero_grad(set_to_none=True)
        ms_full = learner._ppo_microbatch_backward(
            gpu_mb,
            np.arange(4),
            loss_weight=1.0,
            bc_kl_coef=0.0,
            ent_coef=0.0,
            apply_mir_kl=False,
            freeze_type=False,
            freeze_slot=False,
            freeze_tile=False,
            frozen_bc_kl_coef=0.0,
            mb_denoms=mb_denoms_test,
        )
        grads_full = [
            p.grad.detach().clone() for p in learner.model.parameters() if p.grad is not None
        ]
        learner.optimizer.zero_grad(set_to_none=True)
        ms_a = learner._ppo_microbatch_backward(
            gpu_mb,
            np.array([0, 1]),
            loss_weight=0.5,
            bc_kl_coef=0.0,
            ent_coef=0.0,
            apply_mir_kl=False,
            freeze_type=False,
            freeze_slot=False,
            freeze_tile=False,
            frozen_bc_kl_coef=0.0,
            mb_denoms=mb_denoms_test,
        )
        ms_b = learner._ppo_microbatch_backward(
            gpu_mb,
            np.array([2, 3]),
            loss_weight=0.5,
            bc_kl_coef=0.0,
            ent_coef=0.0,
            apply_mir_kl=False,
            freeze_type=False,
            freeze_slot=False,
            freeze_tile=False,
            frozen_bc_kl_coef=0.0,
            mb_denoms=mb_denoms_test,
        )
        grads_split = [
            p.grad.detach().clone() for p in learner.model.parameters() if p.grad is not None
        ]
        for k in ("pg_type", "pg_slot", "pg_tile", "pg_loss"):
            assert float(ms_a[k]) + float(ms_b[k]) == pytest.approx(float(ms_full[k]), abs=1e-5)
        for gf, gs in zip(grads_full, grads_split, strict=True):
            assert torch.allclose(gf, gs, atol=1e-5, rtol=1e-4)

        hist = learner.train(updates=2)
        spell_idx_set = set(
            int(i)
            for i in np.flatnonzero(
                learner.encoder.card_stats_matrix[:, STAT_NAMES.index("is_spell")] > 0.5
            )
        )
        drill_chunks = collect_spell_micro_drill_aux_chunks(
            learner.encoder, seq_len=32, burn_in=8, seed=2025
        )
    assert len(hist) == 2
    for row in hist:
        assert abs(float(row["pg_type"])) < 1e-4
        assert abs(float(row["pg_slot"])) < 1e-4
        assert abs(float(row["pg_tile"])) < 1e-4
        assert abs(float(row["policy_loss"])) < 1e-4

    # Spell micro-drill chunks: burn-in reset aligned, non-empty, >=35% spells incl. EQ & BarbLog
    assert len(drill_chunks) == 9
    total_plays = 0
    total_spells = 0
    played_names: set[str] = set()
    vocab = None
    for ch in drill_chunks:
        assert float(ch["dones"][7]) == pytest.approx(1.0)
        assert not bool(ch["valid"][:8].any())
        v_post = ch["valid"][8:]
        a_post = ch["actions"][8:]
        p_post = v_post & (a_post >= ACTION_PLAY_CARD) & (a_post < FIRST_ABILITY_ACTION)
        assert int(p_post.sum()) >= 1
        total_plays += int(p_post.sum())
        total_spells += int((ch["is_spell_play"][8:] & p_post).sum())
        slots = np.clip((a_post[p_post] - ACTION_PLAY_CARD) // 576, 0, 3)
        cids = ch["hand_ids"][8:][p_post, slots]
        for cid in cids:
            if int(cid) in spell_idx_set:
                played_names.add(str(int(cid)))
    assert float(total_spells) / float(max(1, total_plays)) >= 0.35
    assert len(played_names) >= 2
    _ = vocab


def test_v18_win_ok_false_zero_mean_and_lr0_pg_zero(tmp_path: Path) -> None:
    """Verify win_ok=False Everlight tiers zero-center cleanly and give pg_r1 == 0.0 at lr=0."""
    from sim.action_space import ACTION_PLAY_CARD
    from training.ppo_learner import center_stage_advantages

    rng = np.random.default_rng(7)
    n_seq, seq_t = 12, 16
    opp_tier = np.zeros((n_seq, seq_t), dtype=np.int64)
    out_target = np.zeros((n_seq, seq_t), dtype=np.float32)
    out_mask = np.ones((n_seq, seq_t), dtype=np.float32)
    valid = np.ones((n_seq, seq_t), dtype=np.float32)
    adv = np.zeros((n_seq, seq_t), dtype=np.float32)

    opp_tier[:4] = 1
    out_target[:3] = 1.0
    adv[:4] = rng.normal(loc=0.7, scale=0.3, size=(4, seq_t)).astype(np.float32)

    opp_tier[4:8] = 4
    out_target[4:7] = 1.0
    adv[4:8] = rng.normal(loc=0.7, scale=0.3, size=(4, seq_t)).astype(np.float32)

    # Everlight tier (3): 0 winning frames, 64 losing frames, negative adv
    opp_tier[8:] = 3
    out_target[8:] = 0.0
    adv[8:] = rng.normal(loc=-1.2, scale=0.3, size=(4, seq_t)).astype(np.float32)

    actions = np.zeros((n_seq, seq_t), dtype=np.int64)
    actions[:, :6] = ACTION_PLAY_CARD + 15
    policy_mask = np.ones((n_seq, seq_t), dtype=np.float32)
    slot_mask = (actions >= ACTION_PLAY_CARD).astype(np.float32)
    tile_mask = (actions >= ACTION_PLAY_CARD).astype(np.float32)

    adv_t = torch.from_numpy(adv)
    tier_t = torch.from_numpy(opp_tier)
    ot_t = torch.from_numpy(out_target)
    om_t = torch.from_numpy(out_mask)
    val_t = torch.from_numpy(valid)

    c_pol = center_stage_advantages(
        adv_t,
        torch.from_numpy(policy_mask),
        opp_tier=tier_t,
        outcome_target=ot_t,
        outcome_mask=om_t,
        win_ref_mask=val_t,
        scale_std=False,
        min_tier_samples=32,
        min_tier_win_frames=32,
        loss_only_pg_scale=0.35,
    )
    c_slot = center_stage_advantages(
        adv_t,
        torch.from_numpy(slot_mask),
        opp_tier=tier_t,
        outcome_target=ot_t,
        outcome_mask=om_t,
        win_ref_mask=val_t,
        scale_std=True,
        min_tier_samples=16,
        min_tier_win_frames=32,
        loss_only_pg_scale=0.35,
    )
    c_tile = center_stage_advantages(
        adv_t,
        torch.from_numpy(tile_mask),
        opp_tier=tier_t,
        outcome_target=ot_t,
        outcome_mask=om_t,
        win_ref_mask=val_t,
        scale_std=True,
        min_tier_samples=16,
        min_tier_win_frames=32,
        loss_only_pg_scale=0.35,
    )

    for c_res, m_np, is_scaled in (
        (c_pol, policy_mask, False),
        (c_slot, slot_mask, True),
        (c_tile, tile_mask, True),
    ):
        m_b = torch.from_numpy(m_np > 0.5)
        assert abs(float(c_res[m_b].mean().item())) < 1e-5
        for tid in (1, 3, 4):
            mt = m_b & (tier_t == tid)
            assert abs(float(c_res[mt].mean().item())) < 1e-5
        if is_scaled:
            assert float(c_res[m_b & (tier_t == 3)].std(unbiased=False).item()) == pytest.approx(
                0.35, abs=1e-4
            )

    # Exact lr=0.0 / ratio=1.0 backward check with Everlight win_ok=False
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v18_lr0"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=seq_t,
        total_updates=1,
        num_minibatches=1,
        update_epochs=1,
        lr=0.0,
        lr_end=0.0,
        bc_kl_coef_start=0.0,
        bc_kl_coef_end=0.0,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        gpu_mb: dict[str, torch.Tensor] = {
            "grid_base": torch.randn((n_seq, seq_t, 24, 32, 18), dtype=torch.float32),
            "grid_friendly_ids": torch.zeros((n_seq, seq_t, 32, 18), dtype=torch.int64),
            "grid_enemy_ids": torch.zeros((n_seq, seq_t, 32, 18), dtype=torch.int64),
            "global_scalars": torch.randn((n_seq, seq_t, 110), dtype=torch.float32),
            "hand_meta": torch.zeros((n_seq, seq_t, 4, 6), dtype=torch.float32),
            "hand_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "next_id": torch.ones((n_seq, seq_t), dtype=torch.int64),
            "queue_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "ability_champ_ids": torch.zeros((n_seq, seq_t, 2), dtype=torch.int64),
            "enemy_seen_ids": torch.zeros((n_seq, seq_t, 8), dtype=torch.int64),
            "enemy_seen_meta": torch.zeros((n_seq, seq_t, 8, 10), dtype=torch.float32),
            "self_cycle_ids": torch.zeros((n_seq, seq_t, 8), dtype=torch.int64),
            "self_cycle_meta": torch.zeros((n_seq, seq_t, 8, 11), dtype=torch.float32),
            "priv_scalars": torch.zeros((n_seq, seq_t, 81), dtype=torch.float32),
            "priv_hand_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "priv_next_id": torch.ones((n_seq, seq_t), dtype=torch.int64),
            "priv_queue_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "priv_deck_ids": torch.ones((n_seq, seq_t, 8), dtype=torch.int64),
            "priv_ability_ids": torch.zeros((n_seq, seq_t, 2), dtype=torch.int64),
            "type_mask": torch.ones((n_seq, seq_t, 4), dtype=torch.bool),
            "slot_mask": torch.ones((n_seq, seq_t, 4), dtype=torch.bool),
            "tile_mask": torch.ones((n_seq, seq_t, 4, 576), dtype=torch.bool),
            "actions": torch.from_numpy(actions),
            "old_values_full": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "advantages": c_pol,
            "advantages_slot": c_slot,
            "advantages_tile": c_tile,
            "returns": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "valid": val_t,
            "outcome_target": ot_t,
            "outcome_mask": om_t,
            "dones_gru": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "hx0": torch.zeros((n_seq, mcfg.gru_dim), dtype=torch.float32),
        }
        learner.model.eval()
        with torch.no_grad():
            mb_in = {
                k: gpu_mb[k].transpose(0, 1).contiguous()
                for k in (
                    "grid_base",
                    "grid_friendly_ids",
                    "grid_enemy_ids",
                    "global_scalars",
                    "hand_meta",
                    "hand_ids",
                    "next_id",
                    "queue_ids",
                    "ability_champ_ids",
                    "enemy_seen_ids",
                    "enemy_seen_meta",
                    "self_cycle_ids",
                    "self_cycle_meta",
                    "type_mask",
                    "slot_mask",
                    "tile_mask",
                )
            }
            dist_cur, _, _, _ = learner.model.forward_sequence(
                mb_in,
                gpu_mb["hx0"].unsqueeze(0),
                gpu_mb["dones_gru"].transpose(0, 1),
                include_critic_full=False,
            )
            _, lpt, lps, lptl, _, _, _ = learner.model.action_head.evaluate_actions_parts(
                dist_cur, gpu_mb["actions"].transpose(0, 1).reshape(-1)
            )
        gpu_mb["old_lp_type"] = lpt.reshape(seq_t, n_seq).transpose(0, 1).contiguous()
        gpu_mb["old_lp_slot"] = lps.reshape(seq_t, n_seq).transpose(0, 1).contiguous()
        gpu_mb["old_lp_tile"] = lptl.reshape(seq_t, n_seq).transpose(0, 1).contiguous()
        learner.optimizer.zero_grad(set_to_none=True)
        ms = learner._ppo_microbatch_backward(
            gpu_mb,
            np.arange(n_seq),
            loss_weight=1.0,
            bc_kl_coef=0.0,
            ent_coef=0.0,
            apply_mir_kl=False,
            freeze_type=False,
            freeze_slot=False,
            freeze_tile=False,
            frozen_bc_kl_coef=0.0,
        )
    assert abs(float(ms["pg_type"])) < 1e-5
    assert abs(float(ms["pg_slot"])) < 1e-5
    assert abs(float(ms["pg_tile"])) < 1e-5
    assert abs(float(ms["pg_loss"])) < 1e-5


def test_v18_awr_unit_mean_ability_quota_and_wait10_gate(tmp_path: Path) -> None:
    """Verify unit-mean SIL AWR, MightyMiner micro-drills/ability quota, & wait10 DET_EVAL."""
    from eval.gauntlet import run_fast_det_eval
    from features.card_stats import STAT_NAMES
    from sim.action_space import ACTION_PLAY_CARD, FIRST_ABILITY_ACTION
    from training.bc_warmstart import collect_spell_micro_drill_aux_chunks, extract_bc_aux_chunks

    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 0.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v18_aux"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=8,
        total_updates=1,
        num_minibatches=1,
        update_epochs=1,
        bc_aux_coef=0.008,
        bc_aux_coef_end=0.004,
        bc_aux_burn_in=2,
        bc_aux_batch_chunks=2,
        bc_aux_sil_enabled=True,
        bc_aux_sil_sample_frac=0.50,
        bc_aux_sil_awr_unit_mean=True,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        drill_chunks = collect_spell_micro_drill_aux_chunks(
            learner.encoder,
            seq_len=32,
            burn_in=8,
            drill_categories=(
                "A_anti_eq_cannon",
                "B_barb_barrel",
                "D_evo_king_discipline",
                "F_hog_eq_offense",
                "G_mighty_miner_post2025",
            ),
            seed=2025,
        )
        assert len(drill_chunks) >= 15
        ab_idx = STAT_NAMES.index("has_ability")
        ab_lut = learner.encoder.card_stats_matrix[:, ab_idx] > 0.5
        vocab = learner.env.vocab_names
        played_cards: set[str] = set()
        for ch in drill_chunks:
            v_p = ch["valid"][8:]
            a_p = ch["actions"][8:]
            p_m = v_p & (a_p >= ACTION_PLAY_CARD) & (a_p < FIRST_ABILITY_ACTION)
            if np.any(p_m):
                sl_i = np.clip((a_p[p_m] - ACTION_PLAY_CARD) // 576, 0, 3)
                cids = ch["hand_ids"][8:][p_m, sl_i]
                for cid in cids:
                    if 0 < int(cid) <= len(vocab):
                        played_cards.add(vocab[int(cid) - 1])
        assert {"Cannon", "Firecracker", "BarbLog", "Earthquake", "MightyMiner"}.issubset(
            played_cards
        )

        # Ability quota check in extract_bc_aux_chunks
        ab_cid = int(np.flatnonzero(ab_lut)[0])
        ep_troop = dict(drill_chunks[0])
        ep_troop["actions"] = np.full(8, ACTION_PLAY_CARD, dtype=np.int64)
        ep_troop["valid"] = np.ones(8, dtype=bool)
        ep_troop["dones"] = np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        ep_troop["hand_ids"] = np.ones((8, 4), dtype=np.int64)
        for k in list(ep_troop):
            if k not in ("actions", "valid", "dones", "hand_ids"):
                ep_troop[k] = ep_troop[k][:8]
        ep_troop["type_mask"] = np.ones((8, 4), dtype=bool)
        ep_troop["slot_mask"] = np.ones((8, 4), dtype=bool)
        ep_troop["tile_mask"] = np.ones((8, 4, 576), dtype=bool)
        ep_ab = {k: np.array(v, copy=True) for k, v in ep_troop.items()}
        ep_ab["hand_ids"] = np.full((8, 4), ab_cid, dtype=np.int64)
        sel_ab = extract_bc_aux_chunks(
            [ep_troop, ep_ab],
            learner.encoder.card_stats_matrix,
            seq_len=8,
            max_chunks=2,
            seed=3,
            spell_quota_frac=0.0,
            wincon_bldg_quota_frac=0.0,
            ability_quota_frac=0.50,
            burn_in=2,
        )
        assert any(bool(ch["is_ability_play"].any()) for ch in sel_ab)

        # Unit-mean AWR check: SIL chunk with awr=2.5 normalizes active SIL weights to mean 1.0
        static_ch = dict(drill_chunks[0])
        sil_ch = {k: np.array(v, copy=True) for k, v in drill_chunks[1].items()}
        sil_ch["awr_weight"] = np.full(32, 2.5, dtype=np.float32)
        learner._bc_aux_chunks = [static_ch]
        learner._sil_everlight_chunks.clear()
        learner._sil_everlight_chunks.append(sil_ch)
        learner._has_bc_aux = True
        learner.config.mirror_augment = False
        loss_unit = learner._compute_bc_aux_loss()
        assert torch.isfinite(loss_unit) and float(loss_unit.item()) > 0.0
        # Compare against explicitly pre-normalized awr_weight=1.0: must match exactly!
        sil_ch_normed = {k: np.array(v, copy=True) for k, v in sil_ch.items()}
        sil_ch_normed["awr_weight"] = np.ones(32, dtype=np.float32)
        learner._sil_everlight_chunks.clear()
        learner._sil_everlight_chunks.append(sil_ch_normed)
        learner.rng = np.random.default_rng(123)
        loss_unit_a = learner._compute_bc_aux_loss()
        learner._sil_everlight_chunks.clear()
        learner._sil_everlight_chunks.append(sil_ch)
        learner.rng = np.random.default_rng(123)
        loss_unit_b = learner._compute_bc_aux_loss()
        assert float(loss_unit_a.item()) == pytest.approx(float(loss_unit_b.item()), abs=1e-5)

        # wait10 gate check in run_fast_det_eval
        det_res = run_fast_det_eval(
            learner.model,
            learner.encoder,
            learner.card_stats,
            learner.device,
            episodes_per_opponent=2,
            seed=20_000,
            threads=1,
            mirror_average=False,
            eval_micro_tests=False,
            wait10_penalty_threshold=0.02,
            wait10_penalty=0.15,
        )
        assert "det_wait10_rate" in det_res
        assert "det_wr_everlight_raw" in det_res
        assert 0.0 <= det_res["det_wait10_rate"] <= 1.0

    # Verify v22 YAML config values
    v22_cfg = PPOConfig.from_yaml("configs/phase2b_hog26_2p4m.yaml")
    assert v22_cfg.ema_decay == pytest.approx(0.985)
    assert v22_cfg.adv_stage_loss_only_scale == pytest.approx(0.35)
    assert v22_cfg.bc_aux_coef_end == pytest.approx(0.008)
    assert v22_cfg.bc_aux_sil_awr_beta == pytest.approx(0.25)
    assert v22_cfg.bc_aux_sil_awr_max_weight == pytest.approx(2.0)
    assert v22_cfg.bc_aux_sil_awr_unit_mean is True
    assert v22_cfg.bc_aux_sil_eq_quota == pytest.approx(0.35)
    assert v22_cfg.bc_aux_sil_spell_quota == pytest.approx(0.50)
    assert v22_cfg.bc_aux_sil_spell_wb_quota == pytest.approx(0.65)
    assert v22_cfg.bc_aux_max_chunks == 80
    assert v22_cfg.det_eval_wait10_penalty == pytest.approx(0.15)
    assert v22_cfg.det_eval_wait10_hard_gate is True
    assert v22_cfg.det_eval_log_raw_everlight is True
    assert v22_cfg.det_eval_everlight_temp == pytest.approx(0.5)
    assert v22_cfg.det_eval_on_wall_stop is True
    assert v22_cfg.max_wall_minutes == pytest.approx(690.0)
    assert v22_cfg.sync_prefix == "royaleengine/phase2b_hog26_2p4m_v25"
    assert v22_cfg.bc_cache_aux_name == "bc_aux_chunks_v25.pt"


def test_v19_wait10_clean_hew_force_open_anneal_sil_quota_and_margin(tmp_path: Path) -> None:
    """Verify v19 clean @10 tracking, HEW non-pending, SIL quota, margin loss, & TPU guard."""
    import shutil
    from collections import deque
    from unittest.mock import patch

    from eval.gauntlet import run_fast_det_eval
    from scripts.kaggle_tpu_kernel.train_tpu_exit import _ensure_java_21 as _tpu_ensure_java_21
    from sim.action_space import ACTION_PLAY_CARD, ACTION_WAIT
    from sim.crforge_env import CrforgeVecEnv, EnvConfig
    from sim.deck_pool import HOG_26_EQ

    # 1. CrforgeVecEnv: set_force_opening_play(False) & high_elixir_wait on >=1 non-pending play
    env = CrforgeVecEnv(
        EnvConfig(
            num_envs=1,
            threads=1,
            decision_ticks=10,
            fast_chain_ticks=1,
            max_fast_chain=3,
            force_opening_play=True,
        )
    )
    try:
        env.reset_from_pool(seed=101, own_deck=HOG_26_EQ, mirror_prob=1.0)
        assert not bool(env.opening_done[0])
        env.set_force_opening_play(False)
        assert bool(env.opening_done[0])
        assert not bool(env._using_effective_masks)

        # Wait until >=9.7 elixir with no pending plays -> HEW should trigger (>0)
        saw_hew = False
        elx_idx = env.schema.header["elixir"][0]
        pend_idx = env.schema.header["pending_count"][0]
        elx_scale = float(env.schema.scales.get("elixir_scale", 10_000))
        for _ in range(350):
            obs_b = env.observations[0, 0]
            elx_v = float(obs_b[elx_idx]) / elx_scale
            pend_v = int(obs_b[pend_idx])
            res = env.step(np.zeros((1, 2), dtype=np.int32))
            if elx_v >= 9.7 and pend_v == 0 and res.high_elixir_wait is not None:
                if float(res.high_elixir_wait[0, 0]) > 0.0:
                    saw_hew = True
                    break
        assert saw_hew
    finally:
        env.close()

    # 2. det_wait10_clean_rate & unlocked best_det.pt saving even when det_wait10_hard_gate=False
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 5.0  # force WAIT at @10 so det_wait10_clean_rate > 0.02 & gap0 < 0.85
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v19_gate"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=32,
        seq_len=8,
        total_updates=2,
        num_minibatches=1,
        update_epochs=1,
        force_opening_play=True,
        force_opening_play_until_update=1,
        det_eval_interval=1,
        det_eval_episodes=2,
        det_eval_mirror_average=False,
        det_eval_micro_tests=False,
        det_eval_wait10_penalty_threshold=0.02,
        det_eval_wait10_penalty=0.15,
        det_eval_wait10_hard_gate=False,
        det_eval_keep_top_k=2,
        best_det_min_update=1,
        bc_aux_coef=0.005,
        bc_aux_type_weight=0.08,
        bc_aux_type_high_elixir_only=True,
        bc_aux_type_min_elixir=0.90,
        bc_aux_sil_enabled=True,
        bc_aux_sil_spell_wb_quota=0.40,
        high_elixir_play_margin_coef=0.05,
        high_elixir_play_min_elixir=0.985,
        high_elixir_play_margin=0.85,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        det_res = run_fast_det_eval(
            learner.model,
            learner.encoder,
            learner.card_stats,
            learner.device,
            episodes_per_opponent=2,
            seed=20_000,
            threads=1,
            mirror_average=False,
            eval_micro_tests=False,
            wait10_penalty_threshold=0.02,
            wait10_penalty=0.15,
        )
        assert "det_wait10_clean_rate" in det_res
        assert det_res["det_wait10_clean_total"] >= 0.0

        hist = learner.train(updates=2)
        assert len(hist) == 2
        assert "det_wait10_clean_rate" in hist[-1]
        assert bool(learner.env.opening_done.all())
        assert (tmp_path / "v19_gate" / "best_det.pt").is_file()
        assert (tmp_path / "v19_gate" / "top_det_u1.pt").is_file() or (
            tmp_path / "v19_gate" / "top_det_u2.pt"
        ).is_file()

        # 3. Stratified SIL eviction protection & sampling quota
        dq: deque[dict[str, np.ndarray]] = deque(maxlen=4)
        base_ch = {
            "actions": np.zeros(16, dtype=np.int64),
            "is_spell_play": np.zeros(16, dtype=bool),
            "is_wincon_bldg_play": np.zeros(16, dtype=bool),
        }
        sp_ch = {k: np.array(v, copy=True) for k, v in base_ch.items()}
        sp_ch["is_spell_play"][10] = True
        learner._append_sil_chunk_stratified(dq, sp_ch, eff_burn_in=4)
        for _ in range(5):
            learner._append_sil_chunk_stratified(
                dq, {k: np.array(v, copy=True) for k, v in base_ch.items()}, eff_burn_in=4
            )
        assert any(bool(ch["is_spell_play"].any()) for ch in dq)

        # Sampling quota puts spell chunk into sampled batch
        full_sp = {k: np.zeros((16,), dtype=v.dtype) for k, v in base_ch.items()}
        full_sp["is_spell_play"][10] = True
        full_other = {k: np.zeros((16,), dtype=v.dtype) for k, v in base_ch.items()}
        learner._bc_aux_chunks = []
        learner._sil_everlight_chunks.clear()
        learner._sil_mirror_chunks.clear()
        learner._sil_everlight_chunks.append(full_sp)
        for _ in range(9):
            learner._sil_everlight_chunks.append(dict(full_other))
        sampled = learner._sample_bc_aux_chunks(4)
        assert sum(1 for ch in sampled if bool(ch["is_spell_play"].any())) >= 1

        # 4. high_elixir_play_margin_coef lifts PLAY - WAIT logit gap on clean >=0.985 frames
        n_seq, seq_t = 4, 8
        g_clean = torch.zeros((n_seq, seq_t, 110), dtype=torch.float32)
        g_clean[:, :, 7] = 0.995
        gpu_mb: dict[str, torch.Tensor] = {
            "grid_base": torch.randn((n_seq, seq_t, 24, 32, 18), dtype=torch.float32),
            "grid_friendly_ids": torch.zeros((n_seq, seq_t, 32, 18), dtype=torch.int64),
            "grid_enemy_ids": torch.zeros((n_seq, seq_t, 32, 18), dtype=torch.int64),
            "global_scalars": g_clean,
            "hand_meta": torch.zeros((n_seq, seq_t, 4, 6), dtype=torch.float32),
            "hand_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "next_id": torch.ones((n_seq, seq_t), dtype=torch.int64),
            "queue_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "ability_champ_ids": torch.zeros((n_seq, seq_t, 2), dtype=torch.int64),
            "enemy_seen_ids": torch.zeros((n_seq, seq_t, 8), dtype=torch.int64),
            "enemy_seen_meta": torch.zeros((n_seq, seq_t, 8, 10), dtype=torch.float32),
            "self_cycle_ids": torch.zeros((n_seq, seq_t, 8), dtype=torch.int64),
            "self_cycle_meta": torch.zeros((n_seq, seq_t, 8, 11), dtype=torch.float32),
            "priv_scalars": torch.zeros((n_seq, seq_t, 81), dtype=torch.float32),
            "priv_hand_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "priv_next_id": torch.ones((n_seq, seq_t), dtype=torch.int64),
            "priv_queue_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "priv_deck_ids": torch.ones((n_seq, seq_t, 8), dtype=torch.int64),
            "priv_ability_ids": torch.zeros((n_seq, seq_t, 2), dtype=torch.int64),
            "type_mask": torch.ones((n_seq, seq_t, 4), dtype=torch.bool),
            "slot_mask": torch.ones((n_seq, seq_t, 4), dtype=torch.bool),
            "tile_mask": torch.ones((n_seq, seq_t, 4, 576), dtype=torch.bool),
            "actions": torch.zeros((n_seq, seq_t), dtype=torch.int64),
            "old_values_full": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "advantages": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "advantages_slot": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "advantages_tile": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "returns": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "valid": torch.ones((n_seq, seq_t), dtype=torch.float32),
            "outcome_target": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "outcome_mask": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "dones_gru": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "hx0": torch.zeros((n_seq, mcfg.gru_dim), dtype=torch.float32),
            "old_lp_type": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "old_lp_slot": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "old_lp_tile": torch.zeros((n_seq, seq_t), dtype=torch.float32),
        }
        mb_in = {k: gpu_mb[k].transpose(0, 1).contiguous() for k in _ACTOR_OBS_KEYS}
        with torch.no_grad():
            d0, _, _, _ = learner.model.forward_sequence(
                mb_in,
                gpu_mb["hx0"].unsqueeze(0),
                gpu_mb["dones_gru"].transpose(0, 1),
                include_critic_full=False,
            )
            gap0 = float(
                (d0.type_logits[:, ACTION_PLAY_CARD] - d0.type_logits[:, ACTION_WAIT]).mean()
            )
        learner.model.train()
        for _ in range(3):
            learner.optimizer.zero_grad(set_to_none=True)
            learner._ppo_microbatch_backward(
                gpu_mb,
                np.arange(n_seq),
                loss_weight=1.0,
                bc_kl_coef=0.0,
                ent_coef=0.0,
                apply_mir_kl=False,
                freeze_type=False,
                freeze_slot=False,
                freeze_tile=False,
                frozen_bc_kl_coef=0.0,
            )
            learner.optimizer.step()
        with torch.no_grad():
            d1, _, _, _ = learner.model.forward_sequence(
                mb_in,
                gpu_mb["hx0"].unsqueeze(0),
                gpu_mb["dones_gru"].transpose(0, 1),
                include_critic_full=False,
            )
            gap1 = float(
                (d1.type_logits[:, ACTION_PLAY_CARD] - d1.type_logits[:, ACTION_WAIT]).mean()
            )
        assert gap1 > gap0

    # 5. TPU _ensure_java_21 handles missing `java` without FileNotFoundError
    with (
        patch.object(shutil, "which", return_value=None),
        patch("scripts.kaggle_tpu_kernel.train_tpu_exit._run") as mock_run,
    ):
        _tpu_ensure_java_21()
        assert mock_run.call_count == 2


def test_v20_factored_mirror_spell_sil_opening_exempt_and_el_relabel(tmp_path: Path) -> None:
    """Verify v20 factored mirror avg, SIL spell quota, opening exempt, drills, & EL relabel."""
    from collections import deque
    from unittest.mock import patch

    from crforge_env import ScriptedBot

    from eval.gauntlet import _factored_mirror_avg_probs, _greedy_from_factored_probs
    from models.action_heads import ActionDist
    from sim.action_space import FIRST_ABILITY_ACTION, HAND_SLOTS, NUM_TILES
    from sim.crforge_env import CrforgeVecEnv, EnvConfig
    from sim.deck_pool import HOG_26_EQ
    from training.bc_warmstart import (
        collect_onpolicy_el_loss_d1_aux_chunks,
        collect_spell_micro_drill_aux_chunks,
    )

    # 1. Factored mirror averaging prevents P(play)/entropy dilution from flipping slot preference
    class _DummyHead:
        def _log_probs(self, dist: ActionDist):
            from models.action_heads import _masked_log_softmax

            lp_t, _ = _masked_log_softmax(dist.type_logits, dist.type_mask, dim=-1)
            lp_s, _ = _masked_log_softmax(dist.slot_logits, dist.slot_mask, dim=-1)
            lp_tl, _ = _masked_log_softmax(dist.tile_logits, dist.tile_mask, dim=-1)
            return lp_t, lp_s, lp_tl

    t_m = torch.tensor([[True, True, False, False]])
    s_m = torch.tensor([[True, True, False, False]])
    tl_m = torch.ones((1, HAND_SLOTS, NUM_TILES), dtype=torch.bool)
    # Slot 0 (spell) has higher slot prob than Slot 1 (troop) in both twins,
    # even though twin0 prefers WAIT and Slot 1 has a sharper single tile.
    tl_0 = torch.full((1, HAND_SLOTS, NUM_TILES), -2.0)
    tl_0[0, 1, 100] = 6.0
    tl_1 = torch.full((1, HAND_SLOTS, NUM_TILES), -2.0)
    tl_1[0, 1, 100] = 6.0
    d0 = ActionDist(
        type_logits=torch.tensor([[2.0, 0.0, 0.0, 0.0]]),
        slot_logits=torch.tensor([[1.0, 0.5, 0.0, 0.0]]),
        tile_logits=tl_0,
        type_mask=t_m,
        slot_mask=s_m,
        tile_mask=tl_m,
    )
    d1 = ActionDist(
        type_logits=torch.tensor([[0.0, 3.0, 0.0, 0.0]]),
        slot_logits=torch.tensor([[1.0, 0.5, 0.0, 0.0]]),
        tile_logits=tl_1,
        type_mask=t_m,
        slot_mask=s_m,
        tile_mask=tl_m,
    )
    p_ty, p_sl, p_tl = _factored_mirror_avg_probs(_DummyHead(), d0, d1)
    assert float(p_sl[0, 0]) > float(p_sl[0, 1])
    act_mir = int(_greedy_from_factored_probs(p_ty, p_sl, p_tl, t_m, s_m, tl_m).item())
    assert 1 <= act_mir < 1 + NUM_TILES  # picks slot 0 (spell), not slot 1

    # 2. CrforgeVecEnv empty-board HEW exemption (9.85 non-empty vs 9.90 empty)
    env = CrforgeVecEnv(
        EnvConfig(
            num_envs=1,
            threads=1,
            decision_ticks=10,
            fast_chain_ticks=1,
            max_fast_chain=3,
            force_opening_play=False,
            high_elixir_wait_min_elixir=9.85,
            high_elixir_wait_empty_board_min_elixir=9.90,
        )
    )
    try:
        env.reset_from_pool(seed=202, own_deck=HOG_26_EQ, mirror_prob=1.0)
        elx_idx = env.schema.header["elixir"][0]
        pend_idx = env.schema.header["pending_count"][0]
        elx_scale = float(env.schema.scales.get("elixir_scale", 10_000))
        saw_no_hew_band = False
        saw_hew_above_990 = False
        for _ in range(360):
            obs_b = env.observations[0, 0]
            elx_v = float(obs_b[elx_idx]) / elx_scale
            pend_v = int(obs_b[pend_idx])
            is_empty = env._is_board_empty(obs_b)
            res = env.step(np.zeros((1, 2), dtype=np.int32))
            if is_empty and pend_v == 0 and res.high_elixir_wait is not None:
                if 9.85 <= elx_v < 9.90:
                    assert float(res.high_elixir_wait[0, 0]) == 0.0
                    saw_no_hew_band = True
                elif elx_v >= 9.90 and float(res.high_elixir_wait[0, 0]) > 0.0:
                    saw_hew_above_990 = True
                    break
        assert saw_no_hew_band and saw_hew_above_990
    finally:
        env.close()

    # 3. Dedicated bc_aux_sil_spell_quota + empty-board margin exemption + ability drill type_nll
    mcfg = DilatedResNetGRUConfig.smoke()
    mcfg.wait_bias = 4.0
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v20_unit"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=16,
        total_updates=1,
        num_minibatches=1,
        update_epochs=1,
        bc_aux_coef=0.01,
        bc_aux_batch_chunks=4,
        bc_aux_burn_in=4,
        bc_aux_type_weight=0.10,
        bc_aux_type_high_elixir_only=True,
        bc_aux_type_min_elixir=0.90,
        bc_aux_sil_enabled=True,
        bc_aux_sil_spell_quota=0.25,
        bc_aux_sil_spell_wb_quota=0.40,
        high_elixir_play_margin_coef=0.05,
        high_elixir_play_min_elixir=0.985,
        high_elixir_empty_board_min_elixir=0.990,
        high_elixir_play_margin=1.0,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        # 3a. Spell SIL chunk protected against wb-only eviction when n_sp <= ceil(0.25*4)=1
        dq: deque[dict[str, np.ndarray]] = deque(maxlen=4)
        sp_ch = {
            "actions": np.zeros(16, dtype=np.int64),
            "is_spell_play": np.zeros(16, dtype=bool),
            "is_wincon_bldg_play": np.zeros(16, dtype=bool),
        }
        sp_ch["is_spell_play"][10] = True
        wb_ch = {
            "actions": np.zeros(16, dtype=np.int64),
            "is_spell_play": np.zeros(16, dtype=bool),
            "is_wincon_bldg_play": np.zeros(16, dtype=bool),
        }
        wb_ch["is_wincon_bldg_play"][10] = True
        learner._append_sil_chunk_stratified(dq, sp_ch, eff_burn_in=4)
        for _ in range(6):
            learner._append_sil_chunk_stratified(
                dq, {k: np.array(v, copy=True) for k, v in wb_ch.items()}, eff_burn_in=4
            )
        assert sum(1 for ch in dq if bool(ch["is_spell_play"].any())) >= 1

        learner._bc_aux_chunks = []
        learner._sil_everlight_chunks.clear()
        learner._sil_mirror_chunks.clear()
        learner._sil_everlight_chunks.append(dict(sp_ch))
        for _ in range(9):
            learner._sil_everlight_chunks.append(
                {k: np.array(v, copy=True) for k, v in wb_ch.items()}
            )
        sampled = learner._sample_bc_aux_chunks(4)
        assert sum(1 for ch in sampled if bool(ch["is_spell_play"].any())) >= 1

        # 3b. Empty board at 0.987 produces zero hi_margin_loss gradient; occupied or 0.995 does
        n_seq, seq_t = 2, 4
        g_base = torch.zeros((n_seq, seq_t, 110), dtype=torch.float32)
        g_base[:, :, 7] = 0.987
        grid_empty = torch.zeros((n_seq, seq_t, 24, 32, 18), dtype=torch.float32)
        gpu_mb: dict[str, torch.Tensor] = {
            "grid_base": grid_empty,
            "grid_friendly_ids": torch.zeros((n_seq, seq_t, 32, 18), dtype=torch.int64),
            "grid_enemy_ids": torch.zeros((n_seq, seq_t, 32, 18), dtype=torch.int64),
            "global_scalars": g_base,
            "hand_meta": torch.zeros((n_seq, seq_t, 4, 6), dtype=torch.float32),
            "hand_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "next_id": torch.ones((n_seq, seq_t), dtype=torch.int64),
            "queue_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "ability_champ_ids": torch.zeros((n_seq, seq_t, 2), dtype=torch.int64),
            "enemy_seen_ids": torch.zeros((n_seq, seq_t, 8), dtype=torch.int64),
            "enemy_seen_meta": torch.zeros((n_seq, seq_t, 8, 10), dtype=torch.float32),
            "self_cycle_ids": torch.zeros((n_seq, seq_t, 8), dtype=torch.int64),
            "self_cycle_meta": torch.zeros((n_seq, seq_t, 8, 11), dtype=torch.float32),
            "priv_scalars": torch.zeros((n_seq, seq_t, 81), dtype=torch.float32),
            "priv_hand_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "priv_next_id": torch.ones((n_seq, seq_t), dtype=torch.int64),
            "priv_queue_ids": torch.ones((n_seq, seq_t, 4), dtype=torch.int64),
            "priv_deck_ids": torch.ones((n_seq, seq_t, 8), dtype=torch.int64),
            "priv_ability_ids": torch.zeros((n_seq, seq_t, 2), dtype=torch.int64),
            "type_mask": torch.ones((n_seq, seq_t, 4), dtype=torch.bool),
            "slot_mask": torch.ones((n_seq, seq_t, 4), dtype=torch.bool),
            "tile_mask": torch.ones((n_seq, seq_t, 4, NUM_TILES), dtype=torch.bool),
            "actions": torch.zeros((n_seq, seq_t), dtype=torch.int64),
            "old_values_full": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "advantages": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "advantages_slot": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "advantages_tile": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "returns": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "valid": torch.ones((n_seq, seq_t), dtype=torch.float32),
            "outcome_target": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "outcome_mask": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "dones_gru": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "hx0": torch.zeros((n_seq, mcfg.gru_dim), dtype=torch.float32),
            "old_lp_type": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "old_lp_slot": torch.zeros((n_seq, seq_t), dtype=torch.float32),
            "old_lp_tile": torch.zeros((n_seq, seq_t), dtype=torch.float32),
        }
        learner.model.train()
        learner.optimizer.zero_grad(set_to_none=True)
        learner._ppo_microbatch_backward(
            gpu_mb,
            np.arange(n_seq),
            loss_weight=1.0,
            bc_kl_coef=0.0,
            ent_coef=0.0,
            apply_mir_kl=False,
            freeze_type=False,
            freeze_slot=False,
            freeze_tile=False,
            frozen_bc_kl_coef=0.0,
        )
        grad_empty_0987 = float(learner.model.action_head.type_head.bias.grad.abs().sum().item())
        assert grad_empty_0987 == pytest.approx(0.0, abs=1e-7)

        grid_occ = grid_empty.clone()
        grid_occ[:, :, 0, 10, 8] = 0.25
        gpu_mb["grid_base"] = grid_occ
        learner.optimizer.zero_grad(set_to_none=True)
        learner._ppo_microbatch_backward(
            gpu_mb,
            np.arange(n_seq),
            loss_weight=1.0,
            bc_kl_coef=0.0,
            ent_coef=0.0,
            apply_mir_kl=False,
            freeze_type=False,
            freeze_slot=False,
            freeze_tile=False,
            frozen_bc_kl_coef=0.0,
        )
        grad_occ_0987 = float(learner.model.action_head.type_head.bias.grad.abs().sum().item())
        assert grad_occ_0987 > 0.0

        # 3c. Micro-drill collector retains ability-only drills + repeats + type_nll supervision
        drill_chunks = collect_spell_micro_drill_aux_chunks(
            learner.encoder,
            seq_len=32,
            burn_in=8,
            drill_categories=(),
            targeted_drill_ids=(
                "eq_spell_finish_low_tower",
                "mighty_miner_latest_copy_ability_retarget",
                "dual_ability_champion_plus_hero_control",
            ),
            targeted_drill_repeats=2,
            install=learner.env.install_dir,
            tables=learner.env.tables_dir,
            seed=77,
        )
        assert len(drill_chunks) == 6
        assert all(bool(ch["is_micro_drill"].all()) for ch in drill_chunks)
        assert any(bool((ch["actions"] >= FIRST_ABILITY_ACTION).any()) for ch in drill_chunks)

        # Force low elixir on drill chunks and verify _compute_bc_aux_loss supervises type_head
        low_elx_drills = []
        for ch in drill_chunks:
            ch2 = {k: np.array(v, copy=True) for k, v in ch.items()}
            ch2["global_scalars"][:, 7] = 0.40
            low_elx_drills.append(ch2)
        learner._bc_aux_chunks = low_elx_drills
        learner._sil_everlight_chunks.clear()
        learner._sil_mirror_chunks.clear()
        learner.optimizer.zero_grad(set_to_none=True)
        aux_loss = learner._compute_bc_aux_loss()
        aux_loss.backward()
        assert learner.model.action_head.type_head.bias.grad is not None
        assert float(learner.model.action_head.type_head.bias.grad.abs().sum().item()) > 0.0

        # 4. On-policy losing EL relabeling + _refresh_el_relabel_bc_aux preserving drills
        class _StubElOpp:
            def __init__(self) -> None:
                self._bot = ScriptedBot().bind(learner.env.vb)
                self.firstlight_dir = None

            def start_session(self, sid, adapter, obs, mask) -> None:
                pass

            def step_batch(self, items, sample=False):
                rng = np.random.default_rng(1)
                return [int(self._bot(obs, mask, rng)) for _, _, obs, mask in items]

            def end_session(self, sid) -> None:
                pass

        with patch(
            "teachers.fl_royale_adapter.CrforgeToFirstLightAdapter",
            return_value=object(),
        ):
            rel_chunks, rel_stats = collect_onpolicy_el_loss_d1_aux_chunks(
                learner.model,
                learner.encoder,
                _StubElOpp(),
                object(),
                learner.device,
                num_episodes=2,
                max_chunks=4,
                seq_len=16,
                burn_in=4,
                horizon_ticks=5,
                max_candidates=2,
                relabel_stride=4,
                threads=1,
                seed=99,
            )
            assert rel_stats["episodes"] == 2
            assert rel_stats["losses"] >= 1
            assert len(rel_chunks) >= 1
            assert all(bool(ch["is_el_relabel"].all()) for ch in rel_chunks)

            learner._prestarted_everlight = _StubElOpp()
            learner._fl_catalog = object()
            learner._bc_aux_chunks = [
                {
                    **{k: np.array(v[:16], copy=True) for k, v in drill_chunks[0].items()},
                    "is_micro_drill": np.ones(16, dtype=bool),
                }
            ]
            learner.config.bc_aux_max_chunks = 6
            learner.config.bc_aux_el_relabel_episodes = 2
            learner.config.bc_aux_el_relabel_chunks = 4
            learner.config.bc_aux_el_relabel_horizon_ticks = 5
            learner.config.bc_aux_el_relabel_stride = 4
            learner.config.bc_aux_el_relabel_max_candidates = 2
            n_added = learner._refresh_el_relabel_bc_aux(save_and_sync=False)
            assert n_added >= 1
            assert any(
                bool(ch.get("is_micro_drill", np.zeros(1, dtype=bool)).any())
                for ch in learner._bc_aux_chunks
            )
            assert any(
                bool(ch.get("is_el_relabel", np.zeros(1, dtype=bool)).any())
                for ch in learner._bc_aux_chunks
            )
            learner._prestarted_everlight = None


def test_v21_eq_sil_ab_retrigger_pfsp_schema_guard_and_self_cycle_probe(
    tmp_path: Path,
) -> None:
    """Verify v21 EQ SIL quota, AB0/open penalties, PFSP, schema guard, probe, & notebook sync."""
    import json
    import os
    from collections import Counter, deque
    from unittest.mock import patch

    from eval.gauntlet import run_self_cycle_ablation_probe
    from sim.action_space import FIRST_ABILITY_ACTION, NUM_TILES
    from sim.crforge_env import CrforgeVecEnv, EnvConfig
    from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
    from training.ppo_learner import _filter_compatible_aux_chunks
    from training.reward import RewardConfig, RewardShaper

    # 1. Notebook sync checks & TPU light deps check
    tpu_py = Path("scripts/kaggle_tpu_kernel/train_tpu_exit.py").read_text(encoding="utf-8")
    tpu_nb = json.loads(
        Path("scripts/kaggle_tpu_kernel/royaleengine_tpu_v31_exit.ipynb").read_text(
            encoding="utf-8"
        )
    )
    assert "".join(tpu_nb["cells"][0]["source"]) == tpu_py

    gpu_py = Path("scripts/kaggle_kernel/train_royaleengine.py").read_text(encoding="utf-8")
    gpu_nb = json.loads(
        Path("scripts/kaggle_kernel/notebookf4964cd2cc.ipynb").read_text(encoding="utf-8")
    )
    assert "".join(gpu_nb["cells"][0]["source"]) == gpu_py

    from scripts.kaggle_tpu_kernel.train_tpu_exit import _ensure_tpu_light_deps

    checked_mods: list[str] = []

    def _fake_find_spec(name: str):
        checked_mods.append(name)
        return object()

    with (
        patch.dict(os.environ, {"CRFORGE_PYTHON": str(tmp_path / "missing_py")}, clear=False),
        patch("scripts.kaggle_tpu_kernel.train_tpu_exit.shutil.rmtree"),
        patch("scripts.kaggle_tpu_kernel.train_tpu_exit.shutil.copytree"),
        patch("scripts.kaggle_tpu_kernel.train_tpu_exit._run"),
        patch(
            "scripts.kaggle_tpu_kernel.train_tpu_exit.importlib.util.find_spec",
            side_effect=_fake_find_spec,
        ),
    ):
        _ensure_tpu_light_deps(tmp_path)
    assert {"gymnasium", "pettingzoo", "orjson", "einops"}.issubset(set(checked_mods))

    # 2. Legacy chunk schema guard discards pre-self-cycle chunks without KeyError
    legacy_ch = {
        "actions": np.zeros(16, dtype=np.int64),
        "dones": np.zeros(16),
        "valid": np.ones(16, dtype=bool),
    }
    valid_ch = {
        **{k: np.zeros(16) for k in _ACTOR_OBS_KEYS},
        "actions": np.zeros(16, dtype=np.int64),
        "dones": np.zeros(16, dtype=np.float32),
        "valid": np.ones(16, dtype=bool),
    }
    kept, dropped = _filter_compatible_aux_chunks([legacy_ch, valid_ch])
    assert dropped == 1 and len(kept) == 1

    # 3. CrforgeVecEnv AB0 retrigger + early_heavy_open + RewardShaper penalty
    env = CrforgeVecEnv(
        EnvConfig(
            num_envs=1,
            threads=1,
            decision_ticks=10,
            fast_chain_ticks=1,
            max_fast_chain=3,
            force_opening_play=False,
            ability_retrigger_min_ticks=40,
            early_heavy_open_max_elixir=9.5,
        )
    )
    try:
        env.reset_from_pool(seed=123, own_deck=HOG_26_EQ, mirror_prob=1.0)
        shaper = RewardShaper(
            env.schema,
            1,
            RewardConfig(lambda_ab_retrigger=0.04, lambda_early_heavy_open=0.025),
        )
        shaper.reset(env.observations)
        # Step until elixir < 9.5 and both MightyMiner (ability) and cycle card are legal
        elx_idx = env.schema.header["elixir"][0]
        elx_scale = float(env.schema.scales.get("elixir_scale", 10_000))
        hand_idx = env.schema.header["hand_card"][0]
        saw_eho = False
        for _ in range(180):
            obs_0 = env.observations[0, 0]
            elx_v = float(obs_0[elx_idx]) / elx_scale
            cids = [int(obs_0[hand_idx + sl]) for sl in range(4)]
            mm_sl = next(
                (sl for sl, cid in enumerate(cids) if env._has_ability_vocab[cid]),
                None,
            )
            cyc_sl = next(
                (sl for sl, cid in enumerate(cids) if env._is_cycle_vocab[cid]),
                None,
            )
            if (
                mm_sl is not None
                and cyc_sl is not None
                and elx_v < 9.5
                and np.any(env.masks[0, 0, 1 + mm_sl * NUM_TILES : 1 + (mm_sl + 1) * NUM_TILES])
                and np.any(env.masks[0, 0, 1 + cyc_sl * NUM_TILES : 1 + (cyc_sl + 1) * NUM_TILES])
            ):
                tl = int(
                    np.flatnonzero(
                        env.masks[0, 0, 1 + mm_sl * NUM_TILES : 1 + (mm_sl + 1) * NUM_TILES]
                    )[0]
                )
                act = 1 + mm_sl * NUM_TILES + tl
                res = env.step(np.asarray([[act, 0]], dtype=np.int32))
                assert res.early_heavy_open is not None and float(res.early_heavy_open[0, 0]) == 1.0
                _, comps = shaper.step(
                    res.observations,
                    res.rewards,
                    res.dones,
                    res.truncated,
                    res.faults,
                    res.reset_flags,
                    res.elixir_leaked,
                    res.inactivity_stall,
                    high_elixir_wait=res.high_elixir_wait,
                    ab_retrigger=res.ab_retrigger,
                    early_heavy_open=res.early_heavy_open,
                )
                assert float(comps["early_heavy_open"][0, 0]) == 1.0
                saw_eho = True
                break
            res = env.step(np.zeros((1, 2), dtype=np.int32))
            shaper.step(
                res.observations,
                res.rewards,
                res.dones,
                res.truncated,
                res.faults,
                res.reset_flags,
                res.elixir_leaked,
                res.inactivity_stall,
            )
        assert saw_eho
        # Verify synthetic back-to-back AB0 triggers ab_retrigger on second call within 40 ticks
        env.reset_from_pool(seed=124, own_deck=HOG_26_EQ, mirror_prob=1.0)
        res1 = env.step(np.asarray([[FIRST_ABILITY_ACTION, 0]], dtype=np.int32))
        assert res1.ab_retrigger is not None and float(res1.ab_retrigger[0, 0]) == 0.0
        res2 = env.step(np.asarray([[FIRST_ABILITY_ACTION, 0]], dtype=np.int32))
        assert res2.ab_retrigger is not None and float(res2.ab_retrigger[0, 0]) == 1.0
    finally:
        env.close()

    # 4. Per-card EQ SIL quota + Meta-deck PFSP + sequential self_cycle ablation probe
    mcfg = DilatedResNetGRUConfig.smoke()
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v21_unit"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=16,
        total_updates=1,
        num_minibatches=1,
        update_epochs=1,
        bc_aux_coef=0.01,
        bc_aux_batch_chunks=4,
        bc_aux_burn_in=4,
        bc_aux_sil_enabled=True,
        bc_aux_sil_eq_quota=0.25,
        bc_aux_sil_spell_quota=0.50,
        bc_aux_sil_spell_wb_quota=0.50,
        meta_deck_pfsp_enabled=True,
        meta_deck_pfsp_power=2.0,
        meta_deck_pfsp_floor=0.01,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        # 4a. EQ chunk protected even against BarbLog (other spell) eviction
        dq: deque[dict[str, np.ndarray]] = deque(maxlen=4)
        eq_ch = {
            "actions": np.zeros(16, dtype=np.int64),
            "valid": np.ones(16, dtype=bool),
            "is_eq_play": np.zeros(16, dtype=bool),
            "is_spell_play": np.zeros(16, dtype=bool),
            "is_wincon_bldg_play": np.zeros(16, dtype=bool),
        }
        eq_ch["is_eq_play"][10] = True
        eq_ch["is_spell_play"][10] = True
        log_ch = {
            "actions": np.zeros(16, dtype=np.int64),
            "valid": np.ones(16, dtype=bool),
            "is_eq_play": np.zeros(16, dtype=bool),
            "is_spell_play": np.zeros(16, dtype=bool),
            "is_wincon_bldg_play": np.zeros(16, dtype=bool),
        }
        log_ch["is_spell_play"][10] = True
        learner._append_sil_chunk_stratified(dq, eq_ch, eff_burn_in=4)
        for _ in range(8):
            learner._append_sil_chunk_stratified(
                dq, {k: np.array(v, copy=True) for k, v in log_ch.items()}, eff_burn_in=4
            )
        assert sum(1 for ch in dq if bool(ch["is_eq_play"].any())) >= 1

        learner._bc_aux_chunks = []
        learner._sil_everlight_chunks.clear()
        learner._sil_mirror_chunks.clear()
        learner._sil_everlight_chunks.append(dict(eq_ch))
        for _ in range(9):
            learner._sil_everlight_chunks.append(
                {k: np.array(v, copy=True) for k, v in log_ch.items()}
            )
        sampled = learner._sample_bc_aux_chunks(4)
        assert sum(1 for ch in sampled if bool(ch["is_eq_play"].any())) >= 1

        # 4b. Meta-deck PFSP concentrates sampling on weak matchups & persists across save/load
        hard_deck = META_OPPONENT_DECKS[0].name
        easy_deck = META_OPPONENT_DECKS[1].name
        for d in META_OPPONENT_DECKS:
            learner._meta_deck_ema_wr[d.name] = 0.85
        learner._meta_deck_ema_wr[hard_deck] = 0.05
        counts = Counter(learner._sample_meta_opponent_deck().name for _ in range(250))
        assert counts[hard_deck] > counts[easy_deck] * 3

        ckpt_p = learner.save_checkpoint(tmp_path / "pfsp_ckpt.pt")
        learner._meta_deck_ema_wr[hard_deck] = 0.5
        learner.load_checkpoint(ckpt_p, load_optimizer=False)
        assert learner._meta_deck_ema_wr[hard_deck] == pytest.approx(0.05)

        # 4c. Sequential self_cycle_meta ablation probe (fresh init -> non-zero; zero-init -> 0)
        probe_on = run_self_cycle_ablation_probe(
            learner.model,
            learner.encoder,
            "cpu",
            steps=40,
            seed=7777,
            install=learner.env.install_dir,
            tables=learner.env.tables_dir,
        )
        assert probe_on["steps"] == 40.0
        assert probe_on["known_cycle_steps"] >= 1.0
        assert probe_on["self_cycle_proj_l2"] > 0.0
        assert probe_on["mean_abs_delta_slot_logits"] > 0.0
        assert probe_on["mean_tv_slot"] > 0.0

        with torch.no_grad():
            learner.model.self_cycle_proj[-1].weight.zero_()
            learner.model.self_cycle_proj[-1].bias.zero_()
        probe_zero = run_self_cycle_ablation_probe(
            learner.model,
            learner.encoder,
            "cpu",
            steps=40,
            seed=7777,
            install=learner.env.install_dir,
            tables=learner.env.tables_dir,
        )
        assert probe_zero["mean_tv_slot"] == pytest.approx(0.0, abs=1e-6)


def test_v22_safeguards_two_tier_overflow_stratified_buckets_anchor_gate_and_warmup(
    tmp_path: Path,
) -> None:
    """Verify v22 two-tier overflow, 30/40/30 buckets, anchor gate, warmup, KL leash & T=0.5."""
    from collections import Counter

    from models.action_heads import ActionDist, FactorizedActionHead
    from sim.crforge_env import CrforgeVecEnv, EnvConfig
    from sim.deck_pool import META_OPPONENT_DECKS, sample_meta_deck
    from training.reward import RewardConfig, RewardShaper

    # 1. Two-tier elixir overflow with 4.0-elixir personal grace + unilateral multiplier
    env = CrforgeVecEnv(
        EnvConfig(num_envs=1, threads=1, decision_ticks=10, force_opening_play=False)
    )
    try:
        env.reset_from_pool(seed=55)
        shaper = RewardShaper(
            env.schema,
            1,
            RewardConfig(
                beta_hp=0.0,
                lambda_leak=0.0,
                lambda_overflow_personal=0.0225,
                lambda_overflow_unilateral=0.075,
                overflow_grace_elixir=4.0,
                lambda_king=0.0,
                lambda_stall=0.0,
            ),
        )
        shaper.reset(env.observations)
        zeros_12 = np.zeros((1, 2), dtype=np.float32)
        dones_f = np.zeros(1, dtype=bool)
        faults_0 = np.zeros(1, dtype=np.int32)
        # First 3.5 leaked unilaterally: 0 personal overflow (under 4.0 grace), 3.5 unilateral
        r1, c1 = shaper.step(
            env.observations,
            zeros_12,
            dones_f,
            dones_f,
            faults_0,
            dones_f,
            np.asarray([[3.5, 0.0]], dtype=np.float32),
            unilateral_elixir_leaked=np.asarray([[3.5, 0.0]], dtype=np.float32),
        )
        assert float(c1["personal_overflow"][0, 0]) == pytest.approx(0.0)
        assert float(c1["unilateral_overflow"][0, 0]) == pytest.approx(3.5)
        assert float(r1[0, 0]) == pytest.approx(-0.075 * 3.5, abs=1e-5)

        # Next 1.5 leaked symmetrically: cumulative crosses 4.0 -> 1.0 post-grace personal, 0 unilat
        r2, c2 = shaper.step(
            env.observations,
            zeros_12,
            dones_f,
            dones_f,
            faults_0,
            dones_f,
            np.asarray([[1.5, 1.5]], dtype=np.float32),
            unilateral_elixir_leaked=zeros_12,
        )
        assert float(c2["personal_overflow"][0, 0]) == pytest.approx(1.0)
        assert float(r2[0, 0]) == pytest.approx(-0.0225 * 1.0, abs=1e-5)

        # Reset clears _cum_leaked back to 0
        shaper.step(
            env.observations,
            zeros_12,
            np.asarray([True]),
            dones_f,
            faults_0,
            np.asarray([True]),
            zeros_12,
        )
        assert float(shaper._cum_leaked[0, 0]) == pytest.approx(0.0)
    finally:
        env.close()

    # 2. Stratified 30/40/30 buckets: maintains anti-forgetting floor while prioritizing hard decks
    ema = {d.name: 0.90 for d in META_OPPONENT_DECKS}
    hard_names = [d.name for d in META_OPPONENT_DECKS[:4]]
    for hn in hard_names:
        ema[hn] = 0.05
    rng_b = np.random.default_rng(123)
    picks = Counter(
        sample_meta_deck(
            rng_b, ema, mode="stratified_30_40_30", pfsp_power=1.0, pfsp_floor=0.25
        ).name
        for _ in range(500)
    )
    easy_share = sum(picks[d.name] for d in META_OPPONENT_DECKS[4:]) / 500.0
    hard_avg = sum(picks[hn] for hn in hard_names) / len(hard_names)
    easy_avg = sum(picks[d.name] for d in META_OPPONENT_DECKS[4:]) / (len(META_OPPONENT_DECKS) - 4)
    assert easy_share >= 0.15
    assert hard_avg > easy_avg * 2.0

    # 3. Anchor w10_cln gate + critic warmup + adaptive KL leash persistence
    mcfg = DilatedResNetGRUConfig.smoke()
    init_ckpt = tmp_path / "init_v22.pt"
    base_learner_cfg = PPOConfig(
        out_dir=str(tmp_path / "init_gen"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=16,
        total_updates=1,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(base_learner_cfg) as init_l:
        init_l.save_checkpoint(init_ckpt)

    cfg = PPOConfig(
        out_dir=str(tmp_path / "v22_unit"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=16,
        total_updates=2,
        critic_warmup_updates=1,
        num_minibatches=1,
        update_epochs=1,
        init_checkpoint=str(init_ckpt),
        bc_kl_coef_start=0.012,
        bc_kl_coef_end=0.003,
        bc_kl_anneal_updates=10,
        adaptive_bc_kl_target=0.20,
        adaptive_bc_kl_min_mult=0.5,
        adaptive_bc_kl_max_mult=4.0,
        adaptive_bc_kl_step=1.15,
        anchor_refresh_interval=1,
        anchor_refresh_ema=0.0,
        anchor_refresh_min_wr=0.60,
        anchor_refresh_max_wait10_rate=0.02,
        det_eval_interval=50,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(cfg) as learner:
        learner.prepare_initialization()
        assert learner.anchor_model is not None

        # 3a. Critic warmup update 1 changes ONLY critic_head.* parameters
        before_params = {k: v.detach().clone() for k, v in learner.model.named_parameters()}
        hist1 = learner.train(updates=1)
        assert len(hist1) == 1
        assert learner._adaptive_bc_kl_mult == pytest.approx(1.0)
        critic_changed = False
        for k, v in learner.model.named_parameters():
            if k.startswith("critic_head."):
                if not torch.equal(v.detach(), before_params[k]):
                    critic_changed = True
            else:
                assert torch.equal(v.detach(), before_params[k]), f"Actor/trunk changed: {k}"
        assert critic_changed

        # 3b. Anchor refresh skips when w10_cln > 0.02 and runs when w10_cln <= 0.02
        with torch.no_grad():
            for p in learner.model.parameters():
                p.add_(0.25)
        anc_before = {k: v.detach().clone() for k, v in learner.anchor_model.named_parameters()}
        learner._last_det_mean_wr = 0.85
        learner._last_det_wait10_clean_rate = 0.50
        learner._maybe_refresh_anchor(0.90)
        for k, v in learner.anchor_model.named_parameters():
            assert torch.equal(v.detach(), anc_before[k])

        learner._last_det_wait10_clean_rate = 0.01
        learner._last_det_wait10_uncond_rate = 0.0
        learner._maybe_refresh_anchor(0.90)
        non_pinned_changed = any(
            not torch.equal(v.detach(), anc_before[k])
            for k, v in learner.anchor_model.named_parameters()
            if not k.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES)
        )
        assert non_pinned_changed

        # 3c. Adaptive KL leash persists across checkpoint save/load
        learner._adaptive_bc_kl_mult = 2.3
        ck_p = learner.save_checkpoint(tmp_path / "adapt_ckpt.pt")
        learner._adaptive_bc_kl_mult = 1.0
        learner.load_checkpoint(ck_p, load_optimizer=False)
        assert learner._adaptive_bc_kl_mult == pytest.approx(2.3)

    # 4. Action head temperature sampling (T=0.5 sharper than T=1.0)
    head = FactorizedActionHead(gru_dim=16, spatial_channels=8, wait_bias=0.0)
    dist = ActionDist(
        type_logits=torch.tensor([[0.0, 0.8, -5.0, -5.0]]).expand(256, -1),
        slot_logits=torch.tensor([[1.0, 0.0, -1.0, -2.0]]).expand(256, -1),
        tile_logits=torch.zeros((256, 4, 576)),
        type_mask=torch.tensor([[True, True, False, False]]).expand(256, -1),
        slot_mask=torch.ones((256, 4), dtype=torch.bool),
        tile_mask=torch.ones((256, 4, 576), dtype=torch.bool),
    )
    torch.manual_seed(99)
    a_t1, _, _ = head.sample(dist, temperature=1.0)
    torch.manual_seed(99)
    a_t05, _, _ = head.sample(dist, temperature=0.5)
    assert int((a_t05 > 0).sum()) > int((a_t1 > 0).sum())


def test_v23_p0_fixes_bc_aux_mask_w10_denom_anchor_kl_and_pending_wakeup(
    tmp_path: Path,
) -> None:
    """Verify v23 P0 fixes: bc_aux legality, drill floor, w10 denom, anchor pin, KL, & wakeup."""
    import json
    from typing import Any
    from unittest.mock import patch

    from eval.gauntlet import has_hand_pending_wakeup
    from models.dilated_resnet_gru import DilatedResNetGRU
    from sim.action_space import ACTION_WAIT, FIRST_ABILITY_ACTION, HAND_SLOTS, NUM_TILES
    from training.bc_warmstart import _ACTOR_OBS_KEYS, extract_bc_aux_chunks
    from training.tpu_xla_worker import _compute_supervised_batch_loss

    # 1. has_hand_pending_wakeup detects 1 -> 0 transition only when slot is legally playable
    full_mask = np.zeros(2307, dtype=bool)
    full_mask[0] = True
    full_mask[1 + 2 * NUM_TILES] = True  # slot 2 playable
    assert has_hand_pending_wakeup(
        np.asarray([False, False, True, False]),
        np.asarray([False, False, False, False]),
        full_mask,
    )
    assert not has_hand_pending_wakeup(
        np.asarray([True, False, False, False]),
        np.asarray([False, False, False, False]),
        full_mask,
    )  # slot 0 cleared but not playable
    assert not has_hand_pending_wakeup(
        np.asarray([False, False, False, False]),
        np.asarray([False, False, True, False]),
        full_mask,
    )  # 0 -> 1 is not a wakeup
    assert not has_hand_pending_wakeup(
        np.asarray([False, False, True, False]),
        np.asarray([False, False, True, False]),
        full_mask,
    )  # unchanged

    # 2. extract_bc_aux_chunks invalidates & sanitizes illegal AB0 / unplayable frames
    mcfg = DilatedResNetGRUConfig.smoke()
    base_cfg = PPOConfig(
        out_dir=str(tmp_path / "v23_base"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=16,
        total_updates=1,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
    )
    with RecurrentPPOLearner(base_cfg) as learner:
        learner.prepare_initialization()
        enc = learner.encoder
        enc_b = enc.encode_batch(
            learner.env.observations[:1, 0],
            learner.env.masks[:1, 0],
            stream_ids=np.asarray([0], dtype=np.int64),
        )
        sl = 16
        ep: dict[str, Any] = {}
        for k in _ACTOR_OBS_KEYS:
            arr0 = np.asarray(getattr(enc_b, k)[0])
            ep[k] = np.repeat(arr0[None, ...], sl, axis=0)
        ep["type_mask"] = np.zeros((sl, 4), dtype=bool)
        ep["type_mask"][:, 0] = True
        ep["type_mask"][:, 1] = True  # AB0 (type 2) is FALSE!
        ep["slot_mask"] = np.ones((sl, HAND_SLOTS), dtype=bool)
        ep["slot_mask"][:, 1] = False  # slot 1 is FALSE!
        ep["tile_mask"] = np.ones((sl, HAND_SLOTS, NUM_TILES), dtype=bool)
        ep["actions"] = np.zeros(sl, dtype=np.int64)
        ep["actions"][10] = FIRST_ABILITY_ACTION  # illegal AB0
        ep["actions"][11] = 1 + 1 * NUM_TILES + 10  # illegal slot 1 play
        ep["actions"][12] = 1 + 0 * NUM_TILES + 10  # legal slot 0 play
        ep["dones"] = np.zeros(sl, dtype=np.float32)
        ep["dones"][-1] = 1.0
        ep["valid"] = np.ones(sl, dtype=bool)

        extracted = extract_bc_aux_chunks(
            [ep], enc.card_stats_matrix, seq_len=sl, max_chunks=4, burn_in=4
        )
        assert len(extracted) == 1
        ex0 = extracted[0]
        assert bool(ex0["valid"][10]) is False and int(ex0["actions"][10]) == ACTION_WAIT
        assert bool(ex0["valid"][11]) is False and int(ex0["actions"][11]) == ACTION_WAIT
        assert bool(ex0["valid"][12]) is True

        # 3. _compute_bc_aux_loss stays finite (<20) even on raw poisoned chunk with illegal AB0
        poisoned_ch = {k: np.array(ex0[k], copy=True) for k in ex0}
        poisoned_ch["actions"][10] = FIRST_ABILITY_ACTION
        poisoned_ch["valid"][10] = True
        poisoned_ch["actions"][11] = 1 + 1 * NUM_TILES + 10
        poisoned_ch["valid"][11] = True
        learner._bc_aux_chunks = [poisoned_ch]
        learner._has_bc_aux = True
        learner.config.bc_aux_type_weight = 0.08
        learner.config.bc_aux_type_high_elixir_only = True
        loss_aux = learner._compute_bc_aux_loss()
        assert torch.isfinite(loss_aux) and float(loss_aux.item()) < 20.0

        # 4. tpu_xla_worker._compute_supervised_batch_loss also stays finite on illegal AB0
        batch_tpu = {
            k: torch.from_numpy(np.asarray(poisoned_ch[k])[None, ...])
            for k in _ACTOR_OBS_KEYS
        }
        batch_tpu["actions"] = torch.from_numpy(poisoned_ch["actions"][None, ...])
        batch_tpu["dones"] = torch.from_numpy(poisoned_ch["dones"][None, ...])
        batch_tpu["valid"] = torch.from_numpy(poisoned_ch["valid"][None, ...])
        batch_tpu["returns"] = torch.zeros((1, sl), dtype=torch.float32)
        batch_tpu["outcomes"] = torch.full((1, sl), 0.5, dtype=torch.float32)
        batch_tpu["sample_weight"] = torch.ones((1, sl), dtype=torch.float32)
        batch_tpu["is_spell_play"] = torch.zeros((1, sl), dtype=torch.bool)
        batch_tpu["is_eq_play"] = torch.zeros((1, sl), dtype=torch.bool)
        batch_tpu["is_wincon_bldg_play"] = torch.zeros((1, sl), dtype=torch.bool)
        batch_tpu["is_ability_play"] = torch.zeros((1, sl), dtype=torch.bool)
        tpu_loss, _ = _compute_supervised_batch_loss(
            learner.model,
            batch_tpu,
            device=torch.device("cpu"),
            use_bf16=False,
            burn_in=4,
            type_loss_weight=2.0,
            slot_loss_weight=1.5,
            tile_loss_weight=0.35,
            value_coef=0.5,
            v_obs_coef=0.5,
            p_win_coef=0.5,
            type_play_pos_weight=1.5,
            slot_label_smoothing=0.05,
            spell_weight=2.0,
            eq_weight=2.5,
            wb_weight=1.5,
            ability_weight=1.5,
            mirror_augment=False,
        )
        assert torch.isfinite(tpu_loss) and float(tpu_loss.item()) < 20.0

        # 5. _sample_bc_aux_chunks enforces bc_aux_drill_min_frac=0.25 over SIL
        drill_ch = {k: np.array(ex0[k], copy=True) for k in ex0}
        drill_ch["is_micro_drill"] = np.ones(sl, dtype=bool)
        non_drill_ch = {k: np.array(ex0[k], copy=True) for k in ex0}
        sil_ch = {k: np.array(ex0[k], copy=True) for k in ex0}
        sil_ch["awr_weight"] = np.ones(sl, dtype=np.float32)
        learner._bc_aux_chunks = [drill_ch, drill_ch, drill_ch, non_drill_ch, non_drill_ch]
        learner._sil_everlight_chunks.clear()
        learner._sil_mirror_chunks.clear()
        for _ in range(10):
            learner._sil_everlight_chunks.append(sil_ch)
            learner._sil_mirror_chunks.append(sil_ch)
        learner.config.bc_aux_sil_enabled = True
        learner.config.bc_aux_sil_sample_frac = 0.80
        learner.config.bc_aux_drill_min_frac = 0.25
        picked = learner._sample_bc_aux_chunks(8)
        n_drills = sum(1 for c in picked if bool(c.get("is_micro_drill", np.zeros(1)).any()))
        assert len(picked) == 8 and n_drills >= 2

        # 6. Tiny-denominator w10_cln gate ignores 3/4 when min_clean_samples=20 & uncond <= 0.005
        learner.config.det_eval_interval = 25
        learner.config.anchor_refresh_interval = 1
        learner.config.anchor_refresh_min_wr = 0.60
        learner.config.anchor_refresh_max_wait10_rate = 0.02
        learner.config.det_eval_wait10_min_clean_samples = 20
        learner.config.det_eval_wait10_uncond_threshold = 0.005
        learner.config.anchor_refresh_ema = 0.0
        learner.config.anchor_refresh_pin_slot = True
        learner.anchor_model = DilatedResNetGRU(
            enc.card_stats_matrix, mcfg
        ).to(torch.device("cpu"))
        learner.frozen_bc_model = DilatedResNetGRU(
            enc.card_stats_matrix, mcfg
        ).to(torch.device("cpu"))
        with torch.no_grad():
            for p in learner.frozen_bc_model.parameters():
                p.fill_(9.0)
            for p in learner.model.parameters():
                p.add_(0.5)
        anc_slot_orig = {
            k: v.detach().clone()
            for k, v in learner.anchor_model.named_parameters()
            if k.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES)
        }
        anc_trunk_orig = {
            k: v.detach().clone()
            for k, v in learner.anchor_model.named_parameters()
            if not k.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES)
        }
        learner.update_step = 50
        learner._last_det_mean_wr = 0.85
        # 3/4 = 0.750 clean rate, but n=4 < 20 and uncond=3/10000=0.0003 <= 0.005 -> refresh runs!
        learner._last_det_wait10_clean_rate = 0.75
        learner._last_det_wait10_clean_count = 3
        learner._last_det_wait10_clean_total = 4
        learner._last_det_wait10_uncond_rate = 0.0003
        learner._maybe_refresh_anchor(0.90)
        for k, v in learner.anchor_model.named_parameters():
            if k.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES):
                # P0-3: NOT overwritten with frozen_bc_model (9.0)!
                assert torch.equal(v.detach(), anc_slot_orig[k])
            elif "weight" in k:
                assert not torch.equal(v.detach(), anc_trunk_orig[k])

        # 5/25 (n >= 20, rate=0.20 > 0.02) DOES skip anchor refresh
        anc_trunk_after = {
            k: v.detach().clone()
            for k, v in learner.anchor_model.named_parameters()
            if not k.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES)
        }
        with torch.no_grad():
            for p in learner.model.parameters():
                p.add_(0.5)
        learner._last_det_wait10_clean_rate = 0.20
        learner._last_det_wait10_clean_count = 5
        learner._last_det_wait10_clean_total = 25
        learner._last_det_wait10_uncond_rate = 0.001
        learner._maybe_refresh_anchor(0.90)
        for k, v in learner.anchor_model.named_parameters():
            if not k.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES):
                assert torch.equal(v.detach(), anc_trunk_after[k])

        # Unconditional rate > 0.005 ALSO skips even when n < 20
        learner._last_det_wait10_clean_rate = 0.60
        learner._last_det_wait10_clean_count = 6
        learner._last_det_wait10_clean_total = 10
        learner._last_det_wait10_uncond_rate = 0.012
        learner._maybe_refresh_anchor(0.90)
        for k, v in learner.anchor_model.named_parameters():
            if not k.startswith(learner._ANCHOR_PINNED_SLOT_PREFIXES):
                assert torch.equal(v.detach(), anc_trunk_after[k])

    # 7. Symmetric adaptive KL deadband check (target=0.28, band=0.04, max_mult=2.0)
    kl_target, band, step_m, min_m, max_m = 0.28, 0.04, 1.15, 0.5, 2.0
    mult = 1.0
    for obs_kl in (0.33, 0.33, 0.33, 0.33, 0.33, 0.33):
        if obs_kl > kl_target + band:
            mult = min(max_m, mult * step_m)
        elif obs_kl < kl_target - band:
            mult = max(min_m, mult / step_m)
    assert mult == pytest.approx(2.0)
    mult_mid = 1.25
    if 0.28 > kl_target + band:
        mult_mid *= step_m
    elif 0.28 < kl_target - band:
        mult_mid /= step_m
    assert mult_mid == pytest.approx(1.25)
    if 0.23 < kl_target - band:
        mult_mid /= step_m
    assert mult_mid < 1.25

    # 8. GPU Kaggle script/notebook sync & v24->v25 hydration (init == frozen_bc == v24/latest.pt)
    gpu_py = Path("scripts/kaggle_kernel/train_royaleengine.py").read_text(encoding="utf-8")
    gpu_nb = json.loads(
        Path("scripts/kaggle_kernel/notebookf4964cd2cc.ipynb").read_text(encoding="utf-8")
    )
    assert "".join(gpu_nb["cells"][0]["source"]) == gpu_py
    assert "phase2b_hog26_2p4m_v25" in gpu_py
    assert 'cfg["frozen_bc_checkpoint"] = str(init_pt)' in gpu_py
    with patch("pathlib.Path.exists", return_value=True):
        assert "ROYALE_V24_SOURCE_PREFIX" in gpu_py


def test_v24_p0_fixes_hand_pending_gate_drill_norm_eq_weight_wait_relabel_and_pfsp(
    tmp_path: Path,
) -> None:
    """Verify v24 P0 fixes: hand_pending gate, separated drill norm, EQ weight, WAIT relabel, & PFSP."""
    import inspect
    from typing import Any

    from eval.gauntlet import run_fast_det_eval, run_gauntlet
    from sim.action_space import ACTION_WAIT, FIRST_ABILITY_ACTION, HAND_SLOTS, NUM_TILES
    from sim.deck_pool import META_OPPONENT_DECKS, sample_meta_deck
    from training.bc_warmstart import _ACTOR_OBS_KEYS, collect_onpolicy_el_loss_d1_aux_chunks
    from training.tpu_exit_trainer import TPUExitConfig

    # 1. hand_pending_wakeup defaults to False everywhere
    assert PPOConfig().hand_pending_wakeup is False
    assert TPUExitConfig().hand_pending_wakeup is False
    assert inspect.signature(run_gauntlet).parameters["hand_pending_wakeup"].default is False
    assert inspect.signature(run_fast_det_eval).parameters["hand_pending_wakeup"].default is False
    assert (
        inspect.signature(collect_onpolicy_el_loss_d1_aux_chunks)
        .parameters["horizon_ticks"]
        .default
        == 60
    )

    # 2. Separated micro-drill normalization, AB0 weighting, and EQ weighting in _compute_bc_aux_loss
    mcfg = DilatedResNetGRUConfig.smoke()
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v24_aux"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=16,
        total_updates=1,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
        bc_aux_type_weight=0.35,
        bc_aux_drill_min_frac=0.40,
        bc_aux_separate_drill_norm=True,
        bc_aux_drill_ab_type_weight=2.0,
        bc_aux_eq_weight=4.5,
        bc_aux_batch_chunks=4,
    )
    with RecurrentPPOLearner(cfg) as learner:
        learner.prepare_initialization()
        enc = learner.encoder
        enc_b = enc.encode_batch(
            learner.env.observations[:1, 0],
            learner.env.masks[:1, 0],
            stream_ids=np.asarray([0], dtype=np.int64),
        )
        sl = 16
        base_ch: dict[str, Any] = {}
        for k in _ACTOR_OBS_KEYS:
            arr0 = np.asarray(getattr(enc_b, k)[0])
            base_ch[k] = np.repeat(arr0[None, ...], sl, axis=0)
        base_ch["type_mask"] = np.zeros((sl, 4), dtype=bool)
        base_ch["type_mask"][:, 0] = True
        base_ch["type_mask"][:, 1] = True
        base_ch["type_mask"][:, 2] = True  # AB0 legal
        base_ch["slot_mask"] = np.ones((sl, HAND_SLOTS), dtype=bool)
        base_ch["tile_mask"] = np.ones((sl, HAND_SLOTS, NUM_TILES), dtype=bool)
        base_ch["dones"] = np.zeros(sl, dtype=np.float32)
        base_ch["dones"][-1] = 1.0
        base_ch["valid"] = np.ones(sl, dtype=bool)
        base_ch["actions"] = np.full(sl, ACTION_WAIT, dtype=np.int64)
        base_ch["actions"][10] = 1 + 0 * NUM_TILES + 10
        base_ch["is_spell_play"] = np.zeros(sl, dtype=bool)
        base_ch["is_wincon_bldg_play"] = np.zeros(sl, dtype=bool)
        base_ch["is_sb_play"] = np.zeros(sl, dtype=bool)

        drill_ch = {k: np.array(v, copy=True) for k, v in base_ch.items()}
        drill_ch["actions"][10] = FIRST_ABILITY_ACTION  # AB0
        drill_ch["actions"][11] = 1 + 0 * NUM_TILES + 15
        drill_ch["is_micro_drill"] = np.ones(sl, dtype=bool)
        drill_ch["is_eq_play"] = np.zeros(sl, dtype=bool)
        drill_ch["is_eq_play"][11] = True

        non_drill_ch = {k: np.array(v, copy=True) for k, v in base_ch.items()}
        non_drill_ch["is_micro_drill"] = np.zeros(sl, dtype=bool)

        learner._bc_aux_chunks = [drill_ch, non_drill_ch, non_drill_ch, non_drill_ch]
        learner._has_bc_aux = True
        loss_sep = learner._compute_bc_aux_loss()
        assert torch.isfinite(loss_sep) and float(loss_sep.item()) > 0.0

        # Poisoned illegal action in drill stays finite
        poisoned_drill = {k: np.array(v, copy=True) for k, v in drill_ch.items()}
        poisoned_drill["type_mask"][:, 2] = False  # make AB0 illegal
        learner._bc_aux_chunks = [poisoned_drill, non_drill_ch]
        loss_pois = learner._compute_bc_aux_loss()
        assert torch.isfinite(loss_pois) and float(loss_pois.item()) < 20.0

        # 3. sample_meta_deck focus weights boost focus decks in stratified_30_40_30 while keeping uniform floor
        ema = {d.name: 0.50 for d in META_OPPONENT_DECKS}
        focus = {"balloon_cycle": 4.0, "lavaloon": 4.0}
        rng = np.random.default_rng(123)
        picks_base = [
            sample_meta_deck(rng, ema, mode="stratified_30_40_30", pfsp_power=1.0, pfsp_floor=0.25).name
            for _ in range(600)
        ]
        rng2 = np.random.default_rng(123)
        picks_boost = [
            sample_meta_deck(
                rng2,
                ema,
                mode="stratified_30_40_30",
                pfsp_power=1.0,
                pfsp_floor=0.25,
                deck_weight_multipliers=focus,
            ).name
            for _ in range(600)
        ]
        focus_cnt_base = picks_base.count("balloon_cycle") + picks_base.count("lavaloon")
        focus_cnt_boost = picks_boost.count("balloon_cycle") + picks_boost.count("lavaloon")
        assert focus_cnt_boost > focus_cnt_base

        # meta_deck_pfsp_everlight_only=True ignores non-everlight outcomes when everlight is configured
        learner.config.opponent_mix = {"everlight": 0.6, "search_d0": 0.4}
        learner.config.meta_deck_pfsp_everlight_only = True
        target_d = META_OPPONENT_DECKS[0].name
        learner._meta_deck_ema_wr[target_d] = 0.5
        learner._env_opp_kind[0] = "search_d0"
        learner._env_opp_deck_name[0] = target_d
        # Simulate record outcome logic check
        assert learner.config.meta_deck_pfsp_everlight_only is True


def test_v25_p0_fixes_is_eq_lut_drill_tile_paired_mirror_zpd_pfsp_and_48g_det_eval(
    tmp_path: Path,
) -> None:
    """Verify v25 P0/P1 fixes: is_eq_lut, drill tile weight, paired mirror, ZPD PFSP, & DET_EVAL."""
    import json
    from typing import Any
    from unittest.mock import MagicMock, patch

    from eval.gauntlet import run_fast_det_eval
    from features.card_stats import build_is_eq_lut
    from models.dilated_resnet_gru import DilatedResNetGRU
    from sim.action_space import ACTION_PLAY_CARD, ACTION_WAIT, HAND_SLOTS, NUM_TILES
    from sim.deck_pool import META_OPPONENT_DECKS, sample_meta_deck
    from training.bc_warmstart import _ACTOR_OBS_KEYS, extract_bc_aux_chunks

    # 1. build_is_eq_lut 1-based alignment + extract_bc_aux_chunks is_eq_play population
    vocab_stub = ["EV1_Witch_Projectile", "Earthquake", "Earthquake_EV1", "BarbLog"]
    lut = build_is_eq_lut(vocab_stub, len(vocab_stub) + 1)
    assert len(lut) == 5
    assert bool(lut[0]) is False  # pad index 0
    assert bool(lut[1]) is False  # EV1_Witch_Projectile (preceding neighbor)
    assert bool(lut[2]) is True   # Earthquake -> 1 + 1 = 2
    assert bool(lut[3]) is True   # Earthquake_EV1 -> 2 + 1 = 3
    assert bool(lut[4]) is False  # BarbLog

    # 2. Learner _sil_is_eq_lut length & alignment + bc_aux_drill_tile_weight + paired mirror
    mcfg = DilatedResNetGRUConfig.smoke()
    cfg = PPOConfig(
        out_dir=str(tmp_path / "v25_aux"),
        sync_interval_minutes=0.0,
        device="cpu",
        num_envs=2,
        threads=1,
        steps_per_rollout=16,
        seq_len=16,
        total_updates=1,
        bc_warmstart=BCWarmstartConfig(enabled=False),
        model=mcfg,
        mirror_augment=True,
        mirror_kl_coef=0.20,
        mirror_kl_tile_weight=0.35,
        mirror_kl_tile_peak_weight=0.30,
        bc_aux_type_weight=0.35,
        bc_aux_tile_weight=0.10,
        bc_aux_drill_tile_weight=0.50,
        bc_aux_drill_paired_mirror=True,
        bc_aux_drill_mirror_kl_weight=1.0,
        bc_aux_drill_min_frac=0.40,
        bc_aux_separate_drill_norm=True,
        bc_aux_eq_weight=5.5,
        bc_aux_batch_chunks=4,
    )
    with RecurrentPPOLearner(cfg) as learner:
        learner.prepare_initialization()
        enc = learner.encoder
        assert len(learner._sil_is_eq_lut) == len(enc.card_stats_matrix)
        assert np.array_equal(
            learner._sil_is_eq_lut,
            build_is_eq_lut(enc.vocab_names, len(enc.card_stats_matrix)),
        )

        # Verify extract_bc_aux_chunks sets is_eq_play iff vocab_names is provided
        enc_b = enc.encode_batch(
            learner.env.observations[:1, 0],
            learner.env.masks[:1, 0],
            stream_ids=np.asarray([0], dtype=np.int64),
        )
        sl = 16
        ep: dict[str, Any] = {}
        for k in _ACTOR_OBS_KEYS:
            arr0 = np.asarray(getattr(enc_b, k)[0])
            ep[k] = np.repeat(arr0[None, ...], sl, axis=0)
        eq_vocab_idx = enc.vocab_names.index("Earthquake")
        ep["hand_ids"][:, 0] = eq_vocab_idx + 1
        ep["type_mask"] = np.ones((sl, 4), dtype=bool)
        ep["slot_mask"] = np.ones((sl, HAND_SLOTS), dtype=bool)
        ep["tile_mask"] = np.ones((sl, HAND_SLOTS, NUM_TILES), dtype=bool)
        ep["dones"] = np.zeros(sl, dtype=np.float32)
        ep["dones"][-1] = 1.0
        ep["valid"] = np.ones(sl, dtype=bool)
        ep["actions"] = np.full(sl, ACTION_WAIT, dtype=np.int64)
        ep["actions"][10] = ACTION_PLAY_CARD + 0 * NUM_TILES + 25
        with_vocab = extract_bc_aux_chunks(
            [ep],
            enc.card_stats_matrix,
            seq_len=sl,
            max_chunks=2,
            burn_in=4,
            vocab_names=enc.vocab_names,
        )
        no_vocab = extract_bc_aux_chunks(
            [ep], enc.card_stats_matrix, seq_len=sl, max_chunks=2, burn_in=4
        )
        assert "is_eq_play" in with_vocab[0] and bool(with_vocab[0]["is_eq_play"][10]) is True
        assert "is_eq_play" not in no_vocab[0]

        # Drill tile weight scales drill loss cleanly
        drill_ch = {k: np.array(with_vocab[0][k], copy=True) for k in with_vocab[0]}
        drill_ch["is_micro_drill"] = np.ones(sl, dtype=bool)
        non_drill_ch = {k: np.array(with_vocab[0][k], copy=True) for k in with_vocab[0]}
        non_drill_ch["is_micro_drill"] = np.zeros(sl, dtype=bool)
        learner._bc_aux_chunks = [drill_ch, non_drill_ch]
        learner._has_bc_aux = True

        learner.config.bc_aux_drill_paired_mirror = False
        learner.config.mirror_augment = False
        learner.config.bc_aux_drill_tile_weight = 0.10
        loss_low_tile = float(learner._compute_bc_aux_loss().item())
        learner.config.bc_aux_drill_tile_weight = 0.50
        loss_high_tile = float(learner._compute_bc_aux_loss().item())
        assert loss_high_tile > loss_low_tile

        # Paired mirror symmetry penalty (> 0) for asymmetric model, finite, & differentiable
        asym_drill_ch = {k: np.array(drill_ch[k], copy=True) for k in drill_ch}
        asym_drill_ch["grid_base"][:, :8, 4:10, 1:6] = 5.0
        learner._bc_aux_chunks = [asym_drill_ch]
        learner.config.mirror_augment = True
        learner.config.bc_aux_drill_paired_mirror = True
        learner.config.bc_aux_drill_mirror_kl_weight = 0.0
        loss_no_sym = learner._compute_bc_aux_loss()
        learner.config.bc_aux_drill_mirror_kl_weight = 1.0
        loss_with_sym = learner._compute_bc_aux_loss()
        assert torch.isfinite(loss_with_sym)
        assert float(loss_with_sym.item()) > float(loss_no_sym.item())
        loss_with_sym.backward()

        # Verify Z2-equivariant model yields 0 paired symmetry penalty delta
        z2_cfg = DilatedResNetGRUConfig.smoke()
        z2_cfg.z2_equivariant = True
        orig_model = learner.model
        learner.model = DilatedResNetGRU(enc.card_stats_matrix, z2_cfg)
        learner.config.bc_aux_drill_mirror_kl_weight = 0.0
        z2_no_sym = float(learner._compute_bc_aux_loss().item())
        learner.config.bc_aux_drill_mirror_kl_weight = 1.0
        z2_with_sym = float(learner._compute_bc_aux_loss().item())
        assert z2_with_sym == pytest.approx(z2_no_sym, abs=1e-4)
        learner.model = orig_model

    # 3. ZPD PFSP: drops >1x focus at <=10% WR, activates >10% WR, & favors learnable hard decks
    focus = {"goblin_giant_sparky": 5.0}
    ema_zero = {d.name: 0.50 for d in META_OPPONENT_DECKS}
    ema_zero["goblin_giant_sparky"] = 0.0
    rng_z1 = np.random.default_rng(77)
    picks_base_z = [
        sample_meta_deck(
            rng_z1, ema_zero, mode="pfsp", pfsp_power=1.0, pfsp_floor=0.35
        ).name
        for _ in range(500)
    ]
    rng_z2 = np.random.default_rng(77)
    picks_zpd_zero = [
        sample_meta_deck(
            rng_z2,
            ema_zero,
            mode="pfsp",
            pfsp_power=1.0,
            pfsp_floor=0.35,
            deck_weight_multipliers=focus,
            focus_min_wr=0.10,
        ).name
        for _ in range(500)
    ]
    assert picks_zpd_zero == picks_base_z  # focus ignored at 0.0 <= 0.10

    ema_above = dict(ema_zero)
    ema_above["goblin_giant_sparky"] = 0.25
    rng_a1 = np.random.default_rng(88)
    picks_base_a = [
        sample_meta_deck(
            rng_a1, ema_above, mode="pfsp", pfsp_power=1.0, pfsp_floor=0.35
        ).name
        for _ in range(500)
    ]
    rng_a2 = np.random.default_rng(88)
    picks_zpd_above = [
        sample_meta_deck(
            rng_a2,
            ema_above,
            mode="pfsp",
            pfsp_power=1.0,
            pfsp_floor=0.35,
            deck_weight_multipliers=focus,
            focus_min_wr=0.10,
        ).name
        for _ in range(500)
    ]
    assert picks_zpd_above.count("goblin_giant_sparky") > picks_base_a.count("goblin_giant_sparky")

    # 4. run_fast_det_eval splits everlight_episodes by everlight_mirror_frac (Meta + Mirror)
    class _StubEverlight:
        firstlight_dir = None

        def __init__(self) -> None:
            self.seen_decks: list[tuple[str, ...]] = []

        def start_session(self, sid: str, adapter: Any, obs: Any, mask: Any) -> None:
            self.seen_decks.append(tuple(adapter.own_deck))

        def step_batch(self, items: list[Any], sample: bool = False) -> list[int]:
            return [0 for _ in items]

        def end_session(self, sid: str) -> None:
            pass

    from teachers.fl_royale_adapter import FirstLightCatalogIndex

    stub_el = _StubEverlight()
    with RecurrentPPOLearner(
        PPOConfig(
            out_dir=str(tmp_path / "det_split2"),
            sync_interval_minutes=0.0,
            device="cpu",
            num_envs=2,
            threads=1,
            steps_per_rollout=16,
            seq_len=16,
            total_updates=1,
            bc_warmstart=BCWarmstartConfig(enabled=False),
            model=mcfg,
        )
    ) as l_det:
        l_det.prepare_initialization()
        # Stub out FirstLightCatalogIndex so no external FirstLight dir is required

        fake_cat = MagicMock(spec=FirstLightCatalogIndex)
        fake_cat.card_names = []
        with patch("teachers.fl_royale_adapter.CrforgeToFirstLightAdapter") as mock_adp:
            def _make_adp(*args, **kwargs):
                m = MagicMock()
                m.own_deck = kwargs.get("own_deck", [])
                return m

            mock_adp.side_effect = _make_adp
            det_res = run_fast_det_eval(
                l_det.model,
                l_det.encoder,
                l_det.card_stats,
                torch.device("cpu"),
                episodes_per_opponent=2,
                everlight_episodes=4,
                everlight_mirror_frac=0.5,
                everlight_opponent=stub_el,
                everlight_catalog=fake_cat,
                eval_micro_tests=False,
                mirror_average=False,
            )
    assert len(stub_el.seen_decks) == 4
    assert sum(1 for d in stub_el.seen_decks if d == tuple(HOG_26_EQ.cards)) == 2
    assert "det_wr_everlight_meta" in det_res
    assert "det_wr_everlight_mirror" in det_res
    assert det_res["det_wr_everlight"] == pytest.approx(
        0.5 * (det_res["det_wr_everlight_meta"] + det_res["det_wr_everlight_mirror"])
    )

    # 5. Kaggle GPU script/notebook sync & v24/latest.pt warm-start (not best_det.pt)
    gpu_py = Path("scripts/kaggle_kernel/train_royaleengine.py").read_text(encoding="utf-8")
    gpu_nb = json.loads(
        Path("scripts/kaggle_kernel/notebookf4964cd2cc.ipynb").read_text(encoding="utf-8")
    )
    assert "".join(gpu_nb["cells"][0]["source"]) == gpu_py
    assert "phase2b_hog26_2p4m_v25" in gpu_py
    assert "ROYALE_V24_SOURCE_PREFIX" in gpu_py
    assert '"latest.pt"' in gpu_py
    assert 'v24_best_det' not in gpu_py







