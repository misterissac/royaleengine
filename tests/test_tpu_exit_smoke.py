"""End-to-end CPU smoke test for TPU v3.1 ExIt trainer + XLA worker subprocess."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from training.tpu_exit_trainer import TPUExitConfig, run_tpu_exit_training


def test_tpu_exit_round0_and_round1_cpu_smoke(tmp_path: Path) -> None:
    tables_261210 = Path("~/.crforge/tables/17.456.261210").expanduser()
    if not tables_261210.is_dir():
        pytest.skip("17.456.261210 tables not available locally")

    small_cfg = DilatedResNetGRUConfig.smoke()
    small_cfg.use_tower_troop_obs = True
    small_cfg.z2_equivariant = True
    small_cfg.wait_bias = 0.0
    cfg = TPUExitConfig(
        num_envs=2,
        threads=1,
        max_ticks=600,
        tables=str(tables_261210),
        enable_tower_troop_obs=True,
        exact_gauge_dropout_p=0.25,
        gauge_mask_dropout_p=0.10,
        model=small_cfg,
        bc_episodes=2,
        bc_epochs=1,
        bc_micro_drill_categories=["B_barb_barrel"],
        total_rounds=1,
        exit_episodes_per_round=2,
        exit_epochs=1,
        seq_len=16,
        burn_in=4,
        relabel_max_per_episode=2,
        relabel_horizon_ticks=10,
        relabel_max_candidates=2,
        use_everlight=False,
        exit_opp_mix={"search_d1": 0.5, "self_snapshot": 0.5},
        use_tpu=False,
        batch_seqs=2,
        eval_interval=1,
        eval_episodes_per_opponent=2,
        eval_d1_episodes=0,
        eval_everlight_episodes=0,
        eval_micro_tests=False,
        sync_backend="local",
        sync_local_dir=str(tmp_path / "sync"),
        sync_interval_minutes=1.0,
    )

    out_dir = tmp_path / "exit_run"
    prev_env = os.environ.get("CRFORGE_TABLES")
    os.environ["CRFORGE_TABLES"] = str(tables_261210)
    try:
        latest_pt = run_tpu_exit_training(cfg, out_dir, resume=False)
    finally:
        if prev_env is None:
            os.environ.pop("CRFORGE_TABLES", None)
        else:
            os.environ["CRFORGE_TABLES"] = prev_env

    assert latest_pt.is_file()
    ck = torch.load(latest_pt, map_location="cpu", weights_only=False)
    assert int(ck["round"]) == 1
    assert ck["encoder_version"] == "v3.1"
    m = DilatedResNetGRU(
        ck["card_stats_matrix"],
        DilatedResNetGRUConfig.from_dict(ck["model_config"]),
    )
    m.load_state_dict(ck["ema_model_state"])

    metrics_file = out_dir / "metrics.jsonl"
    assert metrics_file.is_file()
    rows = [
        json.loads(line)
        for line in metrics_file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(rows) == 2
    for row in rows:
        assert row["train_loss"] == row["train_loss"]  # finite, non-NaN
        assert 0.0 <= row["det_wr_scripted"] <= 1.0


def test_tpu_exit_yaml_and_stratified_eq_buffer_and_pfsp() -> None:
    """Verify phase3 TPU ExIt YAML config, stratified EQ buffer trimming, & PFSP sampling."""
    import numpy as np

    from sim.deck_pool import META_OPPONENT_DECKS
    from training.tpu_exit_trainer import (
        TPUExitConfig,
        _filter_compatible_exit_chunks,
        _sample_deck_and_tower,
        _trim_replay_buffer_stratified,
    )

    cfg = TPUExitConfig.from_yaml("configs/phase3_tpu_v31_exit.yaml")
    assert cfg.relabel_mode == "neural_lookahead"
    assert cfg.relabel_opp_d0_reply is True
    assert cfg.relabel_min_margin == pytest.approx(0.02)
    assert cfg.everlight_winner_distill_weight == pytest.approx(1.0)
    assert cfg.everlight_winner_max_per_round == 8
    assert cfg.meta_deck_pfsp_enabled is True
    assert cfg.meta_deck_sampling_mode == "stratified_30_40_30"
    assert cfg.meta_deck_pfsp_power == pytest.approx(1.0)
    assert cfg.meta_deck_pfsp_floor == pytest.approx(0.25)
    assert cfg.eq_buffer_quota == pytest.approx(0.20)
    assert cfg.spell_buffer_quota == pytest.approx(0.35)
    assert cfg.hand_pending_wakeup is False
    for focus_deck in ("balloon_cycle", "lavaloon", "3m_pump_bait", "goblin_giant_sparky"):
        assert cfg.meta_deck_focus_weights.get(focus_deck) == pytest.approx(1.5)
    assert cfg.eq_weight == pytest.approx(2.5)
    assert cfg.det_eval_wait10_hard_gate is True
    assert cfg.det_eval_everlight_temp == pytest.approx(0.5)
    assert "H_dual_ability_economy" in cfg.bc_micro_drill_categories
    assert "anti_eq_high_cannon_vs_hog_eq" in cfg.bc_targeted_micro_drill_ids
    assert "eq_spell_finish_low_tower" in cfg.bc_targeted_micro_drill_ids
    assert "hog_then_optimal_eq" in cfg.bc_targeted_micro_drill_ids
    assert cfg.bc_targeted_micro_drill_repeats == 3
    assert cfg.det_eval_wait10_min_clean_samples == 20
    assert cfg.det_eval_wait10_uncond_threshold == pytest.approx(0.005)
    assert cfg.reward.lambda_leak == pytest.approx(0.0)
    assert cfg.reward.lambda_overflow_personal == pytest.approx(0.0225)
    assert cfg.reward.lambda_overflow_unilateral == pytest.approx(0.075)
    assert cfg.reward.overflow_grace_elixir == pytest.approx(4.0)
    assert cfg.reward.lambda_ab_retrigger == pytest.approx(0.04)
    assert cfg.reward.lambda_early_heavy_open == pytest.approx(0.0)
    assert cfg.sync_prefix == "royaleengine/phase3_tpu_v31_exit_v2"

    # Stratified buffer trim preserves EQ and spell chunks over newer non-spell chunks
    eq_ch = {
        "actions": np.zeros(16, dtype=np.int64),
        "is_eq_play": np.ones(16, dtype=bool),
        "is_spell_play": np.ones(16, dtype=bool),
    }
    sp_ch = {
        "actions": np.zeros(16, dtype=np.int64),
        "is_eq_play": np.zeros(16, dtype=bool),
        "is_spell_play": np.ones(16, dtype=bool),
    }
    other_ch = {
        "actions": np.zeros(16, dtype=np.int64),
        "is_eq_play": np.zeros(16, dtype=bool),
        "is_spell_play": np.zeros(16, dtype=bool),
    }
    buf = [dict(eq_ch), dict(sp_ch)] + [dict(other_ch) for _ in range(10)]
    trimmed = _trim_replay_buffer_stratified(
        buf, max_chunks=4, eq_quota=0.25, spell_quota=0.50, burn_in=4
    )
    assert len(trimmed) == 4
    assert sum(1 for c in trimmed if bool(c["is_eq_play"].any())) >= 1
    assert sum(1 for c in trimmed if bool(c["is_spell_play"].any())) >= 2

    # Schema guard rejects legacy chunks lacking self_cycle_* or tower_archetype_ids
    kept, dropped = _filter_compatible_exit_chunks(
        [{"actions": np.zeros(4), "dones": np.zeros(4), "valid": np.ones(4, dtype=bool)}],
        require_tower_obs=True,
    )
    assert kept == [] and dropped == 1

    # PFSP focuses on weak Meta decks; 30/40/30 keeps anti-forgetting floor on beaten decks
    ema = {d.name: 0.90 for d in META_OPPONENT_DECKS}
    target_deck = META_OPPONENT_DECKS[0].name
    ema[target_deck] = 0.05
    rng = np.random.default_rng(7)
    picks = [
        _sample_deck_and_tower(cfg, rng, deck_ema_wr=ema, use_pfsp=True, force_meta_only=True).name
        for _ in range(300)
    ]
    assert picks.count(target_deck) > (
        sum(picks.count(d.name) for d in META_OPPONENT_DECKS[1:])
        / float(len(META_OPPONENT_DECKS) - 1)
    ) * 1.8
    easy_picks = sum(picks.count(d.name) for d in META_OPPONENT_DECKS[1:])
    assert easy_picks >= 150


def test_tpu_kaggle_notebook_and_script_sync() -> None:
    """Verify TPU notebook matches train_tpu_exit.py, installs tqdm, and probes XLA cleanly."""
    py_path = Path("scripts/kaggle_tpu_kernel/train_tpu_exit.py")
    nb_path = Path("scripts/kaggle_tpu_kernel/royaleengine_tpu_v31_exit.ipynb")
    py_text = py_path.read_text(encoding="utf-8")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_text = "".join(nb["cells"][0]["source"])
    assert nb_text == py_text
    assert '("tqdm", "tqdm")' in py_text
    assert "\n        import torch_xla" not in py_text


def test_tpu_exit_episode_to_chunks_is_eq_lut_1_based() -> None:
    """Verify _episode_to_chunks aligns is_eq_lut to 1-based hand_ids (`0` = pad)."""
    import numpy as np

    from features.card_stats import STAT_NAMES
    from training.tpu_exit_trainer import _episode_to_chunks

    vocab_names = ["EV1_Witch_Projectile", "Earthquake", "Earthquake_EV1", "BarbLog"]
    card_stats_matrix = np.zeros((len(vocab_names) + 1, len(STAT_NAMES)), dtype=np.float32)
    hand_ids = np.zeros((4, 4), dtype=np.int16)
    hand_ids[0, 0] = 0  # pad
    hand_ids[1, 0] = 1  # EV1_Witch_Projectile (must NOT tag as EQ)
    hand_ids[2, 0] = 2  # Earthquake (vocab[1] -> hand_id 2)
    hand_ids[3, 0] = 3  # Earthquake_EV1 (vocab[2] -> hand_id 3)

    from sim.action_space import ACTION_PLAY_CARD, HAND_SLOTS, NUM_TILES

    acts = np.array(
        [
            ACTION_PLAY_CARD + 10,
            ACTION_PLAY_CARD + 10,
            ACTION_PLAY_CARD + 10,
            ACTION_PLAY_CARD + 10,
        ],
        dtype=np.int64,
    )
    ep = {
        "obs_keys": ["hand_ids", "type_mask", "slot_mask", "tile_mask"],
        "hand_ids": hand_ids,
        "type_mask": np.ones((4, 4), dtype=bool),
        "slot_mask": np.ones((4, HAND_SLOTS), dtype=bool),
        "tile_mask": np.ones((4, HAND_SLOTS, NUM_TILES), dtype=bool),
        "actions": acts,
        "rewards": np.zeros(4, dtype=np.float32),
        "dt_ticks": np.full(4, 10, dtype=np.int32),
        "dones": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "valid": np.ones(4, dtype=bool),
        "sample_weight": np.ones(4, dtype=np.float32),
        "outcome_target": 0.5,
    }
    chunks = _episode_to_chunks(
        ep,
        card_stats_matrix,
        seq_len=4,
        burn_in=0,
        gamma=0.998,
        decision_ticks=10,
        vocab_names=vocab_names,
    )
    assert len(chunks) == 1
    assert list(chunks[0]["is_eq_play"]) == [False, False, True, True]


def test_tpu_exit_everlight_prestart_and_micro_eval_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end TPU ExIt smoke with Everlight pre-JVM start, FIRSTLIGHT_DIR, & micro eval."""
    from teachers.fl_royale_adapter import DEFAULT_EVERLIGHT_CHECKPOINT, DEFAULT_FIRSTLIGHT_DIR

    tables_261210 = Path("~/.crforge/tables/17.456.261210").expanduser()
    if not tables_261210.is_dir():
        pytest.skip("17.456.261210 tables not available locally")
    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        pytest.skip("Everlight checkpoint not present locally")

    # Simulate Kaggle mounted FIRSTLIGHT_DIR layout at a custom path
    fl_mount = tmp_path / "kaggle_firstlight_mount"
    fl_mount.mkdir(parents=True)
    (fl_mount / "native_runner").symlink_to(
        DEFAULT_FIRSTLIGHT_DIR / "native_runner", target_is_directory=True
    )
    (fl_mount / "checkpoints").symlink_to(
        DEFAULT_FIRSTLIGHT_DIR / "checkpoints", target_is_directory=True
    )

    monkeypatch.setenv("CRFORGE_TABLES", str(tables_261210))
    monkeypatch.setenv("FIRSTLIGHT_DIR", str(fl_mount))
    monkeypatch.setenv(
        "EVERLIGHT_CHECKPOINT",
        str(fl_mount / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"),
    )

    small_cfg = DilatedResNetGRUConfig.smoke()
    small_cfg.use_tower_troop_obs = True
    small_cfg.z2_equivariant = True
    small_cfg.wait_bias = 0.0
    cfg = TPUExitConfig(
        num_envs=2,
        threads=1,
        max_ticks=600,
        tables=str(tables_261210),
        enable_tower_troop_obs=True,
        exact_gauge_dropout_p=0.25,
        gauge_mask_dropout_p=0.10,
        model=small_cfg,
        bc_episodes=2,
        bc_epochs=1,
        bc_micro_drill_categories=["B_barb_barrel"],
        total_rounds=1,
        exit_episodes_per_round=2,
        exit_epochs=1,
        seq_len=16,
        burn_in=4,
        relabel_max_per_episode=2,
        relabel_horizon_ticks=10,
        relabel_max_candidates=2,
        use_everlight=True,
        exit_opp_mix={"everlight": 1.0},
        use_tpu=False,
        batch_seqs=2,
        eval_interval=1,
        eval_episodes_per_opponent=2,
        eval_d1_episodes=0,
        eval_everlight_episodes=2,
        eval_micro_tests=True,
        det_eval_everlight_temp=0.5,
        sync_backend="local",
        sync_local_dir=str(tmp_path / "sync"),
        sync_interval_minutes=1.0,
    )

    out_dir = tmp_path / "exit_everlight_run"
    latest_pt = run_tpu_exit_training(cfg, out_dir, resume=False)
    captured = capsys.readouterr().out
    assert "[TPU-ExIt] pre-started Everlight batch server" in captured
    assert str(fl_mount.resolve()) in captured
    assert latest_pt.is_file()

    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(rows) == 2
    for row in rows:
        assert row["train_loss"] == row["train_loss"]
        assert 0.0 <= row["det_wr_everlight"] <= 1.0
        assert 0.0 <= row["det_wr_everlight_t05"] <= 1.0
        assert 0.0 <= row["det_micro_pass_rate"] <= 1.0


def test_tpu_exit_uneven_episodes_and_early_done_lookahead() -> None:
    """Verify autoreset=True handles uneven wave lengths and early-done scratch lookahead."""
    import numpy as np
    from crforge_env import LadderConfig, ScriptedBot, VectorBattle

    from features.card_stats import CardStatsTable
    from features.encoder import ObsEncoder
    from sim.crforge_snapshot import SnapshotManager, default_arena
    from sim.deck_pool import HOG_26_EQ
    from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
    from teachers.search_teacher import SearchTeacher
    from training.tpu_exit_trainer import (
        TPUExitConfig,
        _collect_and_relabel_episodes,
        _neural_lookahead_relabel,
    )

    tables_261210 = Path("~/.crforge/tables/17.456.261210").expanduser()
    if not tables_261210.is_dir():
        pytest.skip("17.456.261210 tables not available locally")

    ensure_java_home()
    inst, tbl = resolve_crforge_paths(None, tables_261210)
    stats_tbl = CardStatsTable(tbl)
    arena_name = default_arena(tbl)

    small_cfg = DilatedResNetGRUConfig.smoke()
    small_cfg.use_tower_troop_obs = True
    small_cfg.z2_equivariant = True
    small_cfg.wait_bias = 0.0
    cfg = TPUExitConfig(
        num_envs=4,
        threads=2,
        max_ticks=4000,
        tables=str(tables_261210),
        enable_tower_troop_obs=True,
        hand_pending_wakeup=False,
        model=small_cfg,
        seq_len=16,
        burn_in=4,
        relabel_max_per_episode=3,
        relabel_horizon_ticks=20,
        relabel_max_candidates=3,
        relabel_mode="neural_lookahead",
        relabel_min_margin=-1.0,
        use_everlight=False,
    )

    with (
        VectorBattle(
            4,
            2,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=1, level=11, tower_level=11, max_ticks=4000, arena=arena_name),
            jvm_args=default_jvm_args(),
        ) as vb,
        VectorBattle(
            8,
            2,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=10, level=11, tower_level=11, max_ticks=4000, arena=arena_name),
            jvm_args=default_jvm_args(),
        ) as scratch_vb,
    ):
        vb.set_autoreset(True)
        scratch_vb.set_autoreset(True)
        scratch_vb.reset(
            list(range(1, 9)),
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        encoder = ObsEncoder(vb.schema, vb.vocabulary, stats_tbl, enable_tower_troop_obs=True, seed=11)
        la_encoder = ObsEncoder(vb.schema, vb.vocabulary, stats_tbl, enable_tower_troop_obs=True, seed=12)
        student = DilatedResNetGRU(encoder.card_stats_matrix, small_cfg)
        student.eval()
        teacher_d0 = SearchTeacher(depth=0, card_stats=stats_tbl, install=inst, tables=tbl).bind(vb)
        teacher_d1 = SearchTeacher(
            depth=1, horizon_ticks=15, max_candidates=3, card_stats=stats_tbl, install=inst, tables=tbl
        ).bind(vb)
        scripted_bot = ScriptedBot().bind(vb)

        try:
            chunks, stats = _collect_and_relabel_episodes(
                cfg,
                vb,
                encoder,
                stats_tbl,
                num_episodes=4,
                opp_mix={"scripted": 0.5, "search_d1": 0.5},
                student_model=student,
                snap_states=[],
                fl_opp=None,
                fl_cat=None,
                teacher_d0=teacher_d0,
                teacher_d1=teacher_d1,
                scripted_bot=scripted_bot,
                seed=777,
                is_bc_round=False,
                scratch_vb=scratch_vb,
                la_encoder=la_encoder,
            )
            assert int(stats["episodes"]) == 4
            assert len(chunks) > 0

            # Force early termination inside scratch_vb before n_steps=4 finishes
            with VectorBattle(
                8,
                2,
                install=inst,
                tables=tbl,
                config=LadderConfig(decision_ticks=10, level=11, tower_level=11, max_ticks=25, arena=arena_name),
                jvm_args=default_jvm_args(),
            ) as short_scratch:
                short_scratch.set_autoreset(True)
                short_scratch.reset(
                    list(range(1, 9)),
                    list(HOG_26_EQ.cards),
                    list(HOG_26_EQ.cards),
                    slots0=list(HOG_26_EQ.slots),
                    slots1=list(HOG_26_EQ.slots),
                )
                vb.reset(
                    [101, 102, 103, 104],
                    list(HOG_26_EQ.cards),
                    list(HOG_26_EQ.cards),
                    slots0=list(HOG_26_EQ.slots),
                    slots1=list(HOG_26_EQ.slots),
                )
                vb.actions[:] = 0
                vb.step()
                t_now = int(vb.observations[0, 0, int(vb.schema.header["tick"][0])])
                vb.actions[:] = 0
                vb.step()
                vb.actions[:] = 0
                vb.step()
                rep_str = SnapshotManager.export_replay(vb, 0)
                wave_eps = [
                    {
                        "actions": np.asarray([0, 0], dtype=np.int64),
                        "sample_weight": np.asarray([0.0, 0.0], dtype=np.float32),
                    }
                ]
                hx_np = np.zeros(small_cfg.gru_dim, dtype=np.float16)
                cfg_early = TPUExitConfig(
                    num_envs=4,
                    threads=2,
                    tables=str(tables_261210),
                    enable_tower_troop_obs=True,
                    model=small_cfg,
                    relabel_horizon_ticks=40,
                    relabel_max_candidates=3,
                    relabel_min_margin=-10.0,
                )
                relab_n = _neural_lookahead_relabel(
                    cfg_early,
                    vb,
                    short_scratch,
                    la_encoder,
                    student,
                    teacher_d0,
                    wave_eps,
                    [(0, rep_str, t_now, 0, 1, "search_d1", hx_np, (False, False))],
                    np.random.default_rng(9),
                )
                assert relab_n >= 0
        finally:
            teacher_d0.close()
            teacher_d1.close()
