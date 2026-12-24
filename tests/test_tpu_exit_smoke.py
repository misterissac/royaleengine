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
    assert cfg.eq_weight == pytest.approx(2.5)
    assert cfg.det_eval_wait10_hard_gate is True
    assert cfg.det_eval_everlight_temp == pytest.approx(0.5)
    assert "H_dual_ability_economy" in cfg.bc_micro_drill_categories
    assert "eq_spell_finish_low_tower" in cfg.bc_targeted_micro_drill_ids
    assert cfg.bc_targeted_micro_drill_repeats == 3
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
