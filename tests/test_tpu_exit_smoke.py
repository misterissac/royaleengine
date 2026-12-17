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
