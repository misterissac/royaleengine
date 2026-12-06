"""Tests for cloud checkpoint sync: round-trip resume, SHA-256 fallback, retention, and CLI."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from infra.checkpoint_sync import CheckpointSyncer, LocalBackend, compute_sha256


def test_roundtrip_file_and_directory_auto_resume(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    backend = LocalBackend(remote)
    syncer = CheckpointSyncer(backend, keep_top_k=2, milestone_interval=100)

    # Single-file checkpoint
    ckpt_file = tmp_path / "run" / "policy.pt"
    ckpt_file.parent.mkdir(parents=True)
    ckpt_file.write_bytes(b"weights-v1-abc")
    expected_sha = compute_sha256(ckpt_file)

    rec1 = syncer.save_checkpoint(step=50, source_path=ckpt_file, metrics={"elo": 1410.0})
    shutil.rmtree(ckpt_file.parent)
    loaded1, path1 = syncer.load_latest(tmp_path / "resume1")
    assert loaded1.step == 50
    assert loaded1.sha256 == rec1.sha256
    assert compute_sha256(path1) == expected_sha

    # Directory checkpoint
    ckpt_dir = tmp_path / "run_dir"
    (ckpt_dir / "nested").mkdir(parents=True)
    (ckpt_dir / "weights.pt").write_bytes(b"weights-v2-xyz")
    (ckpt_dir / "nested" / "optim.pt").write_bytes(b"adam-state")
    syncer.save_checkpoint(step=100, source_path=ckpt_dir, metrics={"elo": 1550.0})
    shutil.rmtree(ckpt_dir)

    loaded2, path2 = syncer.load_latest(tmp_path / "resume2")
    assert loaded2.step == 100
    assert (path2 / "weights.pt").read_bytes() == b"weights-v2-xyz"
    assert (path2 / "nested" / "optim.pt").read_bytes() == b"adam-state"


def test_corrupted_latest_falls_back_to_previous_valid_checkpoint(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    backend = LocalBackend(remote)
    syncer = CheckpointSyncer(backend, keep_top_k=3, milestone_interval=100)

    f1 = tmp_path / "ckpt1.pt"
    f1.write_bytes(b"good-checkpoint-100")
    syncer.save_checkpoint(step=100, source_path=f1, metrics={"elo": 1500.0})

    f2 = tmp_path / "ckpt2.pt"
    f2.write_bytes(b"corrupt-me-200")
    rec2 = syncer.save_checkpoint(step=200, source_path=f2, metrics={"elo": 1600.0})

    # Corrupt newest uploaded archive on remote storage
    (remote / rec2.filename).write_bytes(b"truncated-corrupted-bytes")

    resumed_rec, resumed_path = syncer.load_latest(tmp_path / "resume")
    assert resumed_rec.step == 100
    assert resumed_path.read_bytes() == b"good-checkpoint-100"

    # If ALL checkpoints are corrupted, fail loudly
    (remote / "checkpoint_step_000000100.tar.gz").unlink()
    with pytest.raises(ValueError, match="failed verification"):
        syncer.load_latest(tmp_path / "resume_fail")


def test_retention_policy_keeps_latest_topk_and_milestones(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    backend = LocalBackend(remote)
    syncer = CheckpointSyncer(backend, keep_top_k=2, milestone_interval=100)

    payloads = [
        (50, 1200.0),
        (100, 1300.0),  # milestone
        (150, 1600.0),  # top-1
        (200, 1400.0),  # milestone
        (250, 1550.0),  # top-2
        (300, 1350.0),  # latest & milestone
    ]
    for step, elo in payloads:
        f = tmp_path / f"m_{step}.pt"
        f.write_bytes(f"step-{step}".encode())
        syncer.save_checkpoint(step=step, source_path=f, metrics={"elo": elo})

    kept_files = {p.name for p in remote.glob("checkpoint_step_*.tar.gz")}
    assert "checkpoint_step_000000050.tar.gz" not in kept_files
    assert "checkpoint_step_000000100.tar.gz" in kept_files  # milestone
    assert "checkpoint_step_000000150.tar.gz" in kept_files  # top-1 elo=1600
    assert "checkpoint_step_000000200.tar.gz" in kept_files  # milestone
    assert "checkpoint_step_000000250.tar.gz" in kept_files  # top-2 elo=1550
    assert "checkpoint_step_000000300.tar.gz" in kept_files  # latest & milestone

    aux = tmp_path / "metrics.jsonl"
    aux.write_text('{"update": 1}\n', encoding="utf-8")
    syncer.sync_auxiliary_file(aux, "metrics.jsonl")
    assert (remote / "metrics.jsonl").read_text(encoding="utf-8") == '{"update": 1}\n'


def test_should_sync_wall_clock_gating(tmp_path: Path) -> None:
    syncer = CheckpointSyncer(LocalBackend(tmp_path / "remote"))
    assert syncer.should_sync(20.0) is True
    syncer.mark_synced(1000.0)
    # Monkeypatch-free check by calling with actual monotonic slightly ahead? Instead test edge:
    syncer.mark_synced()
    assert syncer.should_sync(20.0) is False
    assert syncer.should_sync(0.0) is True


def test_cli_smoke_test_local(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "infra.checkpoint_sync",
            "smoke-test",
            "--backend",
            "local",
            "--local-dir",
            str(tmp_path / "cli_remote"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "OK" in proc.stdout
