"""Background ONNX/PyTorch Elo evaluation daemon for Oracle Always Free ARM & local runs."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from crforge_env import ScriptedBot, random_opponent

from eval.gauntlet import EloTracker, PolicyWrapper, run_gauntlet
from eval.micro_tests import MicroTestSuite
from eval.replay_export import record_match_replay, result_to_dict
from features.card_stats import CardStatsTable
from features.encoder import (
    ENEMY_SEEN_META_DIM,
    GLOBAL_SCALAR_DIM,
    GRID_BASE_CHANNELS,
    HAND_META_DIM,
    SELF_CYCLE_META_DIM,
)
from infra.checkpoint_sync import CheckpointSyncer, build_backend
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.action_space import ARENA_COLS, ARENA_ROWS, HAND_SLOTS, NUM_TILES
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.jvm_utils import resolve_crforge_paths
from teachers.search_teacher import SearchTeacher


def export_checkpoint_to_onnx(
    ckpt_path: str | Path,
    out_onnx_path: str | Path,
    *,
    quantize_int8: bool = True,
    tables_dir: str | Path | None = None,
) -> Path | None:
    """Export a saved `.pt` checkpoint to ONNX (and optionally dynamic INT8).

    Returns ``None`` cleanly when ``onnx`` / ``onnxruntime`` are unavailable.
    """
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return None

    ckpt = torch.load(Path(ckpt_path).expanduser().resolve(), map_location="cpu")
    mcfg = DilatedResNetGRUConfig.from_checkpoint(ckpt["model_config"], ckpt["model_state"])
    vocab_names = ckpt["vocab_names"]
    _, tbl = resolve_crforge_paths(tables=tables_dir)
    stats = CardStatsTable(tbl)
    card_mat = stats.build_vocab_matrix(vocab_names)
    model = DilatedResNetGRU(card_mat, mcfg).cpu()
    model.load_state_dict_compat(ckpt["model_state"], zero_init_new_branches=False)
    model.eval()

    wrapper = model.export_onnx_wrapper()
    out_path = Path(out_onnx_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path.with_suffix(".fp32.onnx") if quantize_int8 else out_path

    dummy = (
        torch.zeros((1, GRID_BASE_CHANNELS, ARENA_ROWS, ARENA_COLS), dtype=torch.float32),
        torch.zeros((1, ARENA_ROWS, ARENA_COLS), dtype=torch.int64),
        torch.zeros((1, ARENA_ROWS, ARENA_COLS), dtype=torch.int64),
        torch.zeros((1, GLOBAL_SCALAR_DIM), dtype=torch.float32),
        torch.zeros((1, HAND_SLOTS, HAND_META_DIM), dtype=torch.float32),
        torch.zeros((1, HAND_SLOTS), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.int64),
        torch.zeros((1, HAND_SLOTS), dtype=torch.int64),
        torch.zeros((1, 2), dtype=torch.int64),
        torch.zeros((1, 8), dtype=torch.int64),
        torch.zeros((1, 8, ENEMY_SEEN_META_DIM), dtype=torch.float32),
        torch.zeros((1, 8), dtype=torch.int64),
        torch.zeros((1, 8, SELF_CYCLE_META_DIM), dtype=torch.float32),
        torch.ones((1, 4), dtype=torch.bool),
        torch.ones((1, HAND_SLOTS), dtype=torch.bool),
        torch.ones((1, HAND_SLOTS, NUM_TILES), dtype=torch.bool),
        torch.zeros((1, 1, mcfg.gru_dim), dtype=torch.float32),
    )
    input_names = [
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
        "hx",
    ]
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=input_names,
        output_names=["flat_log_probs", "v_obs", "next_hx"],
        opset_version=17,
        do_constant_folding=True,
    )
    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(out_path), weight_type=QuantType.QUInt8)
        fp32_path.unlink(missing_ok=True)
    return out_path


class OciEvalDaemon:
    """Polls CheckpointSyncer, runs gauntlet + micro-tests, and writes Elo leaderboard."""

    def __init__(
        self,
        syncer: CheckpointSyncer,
        *,
        out_dir: str | Path = "runs/eval_daemon",
        episodes_per_opponent: int = 8,
        run_micro_tests: bool = True,
        export_sample_replay: bool = True,
        quantize_int8: bool = True,
        poll_interval_seconds: float = 300.0,
    ) -> None:
        self.syncer = syncer
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_per_opponent = int(episodes_per_opponent)
        self.run_micro_tests = bool(run_micro_tests)
        self.export_sample_replay = bool(export_sample_replay)
        self.quantize_int8 = bool(quantize_int8)
        self.poll_interval_seconds = float(poll_interval_seconds)

        self.history_path = self.out_dir / "elo_history.jsonl"
        self.leaderboard_path = self.out_dir / "elo_leaderboard.json"
        self.elo_tracker = EloTracker()

    def _evaluated_steps(self) -> set[int]:
        if not self.history_path.is_file():
            return set()
        steps: set[int] = set()
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            steps.add(int(json.loads(line)["step"]))
        return steps

    def _update_leaderboard(self) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        if self.history_path.is_file():
            for line in self.history_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entries.append(json.loads(line))
        entries.sort(key=lambda e: e["elo"], reverse=True)
        board = {
            "updated_utc": datetime.now(UTC).isoformat(),
            "best": entries[0] if entries else None,
            "latest": max(entries, key=lambda e: e["step"]) if entries else None,
            "entries": entries,
        }
        self.leaderboard_path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
        return board

    def evaluate_once(self, *, force: bool = False) -> dict[str, Any] | None:
        """Pull latest verified checkpoint and evaluate if not yet evaluated."""
        try:
            rec, restored_path = self.syncer.load_latest(self.out_dir / "pulled")
        except FileNotFoundError:
            return None

        if not force and rec.step in self._evaluated_steps():
            return None

        ckpt_file = restored_path / "latest.pt" if restored_path.is_dir() else restored_path
        onnx_path = export_checkpoint_to_onnx(
            ckpt_file,
            self.out_dir / "onnx" / f"step_{rec.step:09d}.onnx",
            quantize_int8=self.quantize_int8,
        )
        if onnx_path is not None:
            candidate = PolicyWrapper.from_onnx(onnx_path, deterministic=True)
            runtime_backend = "onnx_int8" if self.quantize_int8 else "onnx_fp32"
        else:
            candidate = PolicyWrapper.from_checkpoint(ckpt_file, device="cpu", deterministic=True)
            runtime_backend = "torch_cpu"

        _, tbl = resolve_crforge_paths()
        stats = CardStatsTable(tbl)
        opponents = {
            "random": random_opponent,
            "scripted": ScriptedBot(),
            "search_d0": SearchTeacher(depth=0, card_stats=stats),
        }
        report = run_gauntlet(
            candidate,
            opponents,
            episodes_per_opponent=self.episodes_per_opponent,
            own_deck=HOG_26_EQ,
            opp_decks=META_OPPONENT_DECKS,
            elo_tracker=self.elo_tracker,
        )

        micro_summary: dict[str, Any] | None = None
        if self.run_micro_tests:
            suite = MicroTestSuite()
            micro_res = suite.run(candidate)
            report.micro_pass_rate = round(micro_res.pass_rate, 4)
            micro_summary = {
                "passed": micro_res.passed,
                "total": micro_res.total,
                "pass_rate": round(micro_res.pass_rate, 4),
            }

        replay_info: dict[str, Any] | None = None
        if self.export_sample_replay:
            rep = record_match_replay(
                candidate,
                ScriptedBot(),
                deck0=HOG_26_EQ,
                deck1=META_OPPONENT_DECKS[0],
                seed=rec.step + 1,
                out_prefix=self.out_dir / "replays" / f"step_{rec.step:09d}",
                max_steps=480,
            )
            replay_info = result_to_dict(rep)

        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "step": int(rec.step),
            "sha256": rec.sha256,
            "runtime_backend": runtime_backend,
            "elo": round(report.elo, 1),
            "gauntlet": report.to_dict(),
            "micro_tests": micro_summary,
            "sample_replay": replay_info,
        }
        self.elo_tracker.append_history(self.history_path, record)
        self._update_leaderboard()
        return record

    def run_forever(self, max_iterations: int | None = None) -> None:
        """Continuously poll remote checkpoint store and evaluate new checkpoints."""
        iters = 0
        while max_iterations is None or iters < max_iterations:
            iters += 1
            rec = self.evaluate_once()
            if rec is not None:
                print(
                    f"[oci_eval_daemon] step={rec['step']} backend={rec['runtime_backend']} "
                    f"elo={rec['elo']} wr={rec['gauntlet']['overall_win_rate']:.3f}",
                    flush=True,
                )
            if max_iterations is not None and iters >= max_iterations:
                break
            time.sleep(self.poll_interval_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoyaleEngine 24/7 OCI ARM Elo evaluation daemon")
    parser.add_argument("--backend", default="local", choices=("local", "hf", "r2"))
    parser.add_argument("--local-dir", default="runs/local_remote")
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--r2-bucket", default=None)
    parser.add_argument("--prefix", default="royaleengine/checkpoints")
    parser.add_argument("--out-dir", default="runs/eval_daemon")
    parser.add_argument("--episodes-per-opponent", type=int, default=8)
    parser.add_argument("--poll-seconds", type=float, default=300.0)
    parser.add_argument("--no-micro-tests", action="store_true")
    parser.add_argument("--no-replay", action="store_true")
    parser.add_argument("--no-int8", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    backend = build_backend(
        args.backend,
        local_dir=args.local_dir,
        hf_repo_id=args.hf_repo,
        r2_bucket=args.r2_bucket,
        prefix=args.prefix,
    )
    syncer = CheckpointSyncer(backend)
    daemon = OciEvalDaemon(
        syncer,
        out_dir=args.out_dir,
        episodes_per_opponent=args.episodes_per_opponent,
        run_micro_tests=not args.no_micro_tests,
        export_sample_replay=not args.no_replay,
        quantize_int8=not args.no_int8,
        poll_interval_seconds=args.poll_seconds,
    )
    if args.once:
        res = daemon.evaluate_once(force=args.force)
        print(json.dumps(res, indent=2))
        return 0
    daemon.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
