"""Phase 0 benchmark: crforge throughput, DeepCopy fork_from latency, and lookahead latency."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from crforge_env import LadderConfig, VectorBattle
from crforge_env.bench import draw_actions

from sim.crforge_snapshot import SnapshotManager
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths

THROUGHPUT_GRID_FULL: list[tuple[int, int, int]] = [
    (1, 1, 400),
    (16, 1, 200),
    (32, 2, 200),
    (64, 4, 200),
    (128, 4, 150),
    (128, 8, 150),
]

THROUGHPUT_GRID_QUICK: list[tuple[int, int, int]] = [
    (1, 1, 200),
    (16, 1, 100),
    (64, 4, 100),
    (128, 8, 80),
]


def _percentiles_us(samples_ns: list[float]) -> dict[str, float]:
    us = sorted(s / 1_000.0 for s in samples_ns)
    n = len(us)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(us[idx], 2)

    return {
        "mean_us": round(statistics.mean(us), 2),
        "p50_us": pct(0.50),
        "p95_us": pct(0.95),
        "p99_us": pct(0.99),
        "min_us": round(us[0], 2),
        "max_us": round(us[-1], 2),
    }


def benchmark_throughput(
    install: Path,
    tables: Path,
    grid: list[tuple[int, int, int]],
    decision_ticks: int = 5,
    play_rate: float = 0.15,
    fields: bool = False,
) -> list[dict[str, Any]]:
    """Sweep `(envs, threads)` configurations with Hog 2.6 EQ vs cycling meta decks."""
    results: list[dict[str, Any]] = []
    rng = np.random.default_rng(2026)

    for envs, threads, steps in grid:
        deck0 = [list(HOG_26_EQ.cards)] * envs
        slots0 = [list(HOG_26_EQ.slots)] * envs
        deck1 = [list(META_OPPONENT_DECKS[i % len(META_OPPONENT_DECKS)].cards) for i in range(envs)]
        slots1 = [
            list(META_OPPONENT_DECKS[i % len(META_OPPONENT_DECKS)].slots) for i in range(envs)
        ]
        seeds = [1000 + i for i in range(envs)]

        with VectorBattle(
            envs,
            threads,
            install=install,
            tables=tables,
            config=LadderConfig(decision_ticks=decision_ticks, max_ticks=6000),
            fields=fields,
            jvm_args=default_jvm_args(),
        ) as vb:
            vb.reset(seeds, deck0, deck1, slots0=slots0, slots1=slots1)
            # JIT + arena warmup
            for _ in range(30):
                vb.step(draw_actions(vb.masks, rng, play_rate))

            tick_col = vb.schema.info["tick"]
            before = vb.infos[:, tick_col].astype(np.int64)
            total_ticks = 0
            t0 = time.perf_counter()
            for _ in range(steps):
                actions = draw_actions(vb.masks, rng, play_rate)
                vb.step(actions)
                _ = vb.rewards.sum()
                _ = vb.dones.any()
                after = vb.infos[:, tick_col].astype(np.int64)
                total_ticks += int(np.where(after >= before, after - before, after).sum())
                before = after
            elapsed = time.perf_counter() - t0
            decisions = envs * steps
            results.append(
                {
                    "envs": envs,
                    "threads": threads,
                    "steps": steps,
                    "fields": fields,
                    "seconds": round(elapsed, 4),
                    "decisions_per_s": round(decisions / elapsed, 1),
                    "ticks_per_s": round(total_ticks / elapsed, 1),
                    "us_per_decision_call": round((elapsed / steps) * 1e6, 1),
                    "realtime_x": round((total_ticks / elapsed) / 20.0, 1),
                }
            )
    return results


def benchmark_fork_latency(
    install: Path,
    tables: Path,
    batch_sizes: list[int],
    iterations: int = 40,
    warmup_decisions: int = 160,
    threads: int = 4,
) -> list[dict[str, Any]]:
    """Measure per-fork DeepCopy latency from busy mid-game states (both seat=-1 and seat=0)."""
    rng = np.random.default_rng(777)
    max_k = max(batch_sizes)
    rows: list[dict[str, Any]] = []

    with (
        VectorBattle(
            1,
            1,
            install=install,
            tables=tables,
            config=LadderConfig(decision_ticks=5, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as src,
        VectorBattle(
            max_k,
            min(threads, max_k),
            install=install,
            tables=tables,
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
            list(range(1, max_k + 1)),
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )
        # Advance to active mid-game state (~40s) with troops/buildings on board
        for _ in range(warmup_decisions):
            src.step(draw_actions(src.masks, rng, 0.25))
            if src.dones[0]:
                break

        entity_count = int(src.schema.field(src.observations[0, 0], "entity_count"))

        # JIT warmup across exact & determinized modes
        for _ in range(15):
            SnapshotManager.fork_exact(src, 0, dst, list(range(max_k)))
            SnapshotManager.fork_fair_determinized(
                src,
                0,
                seat=0,
                target_vec=dst,
                target_indices=list(range(max_k)),
                shuffles=[100 + i for i in range(max_k)],
                seeds=[200 + i for i in range(max_k)],
            )

        for mode in ("exact_seat_-1", "fair_seat_0"):
            for k in batch_sizes:
                targets = list(range(k))
                shuffles = [1000 + i for i in range(k)]
                seeds = [2000 + i for i in range(k)]
                per_fork_ns: list[float] = []
                batch_ns: list[float] = []
                for it in range(iterations):
                    t0 = time.perf_counter_ns()
                    if mode == "exact_seat_-1":
                        SnapshotManager.fork_exact(src, 0, dst, targets)
                    else:
                        SnapshotManager.fork_fair_determinized(
                            src,
                            0,
                            seat=0,
                            target_vec=dst,
                            target_indices=targets,
                            shuffles=[s + it for s in shuffles],
                            seeds=[s + it for s in seeds],
                        )
                    dt_ns = time.perf_counter_ns() - t0
                    batch_ns.append(float(dt_ns))
                    per_fork_ns.append(dt_ns / float(k))

                per_stats = _percentiles_us(per_fork_ns)
                batch_stats = _percentiles_us(batch_ns)
                rows.append(
                    {
                        "mode": mode,
                        "batch_k": k,
                        "iterations": iterations,
                        "midgame_entities": entity_count,
                        "per_fork_us": per_stats,
                        "batch_call_us": batch_stats,
                    }
                )
    return rows


def benchmark_lookahead(
    install: Path,
    tables: Path,
    horizons_steps: list[int],
    candidates: int = 8,
    iterations: int = 20,
    threads: int = 4,
) -> list[dict[str, Any]]:
    """Measure VectorBattle.lookahead latency for 1.25s (5 steps) and 5s (20 steps) rollouts."""
    rng = np.random.default_rng(909)
    rows: list[dict[str, Any]] = []
    with VectorBattle(
        1,
        threads,
        install=install,
        tables=tables,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        opp = META_OPPONENT_DECKS[1]
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )
        for _ in range(140):
            vb.step(draw_actions(vb.masks, rng, 0.20))
        open_actions = np.flatnonzero(vb.masks[0, 0])
        chosen = [int(open_actions[i % len(open_actions)]) for i in range(candidates)]
        indices = [0] * candidates
        seats = [0] * candidates

        # JIT warmup
        for _ in range(5):
            SnapshotManager.batched_lookahead(
                vb, indices, seats, chosen, horizon_ticks=25, reseed=7
            )

        for steps in horizons_steps:
            horizon_ticks = steps * 5
            per_cand_ns: list[float] = []
            batch_ns: list[float] = []
            for it in range(iterations):
                t0 = time.perf_counter_ns()
                SnapshotManager.batched_lookahead(
                    vb,
                    indices,
                    seats,
                    chosen,
                    horizon_ticks=horizon_ticks,
                    reseed=100 + it,
                )
                dt_ns = time.perf_counter_ns() - t0
                batch_ns.append(float(dt_ns))
                per_cand_ns.append(dt_ns / float(candidates))
            rows.append(
                {
                    "horizon_steps": steps,
                    "horizon_ticks": horizon_ticks,
                    "candidates": candidates,
                    "threads": threads,
                    "iterations": iterations,
                    "per_candidate_us": _percentiles_us(per_cand_ns),
                    "batch_call_us": _percentiles_us(batch_ns),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark crforge throughput and cloning on local/cloud CPUs."
    )
    parser.add_argument("--install", default=None, help="Path to crforge env/build/install/env")
    parser.add_argument("--tables", default=None, help="Path to crforge game tables folder")
    parser.add_argument(
        "--out", default="docs/phase0_bench_m1.json", help="Output JSON report path"
    )
    parser.add_argument("--quick", action="store_true", help="Run shorter sweep for smoke checks")
    parser.add_argument(
        "--threads", type=int, default=4, help="Thread count for fork/lookahead tests"
    )
    args = parser.parse_args()

    java_home = ensure_java_home()
    install, tables = resolve_crforge_paths(args.install, args.tables)

    grid = THROUGHPUT_GRID_QUICK if args.quick else THROUGHPUT_GRID_FULL
    fork_iters = 15 if args.quick else 40
    la_iters = 8 if args.quick else 20

    print(f"Benchmarking crforge | install={install} | tables={tables} | JAVA_HOME={java_home}")
    throughput = benchmark_throughput(install, tables, grid)
    throughput_fields = benchmark_throughput(
        install,
        tables,
        [(64, min(4, os.cpu_count() or 4), 100 if args.quick else 150)],
        fields=True,
    )
    forks = benchmark_fork_latency(
        install, tables, [1, 8, 16, 32], iterations=fork_iters, threads=args.threads
    )
    lookahead = benchmark_lookahead(
        install, tables, [5, 20], candidates=8, iterations=la_iters, threads=args.threads
    )

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "java_home": java_home,
        },
        "throughput": throughput,
        "throughput_fields_enabled": throughput_fields,
        "fork_latency": forks,
        "lookahead_latency": lookahead,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Throughput (Hog 2.6 EQ vs Meta Decks, 5 ticks/decision) ===")
    for row in throughput + throughput_fields:
        print(
            f"envs={row['envs']:3d} threads={row['threads']:2d} fields={str(row['fields']):5s} | "
            f"{row['decisions_per_s']:9.1f} dec/s | {row['ticks_per_s']:10.1f} ticks/s "
            f"({row['realtime_x']:7.1f}x RT)"
        )

    print("\n=== Fork Latency (fork_from) ===")
    for row in forks:
        pf = row["per_fork_us"]
        print(
            f"{row['mode']:14s} k={row['batch_k']:2d} (ents={row['midgame_entities']:2d}) | "
            f"mean={pf['mean_us']:7.2f} us/fork | p50={pf['p50_us']:7.2f} | "
            f"p95={pf['p95_us']:7.2f} | p99={pf['p99_us']:7.2f}"
        )

    print("\n=== Lookahead Latency (k=8 candidates) ===")
    for row in lookahead:
        pc = row["per_candidate_us"]
        bc = row["batch_call_us"]
        print(
            f"horizon={row['horizon_steps']:2d} steps ({row['horizon_ticks']:3d} ticks) | "
            f"per_cand mean={pc['mean_us']:8.2f} us | batch mean={bc['mean_us']:8.2f} us"
        )
    print(f"\nSaved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
