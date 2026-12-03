"""Snapshot, fast cloning, Fog-of-War determinization, lookahead, and replay resync for crforge."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from crforge_env import VectorBattle


def default_arena(tables: str | Path) -> str:
    """Return the first non-TrainingCamp arena name from crforge tables (needed for replay_json)."""
    rows = json.loads((Path(tables).expanduser() / "arenas.json").read_text(encoding="utf-8"))[
        "rows"
    ]
    return next(name for name, row in rows.items() if not row["columns"].get("TrainingCamp"))


class SnapshotManager:
    """Ergonomic wrapper around crforge DeepCopy fork, lookahead, and replay resync APIs."""

    @staticmethod
    def fork_exact(
        source_vec: VectorBattle,
        source_idx: int,
        target_vec: VectorBattle,
        target_indices: Sequence[int],
    ) -> None:
        """Clone exact battle state (seat=-1, keeping RNG and hidden state) into target slots."""
        targets = [int(i) for i in target_indices]
        if not targets:
            return
        target_vec.fork_from(source_vec, int(source_idx), -1, targets)

    @staticmethod
    def fork_fair_determinized(
        source_vec: VectorBattle,
        source_idx: int,
        seat: int,
        target_vec: VectorBattle,
        target_indices: Sequence[int],
        shuffles: Sequence[int],
        seeds: Sequence[int],
        unseen_cards: Sequence[Sequence[str]] | None = None,
        unseen_slots: Sequence[Sequence[int]] | None = None,
    ) -> None:
        """Clone battle state as `seat` observes it (withdrawing unseen pending enemy commands,
        reseeding RNG, and shuffling/dealing unseen enemy cards across target forks)."""
        if seat not in (0, 1):
            raise ValueError(f"seat must be 0 or 1 for fair determinized fork, got {seat}")
        targets = [int(i) for i in target_indices]
        if not targets:
            return
        if len(shuffles) != len(targets) or len(seeds) != len(targets):
            raise ValueError("shuffles and seeds must match length of target_indices")
        target_vec.fork_from(
            source_vec,
            int(source_idx),
            int(seat),
            targets,
            shuffles=[int(x) for x in shuffles],
            seeds=[int(x) for x in seeds],
            unseen_cards=unseen_cards,
            unseen_slots=unseen_slots,
        )

    @staticmethod
    def enemy_seen(vec: VectorBattle, index: int, seat: int) -> list[str]:
        """Return enemy cards already revealed to `seat` in battle `index`."""
        return vec.enemy_seen(int(index), int(seat))

    @staticmethod
    def enemy_unseen_slots(vec: VectorBattle, index: int, seat: int) -> list[int]:
        """Return slot flags (0, 1=evo, 2=hero) for enemy deck positions not yet seen by `seat`."""
        return vec.enemy_unseen_slots(int(index), int(seat))

    @staticmethod
    def batched_lookahead(
        vec: VectorBattle,
        indices: Sequence[int] | np.ndarray,
        seats: Sequence[int] | np.ndarray,
        actions: Sequence[int] | np.ndarray,
        horizon_ticks: int,
        reseed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run non-mutating lookahead forks for each `(index, seat, action)` request."""
        if reseed is not None:
            vec.set_lookahead_reseed(int(reseed))
        return vec.lookahead(
            np.asarray(indices, dtype=np.int32),
            np.asarray(seats, dtype=np.int32),
            np.asarray(actions, dtype=np.int32),
            int(horizon_ticks),
        )

    @staticmethod
    def export_replay(vec: VectorBattle, index: int) -> str:
        """Export episode `index` so far as a crforge replay JSON document."""
        return vec.replay_json(int(index))

    @staticmethod
    def resync_from_replay(
        vec: VectorBattle,
        index: int,
        replay: str | Mapping[str, Any],
        start_tick: int,
    ) -> None:
        """Restore battle `index` to exact state at `start_tick` from a replay document."""
        vec.start_from_replay(int(index), replay, int(start_tick))

    @staticmethod
    def resync_batch_from_replays(
        vec: VectorBattle,
        indices: Sequence[int],
        replays: Sequence[str | Mapping[str, Any]],
        start_ticks: Sequence[int],
    ) -> None:
        """Restore multiple battles mid-match from replay documents in parallel."""
        vec.start_from_replays(indices, replays, start_ticks)
