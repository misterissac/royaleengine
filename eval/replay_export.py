"""Export crforge LibGDX-compatible replay JSON and step-by-step win-probability analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from crforge_env import LadderConfig, SideSetup, VectorBattle

from sim.action_space import FactorizedActionSpace
from sim.crforge_snapshot import SnapshotManager, default_arena
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, DeckSpec
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@dataclass
class ReplayExportResult:
    """Paths and summary metrics from a recorded replay export."""

    replay_path: Path
    analysis_path: Path
    seed: int
    ticks: int
    decisions: int
    winner: int
    crowns_0: int
    crowns_1: int
    fault: str


def _extract_v_obs(policy: Any) -> float | None:
    val = getattr(policy, "last_v_obs", None)
    return None if val is None else float(val)


def record_match_replay(
    policy0: Any,
    policy1: Any,
    *,
    deck0: DeckSpec = HOG_26_EQ,
    deck1: DeckSpec = META_OPPONENT_DECKS[0],
    seed: int = 42,
    out_prefix: str | Path = "runs/replays/match",
    decision_ticks: int = 5,
    max_ticks: int = 6000,
    max_steps: int = 1200,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> ReplayExportResult:
    """Play one match in crforge and write `<out_prefix>.replay.json` + `.analysis.json`."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    arena = default_arena(tbl)

    prefix = Path(out_prefix).expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    replay_path = prefix.with_suffix(".replay.json")
    analysis_path = prefix.with_suffix(".analysis.json")

    rng0 = np.random.default_rng(seed)
    rng1 = np.random.default_rng(seed + 1)

    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=decision_ticks, max_ticks=max_ticks, arena=arena),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.set_autoreset(False)
        for pol in (policy0, policy1):
            bind = getattr(pol, "bind", None)
            if callable(bind):
                bind(vb)
            reset_state = getattr(pol, "reset_state", None)
            if callable(reset_state):
                reset_state()

        vb.reset(
            [int(seed)],
            list(deck0.cards),
            list(deck1.cards),
            slots0=list(deck0.slots),
            slots1=list(deck1.slots),
            setup0=SideSetup(towers=deck0.tower_troop),
            setup1=SideSetup(towers=deck1.tower_troop),
        )
        s = vb.schema
        act_space = FactorizedActionSpace.from_schema(s)
        elixir_scale = float(s.scales.get("elixir_scale", 10_000))

        timeline: list[dict[str, Any]] = []
        steps_run = 0
        for _ in range(max_steps):
            if vb.dones[0]:
                break
            obs0 = vb.observations[0, 0]
            obs1 = vb.observations[0, 1]
            mask0 = vb.masks[0, 0]
            mask1 = vb.masks[0, 1]

            a0 = int(policy0(obs0, mask0, rng0))
            a1 = int(policy1(obs1, mask1, rng1))
            v0 = _extract_v_obs(policy0)
            v1 = _extract_v_obs(policy1)

            tick = int(s.field(obs0, "tick"))
            timeline.append(
                {
                    "step": steps_run,
                    "tick": tick,
                    "time_s": round(tick * 0.05, 2),
                    "v_obs_seat0": None if v0 is None else round(v0, 4),
                    "win_prob_seat0": None if v0 is None else round(0.5 * (v0 + 1.0), 4),
                    "v_obs_seat1": None if v1 is None else round(v1, 4),
                    "elixir_0": round(float(s.field(obs0, "elixir")) / elixir_scale, 2),
                    "enemy_elixir_est_0": round(
                        float(s.field(obs0, "enemy_elixir")) / elixir_scale, 2
                    ),
                    "own_towers_hp": [
                        int(s.field(obs0, "own_king_hp")),
                        int(s.field(obs0, "own_left_hp")),
                        int(s.field(obs0, "own_right_hp")),
                    ],
                    "enemy_towers_hp": [
                        int(s.field(obs0, "enemy_king_hp")),
                        int(s.field(obs0, "enemy_left_hp")),
                        int(s.field(obs0, "enemy_right_hp")),
                    ],
                    "action0": a0,
                    "action0_str": act_space.format_action(a0),
                    "action1": a1,
                    "action1_str": act_space.format_action(a1),
                }
            )
            vb.actions[0, 0] = a0
            vb.actions[0, 1] = a1
            vb.step()
            steps_run += 1

        replay_str = SnapshotManager.export_replay(vb, 0)
        replay_path.write_text(replay_str, encoding="utf-8")

        info = vb.info(0)
        fault_code = int(info["fault"])
        fault_name = s.fault_names[fault_code]
        summary = {
            "seed": int(seed),
            "deck0": deck0.name,
            "deck1": deck1.name,
            "ticks": int(info["tick"]),
            "decisions": steps_run,
            "winner": int(info["winner"]),
            "crowns_0": int(info["crowns_0"]),
            "crowns_1": int(info["crowns_1"]),
            "fault": fault_name,
            "replay_path": str(replay_path),
            "timeline": timeline,
        }
        analysis_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return ReplayExportResult(
        replay_path=replay_path,
        analysis_path=analysis_path,
        seed=int(seed),
        ticks=int(info["tick"]),
        decisions=steps_run,
        winner=int(info["winner"]),
        crowns_0=int(info["crowns_0"]),
        crowns_1=int(info["crowns_1"]),
        fault=fault_name,
    )


def result_to_dict(res: ReplayExportResult) -> dict[str, Any]:
    """Convert `ReplayExportResult` with string paths for JSON logging."""
    d = asdict(res)
    d["replay_path"] = str(res.replay_path)
    d["analysis_path"] = str(res.analysis_path)
    return d
