"""Export crforge LibGDX-compatible replay JSON and step-by-step win-probability analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from crforge_env import LadderConfig, SideSetup, VectorBattle

from eval.gauntlet import _has_non_pending_fast_chain
from sim.action_space import ACTION_WAIT, FactorizedActionSpace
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


def _extract_p_win(policy: Any) -> float | None:
    val = getattr(policy, "last_p_win", None)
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
    fast_chain_ticks: int = 1,
    max_fast_chain: int = 3,
    max_ticks: int | None = None,
    max_steps: int = 2000,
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

    p0_chain = bool(getattr(policy0, "supports_fast_chain", False))
    p1_chain = bool(getattr(policy1, "supports_fast_chain", False))
    use_chain = (p0_chain or p1_chain) and (0 < int(fast_chain_ticks) < int(decision_ticks))
    vb_ticks = int(fast_chain_ticks) if use_chain else int(decision_ticks)
    sub_steps = max(1, int(decision_ticks) // vb_ticks)
    max_ch = min(max(1, int(max_fast_chain)), sub_steps)
    ladder_max_ticks = 0 if (max_ticks is None or int(max_ticks) <= 0) else int(max_ticks)

    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=vb_ticks, max_ticks=ladder_max_ticks, arena=arena),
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
        ab_cmd_idx = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)
        ab_slots = min(s.ability_slots, len(ab_cmd_idx))
        act_space = FactorizedActionSpace.from_schema(s)
        elixir_scale = float(s.scales.get("elixir_scale", 10_000))

        timeline: list[dict[str, Any]] = []
        steps_run = 0
        tick_in_window = 0
        ch0_cnt = 0
        ch1_cnt = 0
        last0_nw = False
        last1_nw = False

        while not vb.dones[0] and steps_run < max_steps:
            obs0 = vb.observations[0, 0]
            obs1 = vb.observations[0, 1]
            mask0 = vb.masks[0, 0]
            mask1 = vb.masks[0, 1]

            is_macro = tick_in_window == 0
            queried0 = False
            queried1 = False
            if is_macro:
                ch0_cnt = ch1_cnt = 0
                last0_nw = last1_nw = False
                a0 = int(policy0(obs0, mask0, rng0))
                a1 = int(policy1(obs1, mask1, rng1))
                queried0 = queried1 = True
                if a0 != ACTION_WAIT:
                    last0_nw = True
                    ch0_cnt = 1
                if a1 != ACTION_WAIT:
                    last1_nw = True
                    ch1_cnt = 1
            else:
                if (
                    p0_chain
                    and last0_nw
                    and ch0_cnt < max_ch
                    and _has_non_pending_fast_chain(obs0, mask0, ab_cmd_idx, ab_slots)
                ):
                    a0 = int(policy0(obs0, mask0, rng0))
                    queried0 = True
                    if a0 != ACTION_WAIT:
                        ch0_cnt += 1
                    else:
                        last0_nw = False
                else:
                    a0 = ACTION_WAIT
                    last0_nw = False

                if (
                    p1_chain
                    and last1_nw
                    and ch1_cnt < max_ch
                    and _has_non_pending_fast_chain(obs1, mask1, ab_cmd_idx, ab_slots)
                ):
                    a1 = int(policy1(obs1, mask1, rng1))
                    queried1 = True
                    if a1 != ACTION_WAIT:
                        ch1_cnt += 1
                    else:
                        last1_nw = False
                else:
                    a1 = ACTION_WAIT
                    last1_nw = False

            if is_macro or queried0 or queried1:
                v0 = _extract_v_obs(policy0)
                v1 = _extract_v_obs(policy1)
                p0 = _extract_p_win(policy0)
                p1 = _extract_p_win(policy1)
                win_prob0 = (
                    round(p0, 4)
                    if p0 is not None
                    else (None if v0 is None else round(0.5 * (v0 + 1.0), 4))
                )
                tick = int(s.field(obs0, "tick"))
                timeline.append(
                    {
                        "step": steps_run,
                        "tick": tick,
                        "time_s": round(tick * 0.05, 2),
                        "v_obs_seat0": None if v0 is None else round(v0, 4),
                        "p_win_seat0": None if p0 is None else round(p0, 4),
                        "win_prob_seat0": win_prob0,
                        "v_obs_seat1": None if v1 is None else round(v1, 4),
                        "p_win_seat1": None if p1 is None else round(p1, 4),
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
                steps_run += 1

            vb.actions[0, 0] = a0
            vb.actions[0, 1] = a1
            vb.step()
            tick_in_window = (tick_in_window + 1) % sub_steps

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
