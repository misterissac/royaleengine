"""Statistically powered evaluation gate with paired cluster-bootstrap, McNemar, & c/g audits.

Replaces noisy 24-48 game checks with >= 150-game paired seat-swapped evaluation,
paired cluster-bootstrap confidence intervals, exact two-sided McNemar tests,
opponent cards/game activity audits, plays/min guardrails, and 0-delay exclusion checks.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from crforge_env import LadderConfig, ScriptedBot, SideSetup, VectorBattle

from eval.gauntlet import (
    PolicyWrapper,
    _has_non_pending_fast_chain,
    has_hand_pending_wakeup,
)
from features.card_stats import CardStatsTable, build_is_eq_lut
from sim.action_space import (
    ACTION_WAIT,
    ARENA_COLS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, DeckSpec, get_deck_pool
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.search_teacher import SearchTeacher

logger = logging.getLogger(__name__)

DEFAULT_MIN_GAMES = 150
EXCLUDED_ZERO_DELAY_PATTERNS: tuple[str, ...] = ("hog26-specialist1", "hog26-specialist2")


def validate_opponent_checkpoint(path: str | Path | None) -> None:
    """Reject 0-tick delay OOD FirstLight checkpoints from 20-tick parity & gate runs."""
    if path is None:
        return
    lower = str(path).lower()
    for pat in EXCLUDED_ZERO_DELAY_PATTERNS:
        if pat in lower:
            raise ValueError(
                f"Checkpoint {path!r} uses 0-tick deploy delay ({pat}) and is OOD in "
                "20-tick crforge; excluded per Permanent Law #16."
            )


def _log_binom_pmf(i: int, n: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Compute exact two-sided McNemar binomial p-value in log-space without overflow."""
    b_i = int(b)
    c_i = int(c)
    if b_i < 0 or c_i < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b_i}, c={c_i}")
    n = b_i + c_i
    if n == 0:
        return 1.0
    k = min(b_i, c_i)
    if 2 * k == n:
        return 1.0
    log_terms = [_log_binom_pmf(i, n) for i in range(k + 1)]
    m = max(log_terms)
    tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, max(0.0, 2.0 * tail))


def wilson_ci(
    successes: float,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute Wilson binomial confidence interval for score fraction."""
    if total <= 0:
        return 0.0, 1.0
    n = float(total)
    p = max(0.0, min(1.0, float(successes) / n))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cluster_bootstrap_mean_ci(
    cluster_means: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 12_345,
) -> tuple[float, float, float]:
    """Compute percentile bootstrap CI over cluster-level mean values."""
    arr = np.asarray(cluster_means, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = float(arr.mean())
    if n == 1:
        return point, point, point

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    chunk = max(1, min(int(n_resamples), max(256, 2_000_000 // max(1, n))))
    pos = 0
    while pos < int(n_resamples):
        m = min(chunk, int(n_resamples) - pos)
        idx = rng.integers(0, n, size=(m, n))
        boot_means[pos : pos + m] = arr[idx].mean(axis=1)
        pos += m

    lo, hi = np.quantile(boot_means, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return point, float(lo), float(hi)


@dataclass(frozen=True)
class EpisodeRecord:
    """Single evaluated episode record carrying outcome, seat, activity, and timing stats."""

    pair_id: int
    deck_name: str
    archetype: str
    seed: int
    cand_seat: int
    outcome: float  # 1.0 win, 0.5 draw/truncated, 0.0 loss
    won: bool
    draw: bool
    truncated: bool
    fault: int
    crowns_own: int
    crowns_opp: int
    crown_diff: int
    ticks: int
    duration_min: float
    cand_plays: int
    cand_abilities: int
    cand_ppm: float
    opp_plays: int
    opp_abilities: int
    opp_cards_per_game: float
    cand_wait10_clean: int
    cand_wait10_clean_total: int
    search_triggered: int = 0
    search_decisions: int = 0
    mean_decision_ms: float = 0.0
    p95_decision_ms: float = 0.0
    own_deck_name: str = "hog_26_eq"
    cand_fast_chain_plays: int = 0
    cand_cannons: int = 0
    cand_high_cannons: int = 0
    cand_eq_plays: int = 0
    cand_log_plays: int = 0
    cand_lethal_eq_opps: int = 0
    cand_lethal_eq_hits: int = 0
    cand_ot_lethal_eq_opps: int = 0
    cand_ot_lethal_eq_hits: int = 0
    cand_ot_lethal_eq_window: bool = False
    cand_ot_lethal_eq_cast: bool = False


@dataclass(frozen=True)
class PairedGateStats:
    """Paired statistical comparison between candidate and baseline policies."""

    n_games: int
    n_pairs: int
    cand_score_rate: float
    base_score_rate: float
    delta_score: float
    ci_low: float
    ci_high: float
    mcnemar_b: int
    mcnemar_c: int
    mcnemar_p: float


@dataclass(frozen=True)
class ActivityAudit:
    """Sanity checks guarding against degenerate opponent stalls, spam, and @10 freeze."""

    passed: bool
    opp_mean_cpg: float
    min_opp_cpg: float
    cand_mean_ppm: float
    base_mean_ppm: float | None
    ppm_ratio: float | None
    ppm_ratio_bounds: tuple[float, float]
    wait10_clean_rate: float
    wait10_clean_samples: int
    max_wait10_clean_rate: float
    total_faults: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateConfig:
    """Promotion gate thresholds."""

    min_games: int = DEFAULT_MIN_GAMES
    alpha: float = 0.05
    n_resamples: int = 10_000
    bootstrap_seed: int = 12_345
    min_delta: float = 0.0
    max_p_value: float = 0.05
    target_score_rate: float | None = None
    target_ci_low: float | None = None
    min_opp_cpg: float = 12.0
    ppm_ratio_bounds: tuple[float, float] = (0.80, 1.20)
    min_cand_ppm: float = 5.0
    max_wait10_clean_rate: float = 0.02
    wait10_min_samples: int = 20


@dataclass(frozen=True)
class GateVerdict:
    """Complete evaluation gate output including paired statistics, audit, & breakdowns."""

    passed: bool
    powered: bool
    mode: str  # "paired" | "standalone"
    n_games: int
    n_pairs: int
    score_rate: float
    win_rate: float
    wilson_ci: tuple[float, float]
    cluster_ci: tuple[float, float]
    avg_crown_diff: float
    paired: PairedGateStats | None
    audit: ActivityAudit
    mean_decision_ms: float
    p95_decision_ms: float
    search_trigger_rate: float
    by_archetype: dict[str, dict[str, float]] = field(default_factory=dict)
    by_deck: dict[str, dict[str, float]] = field(default_factory=dict)
    tactical: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_cluster_bootstrap_ci(
    cand_records: Sequence[EpisodeRecord],
    base_records: Sequence[EpisodeRecord],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 12_345,
) -> PairedGateStats:
    """Align `(seed, deck_name, cand_seat)` episodes, cluster by `pair_id`, and score CI/McNemar."""
    if not cand_records or not base_records:
        raise ValueError("Both cand_records and base_records must be non-empty")

    def _index_by_key(
        records: Sequence[EpisodeRecord], label: str
    ) -> dict[tuple[int, str, int], EpisodeRecord]:
        mapping: dict[tuple[int, str, int], EpisodeRecord] = {}
        for r in records:
            key = (int(r.seed), str(r.deck_name), int(r.cand_seat))
            if key in mapping:
                raise ValueError(f"Duplicate {label} key {key} in paired evaluation")
            mapping[key] = r
        return mapping

    cand_map = _index_by_key(cand_records, "candidate")
    base_map = _index_by_key(base_records, "baseline")
    if set(cand_map.keys()) != set(base_map.keys()):
        raise ValueError(
            f"Candidate ({len(cand_map)}) and baseline ({len(base_map)}) evaluation keys "
            "do not match"
        )

    pair_deltas: dict[int, list[float]] = defaultdict(list)
    mcnemar_b = 0  # cand improved over base
    mcnemar_c = 0  # base better than cand
    cand_sum = 0.0
    base_sum = 0.0
    n_games = len(cand_map)

    for key, cr in cand_map.items():
        br = base_map[key]
        cand_sum += float(cr.outcome)
        base_sum += float(br.outcome)
        delta = float(cr.outcome) - float(br.outcome)
        pair_deltas[int(cr.pair_id)].append(delta)
        if delta > 1e-6:
            mcnemar_b += 1
        elif delta < -1e-6:
            mcnemar_c += 1

    cluster_means = np.array(
        [float(np.mean(vals)) for _, vals in sorted(pair_deltas.items())], dtype=np.float64
    )
    delta_point, ci_lo, ci_hi = cluster_bootstrap_mean_ci(
        cluster_means, n_resamples=n_resamples, alpha=alpha, seed=seed
    )
    p_val = exact_mcnemar_pvalue(mcnemar_b, mcnemar_c)
    return PairedGateStats(
        n_games=n_games,
        n_pairs=len(pair_deltas),
        cand_score_rate=cand_sum / float(n_games),
        base_score_rate=base_sum / float(n_games),
        delta_score=delta_point,
        ci_low=ci_lo,
        ci_high=ci_hi,
        mcnemar_b=mcnemar_b,
        mcnemar_c=mcnemar_c,
        mcnemar_p=p_val,
    )


def audit_records(
    cand_records: Sequence[EpisodeRecord],
    base_records: Sequence[EpisodeRecord] | None = None,
    *,
    min_opp_cpg: float = 12.0,
    ppm_ratio_bounds: tuple[float, float] = (0.80, 1.20),
    min_cand_ppm: float = 5.0,
    max_wait10_clean_rate: float = 0.02,
    wait10_min_samples: int = 20,
) -> ActivityAudit:
    """Audit opponent `c/g` activity, candidate tempo `ppm`, `@10` wait, and sim faults."""
    if not cand_records:
        raise ValueError("cand_records must be non-empty")

    reasons: list[str] = []
    opp_cpg = float(np.mean([r.opp_cards_per_game for r in cand_records]))
    cand_ppm = float(np.mean([r.cand_ppm for r in cand_records]))
    total_faults = int(sum(int(r.fault != 0) for r in cand_records))
    w10_n = int(sum(r.cand_wait10_clean for r in cand_records))
    w10_d = int(sum(r.cand_wait10_clean_total for r in cand_records))
    w10_rate = float(w10_n) / float(w10_d) if w10_d > 0 else 0.0

    if total_faults > 0:
        reasons.append(f"simulator_faults={total_faults}")
    if opp_cpg < float(min_opp_cpg):
        reasons.append(f"opp_cpg={opp_cpg:.2f} < {min_opp_cpg:.2f}")

    base_ppm: float | None = None
    ppm_ratio: float | None = None
    if base_records:
        base_ppm = float(np.mean([r.cand_ppm for r in base_records]))
        ppm_ratio = cand_ppm / max(1e-6, base_ppm)
        lo_r, hi_r = float(ppm_ratio_bounds[0]), float(ppm_ratio_bounds[1])
        if not (lo_r <= ppm_ratio <= hi_r):
            reasons.append(
                f"ppm_ratio={ppm_ratio:.3f} outside [{lo_r:.2f}, {hi_r:.2f}] "
                f"(cand={cand_ppm:.2f}, base={base_ppm:.2f})"
            )
    elif cand_ppm < float(min_cand_ppm):
        reasons.append(f"cand_ppm={cand_ppm:.2f} < {min_cand_ppm:.2f}")

    if w10_d >= int(wait10_min_samples) and w10_rate > float(max_wait10_clean_rate):
        reasons.append(
            f"wait10_clean_rate={w10_rate:.4f} ({w10_n}/{w10_d}) > {max_wait10_clean_rate:.4f}"
        )

    return ActivityAudit(
        passed=len(reasons) == 0,
        opp_mean_cpg=opp_cpg,
        min_opp_cpg=float(min_opp_cpg),
        cand_mean_ppm=cand_ppm,
        base_mean_ppm=base_ppm,
        ppm_ratio=ppm_ratio,
        ppm_ratio_bounds=(float(ppm_ratio_bounds[0]), float(ppm_ratio_bounds[1])),
        wait10_clean_rate=w10_rate,
        wait10_clean_samples=w10_d,
        max_wait10_clean_rate=float(max_wait10_clean_rate),
        total_faults=total_faults,
        reasons=tuple(reasons),
    )


def _summarize_groups(
    records: Sequence[EpisodeRecord], key_fn: Any
) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for r in records:
        buckets[str(key_fn(r))].append(r)
    out: dict[str, dict[str, float]] = {}
    for name, items in sorted(buckets.items()):
        n = len(items)
        wins = sum(1 for r in items if r.won)
        draws = sum(1 for r in items if r.draw or r.truncated)
        losses = n - wins - draws
        score = sum(r.outcome for r in items) / float(n)
        out[name] = {
            "games": float(n),
            "wins": float(wins),
            "draws": float(draws),
            "losses": float(losses),
            "score_rate": round(score, 4),
            "win_rate": round(wins / float(n), 4),
            "avg_crown_diff": round(float(np.mean([r.crown_diff for r in items])), 4),
            "opp_cpg": round(float(np.mean([r.opp_cards_per_game for r in items])), 2),
        }
    return out


def _summarize_tactical(records: Sequence[EpisodeRecord]) -> dict[str, Any]:
    n = max(1, len(records))
    cannons_total = sum(int(r.cand_cannons) for r in records)
    cannons_high = sum(int(r.cand_high_cannons) for r in records)
    plays_total = sum(int(r.cand_plays) for r in records)
    fast_chain_total = sum(int(r.cand_fast_chain_plays) for r in records)
    eq_total = sum(int(r.cand_eq_plays) for r in records)
    log_total = sum(int(r.cand_log_plays) for r in records)
    ab_total = sum(int(r.cand_abilities) for r in records)
    lethal_opps = sum(int(r.cand_lethal_eq_opps) for r in records)
    lethal_hits = sum(int(r.cand_lethal_eq_hits) for r in records)
    ot_opps = sum(int(r.cand_ot_lethal_eq_opps) for r in records)
    ot_hits = sum(int(r.cand_ot_lethal_eq_hits) for r in records)
    ot_win_games = sum(1 for r in records if r.cand_ot_lethal_eq_window)
    ot_cast_games = sum(
        1 for r in records if r.cand_ot_lethal_eq_window and r.cand_ot_lethal_eq_cast
    )
    ot_fin_games = sum(
        1
        for r in records
        if r.cand_ot_lethal_eq_window and r.cand_ot_lethal_eq_cast and r.won
    )
    return {
        "cannons_total": cannons_total,
        "cannons_high": cannons_high,
        "high_anti_eq_cannon_rate": (
            round(float(cannons_high) / float(cannons_total), 4) if cannons_total > 0 else None
        ),
        "eq_plays_per_game": round(float(eq_total) / float(n), 3),
        "log_plays_per_game": round(float(log_total) / float(n), 3),
        "abilities_per_game": round(float(ab_total) / float(n), 3),
        "fast_chain_play_frac": round(float(fast_chain_total) / float(max(1, plays_total)), 4),
        "lethal_eq_opps": lethal_opps,
        "lethal_eq_hits": lethal_hits,
        "lethal_eq_play_rate": (
            round(float(lethal_hits) / float(lethal_opps), 4) if lethal_opps > 0 else None
        ),
        "ot_lethal_eq_opps": ot_opps,
        "ot_lethal_eq_hits": ot_hits,
        "ot_lethal_eq_play_rate": (
            round(float(ot_hits) / float(ot_opps), 4) if ot_opps > 0 else None
        ),
        "ot_lethal_eq_window_games": ot_win_games,
        "ot_lethal_eq_cast_games": ot_cast_games,
        "ot_lethal_eq_finished_games": ot_fin_games,
        "ot_lethal_eq_cast_rate": (
            round(float(ot_cast_games) / float(ot_win_games), 4) if ot_win_games > 0 else None
        ),
        "ot_lethal_eq_finish_rate": (
            round(float(ot_fin_games) / float(ot_win_games), 4) if ot_win_games > 0 else None
        ),
    }


def save_records_json(records: Sequence[EpisodeRecord], path: str | Path) -> Path:
    """Serialize `EpisodeRecord` sequence to JSON for cached paired comparisons."""
    out_p = Path(path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps([asdict(r) for r in records], indent=2) + "\n", encoding="utf-8"
    )
    return out_p


def load_records_json(path: str | Path) -> list[EpisodeRecord]:
    """Load `EpisodeRecord` sequence from JSON, ignoring unknown extra fields."""
    src_p = Path(path).expanduser().resolve()
    raw = json.loads(src_p.read_text(encoding="utf-8"))
    allowed = frozenset(EpisodeRecord.__dataclass_fields__.keys())
    return [EpisodeRecord(**{k: v for k, v in item.items() if k in allowed}) for item in raw]


def evaluate_gate(
    cand_records: Sequence[EpisodeRecord],
    base_records: Sequence[EpisodeRecord] | None = None,
    config: GateConfig | None = None,
) -> GateVerdict:
    """Compute final promotion verdict (paired or standalone) with cluster CIs & audits."""
    cfg = config or GateConfig()
    n_games = len(cand_records)
    if n_games == 0:
        raise ValueError("cand_records is empty")

    warnings: list[str] = []
    powered = n_games >= int(cfg.min_games)
    if not powered:
        msg = (
            f"Underpowered gate run: n_games={n_games} < min_games={cfg.min_games}; "
            "treat result as directional only, not a promotion gate."
        )
        warnings.append(msg)
        logger.warning(msg)

    pair_scores: dict[int, list[float]] = defaultdict(list)
    for r in cand_records:
        pair_scores[int(r.pair_id)].append(float(r.outcome))
    cluster_means = np.array(
        [float(np.mean(vs)) for _, vs in sorted(pair_scores.items())], dtype=np.float64
    )
    _, clu_lo, clu_hi = cluster_bootstrap_mean_ci(
        cluster_means,
        n_resamples=cfg.n_resamples,
        alpha=cfg.alpha,
        seed=cfg.bootstrap_seed,
    )
    score_sum = float(sum(r.outcome for r in cand_records))
    score_rate = score_sum / float(n_games)
    win_rate = float(sum(1 for r in cand_records if r.won)) / float(n_games)
    w_ci = wilson_ci(score_sum, n_games)

    audit = audit_records(
        cand_records,
        base_records,
        min_opp_cpg=cfg.min_opp_cpg,
        ppm_ratio_bounds=cfg.ppm_ratio_bounds,
        min_cand_ppm=cfg.min_cand_ppm,
        max_wait10_clean_rate=cfg.max_wait10_clean_rate,
        wait10_min_samples=cfg.wait10_min_samples,
    )

    reasons: list[str] = list(audit.reasons)
    paired: PairedGateStats | None = None
    mode = "paired" if base_records is not None else "standalone"
    if base_records is not None:
        paired = paired_cluster_bootstrap_ci(
            cand_records,
            base_records,
            n_resamples=cfg.n_resamples,
            alpha=cfg.alpha,
            seed=cfg.bootstrap_seed,
        )
        if paired.ci_low <= float(cfg.min_delta):
            reasons.append(f"paired_ci_low={paired.ci_low:+.4f} <= {cfg.min_delta:+.4f}")
        if paired.mcnemar_p >= float(cfg.max_p_value):
            reasons.append(f"mcnemar_p={paired.mcnemar_p:.4f} >= {cfg.max_p_value:.4f}")
    else:
        if cfg.target_score_rate is not None and score_rate < float(cfg.target_score_rate):
            reasons.append(f"score_rate={score_rate:.4f} < {cfg.target_score_rate:.4f}")
        if cfg.target_ci_low is not None and clu_lo < float(cfg.target_ci_low):
            reasons.append(f"cluster_ci_low={clu_lo:.4f} < {cfg.target_ci_low:.4f}")

    tot_search_trig = sum(r.search_triggered for r in cand_records)
    tot_search_dec = sum(r.search_decisions for r in cand_records)
    trig_rate = float(tot_search_trig) / float(max(1, tot_search_dec)) if tot_search_dec else 0.0

    passed = len(reasons) == 0
    return GateVerdict(
        passed=passed,
        powered=powered,
        mode=mode,
        n_games=n_games,
        n_pairs=len(pair_scores),
        score_rate=score_rate,
        win_rate=win_rate,
        wilson_ci=w_ci,
        cluster_ci=(clu_lo, clu_hi),
        avg_crown_diff=float(np.mean([r.crown_diff for r in cand_records])),
        paired=paired,
        audit=audit,
        mean_decision_ms=float(np.mean([r.mean_decision_ms for r in cand_records])),
        p95_decision_ms=float(np.max([r.p95_decision_ms for r in cand_records])),
        search_trigger_rate=trig_rate,
        by_archetype=_summarize_groups(cand_records, lambda r: r.archetype),
        by_deck=_summarize_groups(cand_records, lambda r: r.deck_name),
        tactical=_summarize_tactical(cand_records),
        warnings=tuple(warnings),
        reasons=tuple(reasons),
    )


def _create_opponent(
    opponent_kind: str,
    *,
    card_stats: CardStatsTable,
    everlight_ckpt: str | Path | None = None,
    everlight_dir: str | Path | None = None,
    everlight_device: str = "cpu",
    opponent_ckpt: str | Path | None = None,
    opponent_device: str = "cpu",
    opponent_mirror_average: bool = True,
    verbose: bool = False,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> tuple[str, Any, Any | None]:
    """Instantiate opponent policy cleanly and enforce 0-delay checkpoint exclusion."""
    kind = str(opponent_kind).strip()
    validate_opponent_checkpoint(everlight_ckpt)
    validate_opponent_checkpoint(opponent_ckpt)

    if kind == "scripted":
        return "scripted", ScriptedBot(), None
    if kind == "search_d0":
        return (
            "search_d0",
            SearchTeacher(depth=0, card_stats=card_stats, install=install, tables=tables),
            None,
        )
    if kind == "search_d1":
        return (
            "search_d1",
            SearchTeacher(
                depth=1,
                max_candidates=4,
                horizon_ticks=10,
                card_stats=card_stats,
                install=install,
                tables=tables,
            ),
            None,
        )
    if kind in ("everlight", "everlight_mirror"):
        from teachers.fl_royale_adapter import (
            FirstLightBatchedPolicyOpponent,
            FirstLightCatalogIndex,
        )

        opp = FirstLightBatchedPolicyOpponent(
            checkpoint=everlight_ckpt,
            firstlight_dir=everlight_dir,
            device=everlight_device,
            sample=False,
        )
        opp.start_process(wait_ready=True)
        catalog = FirstLightCatalogIndex(opp.firstlight_dir)
        return kind, opp, catalog
    if kind.startswith("checkpoint:"):
        ckpt_p = kind.split(":", 1)[1]
        validate_opponent_checkpoint(ckpt_p)
        return (
            "checkpoint",
            PolicyWrapper.from_checkpoint(
                ckpt_p,
                device=opponent_device,
                deterministic=True,
                mirror_average=opponent_mirror_average,
            ),
            None,
        )
    if opponent_ckpt is not None:
        return (
            "checkpoint",
            PolicyWrapper.from_checkpoint(
                opponent_ckpt,
                device=opponent_device,
                deterministic=True,
                mirror_average=opponent_mirror_average,
            ),
            None,
        )
    raise ValueError(
        f"Unsupported opponent_kind={opponent_kind!r}. Use everlight, everlight_mirror, "
        "scripted, search_d0, search_d1, or checkpoint:<path>."
    )


def evaluate_policy_records(
    candidate: Any,
    *,
    opponent_kind: str = "everlight",
    num_games: int = DEFAULT_MIN_GAMES,
    own_deck: DeckSpec = HOG_26_EQ,
    own_decks: Sequence[DeckSpec] | None = None,
    opp_decks: Sequence[DeckSpec] = META_OPPONENT_DECKS,
    seed: int = 30_000,
    decision_ticks: int = 10,
    fast_chain_ticks: int = 1,
    max_fast_chain: int = 3,
    hand_pending_wakeup: bool = False,
    max_ticks: int = 0,
    level: int = 11,
    tower_level: int = 11,
    batch_envs: int = 8,
    threads: int = 4,
    everlight_ckpt: str | Path | None = None,
    everlight_dir: str | Path | None = None,
    everlight_device: str = "cpu",
    opponent_ckpt: str | Path | None = None,
    opponent_device: str = "cpu",
    opponent_mirror_average: bool = True,
    verbose: bool = False,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> list[EpisodeRecord]:
    """Run paired seat-swapped `crforge` evaluation collecting per-episode gate records."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    stats = CardStatsTable(tbl)
    n_games = max(1, int(num_games))

    opp_mode, opp_pol, fl_catalog = _create_opponent(
        opponent_kind,
        card_stats=stats,
        everlight_ckpt=everlight_ckpt,
        everlight_dir=everlight_dir,
        everlight_device=everlight_device,
        opponent_ckpt=opponent_ckpt,
        opponent_device=opponent_device,
        opponent_mirror_average=opponent_mirror_average,
        install=inst,
        tables=tbl,
    )

    is_el = opp_mode in ("everlight", "everlight_mirror")
    is_mirror = opp_mode == "everlight_mirror"
    is_d1 = opp_mode == "search_d1"
    has_search_vb = callable(getattr(candidate, "act_with_vb", None))
    cand_supports_chain = bool(getattr(candidate, "supports_fast_chain", False))
    use_chain = cand_supports_chain and (0 < int(fast_chain_ticks) < int(decision_ticks))
    vb_ticks = int(fast_chain_ticks) if use_chain else int(decision_ticks)
    sub_steps = max(1, int(decision_ticks) // vb_ticks)
    max_ch = min(max(1, int(max_fast_chain)), sub_steps)
    n_envs = min(max(1, int(batch_envs)), n_games)
    ladder_max_ticks = 0 if int(max_ticks) <= 0 else int(max_ticks)

    records: list[EpisodeRecord] = []

    try:
        with VectorBattle(
            n_envs,
            min(max(1, int(threads)), n_envs),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=vb_ticks,
                level=int(level),
                tower_level=int(tower_level),
                max_ticks=ladder_max_ticks,
            ),
            jvm_args=default_jvm_args(),
        ) as vb:
            vb.set_autoreset(True)
            s = vb.schema
            ab_cmd_idx = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)
            ab_slots = min(s.ability_slots, len(ab_cmd_idx))
            pending_count_idx = s.header["pending_count"][0]
            elixir_idx = s.header["elixir"][0]
            elixir_scale = float(s.scales.get("elixir_scale", 10_000))
            enemy_play_cnt_idx = s.header["enemy_play_count"][0]
            crowns_idx = s.header["crowns"][0]
            crowns_en_idx = s.header["crowns_enemy"][0]
            tick_idx = s.header["tick"][0]
            overtime_idx = s.header["overtime"][0]
            en_l_hp_idx = s.header["enemy_left_hp"][0]
            en_l_max_idx = s.header["enemy_left_max_hp"][0]
            en_r_hp_idx = s.header["enemy_right_hp"][0]
            en_r_max_idx = s.header["enemy_right_max_hp"][0]
            hand_card_idx = np.asarray(s.header["hand_card"], dtype=np.int64)
            winner_idx = s.info["winner"]
            fault_idx = s.info["fault"]
            hand_pending_idx = np.asarray(s.header["hand_pending"], dtype=np.int64)
            vocab_list = list(vb.vocabulary)
            cannon_vid = vocab_list.index("Cannon") if "Cannon" in vocab_list else -1
            log_vid = vocab_list.index("BarbLog") if "BarbLog" in vocab_list else -1
            eq_lut = build_is_eq_lut(vocab_list, len(vocab_list) + 1)

            cand_bind = getattr(candidate, "bind", None)
            if callable(cand_bind):
                cand_bind(vb)
            opp_bind = getattr(opp_pol, "bind", None)
            if callable(opp_bind):
                opp_bind(vb)

            # Keep per-env PolicyWrapper instances only for non-batched backends (e.g. ONNX)
            cand_batched_torch = (
                isinstance(candidate, PolicyWrapper) and candidate.backend == "torch"
            )
            opp_batched_torch = (
                opp_mode == "checkpoint"
                and isinstance(opp_pol, PolicyWrapper)
                and opp_pol.backend == "torch"
            )
            opp_wrappers: list[Any] | None = None
            if opp_mode == "checkpoint" and not opp_batched_torch:
                ckpt_arg = (
                    opponent_kind.split(":", 1)[1]
                    if str(opponent_kind).startswith("checkpoint:")
                    else opponent_ckpt
                )
                opp_wrappers = [
                    PolicyWrapper.from_checkpoint(
                        ckpt_arg,
                        device=opponent_device,
                        deterministic=True,
                        mirror_average=opponent_mirror_average,
                    ).bind(vb)
                    for _ in range(n_envs)
                ]

            cand_wrappers: list[Any] | None = None
            if (
                isinstance(candidate, PolicyWrapper)
                and candidate.backend != "callable"
                and not cand_batched_torch
                and n_envs > 1
            ):
                cand_wrappers = [candidate]
                for _ in range(1, n_envs):
                    if candidate.backend == "torch" and candidate._ckpt_path is not None:
                        cw = PolicyWrapper.from_checkpoint(
                            candidate._ckpt_path,
                            device=str(candidate.device),
                            deterministic=candidate.deterministic,
                            mirror_average=candidate.mirror_average,
                        ).bind(vb)
                    elif candidate.backend == "torch" and candidate._model is not None:
                        cw = PolicyWrapper.from_model(
                            candidate._model,
                            device=str(candidate.device),
                            deterministic=candidate.deterministic,
                            mirror_average=candidate.mirror_average,
                            tables_dir=tbl,
                        ).bind(vb)
                    elif candidate.backend == "onnx" and candidate._onnx_path is not None:
                        cw = PolicyWrapper.from_onnx(
                            candidate._onnx_path,
                            deterministic=candidate.deterministic,
                            mirror_average=candidate.mirror_average,
                        ).bind(vb)
                    else:
                        cw = candidate
                    cand_wrappers.append(cw)

            for chunk_start in range(0, n_games, n_envs):
                n_chunk = min(n_envs, n_games - chunk_start)
                pair_ids: list[int] = []
                ep_own_decks: list[DeckSpec] = []
                ep_decks: list[DeckSpec] = []
                ep_seeds: list[int] = []
                cand_seats = np.zeros(n_envs, dtype=np.int32)
                d0_list: list[list[str]] = []
                d1_list: list[list[str]] = []
                sl0_list: list[list[int]] = []
                sl1_list: list[list[int]] = []
                st0_list: list[SideSetup] = []
                st1_list: list[SideSetup] = []
                cand_rngs: list[np.random.Generator] = []
                opp_rngs: list[np.random.Generator] = []

                for i in range(n_envs):
                    g = chunk_start + (i if i < n_chunk else 0)
                    p_id = g // 2
                    c_seat = g % 2
                    cand_deck = (
                        own_decks[(p_id * 7 + 3) % len(own_decks)]
                        if own_decks
                        else own_deck
                    )
                    opp_deck = (
                        cand_deck
                        if is_mirror
                        else (
                            opp_decks[p_id % len(opp_decks)]
                            if len(opp_decks) > 0
                            else cand_deck
                        )
                    )
                    ep_seed = int(seed + p_id)
                    if i < n_chunk:
                        pair_ids.append(p_id)
                        ep_own_decks.append(cand_deck)
                        ep_decks.append(opp_deck)
                        ep_seeds.append(ep_seed)
                    cand_seats[i] = c_seat
                    cand_rngs.append(np.random.default_rng(seed + g * 2 + 1))
                    opp_rngs.append(np.random.default_rng(seed + g * 2 + 2))
                    if c_seat == 0:
                        d0_list.append(list(cand_deck.cards))
                        sl0_list.append(list(cand_deck.slots))
                        st0_list.append(SideSetup(towers=cand_deck.tower_troop))
                        d1_list.append(list(opp_deck.cards))
                        sl1_list.append(list(opp_deck.slots))
                        st1_list.append(SideSetup(towers=opp_deck.tower_troop))
                    else:
                        d0_list.append(list(opp_deck.cards))
                        sl0_list.append(list(opp_deck.slots))
                        st0_list.append(SideSetup(towers=opp_deck.tower_troop))
                        d1_list.append(list(cand_deck.cards))
                        sl1_list.append(list(cand_deck.slots))
                        st1_list.append(SideSetup(towers=cand_deck.tower_troop))

                vb.reset(
                    ep_seeds + [seed] * (n_envs - len(ep_seeds)),
                    d0_list,
                    d1_list,
                    slots0=sl0_list,
                    slots1=sl1_list,
                    setup0=st0_list,
                    setup1=st1_list,
                )

                if hasattr(candidate, "reset_state"):
                    candidate.reset_state()
                if cand_wrappers is not None:
                    for cw in cand_wrappers:
                        if hasattr(cw, "reset_state"):
                            cw.reset_state()
                if opp_wrappers is not None:
                    for ow in opp_wrappers:
                        ow.reset_state()
                elif hasattr(opp_pol, "reset_state"):
                    opp_pol.reset_state()

                fl_adapters: dict[int, Any] = {}
                if is_el:
                    from teachers.fl_royale_adapter import CrforgeToFirstLightAdapter

                    assert fl_catalog is not None
                    for i in range(n_chunk):
                        o_seat = 1 - int(cand_seats[i])
                        adapter = CrforgeToFirstLightAdapter(
                            fl_catalog,
                            s,
                            vb.vocabulary,
                            seat=o_seat,
                            own_deck=d0_list[i] if o_seat == 0 else d1_list[i],
                            own_slots=sl0_list[i] if o_seat == 0 else sl1_list[i],
                            enemy_deck=d1_list[i] if o_seat == 0 else d0_list[i],
                            enemy_slots=sl1_list[i] if o_seat == 0 else sl0_list[i],
                            own_tower_troop=(
                                st0_list[i].towers if o_seat == 0 else st1_list[i].towers
                            ),
                            enemy_tower_troop=(
                                st1_list[i].towers if o_seat == 0 else st0_list[i].towers
                            ),
                            episode_id=f"gate_{chunk_start + i}",
                            seed=int(ep_seeds[i]),
                        )
                        fl_adapters[i] = adapter
                        opp_pol.start_session(
                            f"gate_{i}",
                            adapter,
                            vb.observations[i, o_seat],
                            vb.masks[i, o_seat],
                        )

                done_ep = np.zeros(n_envs, dtype=bool)
                done_ep[n_chunk:] = True
                tick_in_window = 0
                cand_chain_cnt = np.zeros(n_envs, dtype=np.int32)
                cand_last_nw = np.zeros(n_envs, dtype=bool)
                prev_hp = np.zeros((n_envs, HAND_SLOTS), dtype=bool)

                cand_plays = np.zeros(n_envs, dtype=np.int32)
                cand_abs = np.zeros(n_envs, dtype=np.int32)
                cand_fc_plays = np.zeros(n_envs, dtype=np.int32)
                cand_cannons = np.zeros(n_envs, dtype=np.int32)
                cand_high_cannons = np.zeros(n_envs, dtype=np.int32)
                cand_eq_plays = np.zeros(n_envs, dtype=np.int32)
                cand_log_plays = np.zeros(n_envs, dtype=np.int32)
                cand_lethal_eq_opps = np.zeros(n_envs, dtype=np.int32)
                cand_lethal_eq_hits = np.zeros(n_envs, dtype=np.int32)
                cand_ot_lethal_eq_opps = np.zeros(n_envs, dtype=np.int32)
                cand_ot_lethal_eq_hits = np.zeros(n_envs, dtype=np.int32)
                ot_lethal_eq_win = np.zeros(n_envs, dtype=bool)
                ot_lethal_eq_cast = np.zeros(n_envs, dtype=bool)
                opp_plays_act = np.zeros(n_envs, dtype=np.int32)

                def _record_cand_tactics(
                    i_env: int,
                    c_seat_i: int,
                    a_c: int,
                    *,
                    is_fast_chain: bool,
                    _plays: np.ndarray = cand_plays,
                    _abs: np.ndarray = cand_abs,
                    _fc_plays: np.ndarray = cand_fc_plays,
                    _cannons: np.ndarray = cand_cannons,
                    _high_cannons: np.ndarray = cand_high_cannons,
                    _eq_plays: np.ndarray = cand_eq_plays,
                    _log_plays: np.ndarray = cand_log_plays,
                    _leq_opps: np.ndarray = cand_lethal_eq_opps,
                    _leq_hits: np.ndarray = cand_lethal_eq_hits,
                    _ot_opps: np.ndarray = cand_ot_lethal_eq_opps,
                    _ot_hits: np.ndarray = cand_ot_lethal_eq_hits,
                    _ot_win: np.ndarray = ot_lethal_eq_win,
                    _ot_cast: np.ndarray = ot_lethal_eq_cast,
                ) -> None:
                    obs_i = vb.observations[i_env, c_seat_i]
                    mask_i = vb.masks[i_env, c_seat_i]
                    eq_playable = False
                    for h_sl in range(HAND_SLOTS):
                        h_cid = int(obs_i[hand_card_idx[h_sl]])
                        sl_s = 1 + h_sl * NUM_TILES
                        if (
                            h_cid >= 0
                            and (h_cid + 1) < len(eq_lut)
                            and bool(eq_lut[h_cid + 1])
                            and bool(mask_i[sl_s : sl_s + NUM_TILES].any())
                        ):
                            eq_playable = True
                            break
                    en_l_hp = float(obs_i[en_l_hp_idx])
                    en_l_max = max(1.0, float(obs_i[en_l_max_idx]))
                    en_r_hp = float(obs_i[en_r_hp_idx])
                    en_r_max = max(1.0, float(obs_i[en_r_max_idx]))
                    en_l_frac = en_l_hp / en_l_max
                    en_r_frac = en_r_hp / en_r_max
                    has_lethal_win = (0.0 < en_l_frac <= 0.18) or (0.0 < en_r_frac <= 0.18)
                    in_ot = int(obs_i[overtime_idx]) > 0
                    if in_ot and has_lethal_win and eq_playable:
                        _ot_win[i_env] = True

                    if 1 <= a_c < FIRST_ABILITY_ACTION:
                        _plays[i_env] += 1
                        if is_fast_chain:
                            _fc_plays[i_env] += 1
                        sl_i, tile_i = divmod(a_c - 1, NUM_TILES)
                        cid_i = int(obs_i[hand_card_idx[sl_i]])
                        is_eq_act = (
                            cid_i >= 0
                            and (cid_i + 1) < len(eq_lut)
                            and bool(eq_lut[cid_i + 1])
                        )
                        if cid_i == cannon_vid and cannon_vid >= 0:
                            _cannons[i_env] += 1
                            if (tile_i // ARENA_COLS) >= 12:
                                _high_cannons[i_env] += 1
                        if is_eq_act:
                            _eq_plays[i_env] += 1
                        if cid_i == log_vid and log_vid >= 0:
                            _log_plays[i_env] += 1
                        if has_lethal_win and eq_playable:
                            _leq_opps[i_env] += 1
                            if is_eq_act:
                                _leq_hits[i_env] += 1
                            if in_ot:
                                _ot_opps[i_env] += 1
                                if is_eq_act:
                                    _ot_hits[i_env] += 1
                                    _ot_cast[i_env] = True
                    elif a_c >= FIRST_ABILITY_ACTION:
                        _abs[i_env] += 1
                opp_abs_act = np.zeros(n_envs, dtype=np.int32)
                w10_clean = np.zeros(n_envs, dtype=np.int32)
                w10_total = np.zeros(n_envs, dtype=np.int32)
                search_trig = np.zeros(n_envs, dtype=np.int32)
                search_dec = np.zeros(n_envs, dtype=np.int32)
                dec_ms: list[list[float]] = [[] for _ in range(n_envs)]
                last_ticks = np.zeros(n_envs, dtype=np.int32)
                last_crowns_own = np.zeros(n_envs, dtype=np.int32)
                last_crowns_opp = np.zeros(n_envs, dtype=np.int32)
                last_enemy_play_cnt = np.zeros(n_envs, dtype=np.int32)
                final_winner = np.zeros(n_envs, dtype=np.int32)
                final_fault = np.zeros(n_envs, dtype=np.int32)

                try:
                    while not bool(done_ep[:n_chunk].all()):
                        active = np.flatnonzero(~done_ep)
                        full_actions = np.zeros((n_envs, 2), dtype=np.int32)
                        if tick_in_window == 0:
                            cand_chain_cnt[active] = 0
                            cand_last_nw[active] = False
                            if is_d1:
                                opp_seats_a = 1 - cand_seats[active]
                                opp_acts = opp_pol.act_batch(vb, active, opp_seats_a, opp_rngs[0])
                                for k_i, i in enumerate(active):
                                    full_actions[i, int(opp_seats_a[k_i])] = int(opp_acts[k_i])
                            elif is_el:
                                items = [
                                    (
                                        f"gate_{int(i)}",
                                        fl_adapters[int(i)],
                                        vb.observations[int(i), 1 - int(cand_seats[int(i)])],
                                        vb.masks[int(i), 1 - int(cand_seats[int(i)])],
                                    )
                                    for i in active
                                ]
                                acts_el = opp_pol.step_batch(items, sample=False)
                                for i, act_v in zip(active, acts_el, strict=True):
                                    full_actions[int(i), 1 - int(cand_seats[int(i)])] = int(act_v)
                            elif opp_batched_torch:
                                opp_obs = np.stack(
                                    [
                                        vb.observations[int(i), 1 - int(cand_seats[int(i)])]
                                        for i in active
                                    ],
                                    axis=0,
                                )
                                opp_masks = np.stack(
                                    [
                                        vb.masks[int(i), 1 - int(cand_seats[int(i)])]
                                        for i in active
                                    ],
                                    axis=0,
                                )
                                opp_acts = opp_pol.act_batch(
                                    opp_obs,
                                    opp_masks,
                                    active.tolist(),
                                    [opp_rngs[int(i)] for i in active],
                                )
                                for k_i, i in enumerate(active):
                                    full_actions[int(i), 1 - int(cand_seats[int(i)])] = int(
                                        opp_acts[k_i]
                                    )
                            elif opp_wrappers is not None:
                                for i in active:
                                    o_seat = 1 - int(cand_seats[i])
                                    full_actions[i, o_seat] = int(
                                        opp_wrappers[i](
                                            vb.observations[i, o_seat],
                                            vb.masks[i, o_seat],
                                            opp_rngs[i],
                                        )
                                    )
                            else:
                                for i in active:
                                    o_seat = 1 - int(cand_seats[i])
                                    full_actions[i, o_seat] = int(
                                        opp_pol(
                                            vb.observations[i, o_seat],
                                            vb.masks[i, o_seat],
                                            opp_rngs[i],
                                        )
                                    )

                            for i in active:
                                c_seat = int(cand_seats[i])
                                o_seat = 1 - c_seat
                                opp_a = int(full_actions[i, o_seat])
                                if 1 <= opp_a < FIRST_ABILITY_ACTION:
                                    opp_plays_act[i] += 1
                                elif opp_a >= FIRST_ABILITY_ACTION:
                                    opp_abs_act[i] += 1

                            if cand_batched_torch:
                                cand_obs = np.stack(
                                    [
                                        vb.observations[int(i), int(cand_seats[int(i)])]
                                        for i in active
                                    ],
                                    axis=0,
                                )
                                cand_masks = np.stack(
                                    [vb.masks[int(i), int(cand_seats[int(i)])] for i in active],
                                    axis=0,
                                )
                                t0 = time.perf_counter()
                                cand_acts = candidate.act_batch(
                                    cand_obs,
                                    cand_masks,
                                    active.tolist(),
                                    [cand_rngs[int(i)] for i in active],
                                )
                                batch_ms = (time.perf_counter() - t0) * 1000.0
                                for k_i, i in enumerate(active):
                                    c_seat = int(cand_seats[i])
                                    a_cand = int(cand_acts[k_i])
                                    dec_ms[i].append(batch_ms)
                                    full_actions[i, c_seat] = a_cand
                                    prev_hp[i] = vb.observations[i, c_seat, hand_pending_idx] > 0

                                    elx_v = (
                                        float(vb.observations[i, c_seat, elixir_idx])
                                        / elixir_scale
                                    )
                                    if (
                                        elx_v >= 9.95
                                        and bool(vb.masks[i, c_seat, 1:FIRST_ABILITY_ACTION].any())
                                        and int(vb.observations[i, c_seat, pending_count_idx]) == 0
                                    ):
                                        w10_total[i] += 1
                                        if a_cand == ACTION_WAIT:
                                            w10_clean[i] += 1

                                    _record_cand_tactics(i, c_seat, a_cand, is_fast_chain=False)
                                    if a_cand != ACTION_WAIT:
                                        cand_last_nw[i] = True
                                        cand_chain_cnt[i] = 1
                            else:
                                for i in active:
                                    c_seat = int(cand_seats[i])
                                    t0 = time.perf_counter()
                                    if has_search_vb:
                                        a_cand = int(
                                            candidate.act_with_vb(
                                                vb, int(i), c_seat, cand_rngs[i], allow_search=True
                                            )
                                        )
                                        st_s = getattr(candidate, "last_step_stats", None)
                                        search_dec[i] += 1
                                        if st_s is not None and st_s.triggered:
                                            search_trig[i] += 1
                                    else:
                                        pol_i = (
                                            cand_wrappers[i]
                                            if cand_wrappers is not None
                                            else candidate
                                        )
                                        a_cand = int(
                                            pol_i(
                                                vb.observations[i, c_seat],
                                                vb.masks[i, c_seat],
                                                cand_rngs[i],
                                            )
                                        )
                                    dec_ms[i].append((time.perf_counter() - t0) * 1000.0)
                                    full_actions[i, c_seat] = a_cand
                                    prev_hp[i] = vb.observations[i, c_seat, hand_pending_idx] > 0

                                    elx_v = (
                                        float(vb.observations[i, c_seat, elixir_idx])
                                        / elixir_scale
                                    )
                                    if (
                                        elx_v >= 9.95
                                        and bool(vb.masks[i, c_seat, 1:FIRST_ABILITY_ACTION].any())
                                        and int(vb.observations[i, c_seat, pending_count_idx]) == 0
                                    ):
                                        w10_total[i] += 1
                                        if a_cand == ACTION_WAIT:
                                            w10_clean[i] += 1

                                    _record_cand_tactics(i, c_seat, a_cand, is_fast_chain=False)
                                    if a_cand != ACTION_WAIT:
                                        cand_last_nw[i] = True
                                        cand_chain_cnt[i] = 1
                        else:
                            if use_chain:
                                if cand_batched_torch:
                                    wake_envs: list[int] = []
                                    for i in active:
                                        c_seat = int(cand_seats[i])
                                        cur_hp = vb.observations[i, c_seat, hand_pending_idx] > 0
                                        pending_wake = (
                                            bool(hand_pending_wakeup)
                                            and cand_chain_cnt[i] < max_ch
                                            and has_hand_pending_wakeup(
                                                prev_hp[i], cur_hp, vb.masks[i, c_seat]
                                            )
                                        )
                                        chain_wake = (
                                            cand_last_nw[i]
                                            and cand_chain_cnt[i] < max_ch
                                            and _has_non_pending_fast_chain(
                                                vb.observations[i, c_seat],
                                                vb.masks[i, c_seat],
                                                ab_cmd_idx,
                                                ab_slots,
                                            )
                                        )
                                        prev_hp[i] = cur_hp
                                        if pending_wake or chain_wake:
                                            wake_envs.append(int(i))
                                        else:
                                            cand_last_nw[i] = False
                                    if wake_envs:
                                        wake_obs = np.stack(
                                            [
                                                vb.observations[i, int(cand_seats[i])]
                                                for i in wake_envs
                                            ],
                                            axis=0,
                                        )
                                        wake_masks = np.stack(
                                            [vb.masks[i, int(cand_seats[i])] for i in wake_envs],
                                            axis=0,
                                        )
                                        t0 = time.perf_counter()
                                        wake_acts = candidate.act_batch(
                                            wake_obs,
                                            wake_masks,
                                            wake_envs,
                                            [cand_rngs[i] for i in wake_envs],
                                        )
                                        batch_ms = (time.perf_counter() - t0) * 1000.0
                                        for k_i, i in enumerate(wake_envs):
                                            c_seat = int(cand_seats[i])
                                            a_cand = int(wake_acts[k_i])
                                            dec_ms[i].append(batch_ms)
                                            full_actions[i, c_seat] = a_cand
                                            _record_cand_tactics(
                                                i, c_seat, a_cand, is_fast_chain=True
                                            )
                                            if a_cand != ACTION_WAIT:
                                                cand_chain_cnt[i] += 1
                                                cand_last_nw[i] = True
                                            else:
                                                cand_last_nw[i] = False
                                else:
                                    for i in active:
                                        c_seat = int(cand_seats[i])
                                        cur_hp = vb.observations[i, c_seat, hand_pending_idx] > 0
                                        pending_wake = (
                                            bool(hand_pending_wakeup)
                                            and cand_chain_cnt[i] < max_ch
                                            and has_hand_pending_wakeup(
                                                prev_hp[i], cur_hp, vb.masks[i, c_seat]
                                            )
                                        )
                                        chain_wake = (
                                            cand_last_nw[i]
                                            and cand_chain_cnt[i] < max_ch
                                            and _has_non_pending_fast_chain(
                                                vb.observations[i, c_seat],
                                                vb.masks[i, c_seat],
                                                ab_cmd_idx,
                                                ab_slots,
                                            )
                                        )
                                        prev_hp[i] = cur_hp
                                        if pending_wake or chain_wake:
                                            t0 = time.perf_counter()
                                            if has_search_vb:
                                                a_cand = int(
                                                    candidate.act_with_vb(
                                                        vb,
                                                        int(i),
                                                        c_seat,
                                                        cand_rngs[i],
                                                        allow_search=False,
                                                    )
                                                )
                                            else:
                                                pol_i = (
                                                    cand_wrappers[i]
                                                    if cand_wrappers is not None
                                                    else candidate
                                                )
                                                a_cand = int(
                                                    pol_i(
                                                        vb.observations[i, c_seat],
                                                        vb.masks[i, c_seat],
                                                        cand_rngs[i],
                                                    )
                                                )
                                            dec_ms[i].append((time.perf_counter() - t0) * 1000.0)
                                            full_actions[i, c_seat] = a_cand
                                            _record_cand_tactics(
                                                i, c_seat, a_cand, is_fast_chain=True
                                            )
                                            if a_cand != ACTION_WAIT:
                                                cand_chain_cnt[i] += 1
                                                cand_last_nw[i] = True
                                            else:
                                                cand_last_nw[i] = False
                                        else:
                                            cand_last_nw[i] = False

                        vb.step(full_actions)
                        tick_in_window = (tick_in_window + 1) % sub_steps

                        for i in active:
                            c_seat = int(cand_seats[i])
                            last_ticks[i] = int(vb.observations[i, c_seat, tick_idx])
                            last_crowns_own[i] = int(vb.observations[i, c_seat, crowns_idx])
                            last_crowns_opp[i] = int(vb.observations[i, c_seat, crowns_en_idx])
                            last_enemy_play_cnt[i] = max(
                                int(last_enemy_play_cnt[i]),
                                int(vb.observations[i, c_seat, enemy_play_cnt_idx]),
                            )
                            if bool(vb.dones[i]):
                                done_ep[i] = True
                                final_winner[i] = int(vb.infos[i, winner_idx])
                                final_fault[i] = int(vb.infos[i, fault_idx])
                                if is_el:
                                    opp_pol.end_session(f"gate_{int(i)}")
                finally:
                    if is_el:
                        for i in range(n_chunk):
                            opp_pol.end_session(f"gate_{int(i)}")

                for i in range(n_chunk):
                    c_seat = int(cand_seats[i])
                    winner = int(final_winner[i])
                    fault = int(final_fault[i])
                    won = winner == c_seat
                    lost = winner == (1 - c_seat)
                    draw = winner == s.winner_draw
                    truncated = (not won) and (not lost) and (not draw)
                    outcome = 1.0 if won else (0.0 if lost else 0.5)
                    ticks_i = max(1, int(last_ticks[i]))
                    dur_min = float(ticks_i) / 1200.0  # 20 ticks/sec * 60 sec/min
                    opp_cpg_i = float(max(int(last_enemy_play_cnt[i]), int(opp_plays_act[i])))
                    ms_arr = np.asarray(dec_ms[i], dtype=np.float64) if dec_ms[i] else np.zeros(1)
                    records.append(
                        EpisodeRecord(
                            pair_id=pair_ids[i],
                            deck_name=ep_decks[i].name,
                            archetype=ep_decks[i].archetype,
                            seed=ep_seeds[i],
                            cand_seat=c_seat,
                            outcome=outcome,
                            won=won,
                            draw=draw,
                            truncated=truncated,
                            fault=fault,
                            crowns_own=int(last_crowns_own[i]),
                            crowns_opp=int(last_crowns_opp[i]),
                            crown_diff=int(last_crowns_own[i] - last_crowns_opp[i]),
                            ticks=ticks_i,
                            duration_min=dur_min,
                            cand_plays=int(cand_plays[i]),
                            cand_abilities=int(cand_abs[i]),
                            cand_ppm=float(cand_plays[i]) / max(0.05, dur_min),
                            opp_plays=int(opp_plays_act[i]),
                            opp_abilities=int(opp_abs_act[i]),
                            opp_cards_per_game=opp_cpg_i,
                            cand_wait10_clean=int(w10_clean[i]),
                            cand_wait10_clean_total=int(w10_total[i]),
                            search_triggered=int(search_trig[i]),
                            search_decisions=int(search_dec[i]),
                            mean_decision_ms=float(ms_arr.mean()),
                            p95_decision_ms=float(np.percentile(ms_arr, 95)),
                            own_deck_name=ep_own_decks[i].name,
                            cand_fast_chain_plays=int(cand_fc_plays[i]),
                            cand_cannons=int(cand_cannons[i]),
                            cand_high_cannons=int(cand_high_cannons[i]),
                            cand_eq_plays=int(cand_eq_plays[i]),
                            cand_log_plays=int(cand_log_plays[i]),
                            cand_lethal_eq_opps=int(cand_lethal_eq_opps[i]),
                            cand_lethal_eq_hits=int(cand_lethal_eq_hits[i]),
                            cand_ot_lethal_eq_opps=int(cand_ot_lethal_eq_opps[i]),
                            cand_ot_lethal_eq_hits=int(cand_ot_lethal_eq_hits[i]),
                            cand_ot_lethal_eq_window=bool(ot_lethal_eq_win[i]),
                            cand_ot_lethal_eq_cast=bool(ot_lethal_eq_cast[i]),
                        )
                    )
                if verbose:
                    wins_so_far = sum(1 for r in records if r.won)
                    print(
                        f"[rl_gate] {len(records)}/{n_games} games complete "
                        f"(wins={wins_so_far}/{len(records)})",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        if hasattr(opp_pol, "close"):
            opp_pol.close()

    return records


def _build_candidate_from_args(args: argparse.Namespace, tables: Path, install: Path) -> Any:
    if args.use_search:
        from search.rollout_search import RolloutSearchConfig, RolloutSearchPolicy

        cfg = RolloutSearchConfig(
            num_worlds=args.search_worlds,
            num_candidates=args.search_candidates,
            opp_reply_mode=args.search_opp_mode,
            leaf_value_mode=args.search_leaf_mode,
            anti_stall_elixir=args.search_anti_stall_elixir,
            min_override_margin=args.search_override_margin,
            mirror_average_root=args.mirror_average,
        )
        return RolloutSearchPolicy.from_checkpoint(
            args.candidate,
            config=cfg,
            device=args.device,
            tables_dir=tables,
            install=install,
        )
    return PolicyWrapper.from_checkpoint(
        args.candidate,
        device=args.device,
        deterministic=True,
        mirror_average=args.mirror_average,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Statistically powered RL promotion gate.")
    parser.add_argument("--candidate", required=True, help="Candidate checkpoint path (.pt)")
    parser.add_argument(
        "--baseline", default=None, help="Optional paired baseline checkpoint (.pt)"
    )
    parser.add_argument(
        "--opponent",
        default="everlight",
        help=(
            "Opponent: everlight | everlight_mirror | scripted | search_d0 | search_d1 "
            "| checkpoint:<path>"
        ),
    )
    parser.add_argument("--games", type=int, default=DEFAULT_MIN_GAMES)
    parser.add_argument("--min-games", type=int, default=DEFAULT_MIN_GAMES)
    parser.add_argument("--seed", type=int, default=30_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--decision-ticks", type=int, default=10)
    parser.add_argument("--fast-chain-ticks", type=int, default=1)
    parser.add_argument("--mirror-average", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-search", action="store_true")
    parser.add_argument("--search-worlds", type=int, default=2)
    parser.add_argument("--search-candidates", type=int, default=6)
    parser.add_argument(
        "--search-opp-mode", choices=("auto", "heuristic", "model"), default="auto"
    )
    parser.add_argument("--search-leaf-mode", choices=("p_win", "v_obs", "blend"), default="blend")
    parser.add_argument("--search-anti-stall-elixir", type=float, default=9.8)
    parser.add_argument("--search-override-margin", type=float, default=0.03)
    parser.add_argument("--everlight-ckpt", default=None)
    parser.add_argument("--everlight-dir", default=None)
    parser.add_argument("--everlight-device", default="cpu")
    parser.add_argument("--batch-envs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--max-p-value", type=float, default=0.05)
    parser.add_argument("--deck-pool", choices=("core", "expanded"), default="core")
    parser.add_argument("--multi-deck-own", action="store_true", default=False)
    parser.add_argument("--records-out", default=None)
    parser.add_argument("--baseline-records", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    opp_decks = get_deck_pool(args.deck_pool)
    own_decks = opp_decks if args.multi_deck_own else None

    cand = _build_candidate_from_args(args, tbl, inst)
    try:
        cand_records = evaluate_policy_records(
            cand,
            opponent_kind=args.opponent,
            num_games=args.games,
            own_decks=own_decks,
            opp_decks=opp_decks,
            seed=args.seed,
            decision_ticks=args.decision_ticks,
            fast_chain_ticks=args.fast_chain_ticks,
            batch_envs=args.batch_envs,
            threads=args.threads,
            everlight_ckpt=args.everlight_ckpt,
            everlight_dir=args.everlight_dir,
            everlight_device=args.everlight_device,
            verbose=True,
            install=inst,
            tables=tbl,
        )
    finally:
        if hasattr(cand, "close"):
            cand.close()

    if args.records_out:
        save_records_json(cand_records, args.records_out)

    base_records: list[EpisodeRecord] | None = None
    if args.baseline:
        base_pol = PolicyWrapper.from_checkpoint(
            args.baseline,
            device=args.device,
            deterministic=True,
            mirror_average=args.mirror_average,
        )
        base_records = evaluate_policy_records(
            base_pol,
            opponent_kind=args.opponent,
            num_games=args.games,
            own_decks=own_decks,
            opp_decks=opp_decks,
            seed=args.seed,
            decision_ticks=args.decision_ticks,
            fast_chain_ticks=args.fast_chain_ticks,
            batch_envs=args.batch_envs,
            threads=args.threads,
            everlight_ckpt=args.everlight_ckpt,
            everlight_dir=args.everlight_dir,
            everlight_device=args.everlight_device,
            verbose=True,
            install=inst,
            tables=tbl,
        )
    elif args.baseline_records:
        base_records = load_records_json(args.baseline_records)

    verdict = evaluate_gate(
        cand_records,
        base_records,
        GateConfig(
            min_games=args.min_games,
            min_delta=args.min_delta,
            max_p_value=args.max_p_value,
        ),
    )
    payload = verdict.to_dict()
    print(json.dumps(payload, indent=2))
    if args.out_json:
        out_p = Path(args.out_json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
