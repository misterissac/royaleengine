"""Unit & live tests for eval/rl_gate.py (paired cluster bootstrap, McNemar, audits)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from crforge_env import LadderConfig, ScriptedBot, SideSetup, VectorBattle

from eval.gauntlet import PolicyWrapper
from eval.rl_gate import (
    EpisodeRecord,
    GateConfig,
    _summarize_tactical,
    audit_records,
    cluster_bootstrap_mean_ci,
    evaluate_gate,
    evaluate_policy_records,
    exact_mcnemar_pvalue,
    load_records_json,
    paired_cluster_bootstrap_ci,
    save_records_json,
    validate_opponent_checkpoint,
    wilson_ci,
)
from features.card_stats import CardStatsTable
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, get_deck_pool
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.search_teacher import SearchTeacher


def _make_record(
    pair_id: int,
    seed: int,
    seat: int,
    outcome: float,
    *,
    deck: str = "xbow_30",
    arch: str = "siege",
    fault: int = 0,
    cand_ppm: float = 12.0,
    opp_cpg: float = 22.0,
    w10_n: int = 0,
    w10_d: int = 25,
) -> EpisodeRecord:
    return EpisodeRecord(
        pair_id=pair_id,
        deck_name=deck,
        archetype=arch,
        seed=seed,
        cand_seat=seat,
        outcome=outcome,
        won=(outcome > 0.75),
        draw=(0.25 <= outcome <= 0.75),
        truncated=False,
        fault=fault,
        crowns_own=2 if outcome > 0.75 else 1,
        crowns_opp=1 if outcome > 0.75 else 2,
        crown_diff=1 if outcome > 0.75 else -1,
        ticks=3600,
        duration_min=3.0,
        cand_plays=int(round(cand_ppm * 3.0)),
        cand_abilities=2,
        cand_ppm=cand_ppm,
        opp_plays=int(round(opp_cpg)),
        opp_abilities=1,
        opp_cards_per_game=opp_cpg,
        cand_wait10_clean=w10_n,
        cand_wait10_clean_total=w10_d,
    )


def test_exact_mcnemar_and_wilson() -> None:
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert exact_mcnemar_pvalue(5, 5) == 1.0
    # 10 vs 0 discordant -> 2 * (0.5 ** 10)
    expected = 2.0 * (0.5**10)
    assert math.isclose(exact_mcnemar_pvalue(10, 0), expected, rel_tol=1e-9)
    assert math.isclose(exact_mcnemar_pvalue(0, 10), expected, rel_tol=1e-9)
    # Large discordant counts must not overflow float
    p_large = exact_mcnemar_pvalue(180, 120)
    assert 0.0 < p_large < 0.001

    lo, hi = wilson_ci(75, 150)
    assert 0.41 < lo < 0.50 < hi < 0.59


def test_paired_cluster_bootstrap_and_alignment() -> None:
    cand: list[EpisodeRecord] = []
    base: list[EpisodeRecord] = []
    for pid in range(80):  # 160 games total
        deck = META_OPPONENT_DECKS[pid % len(META_OPPONENT_DECKS)]
        for seat in (0, 1):
            base_out = 0.0 if (pid + seat) % 3 == 0 else (1.0 if pid % 5 == 0 else 0.0)
            cand_out = 1.0 if base_out == 1.0 or (pid % 4 != 0) else 0.0
            cand.append(
                _make_record(pid, 1000 + pid, seat, cand_out, deck=deck.name, arch=deck.archetype)
            )
            base.append(
                _make_record(pid, 1000 + pid, seat, base_out, deck=deck.name, arch=deck.archetype)
            )

    verdict = evaluate_gate(cand, base, GateConfig(min_games=150))
    assert verdict.powered is True
    assert verdict.passed is True
    assert verdict.paired is not None
    assert verdict.paired.delta_score > 0.2
    assert verdict.paired.ci_low > 0.0
    assert verdict.paired.mcnemar_p < 1e-6

    # Mismatched alignment raises ValueError
    bad_base = list(base[:-1])
    with pytest.raises(ValueError, match="do not match"):
        paired_cluster_bootstrap_ci(cand, bad_base)

    # Zero delta cannot pass strict > 0.0 CI gate
    tie_verdict = evaluate_gate(cand, cand, GateConfig(min_games=150))
    assert tie_verdict.passed is False
    assert any("paired_ci_low" in r for r in tie_verdict.reasons)

    # Cluster CI utility on constant array
    m, lo, hi = cluster_bootstrap_mean_ci([0.25, 0.25, 0.25])
    assert m == pytest.approx(0.25)
    assert lo == pytest.approx(0.25)
    assert hi == pytest.approx(0.25)


def test_activity_audits_and_zero_delay_exclusion() -> None:
    cand = [
        _make_record(pid, 500 + pid, seat, 1.0, opp_cpg=5.0)
        for pid in range(10)
        for seat in (0, 1)
    ]
    audit_low_opp = audit_records(cand)
    assert audit_low_opp.passed is False
    assert any("opp_cpg" in r for r in audit_low_opp.reasons)

    base = [
        _make_record(pid, 500 + pid, seat, 0.0, cand_ppm=10.0)
        for pid in range(10)
        for seat in (0, 1)
    ]
    cand_spam = [
        _make_record(pid, 500 + pid, seat, 1.0, cand_ppm=18.0)
        for pid in range(10)
        for seat in (0, 1)
    ]
    audit_spam = audit_records(cand_spam, base)
    assert audit_spam.passed is False
    assert any("ppm_ratio" in r for r in audit_spam.reasons)

    cand_w10 = [
        _make_record(pid, 500 + pid, seat, 1.0, w10_n=2, w10_d=10)
        for pid in range(5)
        for seat in (0, 1)
    ]
    audit_w10 = audit_records(cand_w10)
    assert audit_w10.passed is False
    assert any("wait10_clean_rate" in r for r in audit_w10.reasons)

    with pytest.raises(ValueError, match="0-tick deploy delay"):
        validate_opponent_checkpoint("third_party/FirstLight_CR/checkpoints/hog26-specialist2.pt")
    with pytest.raises(ValueError, match="0-tick deploy delay"):
        validate_opponent_checkpoint("hog26-specialist1.pt")
    validate_opponent_checkpoint("third_party/FirstLight_CR/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt")


def test_live_gate_smoke_vs_scripted() -> None:
    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    cand = PolicyWrapper.from_callable(SearchTeacher(depth=0, tables=tbl))
    records = evaluate_policy_records(
        cand,
        opponent_kind="scripted",
        num_games=4,
        seed=50_000,
        decision_ticks=10,
        batch_envs=2,
        threads=2,
        install=inst,
        tables=tbl,
    )
    assert len(records) == 4
    verdict = evaluate_gate(records, config=GateConfig(min_games=150))
    assert verdict.powered is False  # 4 < 150 must flag underpowered warning
    assert len(verdict.warnings) == 1
    assert verdict.audit.total_faults == 0


@pytest.mark.parametrize("mirror_average", [True, False])
def test_policy_wrapper_act_batch_parity_and_v31_shrinking_streams(mirror_average: bool) -> None:
    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    with VectorBattle(
        4,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [11, 22, 33, 44],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
            setup0=[SideSetup(towers="King_KnifeTowers") for _ in range(4)],
            setup1=[SideSetup(towers="King_ChefTowers") for _ in range(4)],
        )
        mat = stats.build_vocab_matrix(vb.vocabulary)
        mcfg = DilatedResNetGRUConfig.smoke()
        mcfg.use_tower_troop_obs = True
        model = DilatedResNetGRU(mat, mcfg).eval()

        batched = PolicyWrapper.from_model(
            model,
            device="cpu",
            deterministic=True,
            mirror_average=mirror_average,
            tables_dir=tbl,
        ).bind(vb)
        singles = [
            PolicyWrapper.from_model(
                model,
                device="cpu",
                deterministic=True,
                mirror_average=mirror_average,
                tables_dir=tbl,
            ).bind(vb)
            for _ in range(4)
        ]

        bot = ScriptedBot().bind(vb)
        rng_bot = np.random.default_rng(777)
        # Step through shrinking active stream subsets: [0,1,2,3] -> [0,2,3] -> [2,3] -> [2]
        active_schedule = [
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [0, 2, 3],
            [0, 2, 3],
            [2, 3],
            [2],
            [0, 2, 3],
        ]
        for step_i, active in enumerate(active_schedule):
            obs_batch = np.stack([vb.observations[i, 0] for i in active], axis=0)
            mask_batch = np.stack([vb.masks[i, 0] for i in active], axis=0)
            rngs_batch = [np.random.default_rng(1000 + step_i * 10 + i) for i in active]
            acts_batch = batched.act_batch(obs_batch, mask_batch, active, rngs_batch)

            acts_single = np.asarray(
                [
                    singles[i](
                        vb.observations[i, 0],
                        vb.masks[i, 0],
                        np.random.default_rng(1000 + step_i * 10 + i),
                    )
                    for i in active
                ],
                dtype=np.int32,
            )
            assert np.array_equal(acts_batch, acts_single)

            for i in range(4):
                vb.actions[i, 0] = bot(vb.observations[i, 0], vb.masks[i, 0], rng_bot)
                vb.actions[i, 1] = bot(vb.observations[i, 1], vb.masks[i, 1], rng_bot)
            vb.step()


def test_tactical_summary_records_roundtrip_and_multideck_own(tmp_path: Path) -> None:
    r0 = EpisodeRecord(
        pair_id=0,
        deck_name="xbow_30",
        archetype="siege",
        seed=30_000,
        cand_seat=0,
        outcome=1.0,
        won=True,
        draw=False,
        truncated=False,
        fault=0,
        crowns_own=1,
        crowns_opp=0,
        crown_diff=1,
        ticks=3600,
        duration_min=3.0,
        cand_plays=20,
        cand_abilities=2,
        cand_ppm=6.67,
        opp_plays=22,
        opp_abilities=1,
        opp_cards_per_game=22.0,
        cand_wait10_clean=0,
        cand_wait10_clean_total=5,
        own_deck_name="hog_26_eq",
        cand_fast_chain_plays=2,
        cand_cannons=4,
        cand_high_cannons=1,
        cand_eq_plays=3,
        cand_log_plays=5,
        cand_lethal_eq_opps=2,
        cand_lethal_eq_hits=2,
        cand_ot_lethal_eq_opps=2,
        cand_ot_lethal_eq_hits=1,
        cand_ot_lethal_eq_window=True,
        cand_ot_lethal_eq_cast=True,
    )
    r1 = EpisodeRecord(
        pair_id=0,
        deck_name="xbow_30",
        archetype="siege",
        seed=30_000,
        cand_seat=1,
        outcome=0.0,
        won=False,
        draw=False,
        truncated=False,
        fault=0,
        crowns_own=0,
        crowns_opp=1,
        crown_diff=-1,
        ticks=3600,
        duration_min=3.0,
        cand_plays=20,
        cand_abilities=0,
        cand_ppm=6.67,
        opp_plays=24,
        opp_abilities=0,
        opp_cards_per_game=24.0,
        cand_wait10_clean=0,
        cand_wait10_clean_total=5,
        own_deck_name="hog_26_eq",
        cand_fast_chain_plays=0,
        cand_cannons=4,
        cand_high_cannons=2,
        cand_eq_plays=1,
        cand_log_plays=3,
        cand_lethal_eq_opps=2,
        cand_lethal_eq_hits=0,
        cand_ot_lethal_eq_opps=2,
        cand_ot_lethal_eq_hits=1,
        cand_ot_lethal_eq_window=True,
        cand_ot_lethal_eq_cast=False,
    )
    tac = _summarize_tactical([r0, r1])
    assert tac["cannons_total"] == 8
    assert tac["cannons_high"] == 3
    assert tac["high_anti_eq_cannon_rate"] == pytest.approx(0.375)
    assert tac["fast_chain_play_frac"] == pytest.approx(0.05)
    assert tac["ot_lethal_eq_play_rate"] == pytest.approx(0.5)
    assert tac["ot_lethal_eq_cast_rate"] == pytest.approx(0.5)
    assert tac["ot_lethal_eq_finish_rate"] == pytest.approx(0.5)

    rec_p = save_records_json([r0, r1], tmp_path / "records.json")
    loaded = load_records_json(rec_p)
    assert loaded == [r0, r1]
    verdict = evaluate_gate([r0, r1], loaded, GateConfig(min_games=2))
    assert verdict.paired is not None
    assert verdict.paired.delta_score == pytest.approx(0.0)
    assert verdict.tactical["high_anti_eq_cannon_rate"] == pytest.approx(0.375)

    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    cand = PolicyWrapper.from_callable(SearchTeacher(depth=0, tables=tbl))
    exp_decks = get_deck_pool("expanded")
    multi_recs = evaluate_policy_records(
        cand,
        opponent_kind="scripted",
        num_games=4,
        own_decks=exp_decks,
        opp_decks=exp_decks,
        seed=51_000,
        decision_ticks=10,
        batch_envs=2,
        threads=2,
        install=inst,
        tables=tbl,
    )
    assert len(multi_recs) == 4
    expected_own = [exp_decks[(r.pair_id * 7 + 3) % len(exp_decks)].name for r in multi_recs]
    assert [r.own_deck_name for r in multi_recs] == expected_own
    assert all(r.fault == 0 for r in multi_recs)
