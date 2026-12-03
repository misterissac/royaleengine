"""Tests for CardStatsTable (all 92 cards + evo/hero), ObsEncoder FoW isolation, and Model."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from crforge_env import LadderConfig, VectorBattle

from features.card_stats import NUM_CARD_STATS, CardStatsTable
from features.encoder import GLOBAL_SCALAR_DIM, GRID_BASE_CHANNELS, ObsEncoder
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def test_card_stats_all_92_cards_and_variants(crforge_paths) -> None:
    _, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    all_cards = sorted({c for d in (HOG_26_EQ, *META_OPPONENT_DECKS) for c in d.cards})
    assert len(all_cards) == 92

    for cname in all_cards + [
        "Firecracker_EV1",
        "Cannon_EV1",
        "KnightHero",
        "BarbLogBarbarianHero",
        "ArcherQueen",
        "MightyMiner",
    ]:
        vec = stats.stats_for_name(cname)
        assert vec.shape == (NUM_CARD_STATS,)
        assert np.isfinite(vec).all(), f"Non-finite stats for {cname}"

    # Spot check physics invariants
    mm = stats.stats_for_name("MightyMiner")
    assert mm[0] == pytest.approx(0.4)  # 4 elixir
    assert mm[21] == 1.0  # has_ability

    fc_evo = stats.stats_for_name("Firecracker_EV1")
    assert fc_evo[20] == 1.0  # has_evo_special
    assert fc_evo[10] == 1.0  # targets_air

    can_evo = stats.stats_for_name("Cannon_EV1")
    assert can_evo[14] == 1.0  # is_building
    assert can_evo[20] == 1.0  # has_evo_special

    eq = stats.stats_for_name("Earthquake")
    assert eq[15] == 1.0  # is_spell
    assert eq[9] > 0.5  # splash_radius 3500/5000=0.70


def test_ctde_fow_isolation_model_params_and_gru_resets(crforge_paths) -> None:
    """Verify Actor logits & V_obs are invariant to hidden opponent state while V_full changes."""
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        for _ in range(30):
            vb.actions[0, 0] = vb.schema.wait
            vb.actions[0, 1] = vb.schema.wait
            vb.step()

        enc = ObsEncoder(vb.schema, vb.vocabulary, stats)
        obs0 = vb.observations[0, 0]
        mask0 = vb.masks[0, 0]
        obs1 = vb.observations[0, 1].copy()
        obs1_perturbed = obs1.copy()
        obs1_perturbed[vb.schema.header["elixir"][0]] = 10_000
        obs1_perturbed[vb.schema.header["hand_card"][0]] = vb.card_id("Golem")

        batch_a = enc.encode_batch(obs0, mask0, opp_obs=obs1)
        batch_b = enc.encode_batch(obs0, mask0, opp_obs=obs1_perturbed)
        assert batch_a.grid_base.shape == (1, GRID_BASE_CHANNELS, 32, 18)
        assert batch_a.global_scalars.shape == (1, GLOBAL_SCALAR_DIM)
        assert np.array_equal(batch_a.grid_base, batch_b.grid_base)
        assert np.array_equal(batch_a.global_scalars, batch_b.global_scalars)

        # Default Backbone A parameter budget check (1.8M - 2.5M)
        model_full = DilatedResNetGRU(enc.card_stats_matrix, DilatedResNetGRUConfig())
        p_cnt = model_full.count_parameters()
        assert 1_800_000 <= p_cnt <= 2_500_000, f"Param count {p_cnt} outside [1.8M, 2.5M]"

        # FoW invariance in eval mode
        model = DilatedResNetGRU(enc.card_stats_matrix, DilatedResNetGRUConfig.smoke())
        model.eval()
        hx = model.init_hidden(1, "cpu")
        with torch.no_grad():
            dist_a, v_obs_a, v_full_a, _ = model.forward_step(
                batch_a.to_torch("cpu"), hx, include_critic_full=True
            )
            dist_b, v_obs_b, v_full_b, _ = model.forward_step(
                batch_b.to_torch("cpu"), hx, include_critic_full=True
            )
        assert torch.equal(dist_a.type_logits, dist_b.type_logits)
        assert torch.equal(dist_a.tile_logits, dist_b.tile_logits)
        assert torch.equal(v_obs_a, v_obs_b)
        assert not torch.allclose(v_full_a, v_full_b)

        # ID embedding dropout active in train(), deterministic in eval()
        model.train()
        torch.manual_seed(123)
        feats_t1 = model.card_encoder(torch.tensor([1, 2, 3, 4]))
        feats_t2 = model.card_encoder(torch.tensor([1, 2, 3, 4]))
        assert not torch.equal(feats_t1, feats_t2)
        model.eval()
        assert torch.equal(
            model.card_encoder(torch.tensor([1, 2, 3, 4])),
            model.card_encoder(torch.tensor([1, 2, 3, 4])),
        )

        # All-masked PLAY_CARD gradient finiteness + GRU hidden reset on dones
        model.train()
        t_seq = {
            k: v.unsqueeze(0).expand(3, 2, *v.shape[1:]).clone()
            for k, v in batch_a.to_torch("cpu").items()
        }
        t_seq["type_mask"][:, :, 1:] = False
        t_seq["slot_mask"][:] = False
        t_seq["tile_mask"][:] = False
        dones = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
        hx0 = model.init_hidden(2, "cpu")
        dist_seq, v_obs_seq, v_full_seq, _ = model.forward_sequence(
            t_seq, hx0, dones, include_critic_full=True
        )
        acts, lp, ent = model.action_head.sample(dist_seq)
        assert torch.all(acts == 0)
        lp_eval, ent_eval = model.action_head.evaluate_actions(dist_seq, acts)
        assert torch.allclose(lp, lp_eval, atol=1e-5)
        assert torch.allclose(ent, ent_eval, atol=1e-5)
        loss = -(lp.mean() + 0.01 * ent.mean()) + v_full_seq.pow(2).mean() + v_obs_seq.pow(2).mean()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()

        # Verify FP16 (AMP) logits do not overflow masked_fill(-1e9)
        from models.action_heads import ActionDist

        half_dist = ActionDist(
            type_logits=dist_a.type_logits.detach().half().requires_grad_(True),
            slot_logits=dist_a.slot_logits.detach().half().requires_grad_(True),
            tile_logits=dist_a.tile_logits.detach().half().requires_grad_(True),
            type_mask=dist_a.type_mask,
            slot_mask=dist_a.slot_mask,
            tile_mask=dist_a.tile_mask,
        )
        h_act, h_lp, h_ent = model.action_head.sample(half_dist)
        h_ev_lp, h_ev_ent = model.action_head.evaluate_actions(half_dist, h_act)
        h_flat = model.action_head.flat_log_probs(half_dist)
        assert h_lp.dtype == torch.float32 and torch.isfinite(h_lp).all()
        assert h_ev_lp.dtype == torch.float32 and torch.isfinite(h_ev_lp).all()
        assert h_ev_ent.dtype == torch.float32 and torch.isfinite(h_ev_ent).all()
        assert h_flat.dtype == torch.float32 and torch.isfinite(h_flat).all()
        (-h_ev_lp.mean() - 0.01 * h_ev_ent.mean()).backward()
        assert torch.isfinite(half_dist.type_logits.grad).all()
