"""Tests for CardStatsTable (all 92 cards + evo/hero), ObsEncoder FoW isolation, and Model."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from crforge_env import LadderConfig, VectorBattle

from features.card_stats import NUM_CARD_STATS, CardStatsTable
from features.encoder import (
    ABILITY_CTX_START,
    ABILITY_SLOT_DIM,
    ABILITY_STATE_NUM_CLASSES,
    ENEMY_SEEN_META_DIM,
    EXTRA_PENDING_OFFSET,
    GLOBAL_SCALAR_DIM,
    GRID_BASE_CHANNELS,
    OPP_TIER_DIM,
    OPP_TIER_OFFSET,
    PRIV_ABILITY_OFFSET,
    PRIV_ABILITY_SLOT_DIM,
    SELF_CYCLE_META_DIM,
    ObsEncoder,
    encode_opp_tier,
)
from features.mirror import (
    mirror_actions_np,
    mirror_actions_torch,
    mirror_dict_np,
    mirror_encoder_batch_np,
)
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

        # ID embedding dropout active in train() with inverted scaling; deterministic in eval()
        drop_cfg = DilatedResNetGRUConfig.smoke()
        drop_cfg.id_dropout_p = 0.25
        drop_model = DilatedResNetGRU(enc.card_stats_matrix, drop_cfg)
        drop_model.train()
        torch.manual_seed(123)
        feats_t1 = drop_model.card_encoder(torch.tensor([1, 2, 3, 4]))
        feats_t2 = drop_model.card_encoder(torch.tensor([1, 2, 3, 4]))
        assert not torch.equal(feats_t1, feats_t2)
        # Monte Carlo mean of inverted-scaled train embeddings matches eval()
        eval_feats = drop_model.card_encoder.eval()(torch.tensor([1, 2, 3, 4])).detach()
        drop_model.train()
        mc_sum = torch.zeros_like(eval_feats)
        for _ in range(400):
            mc_sum += drop_model.card_encoder(torch.tensor([1, 2, 3, 4])).detach()
        assert torch.allclose(mc_sum / 400.0, eval_feats, atol=0.05)
        assert torch.equal(
            drop_model.card_encoder.eval()(torch.tensor([1, 2, 3, 4])),
            drop_model.card_encoder.eval()(torch.tensor([1, 2, 3, 4])),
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

        # Verify hierarchical greedy() vs flat_log_probs argmax bug + ONNX parity + CoordConv/prior
        from eval.gauntlet import _hierarchical_greedy_from_flat_lp

        assert model.action_head.coord_grid.shape == (1, 4, 32, 18)
        model.eval()
        with torch.no_grad():
            model.action_head.type_head.weight.zero_()
            model.action_head.type_head.bias.zero_()
            model.action_head.type_head.bias[0] = -1.4  # P(PLAY_CARD) ~ 80%
            model.action_head.slot_head[-1].weight.zero_()
            model.action_head.slot_head[-1].bias.zero_()
            model.action_head.tile_conv[-1].weight.zero_()
            model.action_head.tile_conv[-1].bias.zero_()
            model.action_head.tile_prior_proj.weight.zero_()
            model.action_head.tile_prior_proj.bias.zero_()
            dist_g, _, _, _ = model.forward_step(batch_a.to_torch("cpu"), hx)
            greedy_act = int(model.action_head.greedy(dist_g).item())
            assert 1 <= greedy_act < 2305
            flat_lp_np = model.action_head.flat_log_probs(dist_g)[0].numpy()
            onnx_greedy = _hierarchical_greedy_from_flat_lp(
                flat_lp_np, batch_a.type_mask[0], batch_a.slot_mask[0], batch_a.tile_mask[0]
            )
            assert 1 <= onnx_greedy < 2305

        # Verify sample_with_parts & evaluate_actions_parts exact log-prob decomposition
        s_act, s_jlp, s_lpt, s_lps, s_lptl = model.action_head.sample_with_parts(dist_a)
        e_jlp, e_lpt, e_lps, e_lptl, _, _, _ = model.action_head.evaluate_actions_parts(
            dist_a, s_act
        )
        assert torch.allclose(s_jlp, s_lpt + s_lps + s_lptl, atol=1e-5)
        assert torch.allclose(s_jlp, e_jlp, atol=1e-5)
        assert torch.allclose(s_lpt, e_lpt, atol=1e-5)
        assert torch.allclose(s_lps, e_lps, atol=1e-5)
        assert torch.allclose(s_lptl, e_lptl, atol=1e-5)

        # Non-tied logits: PyTorch greedy() and ONNX hierarchical greedy agree bit-for-bit
        nt_dist = ActionDist(
            type_logits=torch.tensor([[-1.4, 0.0, -5.0, -5.0]]),
            slot_logits=torch.tensor([[0.1, 0.8, -0.3, 0.2]]),
            tile_logits=torch.arange(4 * 576, dtype=torch.float32).reshape(1, 4, 576) * 0.01,
            type_mask=dist_g.type_mask,
            slot_mask=dist_g.slot_mask,
            tile_mask=dist_g.tile_mask,
        )
        nt_torch = int(model.action_head.greedy(nt_dist).item())
        nt_onnx = _hierarchical_greedy_from_flat_lp(
            model.action_head.flat_log_probs(nt_dist).detach().numpy()[0],
            batch_a.type_mask[0],
            batch_a.slot_mask[0],
            batch_a.tile_mask[0],
        )
        assert nt_torch == nt_onnx and 1 <= nt_torch < 2305

        # Verify decoupled entropy has zero gradient leakage from tile_logits -> slot_logits
        t_log = dist_a.type_logits.detach().clone().requires_grad_(True)
        s_log = dist_a.slot_logits.detach().clone().requires_grad_(True)
        tl_log = dist_a.tile_logits.detach().clone().requires_grad_(True)
        d_ent = ActionDist(
            t_log, s_log, tl_log, dist_a.type_mask, dist_a.slot_mask, dist_a.tile_mask
        )
        _, ht, hs, htile = model.action_head.evaluate_actions_detailed(d_ent, torch.tensor([0]))
        htile.sum().backward(retain_graph=True)
        assert s_log.grad is None or torch.all(s_log.grad == 0.0)
        t_log.grad = None
        s_log.grad = None
        tl_log.grad = None
        ht.sum().backward()
        assert tl_log.grad is None or torch.all(tl_log.grad == 0.0)

        # Verify fused cuDNN GRU fast-path matches step-by-step forward_step for clean, done & mixed
        model.eval()
        for done_pat in (
            torch.zeros((3, 2)),
            torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
            torch.ones((3, 2)),
        ):
            t_s = {
                k: v.unsqueeze(0).expand(3, 2, *v.shape[1:]).clone()
                for k, v in batch_a.to_torch("cpu").items()
            }
            hx_step = model.init_hidden(2, "cpu")
            with torch.no_grad():
                dist_seq2, _, vf_seq2, hx_seq2 = model.forward_sequence(
                    t_s, hx_step, done_pat, include_critic_full=True
                )
                step_vf, step_hx = [], hx_step.clone()
                for t_idx in range(3):
                    step_b = {k: v[t_idx] for k, v in t_s.items()}
                    _, _, vf_t, step_hx = model.forward_step(
                        step_b, step_hx, include_critic_full=True
                    )
                    step_vf.append(vf_t)
                    step_hx = step_hx * (1.0 - done_pat[t_idx]).view(1, 2, 1)
                assert torch.allclose(vf_seq2, torch.cat(step_vf, dim=0), atol=1e-5)
                assert torch.allclose(hx_seq2, step_hx, atol=1e-5)
                assert torch.isfinite(dist_seq2.tile_logits).all()

        # Verify strict left-right spatial symmetry of CoordConv and rank-4 tile_prior_basis,
        # and verify type_head sensitivity to elixir & hand_meta inputs on a fresh unzeroed model
        model_sens = DilatedResNetGRU(enc.card_stats_matrix, DilatedResNetGRUConfig.smoke()).eval()
        cg = model_sens.action_head.coord_grid
        assert torch.allclose(cg, cg.flip(-1), atol=1e-6)

        t_in = batch_a.to_torch("cpu")
        t_in_low = {k: v.clone() for k, v in t_in.items()}
        t_in_low["global_scalars"][:, 7] = 0.1
        t_in_low["hand_meta"][:, :, 0] = 0.8
        t_in_high = {k: v.clone() for k, v in t_in.items()}
        t_in_high["global_scalars"][:, 7] = 0.95
        t_in_high["hand_meta"][:, :, 0] = 0.1
        with torch.no_grad():
            d_low, _, _, _ = model_sens.forward_step(t_in_low, model_sens.init_hidden(1, "cpu"))
            d_high, _, _, _ = model_sens.forward_step(t_in_high, model_sens.init_hidden(1, "cpu"))
            assert not torch.allclose(d_low.type_logits, d_high.type_logits)

        # Verify type_head sensitivity to ability context [61:107] (with one-hot ability_state)
        t_ab_off = {k: v.clone() for k, v in t_in.items()}
        t_ab_on = {k: v.clone() for k, v in t_in.items()}
        ab_on_vec = torch.zeros(ABILITY_SLOT_DIM, dtype=torch.float32)
        ab_on_vec[:8] = torch.tensor([1.0, 1.0, 0.5, 0.6, 0.0, 0.2, 0.0, 1.0])
        ab_on_vec[8 + 2] = 1.0  # Ready (code 2)
        t_ab_on["global_scalars"][
            :, ABILITY_CTX_START : ABILITY_CTX_START + ABILITY_SLOT_DIM
        ] = ab_on_vec
        t_ab_on["type_mask"][:, 2] = True
        with torch.no_grad():
            d_ab_off, _, _, _ = model_sens.forward_step(t_ab_off, model_sens.init_hidden(1, "cpu"))
            d_ab_on, _, _, _ = model_sens.forward_step(t_ab_on, model_sens.init_hidden(1, "cpu"))
            assert not torch.allclose(d_ab_off.type_logits, d_ab_on.type_logits)

        # Verify exact hand-slot permutation equivariance / invariance
        perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        inv_perm = torch.argsort(perm)
        t_perm = {k: v.clone() for k, v in t_in.items()}
        t_perm["hand_ids"] = t_in["hand_ids"][:, perm]
        t_perm["hand_meta"] = t_in["hand_meta"][:, perm]
        t_perm["slot_mask"] = t_in["slot_mask"][:, perm]
        t_perm["tile_mask"] = t_in["tile_mask"][:, perm]
        t_perm["priv_hand_ids"] = t_in["priv_hand_ids"][:, perm]
        hx_perm_test = model_sens.init_hidden(1, "cpu")
        with torch.no_grad():
            d_orig, vo_orig, vf_orig, nhx_orig = model_sens.forward_step(
                t_in, hx_perm_test, include_critic_full=True
            )
            d_perm, vo_perm, vf_perm, nhx_perm = model_sens.forward_step(
                t_perm, hx_perm_test, include_critic_full=True
            )
        assert torch.allclose(d_orig.type_logits, d_perm.type_logits, atol=1e-5)
        assert torch.allclose(vo_orig, vo_perm, atol=1e-5)
        assert torch.allclose(vf_orig, vf_perm, atol=1e-5)
        assert torch.allclose(nhx_orig, nhx_perm, atol=1e-5)
        assert torch.allclose(d_orig.slot_logits[:, perm], d_perm.slot_logits, atol=1e-5)
        assert torch.allclose(d_orig.tile_logits[:, perm], d_perm.tile_logits, atol=1e-5)
        assert torch.allclose(d_perm.slot_logits[:, inv_perm], d_orig.slot_logits, atol=1e-5)

        # Verify detach_v_obs=True blocks gradients from v_obs & p_win_head into GRU
        model_det = DilatedResNetGRU(enc.card_stats_matrix, DilatedResNetGRUConfig.smoke()).train()
        assert model_det.config.detach_v_obs is True
        _, vo_det, _, _ = model_det.forward_step(t_in, model_det.init_hidden(1, "cpu"))
        pw_logit_det = model_det.last_p_win_logit()
        model_det.zero_grad()
        (vo_det.pow(2).sum() + pw_logit_det.pow(2).sum()).backward()
        assert model_det.gru.weight_ih_l0.grad is None or torch.all(
            model_det.gru.weight_ih_l0.grad == 0.0
        )
        assert model_det.critic_head.v_obs_head[0].weight.grad is not None
        assert torch.any(model_det.critic_head.v_obs_head[0].weight.grad != 0.0)
        assert model_det.critic_head.v_obs_head[1].weight.grad is not None
        assert torch.any(model_det.critic_head.v_obs_head[1].weight.grad != 0.0)
        assert model_det.critic_head.p_win_head[1].weight.grad is not None
        assert torch.any(model_det.critic_head.p_win_head[1].weight.grad != 0.0)

        # Verify 5-tier opponent one-hot alters V_full while preserving Actor & V_obs
        assert OPP_TIER_DIM == 5
        assert encode_opp_tier("everlight") == 3
        assert encode_opp_tier("self_snapshot") == 4
        batch_t0 = enc.encode_batch(obs0, mask0, opp_obs=obs1, opp_tier=0)
        batch_t1 = enc.encode_batch(obs0, mask0, opp_obs=obs1, opp_tier=3)
        assert batch_t0.priv_scalars[0, OPP_TIER_OFFSET] == 1.0
        assert batch_t1.priv_scalars[0, OPP_TIER_OFFSET + 3] == 1.0
        model_sens.eval()
        with torch.no_grad():
            dt0, vot0, vft0, _ = model_sens.forward_step(
                batch_t0.to_torch("cpu"), model_sens.init_hidden(1, "cpu"), include_critic_full=True
            )
            dt1, vot1, vft1, _ = model_sens.forward_step(
                batch_t1.to_torch("cpu"), model_sens.init_hidden(1, "cpu"), include_critic_full=True
            )
        assert torch.equal(dt0.type_logits, dt1.type_logits)
        assert torch.equal(dt0.slot_logits, dt1.slot_logits)
        assert torch.equal(vot0, vot1)
        assert not torch.allclose(vft0, vft1)

        # Verify one-hot ability_state encoding in Actor global_scalars & Critic priv_scalars
        obs_ab = obs0.copy()
        obs_ab[vb.schema.header["ability_state"][0]] = 2  # Ready
        obs_ab[vb.schema.header["ability_state"][1]] = 8  # OnCooldown
        opp_ab = obs1.copy()
        opp_ab[vb.schema.header["ability_state"][0]] = 10  # ChampionCasting
        opp_ab[vb.schema.header["ability_state"][1]] = 99  # out-of-range -> clamped to 0
        b_ab = enc.encode_batch(obs_ab, mask0, opp_obs=opp_ab, opp_tier=0)
        s0_oh = b_ab.global_scalars[0, ABILITY_CTX_START + 8 : ABILITY_CTX_START + ABILITY_SLOT_DIM]
        s1_oh = b_ab.global_scalars[
            0, ABILITY_CTX_START + ABILITY_SLOT_DIM + 8 : ABILITY_CTX_START + 2 * ABILITY_SLOT_DIM
        ]
        assert s0_oh.shape == (ABILITY_STATE_NUM_CLASSES,)
        assert float(s0_oh.sum()) == pytest.approx(1.0) and float(s0_oh[2]) == 1.0
        assert float(s1_oh.sum()) == pytest.approx(1.0) and float(s1_oh[8]) == 1.0
        p0_oh = b_ab.priv_scalars[
            0, PRIV_ABILITY_OFFSET + 5 : PRIV_ABILITY_OFFSET + PRIV_ABILITY_SLOT_DIM
        ]
        p1_oh = b_ab.priv_scalars[
            0,
            PRIV_ABILITY_OFFSET + PRIV_ABILITY_SLOT_DIM + 5 : PRIV_ABILITY_OFFSET
            + 2 * PRIV_ABILITY_SLOT_DIM,
        ]
        assert float(p0_oh.sum()) == pytest.approx(1.0) and float(p0_oh[10]) == 1.0
        assert float(p1_oh.sum()) == pytest.approx(1.0) and float(p1_oh[0]) == 1.0

        # Verify enemy_seen_meta shape, permutation invariance over seen slots, & cycle sensitivity
        assert b_ab.enemy_seen_meta.shape == (1, 8, ENEMY_SEEN_META_DIM)
        t_seen = {k: v.clone() for k, v in t_in.items()}
        t_seen["enemy_seen_ids"] = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0]], dtype=torch.long)
        meta_a = torch.zeros((1, 8, ENEMY_SEEN_META_DIM), dtype=torch.float32)
        # Card 0: out of cycle (4 cards until hand -> index 5+4=9)
        meta_a[0, 0] = torch.tensor([1.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        # Card 1: 1 card until hand (index 5+1=6)
        meta_a[0, 1] = torch.tensor([1.0, 0.0, 0.25, 0.2, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0])
        # Card 2: back in hand (0 cards until hand -> index 5+0=5)
        meta_a[0, 2] = torch.tensor([1.0, 1.0, 0.0, 0.4, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        t_seen["enemy_seen_meta"] = meta_a

        seen_perm = torch.tensor([2, 0, 5, 1, 4, 3, 7, 6], dtype=torch.long)
        t_seen_perm = {k: v.clone() for k, v in t_seen.items()}
        t_seen_perm["enemy_seen_ids"] = t_seen["enemy_seen_ids"][:, seen_perm]
        t_seen_perm["enemy_seen_meta"] = t_seen["enemy_seen_meta"][:, seen_perm]

        t_seen_shift = {k: v.clone() for k, v in t_seen.items()}
        meta_shift = meta_a.clone()
        meta_shift[0, 0] = torch.tensor([1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        t_seen_shift["enemy_seen_meta"] = meta_shift

        hx_seen = model_sens.init_hidden(1, "cpu")
        with torch.no_grad():
            d_sa, vo_sa, _, _ = model_sens.forward_step(t_seen, hx_seen)
            d_sp, vo_sp, _, _ = model_sens.forward_step(t_seen_perm, hx_seen)
            d_ss, _, _, _ = model_sens.forward_step(t_seen_shift, hx_seen)
        assert torch.allclose(d_sa.type_logits, d_sp.type_logits, atol=1e-5)
        assert torch.allclose(d_sa.slot_logits, d_sp.slot_logits, atol=1e-5)
        assert torch.allclose(vo_sa, vo_sp, atol=1e-5)
        assert not torch.allclose(d_sa.type_logits, d_ss.type_logits)

        # Verify self_cycle_ids / self_cycle_meta shapes, permutation invariance, cycle sensitivity,
        # FoW queue-order invariance, and legacy checkpoint compatibility
        assert b_ab.self_cycle_ids.shape == (1, 8)
        assert b_ab.self_cycle_meta.shape == (1, 8, SELF_CYCLE_META_DIM)
        sc_perm = torch.tensor([3, 1, 7, 0, 5, 2, 6, 4], dtype=torch.long)
        t_sc = {k: v.clone() for k, v in t_in.items()}
        t_sc["self_cycle_ids"] = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        sc_meta_a = torch.zeros((1, 8, SELF_CYCLE_META_DIM), dtype=torch.float32)
        sc_meta_a[0, :4, 0] = 1.0
        sc_meta_a[0, :4, 1] = 1.0
        sc_meta_a[0, :4, 6] = 1.0  # cuh = 0
        sc_meta_a[0, 4] = torch.tensor([1, 0, 1, 0.25, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float32)
        sc_meta_a[0, 5] = torch.tensor([1, 0, 0, 1.0, 0, 0, 0, 0, 0, 0, 1], dtype=torch.float32)
        t_sc["self_cycle_meta"] = sc_meta_a

        t_sc_perm = {k: v.clone() for k, v in t_sc.items()}
        t_sc_perm["self_cycle_ids"] = t_sc["self_cycle_ids"][:, sc_perm]
        t_sc_perm["self_cycle_meta"] = t_sc["self_cycle_meta"][:, sc_perm]

        t_sc_shift = {k: v.clone() for k, v in t_sc.items()}
        sc_meta_shift = sc_meta_a.clone()
        sc_meta_shift[0, 5] = torch.tensor([1, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0], dtype=torch.float32)
        t_sc_shift["self_cycle_meta"] = sc_meta_shift

        hx_sc = model_sens.init_hidden(1, "cpu")
        with torch.no_grad():
            d_sca, vo_sca, _, _ = model_sens.forward_step(t_sc, hx_sc)
            d_scp, vo_scp, _, _ = model_sens.forward_step(t_sc_perm, hx_sc)
            d_scs, _, _, _ = model_sens.forward_step(t_sc_shift, hx_sc)
        assert torch.allclose(d_sca.type_logits, d_scp.type_logits, atol=1e-5)
        assert torch.allclose(d_sca.slot_logits, d_scp.slot_logits, atol=1e-5)
        assert torch.allclose(vo_sca, vo_scp, atol=1e-5)
        assert not torch.allclose(d_sca.type_logits, d_scs.type_logits)

        # FoW queue-order invariance: permuting H_QUEUE leaves all Actor tensors & logits identical
        obs_q_perm = obs0.copy()
        q_hdr = np.asarray(vb.schema.header["queue"], dtype=np.int64)
        obs_q_perm[q_hdr] = obs_q_perm[q_hdr][::-1]
        enc_fow = ObsEncoder(vb.schema, vb.vocabulary, stats)
        b_q1 = enc_fow.encode_batch(obs0, mask0, stream_ids=[0])
        b_q2 = enc_fow.encode_batch(obs_q_perm, mask0, stream_ids=[1])
        assert np.array_equal(b_q1.queue_ids, b_q2.queue_ids)
        assert np.array_equal(b_q1.self_cycle_ids, b_q2.self_cycle_ids)
        assert np.array_equal(b_q1.self_cycle_meta, b_q2.self_cycle_meta)
        with torch.no_grad():
            dq1, _, _, _ = model_sens.forward_step(b_q1.to_torch("cpu"), hx_sc)
            dq2, _, _, _ = model_sens.forward_step(b_q2.to_torch("cpu"), hx_sc)
        assert torch.equal(dq1.type_logits, dq2.type_logits)
        assert torch.equal(dq1.slot_logits, dq2.slot_logits)

        # Legacy checkpoint compatibility: from_checkpoint infers use_self_cycle_obs=False,
        # and load_state_dict_compat(..., zero_init_new_branches=True) gives step-0 parity
        leg_cfg = DilatedResNetGRUConfig.smoke()
        leg_cfg.use_self_cycle_obs = False
        m_leg = DilatedResNetGRU(enc.card_stats_matrix, leg_cfg).eval()
        leg_dict = leg_cfg.to_dict()
        leg_dict.pop("use_self_cycle_obs", None)
        inferred_cfg = DilatedResNetGRUConfig.from_checkpoint(leg_dict, m_leg.state_dict())
        assert inferred_cfg.use_self_cycle_obs is False
        m_upg = DilatedResNetGRU(enc.card_stats_matrix, DilatedResNetGRUConfig.smoke()).eval()
        m_upg.load_state_dict_compat(m_leg.state_dict(), zero_init_new_branches=True)
        with torch.no_grad():
            dl, vl, _, _ = m_leg.forward_step(t_in, hx_sc)
            du, vu, _, _ = m_upg.forward_step(t_in, hx_sc)
        assert torch.allclose(dl.type_logits, du.type_logits, atol=1e-6)
        assert torch.allclose(dl.slot_logits, du.slot_logits, atol=1e-6)
        assert torch.allclose(dl.tile_logits, du.tile_logits, atol=1e-6)
        assert torch.allclose(vl, vu, atol=1e-6)

        # With tile_conv zeroed out, static spatial prior is strictly symmetric across lanes
        with torch.no_grad():
            model_sens.action_head.tile_conv[-1].weight.zero_()
            model_sens.action_head.tile_conv[-1].bias.zero_()
            torch.nn.init.normal_(model_sens.action_head.tile_prior_proj.weight, std=0.2)
            d_sym, _, _, _ = model_sens.forward_step(t_in, model_sens.init_hidden(1, "cpu"))
            tl_2d = d_sym.tile_logits.reshape(1, 4, 32, 18)
            assert torch.allclose(tl_2d, tl_2d.flip(-1), atol=1e-6)


def test_horizontal_mirror_exact_involution_and_action_legality(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        2,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [1, 7],
            [list(HOG_26_EQ.cards), list(HOG_26_EQ.cards)],
            [list(META_OPPONENT_DECKS[0].cards), list(META_OPPONENT_DECKS[1].cards)],
        )
        # Step to ~6 elixir and make an asymmetric troop placement on col 2
        for _ in range(12):
            vb.step(np.zeros((2, 2), dtype=np.int32))
        acts = np.zeros((2, 2), dtype=np.int32)
        for i in range(2):
            legal_play = np.flatnonzero(vb.masks[i, 0, 1:2305])
            if len(legal_play) > 0:
                # Pick first legal tile with col < 6 for clear L/R asymmetry
                cols = (legal_play % 576) % 18
                left_idx = np.flatnonzero(cols < 6)
                pick = legal_play[left_idx[0]] if len(left_idx) > 0 else legal_play[0]
                acts[i, 0] = int(1 + pick)
        vb.step(acts)
        vb.step(np.zeros((2, 2), dtype=np.int32))

        enc = ObsEncoder(vb.schema, vb.vocabulary, stats)
        delay_pend = np.array(
            [
                [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0 / 17.0, 10.0 / 31.0, 0.5],
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25],
            ],
            dtype=np.float32,
        )
        batch = enc.encode_batch(
            vb.observations[:, 0],
            vb.masks[:, 0],
            delay_pending=delay_pend,
            opp_obs=vb.observations[:, 1],
            opp_tier=np.array([0, 2], dtype=np.int64),
        )
        # Exercise asymmetric tower HP ratios, dx velocity, and ability-unit coordinates
        batch.global_scalars[:, 12] = 0.85
        batch.global_scalars[:, 13] = 0.65
        batch.global_scalars[:, 15] = 0.45
        batch.global_scalars[:, 16] = 0.95
        batch.global_scalars[0, ABILITY_CTX_START + 1] = 1.0
        batch.global_scalars[0, ABILITY_CTX_START + 2] = 0.25
        batch.global_scalars[0, ABILITY_CTX_START + ABILITY_SLOT_DIM + 1] = 1.0
        batch.global_scalars[0, ABILITY_CTX_START + ABILITY_SLOT_DIM + 2] = 0.20
        batch.grid_base[0, 9, 10, 4] = 0.4

        mir = mirror_encoder_batch_np(batch)
        inv = mirror_encoder_batch_np(mir)

        assert mir.grid_base.flags["C_CONTIGUOUS"]
        assert mir.tile_mask.flags["C_CONTIGUOUS"]
        assert float(mir.global_scalars[0, 12]) == pytest.approx(0.65)
        assert float(mir.global_scalars[0, 13]) == pytest.approx(0.85)
        assert float(mir.global_scalars[0, 15]) == pytest.approx(0.95)
        assert float(mir.global_scalars[0, 16]) == pytest.approx(0.45)
        assert float(mir.global_scalars[0, EXTRA_PENDING_OFFSET + 9]) == pytest.approx(14.0 / 17.0)
        assert float(mir.global_scalars[1, EXTRA_PENDING_OFFSET + 9]) == pytest.approx(0.0)
        assert float(mir.global_scalars[0, ABILITY_CTX_START + 2]) == pytest.approx(0.75)
        assert float(
            mir.global_scalars[0, ABILITY_CTX_START + ABILITY_SLOT_DIM + 2]
        ) == pytest.approx(0.80)
        assert float(mir.grid_base[0, 9, 10, 13]) == pytest.approx(-0.4)

        for key in ("grid_base", "global_scalars", "priv_scalars"):
            assert np.allclose(getattr(batch, key), getattr(inv, key), atol=1e-6), (
                f"Float mismatch on {key}"
            )
        for key in ("grid_friendly_ids", "grid_enemy_ids", "tile_mask"):
            assert np.array_equal(getattr(batch, key), getattr(inv, key)), f"Mismatch on {key}"

        # Partial batch mask flips row 0 only and leaves row 1 intact
        d_raw = {k: getattr(batch, k) for k in ("grid_base", "global_scalars", "tile_mask")}
        d_half = mirror_dict_np(d_raw, mask=np.array([True, False]))
        assert np.array_equal(d_half["grid_base"][0], mir.grid_base[0])
        assert np.array_equal(d_half["grid_base"][1], batch.grid_base[1])
        assert np.array_equal(d_half["tile_mask"][0], mir.tile_mask[0])
        assert np.array_equal(d_half["tile_mask"][1], batch.tile_mask[1])

        # Action bijection and exact legality correspondence
        assert mirror_actions_np(0) == 0
        assert mirror_actions_np(2305) == 2305
        assert mirror_actions_np(2306) == 2306
        all_acts = np.arange(2307, dtype=np.int64)
        mir_acts = mirror_actions_np(all_acts)
        assert np.array_equal(mirror_actions_np(mir_acts), all_acts)
        mir_acts_t = mirror_actions_torch(torch.from_numpy(all_acts))
        assert torch.equal(mir_acts_t, torch.from_numpy(mir_acts))

        for sl in range(4):
            legal_tiles = np.flatnonzero(batch.tile_mask[0, sl])
            for tl in legal_tiles:
                act_id = int(1 + sl * 576 + tl)
                m_act_id = int(mirror_actions_np(act_id))
                m_tl = (m_act_id - 1) % 576
                assert bool(mir.tile_mask[0, sl, m_tl])
                assert int(mirror_actions_np(m_act_id)) == act_id
