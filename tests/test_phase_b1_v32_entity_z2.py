"""Phase B1 verification suite: ObsEncoder v3.2, EntitySpatialZ2Net, DoctrinePrior,
ResidualDualCriticHead, hp_point_weighted, and 128-deck pool.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from crforge_env import LadderConfig, SideSetup, VectorBattle

from eval.gauntlet import PolicyWrapper
from features.card_stats import CardStatsTable
from features.encoder import (
    ENCODER_VERSION_V32,
    ENEMY_PLAY_META_DIM,
    ENTITY_BUFF_SLOTS,
    ENTITY_DIR_DIM,
    ENTITY_INV_FEAT_DIM,
    GRID_V32_CHANNELS,
    MAX_ENTITY_TOKENS_V32,
    ObsEncoder,
)
from features.mirror import mirror_dict_torch, mirror_encoder_batch_np
from models import build_model_from_config
from models.action_heads import _masked_entropy, _masked_log_softmax
from models.critic import ResidualDualCriticHead
from models.entity_spatial_z2 import (
    EntitySpatialZ2Config,
    EntitySpatialZ2Net,
    swap_reg_halves,
)
from sim.action_space import ARENA_COLS, ARENA_ROWS, HAND_SLOTS
from sim.deck_pool import (
    EXPANDED_META_DECKS,
    HOG_26_EQ,
    META_OPPONENT_DECKS,
    SUPPORTED_TOWER_TROOPS,
    get_deck_by_name,
    get_deck_pool,
)
from sim.doctrine import DoctrineConfig, compute_doctrine_prior
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.fl_royale_adapter import DEFAULT_FIRSTLIGHT_DIR, FirstLightCatalogIndex
from training.reward import tower_hp_potential


def _make_vb(num_envs: int = 1, decision_ticks: int = 5) -> tuple[VectorBattle, CardStatsTable]:
    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    vb = VectorBattle(
        num_envs,
        2,
        install=inst,
        tables=tbl,
        config=LadderConfig(
            decision_ticks=decision_ticks,
            level=11,
            tower_level=11,
            max_ticks=0,
        ),
        jvm_args=default_jvm_args(),
    )
    return vb, stats


def test_entity_spatial_z2_param_budgets() -> None:
    _, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    dummy_mat = np.zeros((1673, 24), dtype=np.float32)

    m_def = EntitySpatialZ2Net(dummy_mat, EntitySpatialZ2Config())
    n_def = m_def.count_parameters(trainable_only=True)
    assert 6_500_000 <= n_def <= 10_000_000, f"Unexpected default params: {n_def}"

    m_smk = EntitySpatialZ2Net(dummy_mat, EntitySpatialZ2Config.smoke())
    n_smk = m_smk.count_parameters(trainable_only=True)
    assert n_smk < 2_000_000, f"Unexpected smoke params: {n_smk}"

    built = build_model_from_config(dummy_mat, EntitySpatialZ2Config.smoke().to_dict())
    assert isinstance(built, EntitySpatialZ2Net)
    assert stats is not None


def test_v32_encoder_stacked_units_combat_fields_and_fair_projectile_rays() -> None:
    vb, stats = _make_vb(num_envs=1, decision_ticks=5)
    with vb:
        s = vb.schema
        enc = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_v32_obs=True)
        assert enc.encoder_version == ENCODER_VERSION_V32
        assert enc.enable_tower_troop_obs is True

        # Deck 0: Hog 2.6 EQ; Deck 1: stacked Sparky + GoblinGiant + GoblinBarrel
        opp_deck = (
            "GoblinGiant",
            "ZapMachine",
            "GoblinBarrel",
            "Fireball",
            "Cannon",
            "ThreeMusketeers",
            "Skeletons",
            "Zap",
        )
        vb.reset(
            [2026],
            list(HOG_26_EQ.cards),
            list(opp_deck),
            slots0=list(HOG_26_EQ.slots),
            slots1=[0] * 8,
            setup0=SideSetup(towers="King_PrincessTowers"),
            setup1=SideSetup(towers="King_KnifeTowers"),
        )
        # Wait to accumulate 10 elixir on both sides
        for _ in range(40):
            vb.step(np.zeros((1, 2), dtype=np.int32))
            enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])

        # Play GoblinGiant + ZapMachine (Sparky) on same enemy tile & GoblinBarrel at own tower
        def _find_action(seat: int, card_name: str, col: int, row: int) -> int | None:
            hand = vb.observations[0, seat, s.header["hand_card"]]
            for sl in range(HAND_SLOTS):
                cid = int(hand[sl])
                if cid >= 0 and vb.vocabulary[cid] == card_name:
                    act = enc.action_space.encode(
                        1, sl, enc.action_space.col_row_to_tile(col, row)
                    )
                    if vb.masks[0, seat, act]:
                        return act
            return None

        # Seat 0 plays Cannon; Seat 1 plays GoblinGiant, ZapMachine, and GoblinBarrel
        for _ in range(12):
            acts = np.zeros((1, 2), dtype=np.int32)
            a0 = _find_action(0, "Cannon", 9, 13)
            if a0 is not None:
                acts[0, 0] = a0
            a1 = _find_action(1, "GoblinGiant", 14, 10)
            if a1 is None:
                a1 = _find_action(1, "ZapMachine", 14, 10)
            if a1 is None:
                a1 = _find_action(1, "GoblinBarrel", 3, 25)
            if a1 is None:
                a1 = _find_action(1, "Fireball", 3, 25)
            if a1 is not None:
                acts[0, 1] = a1
            vb.step(acts)
            enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])

        # Step after plays and collect v3.2 observations across projectile flight
        saw_launched_aim_masked = False
        saw_ray_active = False
        saw_stacked_same_tile = False
        saw_building = False
        saw_enemy_play = False

        for _ in range(30):
            acts = np.zeros((1, 2), dtype=np.int32)
            a1_b = _find_action(1, "GoblinBarrel", 3, 25)
            if a1_b is not None:
                acts[0, 1] = a1_b
            else:
                a1_s = _find_action(1, "ZapMachine", 14, 10)
                if a1_s is not None:
                    acts[0, 1] = a1_s
            vb.step(acts)
            b = enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])
            assert b.grid_v32 is not None
            assert b.grid_v32.shape == (1, GRID_V32_CHANNELS, ARENA_ROWS, ARENA_COLS)
            assert b.entity_ids.shape == (1, MAX_ENTITY_TOKENS_V32)
            assert b.entity_mask.shape == (1, MAX_ENTITY_TOKENS_V32)
            assert b.entity_pos.shape == (1, MAX_ENTITY_TOKENS_V32, 2)
            assert b.entity_dir.shape == (1, MAX_ENTITY_TOKENS_V32, ENTITY_DIR_DIM)
            assert b.entity_feats.shape == (1, MAX_ENTITY_TOKENS_V32, ENTITY_INV_FEAT_DIM)
            assert b.entity_state_ids.shape == (1, MAX_ENTITY_TOKENS_V32)
            assert b.entity_buff_ids.shape == (1, MAX_ENTITY_TOKENS_V32, ENTITY_BUFF_SLOTS)
            assert b.enemy_play_ids.shape == (1, 8)
            assert b.enemy_play_meta.shape == (1, 8, ENEMY_PLAY_META_DIM)
            assert np.isfinite(b.grid_v32).all()
            assert np.isfinite(b.entity_feats).all()

            if np.any(b.enemy_play_ids > 0):
                saw_enemy_play = True
            if float(b.grid_v32[0, 6].sum() + b.grid_v32[0, 7].sum()) > 0.0:
                saw_building = True

            # Check raw schema for masked enemy launched projectile aim_x == -1
            obs0 = vb.observations[0, 0]
            ec = int(obs0[s.header["entity_count"][0]])
            ents = obs0[s.header_ints : s.header_ints + ec * s.entity_ints].reshape(
                ec, s.entity_ints
            )
            for row in ents:
                if (
                    row[s.entity["kind"]] == s.kinds["projectile"]
                    and row[s.entity["side"]] == 1
                    and row[s.entity["aim_x"]] < 0
                ):
                    saw_launched_aim_masked = True
                    if float(b.grid_v32[0, 3].max()) > 0.0 and np.any(
                        b.entity_feats[0, :, 28] > 0.5
                    ):
                        saw_ray_active = True

            # Check if >= 2 non-tower enemy entities coexist in entity tokens
            nt_enemy = (b.entity_mask[0, 6:]) & (b.entity_feats[0, 6:, 0] > 0.5)
            if int(nt_enemy.sum()) >= 2:
                saw_stacked_same_tile = True

            # Double-mirror roundtrip on v3.2 batch
            mir1 = mirror_encoder_batch_np(b)
            mir2 = mirror_encoder_batch_np(mir1)
            assert np.allclose(b.grid_v32, mir2.grid_v32, atol=1e-6)
            assert np.array_equal(b.entity_ids, mir2.entity_ids)
            assert np.array_equal(b.entity_mask, mir2.entity_mask)
            assert np.allclose(b.entity_pos, mir2.entity_pos, atol=1e-6)
            assert np.allclose(b.entity_dir, mir2.entity_dir, atol=1e-6)
            assert np.allclose(b.entity_feats, mir2.entity_feats, atol=1e-6)
            assert np.allclose(b.enemy_play_meta, mir2.enemy_play_meta, atol=1e-6)

        assert saw_enemy_play
        assert saw_building
        assert saw_stacked_same_tile
        assert saw_launched_aim_masked and saw_ray_active


def test_exact_z2_equivariance_and_lane_memory_retention() -> None:
    torch.manual_seed(42)
    vb, stats = _make_vb(num_envs=1, decision_ticks=5)
    with vb:
        s = vb.schema
        enc = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_v32_obs=True)
        vb.reset(
            [777],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        # Advance to get elixir, then play HogRider strictly on the LEFT lane (col=3, row=14)
        for _ in range(30):
            vb.step(np.zeros((1, 2), dtype=np.int32))
            enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])

        # Capture neutral pre-play symmetric-board obs first (zero out tower asymmetry if any)
        neutral_b = enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])
        neutral_b.grid_base[:] = 0.0
        neutral_b.grid_v32[:] = 0.0
        neutral_b.grid_friendly_ids[:] = 0
        neutral_b.grid_enemy_ids[:] = 0
        neutral_b.entity_mask[:, 6:] = False
        neutral_b.entity_ids[:, 6:] = 0
        neutral_b.entity_pos[:, 6:] = 0.5
        neutral_b.entity_dir[:] = 0.0
        neutral_b.entity_feats[:, :6, 9:11] = 0.0
        neutral_b.entity_feats[:, 6:] = 0.0
        neutral_b.enemy_play_ids[:] = 0
        neutral_b.enemy_play_meta[:] = 0.0
        neutral_b.enemy_play_meta[:, :, 3:5] = 0.5
        neutral_b.global_scalars[:, 12] = neutral_b.global_scalars[:, 13]
        neutral_b.global_scalars[:, 15] = neutral_b.global_scalars[:, 16]
        neutral_b.global_scalars[:, 33:61] = 0.0
        neutral_mir = mirror_encoder_batch_np(neutral_b)
        assert np.allclose(neutral_b.entity_pos, neutral_mir.entity_pos, atol=1e-6)
        assert np.allclose(neutral_b.entity_dir, neutral_mir.entity_dir, atol=1e-6)
        assert np.allclose(neutral_b.entity_feats, neutral_mir.entity_feats, atol=1e-6)

        # Step until HogRider is played on left lane and spawns on board
        hand = vb.observations[0, 0, s.header["hand_card"]]
        slot_play = 0
        for sl in range(HAND_SLOTS):
            if int(hand[sl]) >= 0:
                act = enc.action_space.encode(1, sl, enc.action_space.col_row_to_tile(3, 14))
                if vb.masks[0, 0, act]:
                    slot_play = sl
                    break
        left_act = enc.action_space.encode(
            1, slot_play, enc.action_space.col_row_to_tile(3, 14)
        )
        vb.step(np.array([[left_act, 0]], dtype=np.int32))
        for _ in range(25):
            vb.step(np.zeros((1, 2), dtype=np.int32))
            b_asym = enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])
            if int(b_asym.entity_mask[0, 6:].sum()) >= 1:
                break

        assert int(b_asym.entity_mask[0, 6:].sum()) >= 1
        b_mir = mirror_encoder_batch_np(b_asym)

        model = EntitySpatialZ2Net(enc.card_stats_matrix, EntitySpatialZ2Config.smoke()).eval()
        hx0 = model.init_hidden(1, "cpu")
        t_orig = b_asym.to_torch("cpu")
        t_mir = b_mir.to_torch("cpu")

        with torch.no_grad():
            d_orig, v_orig, _, nhx_orig = model.forward_step(t_orig, hx0)
            p_orig = model.last_p_win()
            d_mir, v_mir, _, nhx_mir = model.forward_step(t_mir, hx0)
            p_mir = model.last_p_win()

        assert torch.max(torch.abs(d_orig.type_logits - d_mir.type_logits)).item() < 1e-5
        assert torch.max(torch.abs(d_orig.slot_logits - d_mir.slot_logits)).item() < 1e-5
        tl_orig = d_orig.tile_logits.reshape(1, 4, ARENA_ROWS, ARENA_COLS)
        tl_mir_unflip = d_mir.tile_logits.reshape(1, 4, ARENA_ROWS, ARENA_COLS).flip(-1)
        assert torch.max(torch.abs(tl_orig - tl_mir_unflip)).item() < 1e-5
        assert torch.max(torch.abs(v_orig - v_mir)).item() < 1e-5
        assert torch.max(torch.abs(p_orig - p_mir)).item() < 1e-5
        assert torch.max(torch.abs(nhx_mir - swap_reg_halves(nhx_orig, dim=-1))).item() < 1e-5

        # Lane Memory Retention Proof: asymmetric hx drives asymmetric step-2 logits
        assert torch.max(torch.abs(nhx_orig - nhx_mir)).item() > 1e-2
        t_neutral = neutral_b.to_torch("cpu")
        with torch.no_grad():
            d_nl, _, _, _ = model.forward_step(t_neutral, nhx_orig)
            d_nr, _, _, _ = model.forward_step(t_neutral, nhx_mir)
        tl_nl = d_nl.tile_logits.reshape(1, 4, ARENA_ROWS, ARENA_COLS)
        tl_nr = d_nr.tile_logits.reshape(1, 4, ARENA_ROWS, ARENA_COLS)
        asym_diff = torch.max(torch.abs(tl_nl - tl_nl.flip(-1))).item()
        mir_err = torch.max(torch.abs(tl_nl - tl_nr.flip(-1))).item()
        assert asym_diff > 2e-4
        assert mir_err < 1e-5
        assert asym_diff > 20.0 * max(mir_err, 1e-9)


def test_sequence_equivalence_grad_checkpoint_and_bf16_autocast() -> None:
    vb, stats = _make_vb(num_envs=2, decision_ticks=5)
    with vb:
        enc = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_v32_obs=True)
        vb.reset(
            [11, 22],
            [list(HOG_26_EQ.cards)] * 2,
            [list(META_OPPONENT_DECKS[0].cards), list(META_OPPONENT_DECKS[6].cards)],
            slots0=[list(HOG_26_EQ.slots)] * 2,
            slots1=[list(META_OPPONENT_DECKS[0].slots), list(META_OPPONENT_DECKS[6].slots)],
        )
        # Advance to ~7.5s so cards/tiles are legal for action_head gradient & entropy checks
        for _ in range(30):
            vb.step(np.zeros((2, 2), dtype=np.int32))
            enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0, 1])

        t_steps = 4
        bsz = 2
        steps_t: list[dict[str, torch.Tensor]] = []
        for _ in range(t_steps):
            vb.step(np.zeros((bsz, 2), dtype=np.int32))
            b = enc.encode_batch(
                vb.observations[:, 0],
                vb.masks[:, 0],
                opp_obs=vb.observations[:, 1],
                opp_tier=3,
                stream_ids=[0, 1],
            )
            steps_t.append(b.to_torch("cpu"))  # type: ignore[arg-type]

        seq_batch = {k: torch.stack([st[k] for st in steps_t], dim=0) for k in steps_t[0]}
        dones = torch.zeros((t_steps, bsz), dtype=torch.float32)
        dones[1, 0] = 1.0  # Mid-sequence episode reset on env 0 only

        cfg = EntitySpatialZ2Config.smoke()
        cfg.grad_checkpoint_blocks = True
        cfg.cnn_chunk_size = 4
        model = EntitySpatialZ2Net(enc.card_stats_matrix, cfg)
        model.eval()

        hx0 = model.init_hidden(bsz, "cpu")
        with torch.no_grad():
            seq_dist, seq_vo, seq_vf, seq_hx = model.forward_sequence(
                seq_batch, hx0, dones, include_critic_full=True
            )
            hx = hx0
            step_tl, step_vo, step_vf = [], [], []
            for t in range(t_steps):
                d_t, vo_t, vf_t, hx = model.forward_step(
                    steps_t[t], hx, include_critic_full=True
                )
                step_tl.append(d_t.tile_logits)
                step_vo.append(vo_t)
                step_vf.append(vf_t)
                hx = hx * (1.0 - dones[t]).view(1, bsz, 1)

        assert torch.allclose(
            seq_dist.tile_logits, torch.cat(step_tl, dim=0), atol=1e-5
        )
        assert torch.allclose(seq_vo, torch.cat(step_vo, dim=0), atol=1e-5)
        assert seq_vf is not None and torch.allclose(seq_vf, torch.cat(step_vf, dim=0), atol=1e-5)
        assert torch.allclose(seq_hx, hx, atol=1e-5)

        # Gradient flow with grad_checkpoint_blocks=True
        model.train()
        d_tr, vo_tr, vf_tr, _ = model.forward_sequence(
            seq_batch, hx0, dones, include_critic_full=True
        )
        assert vf_tr is not None
        lp_t, lp_s, lp_tl = model.action_head._log_probs(d_tr)
        legal_tl = torch.where(d_tr.tile_mask, lp_tl, torch.zeros_like(lp_tl))
        legal_sl = torch.where(d_tr.slot_mask, lp_s, torch.zeros_like(lp_s))
        legal_ty = torch.where(d_tr.type_mask, lp_t, torch.zeros_like(lp_t))
        loss = (
            -(legal_ty.mean() + legal_sl.mean() + legal_tl.mean())
            + vo_tr.pow(2).mean()
            + vf_tr.pow(2).mean()
            + model.last_p_win_logit().pow(2).mean()
        )
        loss.backward()
        for mod_name, mod in (
            ("entity_blocks", model.entity_blocks),
            ("spatial_stem", model.spatial_stem),
            ("blocks", model.blocks),
            ("gru", model.gru),
            ("action_head", model.action_head),
            ("critic_head", model.critic_head),
        ):
            grads = [p.grad for p in mod.parameters() if p.requires_grad and p.grad is not None]
            assert grads, f"No gradients in {mod_name}"
            assert all(torch.isfinite(g).all() for g in grads), f"Non-finite grad in {mod_name}"
            assert max(g.abs().max().item() for g in grads) > 0.0, f"Zero grad in {mod_name}"

        # BF16 autocast check + spatial pointer 0.01x near-uniform initial entropy
        model.eval()
        b_test = steps_t[-1]
        b_mir_test = mirror_dict_torch(b_test)
        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            d_bf, v_bf, _, _ = model.forward_step(b_test, hx0)
            d_bf_m, v_bf_m, _, _ = model.forward_step(b_mir_test, hx0)
        assert torch.isfinite(d_bf.tile_logits).all() and torch.isfinite(v_bf).all()
        assert (
            torch.max(
                torch.abs(
                    d_bf.tile_logits.reshape(bsz, 4, ARENA_ROWS, ARENA_COLS)
                    - d_bf_m.tile_logits.reshape(bsz, 4, ARENA_ROWS, ARENA_COLS).flip(-1)
                )
            ).item()
            < 5e-2
        )

        # Verify 0.01x spatial pointer produces near-uniform initial tile entropy (>0.95 * log(N))
        lp_tl_init, _ = _masked_log_softmax(d_bf.tile_logits, d_bf.tile_mask, dim=-1)
        ent_init = _masked_entropy(lp_tl_init, d_bf.tile_mask, dim=-1)
        n_legal = d_bf.tile_mask.sum(dim=-1).float().clamp(min=1.0)
        valid_sl = d_bf.tile_mask.any(dim=-1)
        if bool(valid_sl.any()):
            ratio = (ent_init[valid_sl] / torch.log(n_legal[valid_sl])).min().item()
            assert ratio > 0.95, f"Initial spatial pointer entropy ratio too low: {ratio}"


def test_doctrine_prior_residual_critic_and_hp_point_weighted() -> None:
    vb, stats = _make_vb(num_envs=1, decision_ticks=5)
    with vb:
        enc = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_v32_obs=True)
        vb.reset(
            [901],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[4].cards),  # royal_hogs_eq (has Earthquake)
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[4].slots),
        )
        vb.step(np.zeros((1, 2), dtype=np.int32))
        b = enc.encode_batch(vb.observations[:, 0], vb.masks[:, 0], stream_ids=[0])

        # Find Cannon slot (or place Cannon ID in slot 0 for deterministic doctrine check)
        cannon_vid = vb.vocabulary.index("Cannon") + 1
        eq_vid = vb.vocabulary.index("Earthquake") + 1
        b.hand_ids[0, 0] = cannon_vid
        b.enemy_seen_ids[0, 0] = eq_vid
        b.grid_base[0, 1, 16, 12] = 1.0  # Asymmetric enemy threat on right

        t_orig = b.to_torch("cpu")
        t_mir = mirror_encoder_batch_np(b).to_torch("cpu")
        cs_t = torch.from_numpy(enc.card_stats_matrix)
        prior_orig = compute_doctrine_prior(t_orig, cs_t, DoctrineConfig())  # type: ignore[arg-type]
        prior_mir = compute_doctrine_prior(t_mir, cs_t, DoctrineConfig())  # type: ignore[arg-type]

        p_orig_2d = prior_orig.reshape(1, 4, ARENA_ROWS, ARENA_COLS)
        p_mir_2d = prior_mir.reshape(1, 4, ARENA_ROWS, ARENA_COLS).flip(-1)
        assert torch.max(torch.abs(p_orig_2d - p_mir_2d)).item() < 1e-6

        # High anti-EQ Cannon (col=9, row=13) strictly beats low-center (col=9, row=10)
        t_high = enc.action_space.col_row_to_tile(9, 13)
        t_low = enc.action_space.col_row_to_tile(9, 10)
        assert float(prior_orig[0, 0, t_high]) > float(prior_orig[0, 0, t_low])

        # doctrine_frac == 0.0 must be an exact no-op
        model = EntitySpatialZ2Net(enc.card_stats_matrix, EntitySpatialZ2Config.smoke()).eval()
        hx = model.init_hidden(1, "cpu")
        with torch.no_grad():
            d0, _, _, _ = model.forward_step(t_orig, hx, doctrine_frac=0.0)
            d1, _, _, _ = model.forward_step(t_orig, hx, doctrine_frac=0.25)
        diff = torch.abs((d1.tile_logits - d0.tile_logits) - 0.25 * prior_orig)
        assert torch.max(diff).item() < 1e-5

        # ResidualDualCriticHead exact algebra
        rc = ResidualDualCriticHead(in_dim=64, v_scale=1.5)
        phi_t = torch.tensor([0.3, -0.4], dtype=torch.float32)
        ret_t = torch.tensor([1.0, -0.8], dtype=torch.float32)
        tgt = rc.residual_target(ret_t, phi_t, alpha_stage=0.5, beta_hp=0.2)
        rec = rc.combine_v_eff(tgt, phi_t, alpha_stage=0.5, beta_hp=0.2)
        assert torch.allclose(rec, ret_t, atol=1e-6)

        # hp_point_weighted bounds, zero-sum, Z2 invariance, and OT focused-damage preference
        s = vb.schema
        obs_pair = vb.observations[0].copy()  # (2, seat_ints)
        phi_pair = tower_hp_potential(s, obs_pair, mode="hp_point_weighted")
        assert np.allclose(phi_pair[0], -phi_pair[1], atol=1e-6)

        obs_ot = obs_pair[0].copy()
        obs_ot[s.header["overtime"][0]] = 1
        obs_split = obs_ot.copy()
        obs_focus = obs_ot.copy()
        # Same total enemy Princess HP (2000 out of 2*max): split (1000+1000) vs focused (200+1800)
        obs_split[s.header["enemy_left_hp"][0]] = 1000
        obs_split[s.header["enemy_right_hp"][0]] = 1000
        obs_focus[s.header["enemy_left_hp"][0]] = 200
        obs_focus[s.header["enemy_right_hp"][0]] = 1800
        phi_split = float(tower_hp_potential(s, obs_split, mode="hp_point_weighted"))
        phi_focus = float(tower_hp_potential(s, obs_focus, mode="hp_point_weighted"))
        assert -1.0 <= phi_split <= 1.0 and -1.0 <= phi_focus <= 1.0
        assert phi_focus > phi_split


def test_expanded_128_deck_pool_and_policy_wrapper_smoke(tmp_path: Path) -> None:
    assert len(META_OPPONENT_DECKS) == 25
    assert len(EXPANDED_META_DECKS) >= 120
    assert get_deck_pool("core") == META_OPPONENT_DECKS
    assert get_deck_pool("expanded") == EXPANDED_META_DECKS
    assert get_deck_by_name(EXPANDED_META_DECKS[-1].name) == EXPANDED_META_DECKS[-1]

    names = [d.name for d in EXPANDED_META_DECKS]
    assert len(names) == len(set(names))
    covered_towers = {d.tower_troop for d in EXPANDED_META_DECKS}
    assert covered_towers == set(SUPPORTED_TOWER_TROOPS)

    if DEFAULT_FIRSTLIGHT_DIR.is_dir():
        fl = FirstLightCatalogIndex(DEFAULT_FIRSTLIGHT_DIR)
        for d in EXPANDED_META_DECKS:
            for c in d.cards:
                assert fl.card_id(c) > 0

    vb, stats = _make_vb(num_envs=1, decision_ticks=10)
    with vb:
        s = vb.schema
        # Step every expanded deck briefly to verify 0 faults & 0 NOT_MODELLED
        for idx, opp in enumerate(EXPANDED_META_DECKS):
            vb.reset(
                [3000 + idx],
                list(HOG_26_EQ.cards),
                list(opp.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(opp.slots),
                setup0=SideSetup(towers=HOG_26_EQ.tower_troop),
                setup1=SideSetup(towers=opp.tower_troop),
            )
            for _ in range(5):
                vb.step(np.zeros((1, 2), dtype=np.int32))
                assert vb.fault(0) is None
                assert int(vb.infos[0, s.info["not_modelled"]]) == 0

        # PolicyWrapper checkpoint save/reload + single & act_batch inference on EntitySpatialZ2Net
        model = EntitySpatialZ2Net(
            stats.build_vocab_matrix(vb.vocabulary), EntitySpatialZ2Config.smoke()
        )
        ckpt_path = tmp_path / "b1_smoke.pt"
        torch.save(
            {
                "model_config": model.config.to_dict(),
                "model_state": model.state_dict(),
                "ema_model_state": model.state_dict(),
            },
            ckpt_path,
        )
        pw = PolicyWrapper.from_checkpoint(ckpt_path, device="cpu", mirror_average=False).bind(vb)
        vb.reset(
            [99],
            list(HOG_26_EQ.cards),
            list(EXPANDED_META_DECKS[30].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(EXPANDED_META_DECKS[30].slots),
        )
        rng = np.random.default_rng(7)
        for _ in range(8):
            act = pw(vb.observations[0, 0], vb.masks[0, 0], rng)
            assert vb.masks[0, 0, act]
            vb.step(np.array([[act, 0]], dtype=np.int32))
            assert vb.fault(0) is None

        acts_b = pw.act_batch(vb.observations[:, 0], vb.masks[:, 0], [0], [rng])
        assert acts_b.shape == (1,) and vb.masks[0, 0, int(acts_b[0])]
