"""Tests for ObsEncoder v3.1 (TowerTroopObs + Tier-1 TowerResourceTracker) & Z2 equivariance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from crforge_env import LadderConfig, SideSetup, VectorBattle

from features.card_stats import CardStatsTable
from features.encoder import ENCODER_VERSION, ENCODER_VERSION_V31, ObsEncoder
from features.mirror import mirror_encoder_batch_np
from features.tower_troop import (
    ARCH_CANNONEER,
    ARCH_DAGGER_DUCHESS,
    ARCH_PRINCESS,
    ARCH_ROYAL_CHEF,
    TOWER_KING_DYN_DIM,
    TOWER_PRINCESS_DYN_DIM,
    TOWER_SPATIAL_CHANNELS,
    TOWER_SPEC_STAT_DIM,
)
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, SUPPORTED_TOWER_TROOPS
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


def _tables_261210_or_default() -> Path:
    p = Path("~/.crforge/tables/17.456.261210").expanduser()
    if p.is_dir():
        return p
    _, tbl = resolve_crforge_paths()
    return tbl


def test_v31_tower_troops_tracker_zero_init_and_exact_z2_equivariance() -> None:
    ensure_java_home()
    inst, _ = resolve_crforge_paths()
    tbl = _tables_261210_or_default()
    stats = CardStatsTable(tbl)

    # Verify scaled_tpu_v31 parameter count is in [5M, 10M]
    tpu_cfg = DilatedResNetGRUConfig.scaled_tpu_v31()
    assert tpu_cfg.use_tower_troop_obs is True
    assert tpu_cfg.z2_equivariant is True

    with VectorBattle(
        4,
        2,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, max_ticks=0),
        jvm_args=default_jvm_args(),
    ) as vb:
        enc_v30 = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_tower_troop_obs=False)
        enc_v31 = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_tower_troop_obs=True)
        assert enc_v30.encoder_version == ENCODER_VERSION
        assert enc_v31.encoder_version == ENCODER_VERSION_V31

        tpu_model = DilatedResNetGRU(enc_v31.card_stats_matrix, tpu_cfg)
        n_params = tpu_model.count_parameters(trainable_only=True)
        assert 5_000_000 <= n_params <= 10_000_000, f"Unexpected param count {n_params}"

        # Reset 4 envs with all 4 SUPPORTED_TOWER_TROOPS as opponent towers
        vb.reset(
            [101, 102, 103, 104],
            [list(HOG_26_EQ.cards)] * 4,
            [list(META_OPPONENT_DECKS[0].cards)] * 4,
            slots0=[list(HOG_26_EQ.slots)] * 4,
            slots1=[list(META_OPPONENT_DECKS[0].slots)] * 4,
            setup0=[SideSetup(towers="King_PrincessTowers")] * 4,
            setup1=[SideSetup(towers=tt) for tt in SUPPORTED_TOWER_TROOPS],
        )
        # Advance 35 decision steps (~17.5s) so Chef start delay (13s) expires and towers activate
        for _ in range(35):
            vb.step(np.zeros((4, 2), dtype=np.int32))
            b31 = enc_v31.encode_batch(vb.observations[:, 0], vb.masks[:, 0])

        assert b31.tower_archetype_ids is not None
        assert b31.tower_spec_stats is not None
        assert b31.tower_princess_dyn is not None
        assert b31.tower_king_dyn is not None
        assert b31.tower_spatial is not None
        assert b31.tower_archetype_ids.shape == (4, 2)
        assert b31.tower_spec_stats.shape == (4, 2, TOWER_SPEC_STAT_DIM)
        assert b31.tower_princess_dyn.shape == (4, 4, TOWER_PRINCESS_DYN_DIM)
        assert b31.tower_king_dyn.shape == (4, 2, TOWER_KING_DYN_DIM)
        assert b31.tower_spatial.shape == (4, TOWER_SPATIAL_CHANNELS, 32, 18)

        assert b31.tower_archetype_ids[:, 0].tolist() == [ARCH_PRINCESS] * 4
        assert b31.tower_archetype_ids[:, 1].tolist() == [
            ARCH_PRINCESS,
            ARCH_CANNONEER,
            ARCH_DAGGER_DUCHESS,
            ARCH_ROYAL_CHEF,
        ]
        # Duchess (env 2) reports burst gauge known=1, full ammo=1.0
        assert float(b31.tower_princess_dyn[2, 2, 7]) == pytest.approx(1.0)
        assert float(b31.tower_princess_dyn[2, 2, 9]) == pytest.approx(1.0)
        # Chef (env 3) reports support gauge known=1 and non-zero cook progress after 17.5s
        assert float(b31.tower_king_dyn[3, 1, 4]) == pytest.approx(1.0)
        assert float(b31.tower_king_dyn[3, 1, 6]) > 0.1

        # Zero-init parity: v3.0 weights -> v3.1 (z2_equivariant=False) give identical logits
        v30_cfg = DilatedResNetGRUConfig.smoke()
        v31_zero_cfg = DilatedResNetGRUConfig.smoke()
        v31_zero_cfg.use_tower_troop_obs = True
        m30 = DilatedResNetGRU(enc_v30.card_stats_matrix, v30_cfg).eval()
        m31 = DilatedResNetGRU(enc_v31.card_stats_matrix, v31_zero_cfg).eval()
        m31.load_state_dict(m30.state_dict(), strict=False)
        b30 = enc_v30.encode_batch(vb.observations[:, 0], vb.masks[:, 0])
        hx0 = m30.init_hidden(4, "cpu")
        with torch.no_grad():
            d30, v30, _, _ = m30.forward_step(b30.to_torch("cpu"), hx0)
            d31, v31, _, _ = m31.forward_step(b31.to_torch("cpu"), hx0)
        assert torch.allclose(d30.type_logits, d31.type_logits, atol=1e-6)
        assert torch.allclose(d30.slot_logits, d31.slot_logits, atol=1e-6)
        assert torch.allclose(d30.tile_logits, d31.tile_logits, atol=1e-6)
        assert torch.allclose(v30, v31, atol=1e-6)

        # Exact Z2 equivariance under asymmetric L/R Dagger Duchess ammo
        b31_asym = enc_v31.encode_batch(vb.observations[:, 0], vb.masks[:, 0])
        assert b31_asym.tower_princess_dyn is not None and b31_asym.tower_spatial is not None
        b31_asym.tower_princess_dyn[2, 2, 9] = 0.0  # Enemy left Duchess empty
        b31_asym.tower_princess_dyn[2, 2, 10] = 1.0
        b31_asym.tower_princess_dyn[2, 3, 9] = 1.0  # Enemy right Duchess full
        b31_asym.tower_spatial[2, 1, 24:27, 2:5] = 0.0
        b31_asym.tower_spatial[2, 1, 24:27, 13:16] = 1.0
        mir_asym = mirror_encoder_batch_np(b31_asym)

        tpu_model.eval()
        hx_tpu = tpu_model.init_hidden(4, "cpu")
        with torch.no_grad():
            d_orig, v_orig, _, nhx_orig = tpu_model.forward_step(b31_asym.to_torch("cpu"), hx_tpu)
            d_mir, v_mir, _, nhx_mir = tpu_model.forward_step(mir_asym.to_torch("cpu"), hx_tpu)
        assert torch.max(torch.abs(d_orig.type_logits - d_mir.type_logits)).item() < 1e-5
        assert torch.max(torch.abs(d_orig.slot_logits - d_mir.slot_logits)).item() < 1e-5
        tl_orig = d_orig.tile_logits.reshape(4, 4, 32, 18)
        tl_mir_unflip = d_mir.tile_logits.reshape(4, 4, 32, 18).flip(-1)
        assert torch.max(torch.abs(tl_orig - tl_mir_unflip)).item() < 1e-5
        assert torch.max(torch.abs(v_orig - v_mir)).item() < 1e-5
        assert torch.max(torch.abs(nhx_orig - nhx_mir)).item() < 1e-5
