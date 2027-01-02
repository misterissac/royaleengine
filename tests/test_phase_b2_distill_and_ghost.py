"""Phase B2 verification suite: zero-pro-replay v3.2 shard collector, Everlight RPC,
100% offline TPU worker + CTDE critic warmup + contrastive OT EQ, offline Kaggle runner,
and 8x counterfactual Ghost Review.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from crforge_env import LadderConfig, SideSetup, VectorBattle

from eval.gauntlet import PolicyWrapper
from features.card_stats import CardStatsTable, build_is_eq_lut
from features.encoder import (
    ENCODER_VERSION_V32,
    ENEMY_PLAY_META_DIM,
    ENEMY_PLAY_ROWS,
    ENEMY_SEEN_META_DIM,
    ENTITY_BUFF_SLOTS,
    ENTITY_DIR_DIM,
    ENTITY_INV_FEAT_DIM,
    GLOBAL_SCALAR_DIM,
    GRID_BASE_CHANNELS,
    GRID_V32_CHANNELS,
    HAND_META_DIM,
    MAX_ENTITY_TOKENS_V32,
    PRIV_SCALAR_DIM,
    SELF_CYCLE_META_DIM,
)
from features.mirror import mirror_dict_torch
from features.tower_troop import (
    TOWER_KING_DYN_DIM,
    TOWER_PRINCESS_DYN_DIM,
    TOWER_SPATIAL_CHANNELS,
    TOWER_SPEC_STAT_DIM,
)
from models.entity_spatial_z2 import EntitySpatialZ2Config, swap_reg_halves
from search.rollout_search import RolloutSearchConfig, RolloutSearchPolicy
from sim.action_space import ACTION_PLAY_CARD, ACTION_WAIT, FIRST_ABILITY_ACTION, NUM_TILES
from sim.crforge_snapshot import SnapshotManager, default_arena
from sim.deck_pool import HOG_26_EQ, get_deck_pool
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.fl_royale_adapter import DEFAULT_EVERLIGHT_CHECKPOINT
from teachers.search_teacher import SearchTeacher
from training.bc_warmstart import actions_legal_mask
from training.ghost_review import (
    GhostReviewConfig,
    LostMatchRecord,
    ghost_review_match,
    run_ghost_review,
)
from training.reward import tower_hp_potential
from training.shard_collector import ShardCollectorConfig, collect_v32_shards
from training.tpu_xla_worker import _compute_supervised_batch_loss, _ShardDataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def _forbidden_jvm_imports(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if "jpype" in name or "crforge" in name:
                    bad.append(name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "jpype" in mod or "crforge" in mod:
                bad.append(mod)
    return bad


def test_phase_b2_config_and_zero_jvm_offline_runner() -> None:
    cfg_path = REPO_ROOT / "configs" / "phase_b2_pretrain_v32.yaml"
    assert cfg_path.is_file()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    mcfg = EntitySpatialZ2Config.from_dict(raw["model"])
    assert mcfg.use_v32_obs is True
    assert mcfg.exact_z2_equivariant is True

    scfg = ShardCollectorConfig.from_yaml(cfg_path)
    assert scfg.deck_pool == "expanded"
    assert set(scfg.tower_troop_probs.keys()) == {
        "King_PrincessTowers",
        "King_CannonTowers",
        "King_KnifeTowers",
        "King_ChefTowers",
    }

    gcfg = GhostReviewConfig.from_yaml(cfg_path)
    assert gcfg.num_ghosts == 8
    assert len(gcfg.doctrine_fracs) == 8
    assert len(gcfg.ghost_temperatures) == 8
    assert raw["worker"]["use_tpu"] is True
    assert raw["worker"]["contrastive_eq_coef"] > 0.0

    # Zero jpype / crforge imports in offline trainer & Kaggle offline kernel script
    assert _forbidden_jvm_imports(REPO_ROOT / "training" / "tpu_xla_worker.py") == []
    assert (
        _forbidden_jvm_imports(
            REPO_ROOT / "scripts" / "kaggle_tpu_kernel" / "train_tpu_v32_offline.py"
        )
        == []
    )

    from scripts.kaggle_tpu_kernel.train_tpu_v32_offline import build_worker_command

    cmd = build_worker_command(
        python_exe=sys.executable,
        shard_dir=Path("/tmp/shards"),
        ckpt_in="none",
        ckpt_out=Path("/tmp/out.pt"),
        model_config_json=Path("/tmp/m.json"),
        metrics_out=Path("/tmp/metrics.jsonl"),
        worker_cfg=raw["worker"],
    )
    assert "--contrastive-eq-coef" in cmd
    assert "--critic-warmup-epochs" in cmd
    assert "--alpha-stage" in cmd
    assert "--model-config-json" in cmd


def test_zero_pro_replay_multi_deck_v32_collector_and_micro_drills(tmp_path: Path) -> None:
    out_spec = tmp_path / "shards_specialist"
    cfg_spec = ShardCollectorConfig(
        mode="specialist_a",
        deck_pool="expanded",
        teacher="search_d0",
        num_envs=2,
        threads=2,
        episodes_total=2,
        episodes_per_shard=2,
        seq_len=32,
        burn_in=4,
        max_ticks=500,
        include_micro_drills=True,
        micro_drill_repeats=1,
        seed=101,
    )
    shards_spec = collect_v32_shards(cfg_spec, out_spec)
    assert len(shards_spec) >= 1
    assert (out_spec / "manifest.json").is_file()

    sh = torch.load(shards_spec[0], map_location="cpu", weights_only=False)
    meta = sh["metadata"]
    assert meta["encoder_version"] == ENCODER_VERSION_V32
    for key in (
        "entity_ids",
        "grid_v32",
        "self_cycle_ids",
        "enemy_play_ids",
        "priv_scalars",
        "phi_hp",
        "contrastive_eq_sign",
        "is_eq_play",
        "is_spell_play",
        "type_mask",
        "slot_mask",
        "tile_mask",
        "actions",
        "valid",
    ):
        assert key in sh, f"Missing v3.2 shard key {key}"

    acts = sh["actions"].numpy()
    valid = sh["valid"].numpy()
    legal = actions_legal_mask(
        acts, sh["type_mask"].numpy(), sh["slot_mask"].numpy(), sh["tile_mask"].numpy()
    )
    bad = valid & (~legal)
    assert int(bad.sum()) == 0, f"Found {int(bad.sum())} illegal actions in collected shard"
    assert torch.isfinite(sh["returns"]).all()
    assert torch.isfinite(sh["phi_hp"]).all()

    vocab_names = meta.get("vocab_names") or []
    assert len(vocab_names) > 0
    is_eq_lut = build_is_eq_lut(vocab_names, len(vocab_names) + 1)
    play_mask = valid & (acts >= ACTION_PLAY_CARD) & (acts < FIRST_ABILITY_ACTION)
    if np.any(play_mask):
        slots = np.clip((acts[play_mask] - ACTION_PLAY_CARD) // NUM_TILES, 0, 3)
        cids = np.clip(sh["hand_ids"].numpy()[play_mask, slots], 0, len(is_eq_lut) - 1)
        expected_eq = is_eq_lut[cids]
        recorded_eq = sh["is_eq_play"].numpy()[play_mask]
        assert int(np.sum(expected_eq != recorded_eq)) == 0
    assert int(sh["is_eq_play"].sum()) > 0, "Expected EQ plays from micro-drills"
    assert int(sh["contrastive_eq_sign"].gt(0.5).sum()) > 0

    # Generalist B collects both seats into multiple shards cleanly
    out_gen = tmp_path / "shards_generalist"
    cfg_gen = ShardCollectorConfig(
        mode="generalist_b",
        deck_pool="expanded",
        teacher="search_d0",
        num_envs=2,
        threads=2,
        episodes_total=2,
        episodes_per_shard=1,
        seq_len=32,
        burn_in=4,
        max_ticks=400,
        include_micro_drills=False,
        seed=202,
    )
    shards_gen = collect_v32_shards(cfg_gen, out_gen)
    assert len(shards_gen) == 2

    # Mixed search_d1 + search_d0 path (verifies teacher_d1.act_batch in shard_collector)
    out_d1 = tmp_path / "shards_d1"
    cfg_d1 = ShardCollectorConfig(
        mode="generalist_b",
        deck_pool="core",
        teacher="search_d1",
        num_envs=2,
        threads=2,
        episodes_total=2,
        episodes_per_shard=2,
        seq_len=32,
        burn_in=4,
        max_ticks=250,
        include_micro_drills=False,
        seed=203,
    )
    shards_d1 = collect_v32_shards(cfg_d1, out_d1)
    assert len(shards_d1) == 1


def test_everlight_rpc_subprocess_collector_smoke(tmp_path: Path) -> None:
    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        return
    out_el = tmp_path / "shards_everlight"
    cfg = ShardCollectorConfig(
        mode="specialist_a",
        deck_pool="expanded",
        teacher="everlight",
        everlight_device="cpu",
        num_envs=2,
        threads=2,
        episodes_total=2,
        episodes_per_shard=2,
        seq_len=32,
        burn_in=4,
        max_ticks=400,
        include_micro_drills=False,
        seed=303,
    )
    shards = collect_v32_shards(cfg, out_el)
    assert len(shards) == 1
    manifest = json.loads((out_el / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["episodes"] == 2
    assert manifest["faults"] == 0
    sh = torch.load(shards[0], map_location="cpu", weights_only=False)
    assert sh["metadata"]["encoder_version"] == ENCODER_VERSION_V32
    assert int(sh["valid"].sum()) > 0


def test_offline_tpu_worker_multishard_critic_warmup_and_z2_invariance(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    cfg_col = ShardCollectorConfig(
        mode="specialist_a",
        deck_pool="core",
        teacher="search_d0",
        num_envs=2,
        threads=2,
        episodes_total=2,
        episodes_per_shard=1,
        seq_len=32,
        burn_in=4,
        max_ticks=350,
        include_micro_drills=True,
        micro_drill_repeats=1,
        seed=404,
    )
    shards = collect_v32_shards(cfg_col, shard_dir)
    assert len(shards) >= 2

    # Ensure contrastive_eq_sign has both +1 and -1 samples across shards
    sh2 = torch.load(shards[-1], map_location="cpu", weights_only=False)
    eq_coords = torch.nonzero(sh2["is_eq_play"], as_tuple=False)
    if eq_coords.numel() > 0:
        n_idx = int(eq_coords[0, 0].item())
        t_idx = int(eq_coords[0, 1].item())
        sh2["contrastive_eq_sign"][n_idx, t_idx] = -1.0
        torch.save(sh2, shards[-1])

    smoke_cfg = EntitySpatialZ2Config.smoke().to_dict()
    model_json = tmp_path / "smoke_model.json"
    model_json.write_text(json.dumps(smoke_cfg), encoding="utf-8")

    ckpt_out = tmp_path / "v32_b2_ep2.pt"
    metrics_out = tmp_path / "metrics.json"
    cmd = [
        sys.executable,
        "-m",
        "training.tpu_xla_worker",
        "--shard",
        str(shard_dir),
        "--ckpt-in",
        "none",
        "--ckpt-out",
        str(ckpt_out),
        "--model-config-json",
        str(model_json),
        "--metrics-out",
        str(metrics_out),
        "--epochs",
        "2",
        "--critic-warmup-epochs",
        "1",
        "--batch-seqs",
        "4",
        "--burn-in",
        "4",
        "--lr",
        "5e-4",
        "--alpha-stage",
        "1.0",
        "--beta-hp",
        "0.20",
        "--contrastive-eq-coef",
        "0.25",
        "--mirror-augment",
        "0",
        "--use-tpu",
        "0",
        "--seed",
        "42",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"tpu_xla_worker failed:\n{proc.stdout}\n{proc.stderr}"
    assert ckpt_out.is_file()
    assert metrics_out.is_file()
    metrics_payload = json.loads(metrics_out.read_text(encoding="utf-8"))
    lines = metrics_payload["history"]
    assert len(lines) == 2
    assert lines[0]["critic_only"] == 1.0
    assert lines[1]["critic_only"] == 0.0
    for entry in lines:
        assert np.isfinite(entry["loss"])
        assert np.isfinite(entry["ceq_loss"])

    # Also test resume through offline Kaggle launcher (--no-hf --use-tpu 0)
    offline_yaml = tmp_path / "offline_test.yaml"
    offline_yaml.write_text(
        yaml.safe_dump(
            {
                "model": smoke_cfg,
                "worker": {
                    "epochs": 1,
                    "batch_seqs": 4,
                    "lr": 3.0e-4,
                    "burn_in": 4,
                    "alpha_stage": 1.0,
                    "beta_hp": 0.20,
                    "contrastive_eq_coef": 0.25,
                    "critic_warmup_epochs": 0,
                    "mirror_augment": False,
                    "use_tpu": False,
                    "seed": 43,
                },
                "checkpoint_sync": {"sync_backend": "hf"},
            }
        ),
        encoding="utf-8",
    )
    offline_out = tmp_path / "offline_run"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "kaggle_tpu_kernel" / "train_tpu_v32_offline.py"),
            "--config",
            str(offline_yaml),
            "--workdir",
            str(REPO_ROOT),
            "--shard-dir",
            str(shard_dir),
            "--out-dir",
            str(offline_out),
            "--ckpt-in",
            str(ckpt_out),
            "--no-hf",
            "--use-tpu",
            "0",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"offline runner failed:\n{proc2.stdout}\n{proc2.stderr}"
    ckpt_final = offline_out / "latest.pt"
    assert ckpt_final.is_file()

    # Load checkpoint and verify PolicyWrapper + RolloutSearchPolicy + Z2 equivariance post-training
    ckpt_loaded = torch.load(ckpt_final, map_location="cpu", weights_only=False)
    assert ckpt_loaded["encoder_version"] == ENCODER_VERSION_V32

    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    pw = PolicyWrapper.from_checkpoint(ckpt_final, device="cpu")
    with VectorBattle(
        1,
        2,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, max_ticks=600),
        jvm_args=default_jvm_args(),
    ) as vb:
        pw.bind(vb)
        model = pw._model
        assert model is not None
        model.eval()
        assert pw._encoder is not None and pw._encoder.encoder_version == ENCODER_VERSION_V32

        sh0 = torch.load(shards[0], map_location="cpu", weights_only=False)
        ds = _ShardDataset(sh0, target_len=2)
        batch = torch.utils.data.default_collate([ds[0], ds[1]])
        batch_m = mirror_dict_torch(batch)
        with torch.no_grad():
            hx = model.init_hidden(2, torch.device("cpu"))
            dist0, val0, _, _ = model.forward_step(
                {k: v[:, 0] for k, v in batch.items() if torch.is_tensor(v) and v.ndim >= 2},
                hx,
                include_critic_full=True,
            )
            dist_m, val_m, _, _ = model.forward_step(
                {k: v[:, 0] for k, v in batch_m.items() if torch.is_tensor(v) and v.ndim >= 2},
                swap_reg_halves(hx),
                include_critic_full=True,
            )
        assert torch.allclose(val0, val_m, atol=1e-5, rtol=1e-4)
        tile_m = dist0.tile_logits.reshape(2, 4, 32, 18).flip(-1).reshape(2, 4, 576)
        assert torch.allclose(dist_m.tile_logits, tile_m, atol=1e-5, rtol=1e-4)

        sp = RolloutSearchPolicy.from_checkpoint(
            ckpt_final,
            config=RolloutSearchConfig(num_worlds=1, num_candidates=2, doctrine_frac=0.25),
            device="cpu",
        ).bind(vb)
        try:
            d0 = HOG_26_EQ
            d1 = get_deck_pool("core")[0]
            vb.reset(
                [17],
                list(d0.cards),
                list(d1.cards),
                slots0=list(d0.slots),
                slots1=list(d1.slots),
                setup0=SideSetup(towers=d0.tower_troop),
                setup1=SideSetup(towers=d1.tower_troop),
            )
            a_pw = int(pw(vb.observations[0, 0], vb.masks[0, 0], np.random.default_rng(17)))
            assert bool(vb.masks[0, 0, a_pw])
            a = sp.act_with_vb(vb, 0, 0, np.random.default_rng(17), allow_search=True)
            assert bool(vb.masks[0, 0, a]), f"Illegal search action {a}"
        finally:
            sp.close()


def test_contrastive_eq_loss_direction() -> None:
    _, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    dummy_mat = stats.build_vocab_matrix(["Empty", "HogRider", "Earthquake", "Cannon"])
    from models import build_model_from_config

    cfg = EntitySpatialZ2Config.smoke().to_dict()
    model = build_model_from_config(dummy_mat, cfg)
    model.train()

    bsz, seq_t = 2, 10
    gs = torch.zeros((bsz, seq_t, GLOBAL_SCALAR_DIM), dtype=torch.float32)
    gs[0, :, 15] = 0.10  # low enemy left princess -> lethal EQ
    gs[1, :, 15] = 0.95  # healthy enemy left princess -> wasteful EQ
    hand_ids = torch.zeros((bsz, seq_t, 4), dtype=torch.long)
    hand_ids[:, :, 0] = 2  # Earthquake
    actions = torch.zeros((bsz, seq_t), dtype=torch.long)
    actions[:, 5] = ACTION_PLAY_CARD + 0 * NUM_TILES + (20 * 18 + 9)
    type_mask = torch.ones((bsz, seq_t, 4), dtype=torch.bool)
    slot_mask = torch.ones((bsz, seq_t, 4), dtype=torch.bool)
    tile_mask = torch.ones((bsz, seq_t, 4, NUM_TILES), dtype=torch.bool)
    ceq_sign = torch.zeros((bsz, seq_t), dtype=torch.float32)
    ceq_sign[0, 5] = 1.0   # positive lethal EQ -> push UP
    ceq_sign[1, 5] = -1.0  # negative wasteful EQ -> push DOWN

    batch = {
        "grid_base": torch.zeros((bsz, seq_t, GRID_BASE_CHANNELS, 32, 18), dtype=torch.float32),
        "grid_friendly_ids": torch.zeros((bsz, seq_t, 32, 18), dtype=torch.long),
        "grid_enemy_ids": torch.zeros((bsz, seq_t, 32, 18), dtype=torch.long),
        "global_scalars": gs,
        "hand_meta": torch.zeros((bsz, seq_t, 4, HAND_META_DIM), dtype=torch.float32),
        "hand_ids": hand_ids,
        "next_id": torch.zeros((bsz, seq_t), dtype=torch.long),
        "queue_ids": torch.zeros((bsz, seq_t, 4), dtype=torch.long),
        "ability_champ_ids": torch.zeros((bsz, seq_t, 2), dtype=torch.long),
        "enemy_seen_ids": torch.zeros((bsz, seq_t, 8), dtype=torch.long),
        "enemy_seen_meta": torch.zeros((bsz, seq_t, 8, ENEMY_SEEN_META_DIM), dtype=torch.float32),
        "self_cycle_ids": torch.zeros((bsz, seq_t, 8), dtype=torch.long),
        "self_cycle_meta": torch.zeros((bsz, seq_t, 8, SELF_CYCLE_META_DIM), dtype=torch.float32),
        "tower_archetype_ids": torch.zeros((bsz, seq_t, 2), dtype=torch.long),
        "tower_spec_stats": torch.zeros((bsz, seq_t, 2, TOWER_SPEC_STAT_DIM), dtype=torch.float32),
        "tower_princess_dyn": torch.zeros(
            (bsz, seq_t, 4, TOWER_PRINCESS_DYN_DIM), dtype=torch.float32
        ),
        "tower_king_dyn": torch.zeros((bsz, seq_t, 2, TOWER_KING_DYN_DIM), dtype=torch.float32),
        "tower_spatial": torch.zeros(
            (bsz, seq_t, TOWER_SPATIAL_CHANNELS, 32, 18), dtype=torch.float32
        ),
        "grid_v32": torch.zeros((bsz, seq_t, GRID_V32_CHANNELS, 32, 18), dtype=torch.float32),
        "entity_ids": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32), dtype=torch.long),
        "entity_mask": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32), dtype=torch.bool),
        "entity_pos": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32, 2), dtype=torch.float32),
        "entity_dir": torch.zeros(
            (bsz, seq_t, MAX_ENTITY_TOKENS_V32, ENTITY_DIR_DIM), dtype=torch.float32
        ),
        "entity_feats": torch.zeros(
            (bsz, seq_t, MAX_ENTITY_TOKENS_V32, ENTITY_INV_FEAT_DIM), dtype=torch.float32
        ),
        "entity_state_ids": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32), dtype=torch.long),
        "entity_buff_ids": torch.zeros(
            (bsz, seq_t, MAX_ENTITY_TOKENS_V32, ENTITY_BUFF_SLOTS), dtype=torch.long
        ),
        "enemy_play_ids": torch.zeros((bsz, seq_t, ENEMY_PLAY_ROWS), dtype=torch.long),
        "enemy_play_meta": torch.zeros(
            (bsz, seq_t, ENEMY_PLAY_ROWS, ENEMY_PLAY_META_DIM), dtype=torch.float32
        ),
        "priv_scalars": torch.zeros((bsz, seq_t, PRIV_SCALAR_DIM), dtype=torch.float32),
        "priv_hand_ids": torch.zeros((bsz, seq_t, 4), dtype=torch.long),
        "priv_next_id": torch.zeros((bsz, seq_t), dtype=torch.long),
        "priv_queue_ids": torch.zeros((bsz, seq_t, 4), dtype=torch.long),
        "priv_deck_ids": torch.zeros((bsz, seq_t, 8), dtype=torch.long),
        "priv_ability_ids": torch.zeros((bsz, seq_t, 2), dtype=torch.long),
        "type_mask": type_mask,
        "slot_mask": slot_mask,
        "tile_mask": tile_mask,
        "actions": actions,
        "dones": torch.zeros((bsz, seq_t), dtype=torch.float32),
        "valid": torch.ones((bsz, seq_t), dtype=torch.bool),
        "returns": torch.zeros((bsz, seq_t), dtype=torch.float32),
        "phi_hp": torch.zeros((bsz, seq_t), dtype=torch.float32),
        "outcomes": torch.full((bsz, seq_t), 0.5, dtype=torch.float32),
        "sample_weight": torch.ones((bsz, seq_t), dtype=torch.float32),
        "value_mask": torch.ones((bsz, seq_t), dtype=torch.bool),
        "priv_valid": torch.ones((bsz, seq_t), dtype=torch.bool),
        "is_spell_play": torch.zeros((bsz, seq_t), dtype=torch.bool),
        "is_eq_play": (actions > 0),
        "is_wincon_bldg_play": torch.zeros((bsz, seq_t), dtype=torch.bool),
        "is_ability_play": torch.zeros((bsz, seq_t), dtype=torch.bool),
        "contrastive_eq_sign": ceq_sign,
    }
    loss, stats_d = _compute_supervised_batch_loss(
        model,
        batch,
        device=torch.device("cpu"),
        use_bf16=False,
        burn_in=2,
        type_loss_weight=1.0,
        slot_loss_weight=1.0,
        tile_loss_weight=1.0,
        value_coef=0.5,
        v_obs_coef=0.25,
        p_win_coef=0.25,
        type_play_pos_weight=1.5,
        slot_label_smoothing=0.0,
        spell_weight=1.0,
        eq_weight=2.0,
        wb_weight=1.0,
        ability_weight=1.0,
        mirror_augment=False,
        alpha_stage=1.0,
        beta_hp=0.20,
        contrastive_eq_coef=0.5,
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(stats_d["ceq_loss"])
    assert float(stats_d["ceq_loss"].item()) > 0.0

    def _eq_play_probs() -> tuple[float, float]:
        model.eval()
        with torch.no_grad():
            seq_obs = {
                k: v.transpose(0, 1).contiguous()
                for k, v in batch.items()
                if torch.is_tensor(v) and v.ndim >= 2
            }
            dones = batch["dones"].transpose(0, 1).float().contiguous()
            dist_ev, _, _, _ = model.forward_sequence(
                seq_obs,
                model.init_hidden(bsz, torch.device("cpu")),
                dones,
                include_critic_full=True,
            )
            lp_t_ev, lp_s_ev, _ = model.action_head._log_probs(dist_ev)
            p_eq_ev = (lp_t_ev[:, 1] + lp_s_ev[:, 0]).exp().reshape(seq_t, bsz)
            return float(p_eq_ev[5, 0].item()), float(p_eq_ev[5, 1].item())

    p_pos_0, p_neg_0 = _eq_play_probs()
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(10):
        opt.zero_grad()
        l_step, _ = _compute_supervised_batch_loss(
            model,
            batch,
            device=torch.device("cpu"),
            use_bf16=False,
            burn_in=2,
            type_loss_weight=1.0,
            slot_loss_weight=1.0,
            tile_loss_weight=1.0,
            value_coef=0.5,
            v_obs_coef=0.25,
            p_win_coef=0.25,
            type_play_pos_weight=1.5,
            slot_label_smoothing=0.0,
            spell_weight=1.0,
            eq_weight=2.0,
            wb_weight=1.0,
            ability_weight=1.0,
            mirror_augment=False,
            alpha_stage=1.0,
            beta_hp=0.20,
            contrastive_eq_coef=0.5,
        )
        l_step.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()
    p_pos_1, p_neg_1 = _eq_play_probs()
    assert p_pos_1 > p_pos_0
    assert p_pos_1 > p_neg_1

    # Verify ghost_review lost chunk (outcomes=0.0, sample_weight=1.5, one ceq_sign=-1.0 frame)
    # has zero BC NLL on all frames while ceq_loss pushes P(PLAY & EQ) strictly DOWN
    neg_lost_batch = {k: (v[1:2].clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    neg_lost_batch["outcomes"] = torch.zeros((1, seq_t), dtype=torch.float32)
    neg_lost_batch["sample_weight"] = torch.full((1, seq_t), 1.5, dtype=torch.float32)
    neg_lost_batch["actions"][:, 4] = ACTION_PLAY_CARD + 1 * NUM_TILES + 10

    def _neg_only_eq_prob() -> float:
        model.eval()
        with torch.no_grad():
            seq_obs = {
                k: v.transpose(0, 1).contiguous()
                for k, v in neg_lost_batch.items()
                if torch.is_tensor(v) and v.ndim >= 2
            }
            dones_n = neg_lost_batch["dones"].transpose(0, 1).float().contiguous()
            dist_ev, _, _, _ = model.forward_sequence(
                seq_obs,
                model.init_hidden(1, torch.device("cpu")),
                dones_n,
                include_critic_full=True,
            )
            lp_t_ev, lp_s_ev, _ = model.action_head._log_probs(dist_ev)
            return float((lp_t_ev[5, 1] + lp_s_ev[5, 0]).exp().item())

    p_neg_before = _neg_only_eq_prob()
    model.train()
    opt_neg = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(5):
        opt_neg.zero_grad()
        l_neg, st_neg = _compute_supervised_batch_loss(
            model,
            neg_lost_batch,
            device=torch.device("cpu"),
            use_bf16=False,
            burn_in=2,
            type_loss_weight=1.0,
            slot_loss_weight=1.0,
            tile_loss_weight=1.0,
            value_coef=0.0,
            v_obs_coef=0.0,
            p_win_coef=0.0,
            type_play_pos_weight=1.5,
            slot_label_smoothing=0.0,
            spell_weight=1.0,
            eq_weight=2.0,
            wb_weight=1.0,
            ability_weight=1.0,
            mirror_augment=False,
            contrastive_eq_coef=0.5,
        )
        assert float(st_neg["type_nll"].item()) == 0.0
        assert float(st_neg["slot_nll"].item()) == 0.0
        assert float(st_neg["tile_nll"].item()) == 0.0
        assert float(st_neg["ceq_loss"].item()) > 0.0
        l_neg.backward()
        opt_neg.step()
    p_neg_after = _neg_only_eq_prob()
    assert p_neg_after < p_neg_before


def test_ghost_review_8x_counterfactual_replay(tmp_path: Path) -> None:
    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    arena = default_arena(tbl)

    # Deterministic lost-match record (seat 0 plays WAIT while SearchTeacher attacks)
    with VectorBattle(
        1,
        2,
        install=inst,
        tables=tbl,
        config=LadderConfig(
            decision_ticks=10,
            level=11,
            tower_level=11,
            max_ticks=600,
            arena=arena,
        ),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.set_autoreset(False)
        card_stats_matrix = stats.build_vocab_matrix(vb.vocabulary)
        opp_deck = get_deck_pool("core")[0]
        vb.reset(
            [99],
            list(HOG_26_EQ.cards),
            list(opp_deck.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp_deck.slots),
            setup0=SideSetup(towers=HOG_26_EQ.tower_troop),
            setup1=SideSetup(towers=opp_deck.tower_troop),
        )
        opp_teacher = SearchTeacher(depth=0, card_stats=stats, install=inst, tables=tbl).bind(vb)
        opp_trace: dict[int, int] = {}
        tick_col = vb.schema.info["tick"]
        rng = np.random.default_rng(99)
        while not bool(vb.dones[0]):
            t_cur = int(vb.infos[0, tick_col])
            a1 = int(opp_teacher(vb.observations[0, 1], vb.masks[0, 1], rng))
            if not bool(vb.masks[0, 1, a1]):
                a1 = ACTION_WAIT
            opp_trace[t_cur] = a1
            vb.actions[0, 0] = ACTION_WAIT
            vb.actions[0, 1] = a1
            vb.step()
        opp_teacher.close()
        replay_json = SnapshotManager.export_replay(vb, 0)
        orig_phi = float(tower_hp_potential(vb.schema, vb.observations[0, 0]))

    rec = LostMatchRecord(
        replay_json=replay_json,
        deck0=HOG_26_EQ,
        deck1=opp_deck,
        opp_action_trace=opp_trace,
        start_tick=40,
        orig_final_phi=orig_phi,
        orig_crown_diff=-1,
        orig_lost_chunks=[],
    )

    from models import build_model_from_config

    smoke_cfg = EntitySpatialZ2Config.smoke().to_dict()
    model = build_model_from_config(card_stats_matrix, smoke_cfg)
    ckpt_p = tmp_path / "ghost_model.pt"
    torch.save(
        {
            "model_config": smoke_cfg,
            "model_state": model.state_dict(),
            "card_stats_matrix": card_stats_matrix,
            "encoder_version": ENCODER_VERSION_V32,
        },
        ckpt_p,
    )

    gcfg = GhostReviewConfig(
        num_ghosts=8,
        use_search_ghosts=True,
        search_ghost_indices=(0, 7),
        search_num_worlds=1,
        search_num_candidates=2,
        min_phi_improvement=-999.0,  # force chunk emission for verification
        seq_len=32,
        burn_in=4,
        max_ticks=600,
        threads=2,
        seed=505,
    )
    chunks, st = ghost_review_match(rec, model, gcfg)
    assert st.faults == 0
    assert st.matches_reviewed == 1
    assert st.ghosts_per_match == 8
    assert 0.0 <= st.high_anti_eq_cannon_rate <= 1.0
    assert 0.0 <= st.ot_lethal_eq_rate <= 1.0
    assert np.isfinite(st.mean_phi_gain)

    out_dir = tmp_path / "ghost_out"
    shard_p, agg_st = run_ghost_review(ckpt_p, out_dir, gcfg, records=[rec])
    assert agg_st.faults == 0
    assert agg_st.matches_reviewed == 1
    assert shard_p is not None and shard_p.is_file()
    sh = torch.load(shard_p, map_location="cpu", weights_only=False)
    assert sh["metadata"]["encoder_version"] == ENCODER_VERSION_V32
    acts = sh["actions"].numpy()
    valid = sh["valid"].numpy()
    legal = actions_legal_mask(
        acts, sh["type_mask"].numpy(), sh["slot_mask"].numpy(), sh["tile_mask"].numpy()
    )
    bad = valid & (~legal)
    assert int(bad.sum()) == 0


def test_phase_b2_xla_autocast_compressed_shards_streaming_and_stage_routing(
    tmp_path: Path,
) -> None:
    from models.action_heads import _autocast_device_type as ah_autocast
    from models.entity_spatial_z2 import _autocast_device_type as ez_autocast
    from scripts.kaggle_tpu_kernel.train_tpu_v32_offline import resolve_stage_settings
    from training.shard_collector import load_v32_shard, save_v32_shard

    xla_like = type("_XlaDev", (), {"type": "xla"})()
    assert ez_autocast(xla_like) == "xla"
    assert ah_autocast(xla_like) == "xla"

    # Stage preset routing
    sync_cfg = {
        "shard_prefix_b": "royaleengine/shards_v32_b",
        "shard_prefix_a": "royaleengine/shards_v32_a",
        "shard_prefix_ghost": "royaleengine/shards_v32_ghost",
        "sync_prefix_b": "royaleengine/phase_b2_v32_b",
        "sync_prefix_a": "royaleengine/phase_b2_v32_a",
        "sync_prefix_a_ghost": "royaleengine/phase_b2_v32_a_ghost",
    }
    w_b: dict[str, object] = {}
    st_b = resolve_stage_settings("pretrain_b", sync_cfg, w_b)
    assert st_b["shard_prefix"] == "royaleengine/shards_v32_b"
    assert st_b["sync_prefix"] == "royaleengine/phase_b2_v32_b"
    assert st_b["init_prefix"] == ""

    w_a: dict[str, object] = {}
    st_a = resolve_stage_settings("pretrain_a", sync_cfg, w_a)
    assert st_a["shard_prefix"] == "royaleengine/shards_v32_a"
    assert st_a["sync_prefix"] == "royaleengine/phase_b2_v32_a"
    assert st_a["init_prefix"] == "royaleengine/phase_b2_v32_b"

    w_g: dict[str, object] = {}
    st_g = resolve_stage_settings("ghost_distill_a", sync_cfg, w_g)
    assert st_g["shard_prefix"] == "royaleengine/shards_v32_ghost"
    assert st_g["sync_prefix"] == "royaleengine/phase_b2_v32_a_ghost"
    assert st_g["anchor_prefix"] == "royaleengine/shards_v32_a"
    assert w_g["critic_warmup_epochs"] == 0
    assert w_g["anchor_shards_per_group"] == 2

    # Compressed .pt.gz collection + backwards-compatible .pt load + streaming shard-group training
    main_dir = tmp_path / "shards_gz"
    cfg_main = ShardCollectorConfig(
        mode="specialist_a",
        deck_pool="core",
        teacher="search_d0",
        num_envs=2,
        threads=2,
        episodes_total=2,
        episodes_per_shard=1,
        seq_len=32,
        burn_in=4,
        max_ticks=300,
        include_micro_drills=False,
        compress=True,
        seed=606,
    )
    gz_shards = collect_v32_shards(cfg_main, main_dir)
    assert len(gz_shards) == 2
    assert all(p.name.endswith(".pt.gz") for p in gz_shards)
    loaded_gz = load_v32_shard(gz_shards[0])
    assert loaded_gz["metadata"]["encoder_version"] == ENCODER_VERSION_V32

    plain_p = tmp_path / "plain.pt"
    save_v32_shard(loaded_gz, plain_p, compress=False)
    loaded_pt = load_v32_shard(plain_p)
    assert torch.equal(loaded_gz["actions"], loaded_pt["actions"])

    anc_dir = tmp_path / "anc"
    anc_dir.mkdir()
    save_v32_shard(loaded_gz, anc_dir / "anc_0000.pt.gz", compress=True)

    # First train a tiny init checkpoint, then stream shard_group_size=1 + anchor + init-ckpt
    smoke_cfg = EntitySpatialZ2Config.smoke().to_dict()
    model_json = tmp_path / "smoke_model.json"
    model_json.write_text(json.dumps(smoke_cfg), encoding="utf-8")
    init_ckpt = tmp_path / "init_b.pt"
    from models import build_model_from_config

    m_init = build_model_from_config(
        np.asarray(loaded_gz["metadata"]["card_stats_matrix"], dtype=np.float32),
        smoke_cfg,
    )
    torch.save(
        {
            "model_config": smoke_cfg,
            "model_state": m_init.state_dict(),
            "ema_model_state": m_init.state_dict(),
            "card_stats_matrix": loaded_gz["metadata"]["card_stats_matrix"],
            "encoder_version": ENCODER_VERSION_V32,
        },
        init_ckpt,
    )

    ckpt_out = tmp_path / "streamed_a.pt"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.tpu_xla_worker",
            "--shard",
            str(main_dir),
            "--anchor-shard",
            str(anc_dir),
            "--anchor-shards-per-group",
            "1",
            "--shard-group-size",
            "1",
            "--ckpt-in",
            "none",
            "--init-ckpt",
            str(init_ckpt),
            "--ckpt-out",
            str(ckpt_out),
            "--model-config-json",
            str(model_json),
            "--epochs",
            "1",
            "--critic-warmup-epochs",
            "0",
            "--batch-seqs",
            "2",
            "--burn-in",
            "4",
            "--mirror-augment",
            "0",
            "--use-tpu",
            "0",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Streaming tpu_xla_worker failed:\n{proc.stdout}\n{proc.stderr}"
    assert ckpt_out.is_file()


def test_multi_worker_shard_collector_disjoint_outputs(tmp_path: Path) -> None:
    from training.shard_collector import _parse_shard_index

    assert _parse_shard_index("shard_0000.pt.gz", worker_id=-1) == 0
    assert _parse_shard_index("shard_w0_0003.pt.gz", worker_id=-1) is None
    assert _parse_shard_index("shard_w2_0003.pt.gz", worker_id=2) == 3
    assert _parse_shard_index("shard_w1_0003.pt.gz", worker_id=2) is None
    assert _parse_shard_index("ghost_shard_w0_0001.pt.gz", worker_id=0) == 1

    out_dir = tmp_path / "mw_shards"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.shard_collector",
            "--mode",
            "generalist_b",
            "--deck-pool",
            "core",
            "--teacher",
            "search_d0",
            "--episodes",
            "2",
            "--episodes-per-shard",
            "1",
            "--num-workers",
            "2",
            "--num-envs",
            "1",
            "--threads",
            "1",
            "--seq-len",
            "32",
            "--compress",
            "--out-dir",
            str(out_dir),
            "--seed",
            "707",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Multi-worker failed:\n{proc.stdout}\n{proc.stderr}"
    assert (out_dir / "w0" / "shard_w0_0000.pt.gz").is_file()
    assert (out_dir / "w1" / "shard_w1_0000.pt.gz").is_file()
    assert (out_dir / "w0" / "manifest_w0.json").is_file()
    assert (out_dir / "w1" / "manifest_w1.json").is_file()


def test_tpu_worker_grad_accum_and_ema_from_scratch(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    smoke_cfg = EntitySpatialZ2Config.smoke().to_dict()
    model_json = tmp_path / "smoke_model.json"
    model_json.write_text(json.dumps(smoke_cfg), encoding="utf-8")

    n_seq, t_len = 8, 10
    card_stats_matrix = np.zeros((128, 24), dtype=np.float32)
    hand_ids = np.ones((n_seq, t_len, 4), dtype=np.int16)
    type_mask = np.ones((n_seq, t_len, 4), dtype=bool)
    slot_mask = np.ones((n_seq, t_len, 4), dtype=bool)
    tile_mask = np.ones((n_seq, t_len, 4, NUM_TILES), dtype=bool)
    actions = np.full((n_seq, t_len), ACTION_PLAY_CARD + 5, dtype=np.int16)

    shard = {
        "grid_base": rng.normal(0.0, 0.1, (n_seq, t_len, GRID_BASE_CHANNELS, 32, 18)).astype(
            np.float16
        ),
        "grid_friendly_ids": np.zeros((n_seq, t_len, 32, 18), dtype=np.int16),
        "grid_enemy_ids": np.zeros((n_seq, t_len, 32, 18), dtype=np.int16),
        "global_scalars": rng.normal(0.0, 0.1, (n_seq, t_len, GLOBAL_SCALAR_DIM)).astype(
            np.float32
        ),
        "hand_meta": np.zeros((n_seq, t_len, 4, HAND_META_DIM), dtype=np.float32),
        "hand_ids": hand_ids,
        "next_id": np.ones((n_seq, t_len), dtype=np.int16),
        "queue_ids": np.ones((n_seq, t_len, 4), dtype=np.int16),
        "ability_champ_ids": np.zeros((n_seq, t_len, 2), dtype=np.int16),
        "enemy_seen_ids": np.zeros((n_seq, t_len, 8), dtype=np.int16),
        "enemy_seen_meta": np.zeros((n_seq, t_len, 8, ENEMY_SEEN_META_DIM), dtype=np.float32),
        "self_cycle_ids": np.zeros((n_seq, t_len, 8), dtype=np.int16),
        "self_cycle_meta": np.zeros((n_seq, t_len, 8, SELF_CYCLE_META_DIM), dtype=np.float32),
        "type_mask": type_mask,
        "slot_mask": slot_mask,
        "tile_mask": tile_mask,
        "tower_archetype_ids": np.zeros((n_seq, t_len, 2), dtype=np.int16),
        "tower_spec_stats": np.zeros((n_seq, t_len, 2, TOWER_SPEC_STAT_DIM), dtype=np.float32),
        "tower_princess_dyn": np.zeros(
            (n_seq, t_len, 4, TOWER_PRINCESS_DYN_DIM), dtype=np.float32
        ),
        "tower_king_dyn": np.zeros((n_seq, t_len, 2, TOWER_KING_DYN_DIM), dtype=np.float32),
        "tower_spatial": np.zeros((n_seq, t_len, TOWER_SPATIAL_CHANNELS, 32, 18), dtype=np.float16),
        "grid_v32": np.zeros((n_seq, t_len, GRID_V32_CHANNELS, 32, 18), dtype=np.float16),
        "entity_ids": np.zeros((n_seq, t_len, MAX_ENTITY_TOKENS_V32), dtype=np.int16),
        "entity_mask": np.zeros((n_seq, t_len, MAX_ENTITY_TOKENS_V32), dtype=bool),
        "entity_pos": np.zeros((n_seq, t_len, MAX_ENTITY_TOKENS_V32, 2), dtype=np.float16),
        "entity_dir": np.zeros(
            (n_seq, t_len, MAX_ENTITY_TOKENS_V32, ENTITY_DIR_DIM), dtype=np.float16
        ),
        "entity_feats": np.zeros(
            (n_seq, t_len, MAX_ENTITY_TOKENS_V32, ENTITY_INV_FEAT_DIM), dtype=np.float16
        ),
        "entity_state_ids": np.zeros((n_seq, t_len, MAX_ENTITY_TOKENS_V32), dtype=np.int16),
        "entity_buff_ids": np.zeros(
            (n_seq, t_len, MAX_ENTITY_TOKENS_V32, ENTITY_BUFF_SLOTS), dtype=np.int16
        ),
        "enemy_play_ids": np.zeros((n_seq, t_len, ENEMY_PLAY_ROWS), dtype=np.int16),
        "enemy_play_meta": np.zeros(
            (n_seq, t_len, ENEMY_PLAY_ROWS, ENEMY_PLAY_META_DIM), dtype=np.float32
        ),
        "priv_scalars": np.zeros((n_seq, t_len, PRIV_SCALAR_DIM), dtype=np.float32),
        "priv_hand_ids": np.ones((n_seq, t_len, 4), dtype=np.int16),
        "priv_next_id": np.ones((n_seq, t_len), dtype=np.int16),
        "priv_queue_ids": np.ones((n_seq, t_len, 4), dtype=np.int16),
        "priv_deck_ids": np.ones((n_seq, t_len, 8), dtype=np.int16),
        "priv_ability_ids": np.zeros((n_seq, t_len, 2), dtype=np.int16),
        "actions": actions,
        "dones": np.zeros((n_seq, t_len), dtype=np.float32),
        "valid": np.ones((n_seq, t_len), dtype=bool),
        "returns": np.full((n_seq, t_len), 0.5, dtype=np.float32),
        "outcomes": np.ones((n_seq, t_len), dtype=np.float32),
        "sample_weight": np.ones((n_seq, t_len), dtype=np.float32),
        "is_spell_play": np.zeros((n_seq, t_len), dtype=bool),
        "is_eq_play": np.zeros((n_seq, t_len), dtype=bool),
        "is_wincon_bldg_play": np.zeros((n_seq, t_len), dtype=bool),
        "is_ability_play": np.zeros((n_seq, t_len), dtype=bool),
        "phi_hp": np.zeros((n_seq, t_len), dtype=np.float32),
        "metadata": {
            "card_stats_matrix": card_stats_matrix,
            "encoder_version": ENCODER_VERSION_V32,
        },
    }
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    torch.save(shard, shard_dir / "shard_0000.pt")

    ckpt_out = tmp_path / "accum_out.pt"
    metrics_out = tmp_path / "metrics.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.tpu_xla_worker",
            "--shard",
            str(shard_dir),
            "--ckpt-in",
            "none",
            "--ckpt-out",
            str(ckpt_out),
            "--model-config-json",
            str(model_json),
            "--metrics-out",
            str(metrics_out),
            "--epochs",
            "2",
            "--critic-warmup-epochs",
            "1",
            "--batch-seqs",
            "2",
            "--grad-accum-steps",
            "2",
            "--burn-in",
            "2",
            "--lr",
            "5e-3",
            "--ema-decay",
            "0.995",
            "--mirror-augment",
            "0",
            "--use-tpu",
            "0",
            "--seed",
            "42",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"grad_accum worker failed:\n{proc.stdout}\n{proc.stderr}"
    ck = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    ms = ck["model_state"]
    es = ck["ema_model_state"]
    # Zero-initialized biases should move during training and EMA should closely track them
    moved_biases = [
        k
        for k, v in ms.items()
        if k.endswith(".bias") and v.is_floating_point() and float(v.abs().max()) > 1e-4
    ]
    assert len(moved_biases) > 0
    for k in moved_biases:
        ratio = float(es[k].abs().sum() / ms[k].abs().sum().clamp_min(1e-8))
        assert ratio > 0.5, f"EMA stayed stuck near init for {k}: ratio={ratio:.4f}"
    hist = json.loads(metrics_out.read_text(encoding="utf-8"))["history"]
    assert len(hist) == 2 and hist[0]["critic_only"] == 1.0 and hist[1]["critic_only"] == 0.0


def test_rollout_search_scratch_vb_reuse_and_batched_ghost_review(tmp_path: Path) -> None:
    from models import build_model_from_config
    from training.ghost_review import collect_lost_matches

    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    arena = default_arena(tbl)

    with VectorBattle(
        2,
        2,
        install=inst,
        tables=tbl,
        config=LadderConfig(
            decision_ticks=10,
            level=11,
            tower_level=11,
            max_ticks=1800,
            arena=arena,
        ),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.set_autoreset(False)
        card_stats_matrix = stats.build_vocab_matrix(vb.vocabulary)
        smoke_cfg = EntitySpatialZ2Config.smoke().to_dict()
        smoke_cfg["wait_bias"] = 6.0
        model = build_model_from_config(card_stats_matrix, smoke_cfg).eval()

        # 1. Verify _ensure_scratch_vb reuses the same VectorBattle across 4 -> 2 -> 3 -> 4
        sp = RolloutSearchPolicy(
            model,
            config=RolloutSearchConfig(num_worlds=1, num_candidates=4, scratch_threads=2),
            device="cpu",
            install=inst,
            tables_dir=tbl,
        ).bind(vb)
        try:
            vb4 = sp._ensure_scratch_vb(vb, 4)
            vb2 = sp._ensure_scratch_vb(vb, 2)
            vb3 = sp._ensure_scratch_vb(vb, 3)
            vb4_again = sp._ensure_scratch_vb(vb, 4)
            assert vb2 is vb4
            assert vb3 is vb4
            assert vb4_again is vb4
        finally:
            sp.close()

        # 2. Verify batched collect_lost_matches reuses vb and returns accurate played_eps
        gcfg = GhostReviewConfig(
            num_ghosts=2,
            use_search_ghosts=False,
            search_ghost_indices=(),
            opp_mode="search_d0",
            min_phi_improvement=-999.0,
            seq_len=32,
            burn_in=4,
            max_ticks=1800,
            threads=2,
            collect_num_envs=2,
            matches_per_shard=2,
            seed=808,
        )
        collect_res = collect_lost_matches(
            model,
            card_stats_matrix,
            gcfg,
            max_matches=2,
            max_episodes=4,
            deck_pool_name="core",
            vb=vb,
            return_played=True,
        )
        assert isinstance(collect_res, tuple)
        recs, played_eps = collect_res
        assert 1 <= played_eps <= 4
        assert len(recs) >= 1
        # Confirm caller's VectorBattle remains open and usable
        vb.reset(
            [11, 12],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        assert vb.observations.shape[0] == 2

    # 3. Verify end-to-end run_ghost_review (records=None) with search_d0 produces a valid shard
    ckpt_p = tmp_path / "ghost_e2e.pt"
    torch.save(
        {
            "model_config": smoke_cfg,
            "model_state": model.state_dict(),
            "ema_model_state": model.state_dict(),
            "card_stats_matrix": card_stats_matrix,
            "encoder_version": ENCODER_VERSION_V32,
        },
        ckpt_p,
    )
    e2e_cfg = GhostReviewConfig(
        num_ghosts=4,
        use_search_ghosts=True,
        search_ghost_indices=(0,),
        search_num_worlds=1,
        search_num_candidates=2,
        min_phi_improvement=-999.0,
        opp_mode="search_d0",
        seq_len=32,
        burn_in=4,
        max_ticks=1800,
        threads=2,
        matches_per_shard=2,
        seed=809,
    )
    out_dir = tmp_path / "ghost_e2e_out"
    shard_p, agg_st = run_ghost_review(
        ckpt_p,
        out_dir,
        e2e_cfg,
        records=None,
        max_matches=2,
        max_episodes=8,
        deck_pool_name="core",
    )
    assert agg_st.faults == 0
    assert agg_st.matches_reviewed >= 1
    assert shard_p is not None and shard_p.is_file()
    sh = torch.load(shard_p, map_location="cpu", weights_only=False)
    assert sh["metadata"]["encoder_version"] == ENCODER_VERSION_V32
    acts = sh["actions"].numpy()
    valid = sh["valid"].numpy()
    legal = actions_legal_mask(
        acts, sh["type_mask"].numpy(), sh["slot_mask"].numpy(), sh["tile_mask"].numpy()
    )
    assert int((valid & (~legal)).sum()) == 0


def test_tpu_worker_filter_stall_chunks_and_fallback() -> None:
    from training.tpu_xla_worker import _non_stall_chunk_mask

    # 3 chunks: ch0 active play, ch1 pure @10 WAIT draw (stall), ch2 decisive draw-free loss
    n_seq, seq_t = 3, 16
    acts = torch.zeros((n_seq, seq_t), dtype=torch.long)
    acts[0, 4] = ACTION_PLAY_CARD + 10
    valid = torch.ones((n_seq, seq_t), dtype=torch.bool)
    type_mask = torch.ones((n_seq, seq_t, 4), dtype=torch.bool)
    outcomes = torch.tensor([[0.5], [0.5], [0.0]], dtype=torch.float32).expand(n_seq, seq_t)
    gs = torch.zeros((n_seq, seq_t, GLOBAL_SCALAR_DIM), dtype=torch.float32)
    gs[1, :, 9] = 1.0  # stall chunk sits at 10.0 elixir with 0 plays
    shard = {
        "actions": acts,
        "valid": valid,
        "type_mask": type_mask,
        "outcomes": outcomes,
        "global_scalars": gs,
    }
    keep = _non_stall_chunk_mask(shard)
    assert keep.tolist() == [True, False, True]

    ds = _ShardDataset(shard, filter_stall_chunks=True)
    assert ds.raw_len == 2

    # Fallback keeps all chunks if every chunk in the shard is a stall
    all_stall = dict(shard)
    all_stall["actions"] = torch.zeros((n_seq, seq_t), dtype=torch.long)
    all_stall["outcomes"] = torch.full((n_seq, seq_t), 0.5, dtype=torch.float32)
    all_stall["global_scalars"] = torch.ones((n_seq, seq_t, GLOBAL_SCALAR_DIM))
    ds_fallback = _ShardDataset(all_stall, filter_stall_chunks=True)
    assert ds_fallback.raw_len == n_seq


def test_tpu_worker_high_elixir_anti_stall_margin_and_wait_mask() -> None:
    from models import build_model_from_config
    from scripts.kaggle_tpu_kernel.train_tpu_v32_offline import build_worker_command

    _, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    dummy_mat = stats.build_vocab_matrix(["Empty", "HogRider", "Earthquake", "Cannon"])
    cfg = EntitySpatialZ2Config.smoke().to_dict()
    model = build_model_from_config(dummy_mat, cfg)
    model.train()

    bsz, seq_t = 2, 16
    gs = torch.zeros((bsz, seq_t, GLOBAL_SCALAR_DIM), dtype=torch.float32)
    gs[0, :, 7] = 1.0  # raw_elx == 10.0, pend == 0
    gs[1, :, 7] = 0.5  # raw_elx == 5.0, pend == 0
    type_mask = torch.zeros((bsz, seq_t, 4), dtype=torch.bool)
    type_mask[:, :, 0] = True  # ACTION_WAIT
    type_mask[:, :, 1] = True  # ACTION_PLAY_CARD
    actions = torch.zeros((bsz, seq_t), dtype=torch.long)  # all ACTION_WAIT

    batch = {
        "grid_base": torch.zeros((bsz, seq_t, GRID_BASE_CHANNELS, 32, 18), dtype=torch.float32),
        "grid_friendly_ids": torch.zeros((bsz, seq_t, 32, 18), dtype=torch.long),
        "grid_enemy_ids": torch.zeros((bsz, seq_t, 32, 18), dtype=torch.long),
        "global_scalars": gs,
        "hand_meta": torch.zeros((bsz, seq_t, 4, HAND_META_DIM), dtype=torch.float32),
        "hand_ids": torch.zeros((bsz, seq_t, 4), dtype=torch.long),
        "next_id": torch.zeros((bsz, seq_t), dtype=torch.long),
        "queue_ids": torch.zeros((bsz, seq_t, 4), dtype=torch.long),
        "ability_champ_ids": torch.zeros((bsz, seq_t, 2), dtype=torch.long),
        "enemy_seen_ids": torch.zeros((bsz, seq_t, 8), dtype=torch.long),
        "enemy_seen_meta": torch.zeros((bsz, seq_t, 8, ENEMY_SEEN_META_DIM), dtype=torch.float32),
        "self_cycle_ids": torch.zeros((bsz, seq_t, 8), dtype=torch.long),
        "self_cycle_meta": torch.zeros((bsz, seq_t, 8, SELF_CYCLE_META_DIM), dtype=torch.float32),
        "tower_archetype_ids": torch.zeros((bsz, seq_t, 2), dtype=torch.long),
        "tower_spec_stats": torch.zeros((bsz, seq_t, 2, TOWER_SPEC_STAT_DIM), dtype=torch.float32),
        "tower_princess_dyn": torch.zeros(
            (bsz, seq_t, 4, TOWER_PRINCESS_DYN_DIM), dtype=torch.float32
        ),
        "tower_king_dyn": torch.zeros((bsz, seq_t, 2, TOWER_KING_DYN_DIM), dtype=torch.float32),
        "tower_spatial": torch.zeros(
            (bsz, seq_t, TOWER_SPATIAL_CHANNELS, 32, 18), dtype=torch.float32
        ),
        "grid_v32": torch.zeros((bsz, seq_t, GRID_V32_CHANNELS, 32, 18), dtype=torch.float32),
        "entity_ids": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32), dtype=torch.long),
        "entity_mask": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32), dtype=torch.bool),
        "entity_pos": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32, 2), dtype=torch.float32),
        "entity_dir": torch.zeros(
            (bsz, seq_t, MAX_ENTITY_TOKENS_V32, ENTITY_DIR_DIM), dtype=torch.float32
        ),
        "entity_feats": torch.zeros(
            (bsz, seq_t, MAX_ENTITY_TOKENS_V32, ENTITY_INV_FEAT_DIM), dtype=torch.float32
        ),
        "entity_state_ids": torch.zeros((bsz, seq_t, MAX_ENTITY_TOKENS_V32), dtype=torch.long),
        "entity_buff_ids": torch.zeros(
            (bsz, seq_t, MAX_ENTITY_TOKENS_V32, ENTITY_BUFF_SLOTS), dtype=torch.long
        ),
        "enemy_play_ids": torch.zeros((bsz, seq_t, ENEMY_PLAY_ROWS), dtype=torch.long),
        "enemy_play_meta": torch.zeros(
            (bsz, seq_t, ENEMY_PLAY_ROWS, ENEMY_PLAY_META_DIM), dtype=torch.float32
        ),
        "priv_scalars": torch.zeros((bsz, seq_t, PRIV_SCALAR_DIM), dtype=torch.float32),
        "priv_hand_ids": torch.zeros((bsz, seq_t, 4), dtype=torch.long),
        "priv_next_id": torch.zeros((bsz, seq_t), dtype=torch.long),
        "priv_queue_ids": torch.zeros((bsz, seq_t, 4), dtype=torch.long),
        "priv_deck_ids": torch.zeros((bsz, seq_t, 8), dtype=torch.long),
        "priv_ability_ids": torch.zeros((bsz, seq_t, 2), dtype=torch.long),
        "type_mask": type_mask,
        "slot_mask": torch.ones((bsz, seq_t, 4), dtype=torch.bool),
        "tile_mask": torch.ones((bsz, seq_t, 4, NUM_TILES), dtype=torch.bool),
        "actions": actions,
        "dones": torch.zeros((bsz, seq_t), dtype=torch.float32),
        "valid": torch.ones((bsz, seq_t), dtype=torch.bool),
        "returns": torch.zeros((bsz, seq_t), dtype=torch.float32),
        "phi_hp": torch.zeros((bsz, seq_t), dtype=torch.float32),
        "outcomes": torch.full((bsz, seq_t), 0.5, dtype=torch.float32),
        "sample_weight": torch.ones((bsz, seq_t), dtype=torch.float32),
        "value_mask": torch.ones((bsz, seq_t), dtype=torch.bool),
        "priv_valid": torch.ones((bsz, seq_t), dtype=torch.bool),
        "is_spell_play": torch.zeros((bsz, seq_t), dtype=torch.bool),
        "is_eq_play": torch.zeros((bsz, seq_t), dtype=torch.bool),
        "is_wincon_bldg_play": torch.zeros((bsz, seq_t), dtype=torch.bool),
        "is_ability_play": torch.zeros((bsz, seq_t), dtype=torch.bool),
    }

    # 1. With high_elixir_wait_weight=0.0 & margin=0.0 on only hi_clean frames, type_nll == 0.0
    batch_hi_only = dict(batch)
    gs_hi = gs.clone()
    gs_hi[:, :, 7] = 1.0
    batch_hi_only["global_scalars"] = gs_hi
    _, st0 = _compute_supervised_batch_loss(
        model,
        batch_hi_only,
        device=torch.device("cpu"),
        use_bf16=False,
        burn_in=4,
        type_loss_weight=1.0,
        slot_loss_weight=1.0,
        tile_loss_weight=1.0,
        value_coef=0.0,
        v_obs_coef=0.0,
        p_win_coef=0.0,
        type_play_pos_weight=1.5,
        slot_label_smoothing=0.0,
        spell_weight=1.0,
        eq_weight=1.0,
        wb_weight=1.0,
        ability_weight=1.0,
        mirror_augment=False,
        high_elixir_wait_weight=0.0,
        high_elixir_play_margin_coef=0.0,
    )
    assert float(st0["type_nll"].item()) == 0.0

    # 2. Training with hi_margin_coef=0.5 pushes raw_elx=1.0->PLAY while raw_elx=0.5->WAIT
    _, st_init = _compute_supervised_batch_loss(
        model,
        batch,
        device=torch.device("cpu"),
        use_bf16=False,
        burn_in=4,
        type_loss_weight=1.0,
        slot_loss_weight=1.0,
        tile_loss_weight=1.0,
        value_coef=0.0,
        v_obs_coef=0.0,
        p_win_coef=0.0,
        type_play_pos_weight=1.5,
        slot_label_smoothing=0.0,
        spell_weight=1.0,
        eq_weight=1.0,
        wb_weight=1.0,
        ability_weight=1.0,
        mirror_augment=False,
        high_elixir_wait_weight=0.0,
        high_elixir_play_min_elixir=0.985,
        high_elixir_play_margin=1.5,
        high_elixir_play_margin_coef=0.5,
    )
    assert float(st_init["hi_margin"].item()) > 0.0

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(15):
        opt.zero_grad()
        loss_s, _ = _compute_supervised_batch_loss(
            model,
            batch,
            device=torch.device("cpu"),
            use_bf16=False,
            burn_in=4,
            type_loss_weight=1.0,
            slot_loss_weight=1.0,
            tile_loss_weight=1.0,
            value_coef=0.0,
            v_obs_coef=0.0,
            p_win_coef=0.0,
            type_play_pos_weight=1.5,
            slot_label_smoothing=0.0,
            spell_weight=1.0,
            eq_weight=1.0,
            wb_weight=1.0,
            ability_weight=1.0,
            mirror_augment=False,
            high_elixir_wait_weight=0.0,
            high_elixir_play_min_elixir=0.985,
            high_elixir_play_margin=1.5,
            high_elixir_play_margin_coef=0.5,
        )
        loss_s.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        seq_obs = {
            k: v.transpose(0, 1).contiguous()
            for k, v in batch.items()
            if torch.is_tensor(v) and v.ndim >= 2
        }
        dones = batch["dones"].transpose(0, 1).float().contiguous()
        dist_after, _, _, _ = model.forward_sequence(
            seq_obs, model.init_hidden(bsz, torch.device("cpu")), dones, include_critic_full=False
        )
        gaps = (
            dist_after.type_logits[:, ACTION_PLAY_CARD]
            - dist_after.type_logits[:, ACTION_WAIT]
        ).reshape(seq_t, bsz)
    assert float(gaps[4:, 0].mean().item()) > 0.5
    assert float(gaps[4:, 1].mean().item()) < 0.0

    cmd = build_worker_command(
        python_exe=sys.executable,
        shard_dir=Path("/tmp/shards"),
        ckpt_in="none",
        ckpt_out=Path("/tmp/out.pt"),
        model_config_json=Path("/tmp/m.json"),
        metrics_out=Path("/tmp/metrics.json"),
        worker_cfg={},
    )
    assert "--high-elixir-wait-weight" in cmd
    assert "--high-elixir-play-margin-coef" in cmd
    assert "--anchor-only-value-loss" in cmd


def test_anchor_only_value_loss_and_stage_cli_override(tmp_path: Path) -> None:
    from scripts.kaggle_tpu_kernel import train_tpu_v32_offline

    def _make_tiny_shard(path: Path, vm_val: float, pv_val: float) -> None:
        torch.save(
            {
                "actions": torch.zeros((2, 8), dtype=torch.long),
                "valid": torch.ones((2, 8), dtype=torch.bool),
                "outcomes": torch.ones((2, 8), dtype=torch.float32),
                "value_mask": torch.full((2, 8), vm_val, dtype=torch.float32),
                "priv_valid": torch.full((2, 8), pv_val, dtype=torch.float32),
            },
            path,
        )

    ghost_p = tmp_path / "ghost_0000.pt"
    anchor_p = tmp_path / "anc_0000.pt"
    _make_tiny_shard(ghost_p, 1.0, 1.0)
    _make_tiny_shard(anchor_p, 1.0, 1.0)

    ds = _ShardDataset([ghost_p, anchor_p], zero_value_mask_paths={ghost_p})
    assert float(ds.data["value_mask"][:2].abs().max()) == 0.0
    assert float(ds.data["priv_valid"][:2].abs().max()) == 0.0
    assert float(ds.data["value_mask"][2:].min()) == 1.0
    assert float(ds.data["priv_valid"][2:].min()) == 1.0

    # Also test fallback construction when a shard has no value_mask tensor
    ghost_novm = tmp_path / "ghost_novm.pt"
    anchor_novm = tmp_path / "anc_novm.pt"
    for p in (ghost_novm, anchor_novm):
        torch.save(
            {
                "actions": torch.zeros((2, 8), dtype=torch.long),
                "valid": torch.ones((2, 8), dtype=torch.bool),
                "outcomes": torch.ones((2, 8), dtype=torch.float32),
            },
            p,
        )
    ds_novm = _ShardDataset([ghost_novm, anchor_novm], zero_value_mask_paths={ghost_novm})
    assert float(ds_novm.data["value_mask"][:2].abs().max()) == 0.0
    assert float(ds_novm.data["value_mask"][2:].min()) == 1.0

    # Verify CLI overrides are not clobbered by resolve_stage_settings("ghost_distill_a")
    out_dir = tmp_path / "cli_out"
    (tmp_path / "anc_dir").mkdir()
    _make_tiny_shard(tmp_path / "anc_dir" / "anc_0.pt", 1.0, 1.0)
    sh_dir = tmp_path / "sh_dir"
    sh_dir.mkdir()
    _make_tiny_shard(sh_dir / "sh_0.pt", 1.0, 1.0)

    captured_cmds: list[list[str]] = []
    orig_run = train_tpu_v32_offline._run
    try:
        train_tpu_v32_offline._run = lambda cmd, **kw: captured_cmds.append(list(cmd))
        rc = train_tpu_v32_offline.main(
            [
                "--config",
                str(REPO_ROOT / "configs" / "phase_b2_pretrain_v32.yaml"),
                "--stage",
                "ghost_distill_a",
                "--no-hf",
                "--use-tpu",
                "0",
                "--shard-dir",
                str(sh_dir),
                "--anchor-shard-dir",
                str(tmp_path / "anc_dir"),
                "--out-dir",
                str(out_dir),
                "--ckpt-in",
                "none",
                "--epochs",
                "2",
                "--lr",
                "7.5e-5",
                "--lr-end",
                "1.5e-5",
                "--anchor-only-value-loss",
                "0",
            ]
        )
        assert rc == 0
    finally:
        train_tpu_v32_offline._run = orig_run

    assert len(captured_cmds) == 1
    cmd_out = captured_cmds[0]
    assert cmd_out[cmd_out.index("--epochs") + 1] == "2"
    assert float(cmd_out[cmd_out.index("--lr") + 1]) == 7.5e-5
    assert float(cmd_out[cmd_out.index("--lr-end") + 1]) == 1.5e-5
    assert cmd_out[cmd_out.index("--anchor-only-value-loss") + 1] == "0"


def test_path1_ability_weight_unbiased_value_trim_drills_and_ghost_flags(
    tmp_path: Path,
) -> None:
    from features.encoder import ObsEncoder
    from models import build_model_from_config
    from scripts.kaggle_tpu_kernel import train_tpu_v32_offline
    from training.shard_collector import convert_micro_drills_v32, episode_to_v32_chunks

    # 1. Verify --type-ability-pos-weight upweights AB0 in w_type & vw_flat ignores sw=0
    ensure_java_home()
    inst, tbl = resolve_crforge_paths()
    stats = CardStatsTable(tbl)
    with VectorBattle(
        1, 1, install=inst, tables=tbl, config=LadderConfig(decision_ticks=10, max_ticks=600)
    ) as vb:
        csm = stats.build_vocab_matrix(vb.vocabulary)
        vocab_names = list(vb.vocabulary)
        enc = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_v32_obs=True)
        d_ch = convert_micro_drills_v32(
            enc,
            seq_len=32,
            burn_in=4,
            repeats=1,
            install=inst,
            tables=tbl,
            seed=2025,
        )
        assert len(d_ch) > 0
        # No valid dummy trailing WAITs beyond last_act + 2
        for ch in d_ch:
            acts_c = ch["actions"][4:]
            val_c = ch["valid"][4:]
            nz = np.flatnonzero(acts_c != ACTION_WAIT)
            if nz.size > 0:
                last_nz = int(nz.max())
                if last_nz + 3 < len(val_c):
                    assert not bool(np.any(val_c[last_nz + 3 :]))

    smoke_cfg = EntitySpatialZ2Config.smoke().to_dict()
    model = build_model_from_config(csm, smoke_cfg)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()

    bsz, t_len = 2, 10
    n_voc = len(vocab_names) + 1
    tile_mask = torch.ones((bsz, t_len, 4, 576), dtype=torch.bool)
    slot_mask = torch.ones((bsz, t_len, 4), dtype=torch.bool)
    type_mask = torch.ones((bsz, t_len, 4), dtype=torch.bool)
    gs = torch.zeros((bsz, t_len, GLOBAL_SCALAR_DIM), dtype=torch.float32)
    gs[:, :, 7] = 0.50
    hand_ids = torch.ones((bsz, t_len, 4), dtype=torch.long)
    hand_meta = torch.ones((bsz, t_len, 4, HAND_META_DIM), dtype=torch.float32) * 0.5

    # b=0 has sample_weight=0.0 (loss) and ACTION_WAIT; b=1 has sample_weight=1.5 and AB0 at t=5
    acts = torch.zeros((bsz, t_len), dtype=torch.long)
    acts[1, 5] = FIRST_ABILITY_ACTION
    sw = torch.zeros((bsz, t_len), dtype=torch.float32)
    sw[1, :] = 1.5
    outs = torch.tensor([[0.0], [1.0]], dtype=torch.float32).expand(bsz, t_len).clone()

    batch_zero_sw = {
        "actions": acts[:1],
        "dones": torch.zeros((1, t_len), dtype=torch.float32),
        "valid": torch.ones((1, t_len), dtype=torch.bool),
        "returns": torch.full((1, t_len), -1.0, dtype=torch.float32),
        "outcomes": outs[:1],
        "sample_weight": sw[:1],
        "value_mask": torch.ones((1, t_len), dtype=torch.float32),
        "is_spell_play": torch.zeros((1, t_len), dtype=torch.bool),
        "is_eq_play": torch.zeros((1, t_len), dtype=torch.bool),
        "is_wincon_bldg_play": torch.zeros((1, t_len), dtype=torch.bool),
        "is_ability_play": torch.zeros((1, t_len), dtype=torch.bool),
        "grid_base": torch.zeros((1, t_len, GRID_BASE_CHANNELS, 32, 18), dtype=torch.float32),
        "grid_friendly_ids": torch.zeros((1, t_len, 32, 18), dtype=torch.long),
        "grid_enemy_ids": torch.zeros((1, t_len, 32, 18), dtype=torch.long),
        "global_scalars": gs[:1],
        "hand_meta": hand_meta[:1],
        "hand_ids": hand_ids[:1],
        "next_id": torch.ones((1, t_len), dtype=torch.long),
        "queue_ids": torch.ones((1, t_len, 4), dtype=torch.long),
        "ability_champ_ids": torch.ones((1, t_len, 2), dtype=torch.long),
        "enemy_seen_ids": torch.zeros((1, t_len, 8), dtype=torch.long),
        "enemy_seen_meta": torch.zeros((1, t_len, 8, ENEMY_SEEN_META_DIM), dtype=torch.float32),
        "self_cycle_ids": torch.ones((1, t_len, 8), dtype=torch.long),
        "self_cycle_meta": torch.zeros((1, t_len, 8, SELF_CYCLE_META_DIM), dtype=torch.float32),
        "type_mask": type_mask[:1],
        "slot_mask": slot_mask[:1],
        "tile_mask": tile_mask[:1],
        "tower_archetype_ids": torch.ones((1, t_len, 2), dtype=torch.long),
        "tower_spec_stats": torch.zeros((1, t_len, 2, TOWER_SPEC_STAT_DIM), dtype=torch.float32),
        "tower_princess_dyn": torch.zeros(
            (1, t_len, 4, TOWER_PRINCESS_DYN_DIM), dtype=torch.float32
        ),
        "tower_king_dyn": torch.zeros((1, t_len, 2, TOWER_KING_DYN_DIM), dtype=torch.float32),
        "tower_spatial": torch.zeros(
            (1, t_len, TOWER_SPATIAL_CHANNELS, 32, 18), dtype=torch.float32
        ),
        "grid_v32": torch.zeros((1, t_len, GRID_V32_CHANNELS, 32, 18), dtype=torch.float32),
        "entity_ids": torch.zeros((1, t_len, MAX_ENTITY_TOKENS_V32), dtype=torch.long),
        "entity_mask": torch.zeros((1, t_len, MAX_ENTITY_TOKENS_V32), dtype=torch.bool),
        "entity_pos": torch.zeros((1, t_len, MAX_ENTITY_TOKENS_V32, 2), dtype=torch.float32),
        "entity_dir": torch.zeros(
            (1, t_len, MAX_ENTITY_TOKENS_V32, ENTITY_DIR_DIM), dtype=torch.float32
        ),
        "entity_feats": torch.zeros(
            (1, t_len, MAX_ENTITY_TOKENS_V32, ENTITY_INV_FEAT_DIM), dtype=torch.float32
        ),
        "entity_state_ids": torch.zeros((1, t_len, MAX_ENTITY_TOKENS_V32), dtype=torch.long),
        "entity_buff_ids": torch.zeros(
            (1, t_len, MAX_ENTITY_TOKENS_V32, ENTITY_BUFF_SLOTS), dtype=torch.long
        ),
        "enemy_play_ids": torch.zeros((1, t_len, ENEMY_PLAY_ROWS), dtype=torch.long),
        "enemy_play_meta": torch.zeros(
            (1, t_len, ENEMY_PLAY_ROWS, ENEMY_PLAY_META_DIM), dtype=torch.float32
        ),
    }
    loss_sw0, st_sw0 = _compute_supervised_batch_loss(
        model,
        batch_zero_sw,
        device=torch.device("cpu"),
        use_bf16=False,
        burn_in=2,
        type_loss_weight=1.0,
        slot_loss_weight=1.0,
        tile_loss_weight=1.0,
        value_coef=0.5,
        v_obs_coef=0.25,
        p_win_coef=0.25,
        type_play_pos_weight=1.5,
        type_ability_pos_weight=3.5,
        slot_label_smoothing=0.02,
        spell_weight=1.5,
        eq_weight=2.0,
        wb_weight=1.5,
        ability_weight=1.5,
        mirror_augment=False,
        high_elixir_play_margin_coef=0.0,
    )
    assert float(st_sw0["type_nll"]) == 0.0
    assert float(st_sw0["vo_loss"]) > 0.0 and float(st_sw0["pw_loss"]) > 0.0

    # Ability positive weight > 1 produces a strictly larger gradient push toward P(AB0)
    from training.tpu_xla_worker import _ACTOR_SHARD_KEYS as _ACTOR_KEYS_LOCAL

    batch_ab = {k: v.clone() for k, v in batch_zero_sw.items()}
    batch_ab["actions"] = acts[1:2]
    batch_ab["sample_weight"] = sw[1:2]

    def _p_ab0_after_step(ab_w: float) -> float:
        m_c = build_model_from_config(csm, smoke_cfg, init_state)
        m_c.load_state_dict(init_state, strict=True)
        m_c.train()
        loss_c, _ = _compute_supervised_batch_loss(
            m_c,
            batch_ab,
            device=torch.device("cpu"),
            use_bf16=False,
            burn_in=2,
            type_loss_weight=1.0,
            slot_loss_weight=1.0,
            tile_loss_weight=1.0,
            value_coef=0.0,
            v_obs_coef=0.0,
            p_win_coef=0.0,
            type_play_pos_weight=1.5,
            type_ability_pos_weight=ab_w,
            slot_label_smoothing=0.0,
            spell_weight=1.0,
            eq_weight=1.0,
            wb_weight=1.0,
            ability_weight=1.0,
            mirror_augment=False,
            high_elixir_play_margin_coef=0.0,
        )
        loss_c.backward()
        m_c.eval()
        with torch.no_grad():
            for p in m_c.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-0.05)
            d_after, _, _, _ = m_c.forward_sequence(
                {k: v.transpose(0, 1) for k, v in batch_ab.items() if k in _ACTOR_KEYS_LOCAL},
                m_c.init_hidden(1, torch.device("cpu")),
                batch_ab["dones"].transpose(0, 1),
                include_critic_full=False,
            )
            lp_t_after, _, _ = m_c.action_head._log_probs(d_after)
            return float(lp_t_after.reshape(t_len, 1, 4)[5, 0, 2].exp().item())

    assert _p_ab0_after_step(5.0) > _p_ab0_after_step(1.0)

    # 2. episode_to_v32_chunks keeps sw=0 losing episodes when value_mask > 0
    ep_zero_sw = {
        "obs_keys": [
            "hand_ids",
            "type_mask",
            "slot_mask",
            "tile_mask",
            "global_scalars",
            "grid_v32",
        ],
        "actions": np.zeros(16, dtype=np.int64),
        "rewards": np.zeros(16, dtype=np.float32),
        "dt_ticks": np.full(16, 10, dtype=np.int32),
        "dones": np.zeros(16, dtype=np.float32),
        "valid": np.ones(16, dtype=bool),
        "phi_hp": np.zeros(16, dtype=np.float32),
        "sample_weight": np.zeros(16, dtype=np.float32),
        "value_mask": np.ones(16, dtype=np.float32),
        "outcome_target": 0.0,
        "hand_ids": np.ones((16, 4), dtype=np.int16),
        "type_mask": np.ones((16, 4), dtype=bool),
        "slot_mask": np.ones((16, 4), dtype=bool),
        "tile_mask": np.ones((16, 4, 576), dtype=bool),
        "global_scalars": np.zeros((16, GLOBAL_SCALAR_DIM), dtype=np.float32),
        "grid_v32": np.zeros((16, GRID_V32_CHANNELS, 32, 18), dtype=np.float32),
    }
    kept = episode_to_v32_chunks(
        ep_zero_sw,
        np.zeros((n_voc, 24), dtype=np.float32),
        seq_len=16,
        burn_in=4,
        gamma=0.998,
        decision_ticks=10,
        vocab_names=vocab_names,
    )
    assert len(kept) == 1
    assert float(kept[0]["value_mask"].sum()) == 16.0
    assert float(kept[0]["sample_weight"].sum()) == 0.0

    # 3. Verify --prefix-suffix _v2 routing in train_tpu_v32_offline.main
    sh_v2 = tmp_path / "sh_v2"
    anc_v2 = tmp_path / "anc_v2"
    sh_v2.mkdir()
    anc_v2.mkdir()
    for p in (sh_v2 / "s0.pt", anc_v2 / "a0.pt"):
        torch.save({"actions": torch.zeros((2, 8), dtype=torch.long)}, p)
    captured_v2: list[list[str]] = []
    orig_run2 = train_tpu_v32_offline._run
    try:
        train_tpu_v32_offline._run = lambda cmd, **kw: captured_v2.append(list(cmd))
        rc2 = train_tpu_v32_offline.main(
            [
                "--config",
                str(REPO_ROOT / "configs" / "phase_b2_pretrain_v32.yaml"),
                "--stage",
                "ghost_distill_a",
                "--prefix-suffix",
                "_v2",
                "--no-hf",
                "--use-tpu",
                "0",
                "--shard-dir",
                str(sh_v2),
                "--anchor-shard-dir",
                str(anc_v2),
                "--out-dir",
                str(tmp_path / "out_v2"),
                "--ckpt-in",
                "none",
            ]
        )
        assert rc2 == 0
    finally:
        train_tpu_v32_offline._run = orig_run2
    assert len(captured_v2) == 1
    c2 = captured_v2[0]
    assert "--type-ability-pos-weight" in c2
    assert float(c2[c2.index("--type-ability-pos-weight") + 1]) == 3.5
    assert c2[c2.index("--epochs") + 1] == "2"
    assert float(c2[c2.index("--lr") + 1]) == 8.0e-5
    assert c2[c2.index("--anchor-shards-per-group") + 1] == "4"

    # 4. ghost_review_match with require_win=True & ghost_opp_mode="adaptive_generalist"
    from sim.deck_pool import META_OPPONENT_DECKS

    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=600, arena=default_arena(tbl)),
    ) as vb_r:
        vb_r.reset(
            [707],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        for _ in range(5):
            vb_r.actions[0, 0] = ACTION_WAIT
            vb_r.actions[0, 1] = ACTION_WAIT
            vb_r.step()
        r_json = SnapshotManager.export_replay(vb_r, 0)
    rec_gw = LostMatchRecord(
        replay_json=r_json,
        deck0=HOG_26_EQ,
        deck1=META_OPPONENT_DECKS[0],
        opp_action_trace={},
        start_tick=20,
        orig_final_phi=-0.5,
        orig_crown_diff=-1,
        orig_lost_chunks=[],
    )
    gw_cfg = GhostReviewConfig(
        num_ghosts=2,
        use_search_ghosts=False,
        search_ghost_indices=(),
        ghost_opp_mode="adaptive_generalist",
        require_win=True,
        min_phi_improvement=-999.0,
        seq_len=32,
        burn_in=4,
        max_ticks=400,
        threads=2,
        seed=707,
    )
    ch_gw, st_gw = ghost_review_match(rec_gw, model, gw_cfg, generalist_model=model)
    assert st_gw.faults == 0
    assert st_gw.improved_matches == 0
    assert ch_gw == []
