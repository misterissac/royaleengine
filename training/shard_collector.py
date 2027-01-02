"""Zero-pro-replay multi-deck v3.2 shard collector for offline TPU v5e-8 pretraining.

Collects tick-exact `crforge` `17.456` episodes from local `Everlight v15` (subprocess RPC,
yes-delay) and/or `SearchTeacher` across `EXPANDED_META_DECKS` (128 decks) and all 4
supported tower troops, encoding strictly Actor-observable `ObsEncoder v3.2` features plus
CTDE privileged critic inputs and contrastive OT Earthquake tags.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from crforge_env import LadderConfig, SideSetup, VectorBattle

from eval.micro_tests import MicroTestSuite, _find_card_slot, _nearest_open_tile
from features.card_stats import STAT_NAMES, CardStatsTable, build_is_eq_lut
from features.encoder import ENCODER_VERSION_V32, EncoderBatch, ObsEncoder
from sim.action_space import (
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.crforge_snapshot import SnapshotManager
from sim.deck_pool import (
    HOG_26_EQ,
    SUPPORTED_TOWER_TROOPS,
    DeckSpec,
    get_deck_pool,
)
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.fl_royale_adapter import (
    CrforgeToFirstLightAdapter,
    FirstLightBatchedPolicyOpponent,
    FirstLightCatalogIndex,
    resolve_firstlight_paths,
)
from teachers.search_teacher import SearchTeacher
from training.bc_warmstart import actions_legal_mask
from training.reward import tower_hp_potential

V32_ACTOR_KEYS: tuple[str, ...] = (
    "grid_base",
    "grid_friendly_ids",
    "grid_enemy_ids",
    "global_scalars",
    "hand_meta",
    "hand_ids",
    "next_id",
    "queue_ids",
    "ability_champ_ids",
    "enemy_seen_ids",
    "enemy_seen_meta",
    "self_cycle_ids",
    "self_cycle_meta",
    "type_mask",
    "slot_mask",
    "tile_mask",
    "tower_archetype_ids",
    "tower_spec_stats",
    "tower_princess_dyn",
    "tower_king_dyn",
    "tower_spatial",
    "grid_v32",
    "entity_ids",
    "entity_mask",
    "entity_pos",
    "entity_dir",
    "entity_feats",
    "entity_state_ids",
    "entity_buff_ids",
    "enemy_play_ids",
    "enemy_play_meta",
)

V32_PRIV_KEYS: tuple[str, ...] = (
    "priv_scalars",
    "priv_hand_ids",
    "priv_next_id",
    "priv_queue_ids",
    "priv_deck_ids",
    "priv_ability_ids",
)

V32_COMPACT_DTYPES: dict[str, Any] = {
    "grid_base": np.float16,
    "grid_v32": np.float16,
    "tower_spatial": np.float16,
    "entity_pos": np.float16,
    "entity_dir": np.float16,
    "entity_feats": np.float16,
    "grid_friendly_ids": np.int16,
    "grid_enemy_ids": np.int16,
    "hand_ids": np.int16,
    "next_id": np.int16,
    "queue_ids": np.int16,
    "ability_champ_ids": np.int16,
    "enemy_seen_ids": np.int16,
    "self_cycle_ids": np.int16,
    "tower_archetype_ids": np.int16,
    "entity_ids": np.int16,
    "entity_state_ids": np.int16,
    "entity_buff_ids": np.int16,
    "enemy_play_ids": np.int16,
    "priv_hand_ids": np.int16,
    "priv_next_id": np.int16,
    "priv_queue_ids": np.int16,
    "priv_deck_ids": np.int16,
    "priv_ability_ids": np.int16,
}


@dataclass
class ShardCollectorConfig:
    """Configuration for zero-pro-replay multi-deck `v3.2` shard collection."""

    mode: Literal["generalist_b", "specialist_a"] = "specialist_a"
    deck_pool: Literal["core", "expanded"] = "expanded"
    teacher: Literal["everlight", "search_d0", "search_d1", "mixed"] = "mixed"
    everlight_prob: float = 0.80
    search_d1_prob: float = 0.0
    everlight_device: str = "auto"
    everlight_sample: bool = True
    everlight_asym_det: bool = True
    drop_zero_play_draws: bool = True
    everlight_firstlight_dir: str | None = None
    everlight_checkpoint: str | None = None
    num_envs: int = 8
    threads: int = 4
    decision_ticks: int = 10
    fast_chain_ticks: int = 1
    max_fast_chain: int = 3
    max_ticks: int = 6000
    level: int = 11
    tower_level: int = 11
    episodes_total: int = 200
    episodes_per_shard: int = 100
    seq_len: int = 64
    burn_in: int = 8
    gamma: float = 0.998
    keep_policy: Literal["winners_only", "all_weighted", "high_margin"] = "all_weighted"
    win_sample_weight: float = 1.5
    loss_sample_weight: float = 0.5
    enable_v32_obs: bool = True
    potential_mode: str = "hp_point_weighted"
    exact_gauge_dropout_p: float = 0.25
    gauge_mask_dropout_p: float = 0.10
    include_micro_drills: bool = True
    micro_drill_repeats: int = 2
    micro_drill_weight: float = 1.5
    mine_contrastive_eq: bool = True
    lethal_eq_hp_threshold: float = 0.18
    wasteful_eq_hp_threshold: float = 0.70
    tower_troop_probs: dict[str, float] = field(
        default_factory=lambda: {
            "King_PrincessTowers": 0.60,
            "King_CannonTowers": 0.15,
            "King_KnifeTowers": 0.15,
            "King_ChefTowers": 0.10,
        }
    )
    seed: int = 42
    tables: str | None = None
    install: str | None = None
    compress: bool = False
    hf_repo_id: str = ""
    hf_shard_prefix: str = ""
    delete_after_upload: bool = False
    resume: bool = False
    worker_id: int = -1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShardCollectorConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_yaml(cls, path: str | Path) -> ShardCollectorConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "collector" in raw and isinstance(raw["collector"], Mapping):
            raw = raw["collector"]
        return cls.from_dict(raw)


def _sample_tower_troop(
    rng: np.random.Generator, probs_map: Mapping[str, float]
) -> str:
    names = [tt for tt in SUPPORTED_TOWER_TROOPS if float(probs_map.get(tt, 0.0)) > 0.0]
    if not names:
        return "King_PrincessTowers"
    probs = np.array([float(probs_map[n]) for n in names], dtype=np.float64)
    probs /= probs.sum()
    return str(names[int(rng.choice(len(names), p=probs))])


def _extract_batch_row_dict(
    eb: EncoderBatch, row_idx: int, *, include_priv: bool
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    keys = V32_ACTOR_KEYS + (V32_PRIV_KEYS if include_priv else ())
    for k in keys:
        val = getattr(eb, k, None)
        if val is not None:
            dt = V32_COMPACT_DTYPES.get(k, val.dtype)
            out[k] = np.asarray(val[row_idx], dtype=dt).copy()
    return out


def episode_to_v32_chunks(
    ep: Mapping[str, Any],
    card_stats_matrix: np.ndarray,
    *,
    seq_len: int,
    burn_in: int,
    gamma: float,
    decision_ticks: int,
    has_priv: bool = True,
    vocab_names: Sequence[str] | None = None,
    mine_contrastive_eq: bool = True,
    lethal_eq_hp_threshold: float = 0.18,
    wasteful_eq_hp_threshold: float = 0.70,
    forced_contrastive_eq_sign: float | None = None,
) -> list[dict[str, np.ndarray]]:
    """Slice an episode dictionary into static-shape `v3.2` training chunks."""
    t_len = len(ep["actions"])
    if t_len == 0:
        return []
    sl = max(1, int(seq_len))
    eff_burn = min(max(0, int(burn_in)), sl // 2)

    i_bldg = STAT_NAMES.index("is_building")
    i_spell = STAT_NAMES.index("is_spell")
    i_wincon = STAT_NAMES.index("targets_buildings_only")
    i_ability = STAT_NAMES.index("has_ability")
    is_bldg_lut = np.asarray(card_stats_matrix[:, i_bldg], dtype=np.float32) > 0.5
    is_spell_lut = np.asarray(card_stats_matrix[:, i_spell], dtype=np.float32) > 0.5
    is_wincon_lut = np.asarray(card_stats_matrix[:, i_wincon], dtype=np.float32) > 0.5
    is_ability_lut = np.asarray(card_stats_matrix[:, i_ability], dtype=np.float32) > 0.5
    n_vocab = max(1, len(is_spell_lut))
    is_eq_lut = build_is_eq_lut(vocab_names, n_vocab)

    rew_arr = np.asarray(ep["rewards"], dtype=np.float32)
    dt_arr = np.asarray(ep["dt_ticks"], dtype=np.int32)
    done_arr = np.asarray(ep["dones"], dtype=np.float32)
    phi_arr = (
        np.asarray(ep["phi_hp"], dtype=np.float32)
        if "phi_hp" in ep
        else np.zeros(t_len, dtype=np.float32)
    )
    returns = np.zeros(t_len, dtype=np.float32)
    base_ticks = float(max(1, int(decision_ticks)))
    g = 0.0
    for t in range(t_len - 1, -1, -1):
        g_t = float(gamma) ** (float(max(1, int(dt_arr[t]))) / base_ticks)
        g = float(rew_arr[t]) + g_t * (0.0 if done_arr[t] > 0.5 else g)
        returns[t] = g

    acts_ep = np.asarray(ep["actions"], dtype=np.int64)
    valid_ep = np.asarray(ep["valid"], dtype=bool)
    sw_ep = np.asarray(ep["sample_weight"], dtype=np.float32)
    val_mask_ep = np.asarray(
        ep.get("value_mask", valid_ep.astype(np.float32)), dtype=np.float32
    )
    outcome_val = float(ep["outcome_target"])
    outcomes_ep = np.full(t_len, outcome_val, dtype=np.float32)
    obs_keys = list(ep["obs_keys"])

    chunks: list[dict[str, np.ndarray]] = []
    for t0 in range(0, t_len, sl):
        t1 = min(t_len, t0 + sl)
        cur_len = t1 - t0
        sw_sl = sw_ep[t0:t1]
        val_sl = valid_ep[t0:t1]
        vm_sl_pre = val_mask_ep[t0:t1]
        if (not np.any(val_sl[eff_burn:])) or (
            float(sw_sl[eff_burn:].sum()) <= 0.0
            and float(vm_sl_pre[eff_burn:].sum()) <= 0.0
        ):
            continue

        chunk: dict[str, np.ndarray] = {}
        for k in obs_keys:
            src = np.asarray(ep[k][t0:t1])
            dt = V32_COMPACT_DTYPES.get(k, src.dtype)
            arr = np.zeros((sl, *src.shape[1:]), dtype=dt)
            arr[:cur_len] = src.astype(dt, copy=False)
            if cur_len < sl and k in ("type_mask", "slot_mask", "tile_mask"):
                arr[cur_len:, ..., 0] = True
            chunk[k] = arr

        def _pad1d(
            src_a: np.ndarray, pad_val: Any, dtype: Any, _cur_len: int = cur_len
        ) -> np.ndarray:
            out = np.full(sl, pad_val, dtype=dtype)
            out[:_cur_len] = src_a
            return out

        acts_sl = _pad1d(acts_ep[t0:t1], ACTION_WAIT, np.int64)
        valid_sl = _pad1d(val_sl, False, bool)
        if "type_mask" in chunk and "slot_mask" in chunk and "tile_mask" in chunk:
            legal_sl = actions_legal_mask(
                acts_sl,
                chunk["type_mask"],
                chunk["slot_mask"],
                chunk["tile_mask"],
            )
            valid_sl = valid_sl & legal_sl
            acts_sl = np.where(legal_sl, acts_sl, ACTION_WAIT)

        dones_sl = _pad1d(done_arr[t0:t1], 1.0, np.float32)
        rets_sl = _pad1d(returns[t0:t1], 0.0, np.float32)
        phi_sl = _pad1d(phi_arr[t0:t1], 0.0, np.float32)
        out_sl = _pad1d(outcomes_ep[t0:t1], 0.5, np.float32)
        w_sl = _pad1d(sw_sl, 0.0, np.float32)
        vm_sl = _pad1d(val_mask_ep[t0:t1], 0.0, np.float32)
        pv_sl = _pad1d(
            val_mask_ep[t0:t1] if has_priv else np.zeros(cur_len, dtype=np.float32),
            0.0,
            np.float32,
        )

        is_play = valid_sl & (acts_sl >= ACTION_PLAY_CARD) & (acts_sl < FIRST_ABILITY_ACTION)
        is_spell = np.zeros(sl, dtype=bool)
        is_eq = np.zeros(sl, dtype=bool)
        is_wb = np.zeros(sl, dtype=bool)
        is_ab = np.zeros(sl, dtype=bool)
        ceq_sign = np.zeros(sl, dtype=np.float32)

        if np.any(is_play):
            p_idx = np.flatnonzero(is_play)
            slots = np.clip((acts_sl[p_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1)
            cids = np.clip(chunk["hand_ids"][p_idx, slots], 0, n_vocab - 1)
            is_spell[p_idx] = is_spell_lut[cids]
            is_eq[p_idx] = is_eq_lut[cids]
            is_wb[p_idx] = is_bldg_lut[cids] | is_wincon_lut[cids]
            is_ab[p_idx] = is_ability_lut[cids]

            if mine_contrastive_eq and np.any(is_eq[p_idx]):
                eq_idx = p_idx[is_eq[p_idx]]
                if forced_contrastive_eq_sign is not None:
                    ceq_sign[eq_idx] = np.float32(forced_contrastive_eq_sign)
                elif "global_scalars" in chunk:
                    gs_eq = chunk["global_scalars"][eq_idx]
                    en_l = gs_eq[:, 15]
                    en_r = gs_eq[:, 16]
                    low_l = (en_l > 0.0) & (en_l <= float(lethal_eq_hp_threshold))
                    low_r = (en_r > 0.0) & (en_r <= float(lethal_eq_hp_threshold))
                    has_en_bldg = (
                        np.any(chunk["grid_v32"][eq_idx, 7] > 0.5, axis=(1, 2))
                        if "grid_v32" in chunk
                        else np.zeros(len(eq_idx), dtype=bool)
                    )
                    pos_eq = (low_l | low_r) | (has_en_bldg & (outcome_val >= 0.5))
                    healthy_both = (
                        (en_l > float(wasteful_eq_hp_threshold))
                        & (en_r > float(wasteful_eq_hp_threshold))
                    )
                    neg_eq = (outcome_val < 0.5) & healthy_both & (~has_en_bldg)
                    ceq_sign[eq_idx] = np.where(
                        pos_eq, 1.0, np.where(neg_eq, -1.0, 0.0)
                    ).astype(np.float32)

        is_ab |= valid_sl & (acts_sl >= FIRST_ABILITY_ACTION)

        chunk["actions"] = acts_sl
        chunk["dones"] = dones_sl
        chunk["valid"] = valid_sl
        chunk["returns"] = rets_sl
        chunk["phi_hp"] = phi_sl
        chunk["outcomes"] = out_sl
        chunk["sample_weight"] = w_sl
        chunk["value_mask"] = vm_sl
        chunk["priv_valid"] = pv_sl
        chunk["is_spell_play"] = is_spell
        chunk["is_eq_play"] = is_eq
        chunk["is_wincon_bldg_play"] = is_wb
        chunk["is_ability_play"] = is_ab
        chunk["contrastive_eq_sign"] = ceq_sign
        chunks.append(chunk)
    return chunks


def pack_v32_shard(
    chunks: Sequence[Mapping[str, np.ndarray]],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack a non-empty list of `v3.2` chunk dicts into a static-shape tensor shard."""
    if not chunks:
        raise ValueError("Cannot pack empty chunk list into v3.2 shard")
    all_keys = sorted({k for ch in chunks for k in ch.keys()})
    templates: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    for k in all_keys:
        for ch in chunks:
            if k in ch:
                arr = np.asarray(ch[k])
                templates[k] = (arr.shape, arr.dtype)
                break
    shard: dict[str, Any] = {}
    n_c = len(chunks)
    for k in all_keys:
        shp, dt = templates[k]
        stacked = np.zeros((n_c, *shp), dtype=dt)
        for i, ch in enumerate(chunks):
            if k in ch:
                stacked[i] = ch[k]
        shard[k] = torch.from_numpy(stacked)
    if metadata is not None:
        shard["metadata"] = dict(metadata)
    return shard


def save_v32_shard(
    shard: Mapping[str, Any],
    path: str | Path,
    *,
    compress: bool = False,
) -> Path:
    """Save a `v3.2` shard atomically to `.pt` or gzip-compressed `.pt.gz`."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    if compress:
        with gzip.open(tmp, "wb", compresslevel=1) as gz:
            torch.save(dict(shard), gz)
    else:
        torch.save(dict(shard), tmp)
    tmp.replace(dst)
    return dst


def load_v32_shard(path: str | Path) -> dict[str, Any]:
    """Load a `.pt` or gzip-compressed `.pt.gz` shard transparently."""
    src = Path(path)
    with src.open("rb") as f:
        magic = f.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(src, "rb") as gz:
            return torch.load(gz, map_location="cpu", weights_only=False)
    return torch.load(src, map_location="cpu", weights_only=False)


_SHARD_IDX_RE = re.compile(r"(?:shard|ghost_shard)(?:_w(\d+))?_(\d+)\.pt(?:\.gz)?$")


def _parse_shard_index(name: str, worker_id: int | None = None) -> int | None:
    m = _SHARD_IDX_RE.search(Path(name).name)
    if not m:
        return None
    w_str, idx_str = m.group(1), m.group(2)
    if worker_id is not None:
        if worker_id >= 0:
            if w_str != str(worker_id):
                return None
        elif w_str is not None:
            return None
    return int(idx_str)


def _list_remote_shard_indices(
    repo_id: str,
    prefix: str,
    token: str,
    *,
    worker_id: int | None = None,
) -> list[int]:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    clean_prefix = prefix.strip("/")
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    out: list[int] = []
    for f in files:
        if clean_prefix and not f.startswith(f"{clean_prefix}/"):
            continue
        idx = _parse_shard_index(f, worker_id=worker_id)
        if idx is not None:
            out.append(idx)
    return sorted(set(out))


def _try_read_remote_manifest(repo_id: str, prefix: str, token: str) -> dict[str, Any] | None:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    clean_prefix = prefix.strip("/")
    remote_p = f"{clean_prefix}/manifest.json" if clean_prefix else "manifest.json"
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        if remote_p not in files:
            return None
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_p,
                repo_type="model",
                token=token,
                force_download=True,
            )
        )
        return json.loads(cached.read_text(encoding="utf-8"))
    except Exception:
        return None


def _count_existing_shard_episodes(
    out_path: Path,
    *,
    use_hf: bool,
    hf_repo_id: str,
    hf_prefix: str,
    hf_token: str,
    ep_per_shard: int,
    start_shard_idx: int,
) -> int:
    local_manifest = out_path / "manifest.json"
    if local_manifest.is_file():
        try:
            data = json.loads(local_manifest.read_text(encoding="utf-8"))
            if "episodes" in data:
                return int(data["episodes"])
        except Exception:
            pass
    if use_hf:
        remote_manifest = _try_read_remote_manifest(hf_repo_id, hf_prefix, hf_token)
        if remote_manifest and "episodes" in remote_manifest:
            return int(remote_manifest["episodes"])
        # Fallback if a prior run flushed shard_0000 before manifest.json was uploaded per-shard
        try:
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi(token=hf_token)
            clean_prefix = hf_prefix.strip("/")
            files = sorted(
                f
                for f in api.list_repo_files(repo_id=hf_repo_id, repo_type="model")
                if f.startswith(f"{clean_prefix}/") and _parse_shard_index(f) is not None
            )
            total = 0
            for rf in files:
                cached = Path(
                    hf_hub_download(
                        repo_id=hf_repo_id, filename=rf, repo_type="model", token=hf_token
                    )
                )
                sh = load_v32_shard(cached)
                total += int((sh.get("metadata") or {}).get("episodes", ep_per_shard))
            if total > 0:
                return total
        except Exception:
            pass
    return start_shard_idx * ep_per_shard


def _upload_file_to_hf(
    local_path: Path,
    *,
    repo_id: str,
    remote_prefix: str,
    token: str,
    commit_message: str,
) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    clean_prefix = remote_prefix.strip("/")
    remote_path = f"{clean_prefix}/{local_path.name}" if clean_prefix else local_path.name
    delays = (2.0, 5.0, 10.0, 20.0)
    last_exc: Exception | None = None
    for attempt in range(len(delays) + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type="model",
                commit_message=commit_message,
            )
            return remote_path
        except Exception as exc:
            last_exc = exc
            if attempt >= len(delays):
                break
            wait_s = delays[attempt] + random.uniform(0.2, 1.5)
            print(
                f"[HFUpload] retry {attempt + 1}/{len(delays)} for {remote_path} "
                f"in {wait_s:.1f}s ({exc})",
                flush=True,
            )
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def _build_priv_zero_templates(
    schema: Any,
) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    from features.encoder import PRIV_SCALAR_DIM

    return {
        "priv_scalars": ((PRIV_SCALAR_DIM,), np.float32),
        "priv_hand_ids": ((4,), np.int16),
        "priv_next_id": ((), np.int16),
        "priv_queue_ids": ((4,), np.int16),
        "priv_deck_ids": ((8,), np.int16),
        "priv_ability_ids": ((2,), np.int16),
    }


def convert_micro_drills_v32(
    encoder: ObsEncoder,
    *,
    seq_len: int = 64,
    burn_in: int = 8,
    sample_weight: float = 1.5,
    repeats: int = 1,
    targeted_eq_ids: Sequence[str] = (
        "eq_spell_finish_low_tower",
        "eq_hit_cannon_and_tower",
        "hog_then_optimal_eq",
    ),
    install: str | Path | None = None,
    tables: str | Path | None = None,
    seed: int = 2025,
) -> list[dict[str, np.ndarray]]:
    """Replay micro-test reference lines under `ObsEncoder v3.2` into static chunks."""
    suite = MicroTestSuite(install=install, tables=tables)
    selected = list(suite.drills) * max(1, int(repeats))
    if not selected:
        return []

    sl = max(1, int(seq_len))
    eff_burn = min(max(0, int(burn_in)), sl // 2)
    i_bldg = STAT_NAMES.index("is_building")
    i_spell = STAT_NAMES.index("is_spell")
    i_wincon = STAT_NAMES.index("targets_buildings_only")
    i_ability = STAT_NAMES.index("has_ability")
    is_bldg_lut = np.asarray(encoder.card_stats_matrix[:, i_bldg], dtype=np.float32) > 0.5
    is_spell_lut = np.asarray(encoder.card_stats_matrix[:, i_spell], dtype=np.float32) > 0.5
    is_wincon_lut = np.asarray(encoder.card_stats_matrix[:, i_wincon], dtype=np.float32) > 0.5
    is_ability_lut = np.asarray(encoder.card_stats_matrix[:, i_ability], dtype=np.float32) > 0.5
    n_vocab = max(1, len(is_spell_lut))
    is_eq_lut = build_is_eq_lut(encoder.vocab_names, n_vocab)
    eq_drill_set = set(targeted_eq_ids)
    priv_templates = _build_priv_zero_templates(encoder.schema)

    chunks: list[dict[str, np.ndarray]] = []
    with VectorBattle(
        1,
        1,
        install=suite.install_dir,
        tables=suite.tables_dir,
        config=LadderConfig(decision_ticks=5, max_ticks=6000, arena=suite.arena),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.set_autoreset(False)
        s = vb.schema
        name_to_id = {n: i for i, n in enumerate(vb.vocabulary)}
        for idx, spec in enumerate(selected):
            encoder.reset_trackers()
            replay_json, start_tick, _ = suite._prepare_scenario(vb, spec)
            SnapshotManager.resync_from_replay(vb, 0, replay_json, start_tick)
            ref_pol = suite.build_reference_policy(spec, vb)
            rng = np.random.default_rng(int(seed) + idx)
            followup_map = {
                step_off: (card, tile) for step_off, card, tile in spec.opp_followup_plays
            }

            ep_rows: list[dict[str, np.ndarray]] = []
            ep_acts: list[int] = []
            ep_valid: list[bool] = []
            ep_dones: list[float] = []
            ep_phi: list[float] = []
            max_steps = min(sl - eff_burn, int(spec.eval_steps))

            for step_i in range(max_steps):
                if vb.dones[0]:
                    break
                cur_obs = vb.observations[0, 0]
                cur_mask = vb.masks[0, 0]
                eb = encoder.encode_batch(
                    vb.observations[0:1, 0],
                    vb.masks[0:1, 0],
                    stream_ids=np.array([0], dtype=np.int64),
                )
                row_d = _extract_batch_row_dict(eb, 0, include_priv=False)
                act = int(ref_pol(cur_obs, cur_mask, rng))
                if not bool(cur_mask[act]):
                    act = ACTION_WAIT

                opp_act = s.wait
                if step_i in followup_map:
                    f_card, (fx, fy) = followup_map[step_i]
                    f_cid = name_to_id.get(f_card, -1)
                    f_sl = _find_card_slot(vb.observations[0, 1], s, f_cid)
                    if f_sl is not None:
                        cand_act = _nearest_open_tile(vb.masks[0, 1], s, f_sl, fx, fy)
                        opp_act = int(cand_act) if cand_act is not None else s.wait
                vb.actions[0, 0] = act
                vb.actions[0, 1] = opp_act
                vb.step()

                ep_rows.append(row_d)
                ep_acts.append(act)
                ep_valid.append(bool(cur_mask[1:].any()))
                ep_dones.append(1.0 if vb.dones[0] else 0.0)
                ep_phi.append(float(tower_hp_potential(s, cur_obs, mode="hp_point_weighted")))

            if not ep_rows or not any(ep_valid):
                continue

            chunk: dict[str, np.ndarray] = {}
            for k, first_arr in ep_rows[0].items():
                arr = np.zeros((sl, *first_arr.shape), dtype=first_arr.dtype)
                if k in ("type_mask", "slot_mask", "tile_mask"):
                    arr[:, ..., 0] = True
                for j, r_d in enumerate(ep_rows):
                    arr[eff_burn + j] = r_d[k]
                chunk[k] = arr
            for pk, (pshp, pdt) in priv_templates.items():
                chunk[pk] = np.zeros((sl, *pshp), dtype=pdt)

            acts_arr = np.full(sl, ACTION_WAIT, dtype=np.int64)
            dones_arr = np.ones(sl, dtype=np.float32)
            valid_arr = np.zeros(sl, dtype=bool)
            phi_arr = np.zeros(sl, dtype=np.float32)
            sw_arr = np.zeros(sl, dtype=np.float32)
            last_act_j = max(
                (j for j, a in enumerate(ep_acts) if int(a) != ACTION_WAIT),
                default=-1,
            )
            for j in range(len(ep_rows)):
                pos = eff_burn + j
                acts_arr[pos] = ep_acts[j]
                dones_arr[pos] = ep_dones[j]
                phi_arr[pos] = ep_phi[j]
                if last_act_j >= 0 and j > last_act_j + 2:
                    valid_arr[pos] = False
                    sw_arr[pos] = np.float32(0.0)
                else:
                    valid_arr[pos] = ep_valid[j]
                    if ep_valid[j]:
                        mult = 3.0 if int(ep_acts[j]) != ACTION_WAIT else 1.0
                        sw_arr[pos] = np.float32(sample_weight * mult)
            if len(ep_rows) > 0:
                dones_arr[eff_burn + len(ep_rows) - 1] = 1.0

            is_play = valid_arr & (acts_arr >= ACTION_PLAY_CARD) & (
                acts_arr < FIRST_ABILITY_ACTION
            )
            is_spell = np.zeros(sl, dtype=bool)
            is_eq = np.zeros(sl, dtype=bool)
            is_wb = np.zeros(sl, dtype=bool)
            is_ab = np.zeros(sl, dtype=bool)
            ceq_sign = np.zeros(sl, dtype=np.float32)
            if np.any(is_play):
                p_idx = np.flatnonzero(is_play)
                slots = np.clip(
                    (acts_arr[p_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1
                )
                cids = np.clip(chunk["hand_ids"][p_idx, slots], 0, n_vocab - 1)
                is_spell[p_idx] = is_spell_lut[cids]
                is_eq[p_idx] = is_eq_lut[cids]
                is_wb[p_idx] = is_bldg_lut[cids] | is_wincon_lut[cids]
                is_ab[p_idx] = is_ability_lut[cids]
                if spec.drill_id in eq_drill_set and np.any(is_eq[p_idx]):
                    ceq_sign[p_idx[is_eq[p_idx]]] = np.float32(1.0)
            is_ab |= valid_arr & (acts_arr >= FIRST_ABILITY_ACTION)

            chunk["actions"] = acts_arr
            chunk["dones"] = dones_arr
            chunk["valid"] = valid_arr
            chunk["returns"] = np.zeros(sl, dtype=np.float32)
            chunk["phi_hp"] = phi_arr
            chunk["outcomes"] = np.full(sl, 0.5, dtype=np.float32)
            chunk["sample_weight"] = sw_arr
            chunk["value_mask"] = np.zeros(sl, dtype=np.float32)
            chunk["priv_valid"] = np.zeros(sl, dtype=np.float32)
            chunk["is_spell_play"] = is_spell
            chunk["is_eq_play"] = is_eq
            chunk["is_wincon_bldg_play"] = is_wb
            chunk["is_ability_play"] = is_ab
            chunk["contrastive_eq_sign"] = ceq_sign
            chunks.append(chunk)
    return chunks


def _resolve_everlight_device(spec: str) -> str:
    s = str(spec).strip().lower()
    if s in ("cpu", "cuda", "mps") or s.startswith("cuda:"):
        return s
    return "cuda" if torch.cuda.is_available() else "cpu"


def _has_non_pending_fast_chain(
    obs: np.ndarray, mask: np.ndarray, ab_cmd_idx: np.ndarray, ab_slots: int
) -> bool:
    if bool(mask[1:FIRST_ABILITY_ACTION].any()):
        return True
    for k in range(ab_slots):
        if bool(mask[FIRST_ABILITY_ACTION + k]) and int(obs[ab_cmd_idx[k]]) <= 0:
            return True
    return False


def collect_v32_shards(
    cfg: ShardCollectorConfig,
    out_dir: str | Path,
) -> list[Path]:
    """Collect zero-pro-replay `v3.2` shards from `Everlight v15` RPC & `SearchTeacher`."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(cfg.install, cfg.tables)
    stats = CardStatsTable(tbl)
    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    hf_repo_id = (cfg.hf_repo_id or os.environ.get("HF_REPO_ID", "")).strip()
    hf_prefix = cfg.hf_shard_prefix.strip("/")
    use_hf = bool(hf_repo_id and hf_prefix and hf_token)

    worker_id = int(cfg.worker_id)
    start_shard_idx = 0
    if cfg.resume:
        local_indices = [
            idx
            for p in out_path.iterdir()
            if p.is_file()
            and (idx := _parse_shard_index(p.name, worker_id=worker_id)) is not None
        ]
        remote_indices = (
            _list_remote_shard_indices(hf_repo_id, hf_prefix, hf_token, worker_id=worker_id)
            if use_hf
            else []
        )
        all_indices = local_indices + remote_indices
        if all_indices:
            start_shard_idx = max(all_indices) + 1

    ep_per_shard = max(1, int(cfg.episodes_per_shard))
    n_episodes_target = max(1, int(cfg.episodes_total))
    if start_shard_idx > 0 and worker_id >= 0:
        resumed_eps = min(n_episodes_target, start_shard_idx * ep_per_shard)
    elif start_shard_idx > 0:
        resumed_eps = min(
            n_episodes_target,
            _count_existing_shard_episodes(
                out_path,
                use_hf=use_hf,
                hf_repo_id=hf_repo_id,
                hf_prefix=hf_prefix,
                hf_token=hf_token,
                ep_per_shard=ep_per_shard,
                start_shard_idx=start_shard_idx,
            ),
        )
    else:
        resumed_eps = 0
    eff_seed = int(cfg.seed) + (worker_id * 100_003 if worker_id >= 0 else 0)
    rng = np.random.default_rng(eff_seed + start_shard_idx * 1009)
    if cfg.resume and resumed_eps >= n_episodes_target:
        print(
            f"[ShardCollector] Resume found {start_shard_idx} shard(s) covering "
            f"{resumed_eps}/{n_episodes_target} episodes; nothing left to collect.",
            flush=True,
        )
        return sorted(
            p for p in out_path.glob("shard_*.pt*") if p.is_file()
        )
    decks = get_deck_pool(cfg.deck_pool)
    n_envs = max(1, int(cfg.num_envs))

    # Pre-JVM spawn for Everlight batched RPC if requested and checkpoint exists
    fl_runner: FirstLightBatchedPolicyOpponent | None = None
    fl_catalog: FirstLightCatalogIndex | None = None
    use_el = cfg.teacher in ("everlight", "mixed")
    if use_el:
        fl_dir, fl_ckpt = resolve_firstlight_paths(
            cfg.everlight_firstlight_dir, cfg.everlight_checkpoint
        )
        if fl_dir.is_dir() and fl_ckpt.is_file():
            fl_catalog = FirstLightCatalogIndex(fl_dir)
            fl_runner = FirstLightBatchedPolicyOpponent(
                fl_ckpt,
                firstlight_dir=fl_dir,
                device=_resolve_everlight_device(cfg.everlight_device),
                sample=bool(cfg.everlight_sample),
            )
            fl_runner.start_process(wait_ready=True)
        elif cfg.teacher == "everlight":
            raise FileNotFoundError(
                f"Everlight checkpoint not found at {fl_ckpt} (dir={fl_dir})"
            )

    shard_paths: list[Path] = []
    vb: VectorBattle | None = None
    teacher_d0: SearchTeacher | None = None
    teacher_d1: SearchTeacher | None = None

    try:
        vb = VectorBattle(
            n_envs,
            max(1, int(cfg.threads)),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=int(cfg.decision_ticks),
                level=int(cfg.level),
                tower_level=int(cfg.tower_level),
                max_ticks=int(cfg.max_ticks),
            ),
            jvm_args=default_jvm_args(),
        )
        vb.set_autoreset(False)
        s = vb.schema
        encoder = ObsEncoder(
            s,
            vb.vocabulary,
            stats,
            enable_tower_troop_obs=True,
            enable_v32_obs=cfg.enable_v32_obs,
            exact_gauge_dropout_p=cfg.exact_gauge_dropout_p,
            gauge_mask_dropout_p=cfg.gauge_mask_dropout_p,
            seed=eff_seed,
        )
        teacher_d0 = SearchTeacher(depth=0, card_stats=stats, install=inst, tables=tbl).bind(vb)
        if cfg.teacher == "search_d1" or (
            cfg.teacher == "mixed" and float(cfg.search_d1_prob) > 0.0
        ):
            teacher_d1 = SearchTeacher(
                depth=1, horizon_ticks=25, card_stats=stats, install=inst, tables=tbl
            ).bind(vb)

        winner_col = s.info["winner"]
        fault_col = s.info["fault"]
        tick_col = s.info["tick"]

        n_episodes_target = max(1, int(cfg.episodes_total))
        ep_per_shard = max(1, int(cfg.episodes_per_shard))
        collected_eps = resumed_eps
        session_eps = 0
        shard_chunks: list[dict[str, np.ndarray]] = []
        shard_eps_count = 0
        drills_appended = start_shard_idx > 0
        total_chunks_saved = 0
        total_wins = 0
        total_faults = 0
        zero_play_dropped = 0
        ab_plays = 0
        next_shard_idx = start_shard_idx
        ext = ".pt.gz" if cfg.compress else ".pt"
        t_start = time.perf_counter()

        include_drills_here = bool(cfg.include_micro_drills)

        def _write_and_upload_manifest() -> None:
            elapsed_now = time.perf_counter() - t_start
            manifest = {
                "mode": cfg.mode,
                "deck_pool": cfg.deck_pool,
                "teacher": cfg.teacher,
                "worker_id": worker_id,
                "episodes": collected_eps,
                "seat0_wins": total_wins,
                "faults": total_faults,
                "chunks_saved": total_chunks_saved,
                "shards": [p.name for p in shard_paths],
                "elapsed_sec": round(elapsed_now, 2),
            }
            m_name = f"manifest_w{worker_id}.json" if worker_id >= 0 else "manifest.json"
            manifest_path = out_path / m_name
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            if use_hf and worker_id < 0:
                _upload_file_to_hf(
                    manifest_path,
                    repo_id=hf_repo_id,
                    remote_prefix=hf_prefix,
                    token=hf_token,
                    commit_message=f"Update {cfg.mode} {m_name} ({collected_eps} eps)",
                )

        def _flush_shard(force_drills: bool = False) -> None:
            nonlocal shard_chunks, shard_eps_count, drills_appended
            nonlocal total_chunks_saved, next_shard_idx
            if force_drills and include_drills_here and not drills_appended:
                drills_appended = True
                drill_chunks = convert_micro_drills_v32(
                    encoder,
                    seq_len=cfg.seq_len,
                    burn_in=cfg.burn_in,
                    sample_weight=cfg.micro_drill_weight,
                    repeats=cfg.micro_drill_repeats,
                    install=inst,
                    tables=tbl,
                    seed=eff_seed + 77,
                )
                shard_chunks.extend(drill_chunks)
            if not shard_chunks:
                return
            shard_idx = next_shard_idx
            next_shard_idx += 1
            s_name = (
                f"shard_w{worker_id}_{shard_idx:04d}{ext}"
                if worker_id >= 0
                else f"shard_{shard_idx:04d}{ext}"
            )
            sp = out_path / s_name
            meta = {
                "encoder_version": ENCODER_VERSION_V32 if cfg.enable_v32_obs else "v3.1",
                "mode": cfg.mode,
                "deck_pool": cfg.deck_pool,
                "seq_len": int(cfg.seq_len),
                "burn_in": int(cfg.burn_in),
                "num_chunks": len(shard_chunks),
                "episodes": shard_eps_count,
                "card_stats_matrix": encoder.card_stats_matrix.copy(),
                "vocab_names": list(encoder.vocab_names),
            }
            save_v32_shard(
                pack_v32_shard(shard_chunks, metadata=meta),
                sp,
                compress=bool(cfg.compress),
            )
            shard_paths.append(sp)
            total_chunks_saved += len(shard_chunks)
            elapsed_now = time.perf_counter() - t_start
            print(
                f"[ShardCollector] Saved {sp.name} ({len(shard_chunks)} chunks, "
                f"{collected_eps}/{n_episodes_target} eps, {elapsed_now:.1f}s)",
                flush=True,
            )
            if use_hf:
                remote_p = _upload_file_to_hf(
                    sp,
                    repo_id=hf_repo_id,
                    remote_prefix=hf_prefix,
                    token=hf_token,
                    commit_message=f"Upload {cfg.mode} {sp.name}",
                )
                print(
                    f"[ShardCollector] Uploaded hf://{hf_repo_id}/{remote_p}",
                    flush=True,
                )
                if cfg.delete_after_upload and sp.is_file():
                    sp.unlink()
                _write_and_upload_manifest()
            shard_chunks = []
            shard_eps_count = 0

        # Active slot state for n_envs parallel battles
        slot_done = np.ones(n_envs, dtype=bool)
        slot_ep_id = np.full(n_envs, -1, dtype=np.int64)
        slot_deck0: list[DeckSpec] = [HOG_26_EQ] * n_envs
        slot_deck1: list[DeckSpec] = [decks[0]] * n_envs
        slot_adapters: dict[tuple[int, int], CrforgeToFirstLightAdapter] = {}
        slot_sids: dict[tuple[int, int], str] = {}
        slot_seat_role: dict[tuple[int, int], str] = {}
        slot_bufs: dict[tuple[int, int], dict[str, Any]] = {}
        slot_last_tick = np.zeros(n_envs, dtype=np.int32)
        slot_ep_plays = np.zeros(n_envs, dtype=np.int32)
        next_ep_counter = resumed_eps

        def _choose_role() -> str:
            if cfg.teacher == "everlight":
                return "everlight" if fl_runner is not None else "search_d0"
            if cfg.teacher == "search_d0":
                return "search_d0"
            if cfg.teacher == "search_d1":
                return "search_d1"
            if fl_runner is not None and float(rng.random()) < float(cfg.everlight_prob):
                return "everlight"
            if (
                teacher_d1 is not None
                and float(cfg.search_d1_prob) > 0.0
                and float(rng.random()) < float(cfg.search_d1_prob)
            ):
                return "search_d1"
            return "search_d0"

        def _reset_wave() -> bool:
            nonlocal next_ep_counter
            if next_ep_counter >= n_episodes_target:
                return False

            for key in list(slot_sids.keys()):
                old_sid = slot_sids.pop(key, None)
                if old_sid is not None and fl_runner is not None:
                    fl_runner.end_session(old_sid)
                slot_adapters.pop(key, None)

            seeds: list[int] = []
            decks0_cards: list[list[str]] = []
            decks1_cards: list[list[str]] = []
            slots0_list: list[list[int]] = []
            slots1_list: list[list[int]] = []
            setup0_list: list[SideSetup] = []
            setup1_list: list[SideSetup] = []
            wave_specs: list[tuple[int, DeckSpec, DeckSpec, str, str, int] | None] = []

            for i in range(n_envs):
                if next_ep_counter < n_episodes_target:
                    ep_idx = next_ep_counter
                    next_ep_counter += 1
                    slot_ep_id[i] = ep_idx
                    slot_done[i] = False
                    if cfg.mode == "generalist_b":
                        d0 = decks[int(rng.integers(len(decks)))]
                        d1 = decks[int(rng.integers(len(decks)))]
                        t0 = _sample_tower_troop(rng, cfg.tower_troop_probs)
                        t1 = _sample_tower_troop(rng, cfg.tower_troop_probs)
                    else:
                        d0 = HOG_26_EQ
                        d1 = decks[int(rng.integers(len(decks)))]
                        t0 = HOG_26_EQ.tower_troop
                        t1 = d1.tower_troop if rng.random() < 0.7 else _sample_tower_troop(
                            rng, cfg.tower_troop_probs
                        )
                    slot_deck0[i] = d0
                    slot_deck1[i] = d1
                    seed_i = eff_seed + ep_idx * 37 + 1
                    seeds.append(seed_i)
                    decks0_cards.append(list(d0.cards))
                    decks1_cards.append(list(d1.cards))
                    slots0_list.append(list(d0.slots))
                    slots1_list.append(list(d1.slots))
                    setup0_list.append(SideSetup(towers=t0))
                    setup1_list.append(SideSetup(towers=t1))
                    wave_specs.append((ep_idx, d0, d1, t0, t1, seed_i))
                else:
                    slot_ep_id[i] = -1
                    slot_done[i] = True
                    d_ph0 = HOG_26_EQ
                    d_ph1 = decks[0]
                    seeds.append(eff_seed + 99999 + i)
                    decks0_cards.append(list(d_ph0.cards))
                    decks1_cards.append(list(d_ph1.cards))
                    slots0_list.append(list(d_ph0.slots))
                    slots1_list.append(list(d_ph1.slots))
                    setup0_list.append(SideSetup(towers=d_ph0.tower_troop))
                    setup1_list.append(SideSetup(towers=d_ph1.tower_troop))
                    wave_specs.append(None)

            vb.reset(
                seeds,
                decks0_cards,
                decks1_cards,
                slots0=slots0_list,
                slots1=slots1_list,
                setup0=setup0_list,
                setup1=setup1_list,
            )

            encoder.reset_trackers()
            for i, spec in enumerate(wave_specs):
                if spec is None or slot_done[i]:
                    continue
                ep_idx, d0, d1, t0, t1, seed_i = spec
                slot_last_tick[i] = int(vb.infos[i, tick_col])
                slot_ep_plays[i] = 0
                for seat_i, d_self, t_self in ((0, d0, t0), (1, d1, t1)):
                    slot_bufs[(i, seat_i)] = {
                        "rows": [],
                        "actions": [],
                        "rewards": [],
                        "dt_ticks": [],
                        "dones": [],
                        "valid": [],
                        "phi_hp": [],
                        "obs_keys": None,
                    }
                    role = _choose_role()
                    slot_seat_role[(i, seat_i)] = role
                    if role == "everlight" and fl_runner is not None and fl_catalog is not None:
                        try:
                            d_opp = d1 if seat_i == 0 else d0
                            t_opp = t1 if seat_i == 0 else t0
                            sid = f"sc_{ep_idx}_e{i}_s{seat_i}"
                            ad = CrforgeToFirstLightAdapter(
                                fl_catalog,
                                s,
                                vb.vocabulary,
                                seat=seat_i,
                                own_deck=d_self.cards,
                                own_slots=d_self.slots,
                                enemy_deck=d_opp.cards,
                                enemy_slots=d_opp.slots,
                                own_tower_troop=t_self,
                                enemy_tower_troop=t_opp,
                                episode_id=sid,
                                seed=seed_i + seat_i,
                            )
                            fl_runner.start_session(
                                sid, ad, vb.observations[i, seat_i], vb.masks[i, seat_i]
                            )
                            slot_adapters[(i, seat_i)] = ad
                            slot_sids[(i, seat_i)] = sid
                        except KeyError:
                            slot_seat_role[(i, seat_i)] = "search_d0"
            return True

        _reset_wave()

        while collected_eps < n_episodes_target:
            active_envs = [i for i in range(n_envs) if not slot_done[i]]
            if not active_envs:
                if not _reset_wave():
                    break
                active_envs = [i for i in range(n_envs) if not slot_done[i]]
                if not active_envs:
                    break

            # Encode active seats and query Everlight / SearchTeacher
            actions_mat = np.full((n_envs, 2), ACTION_WAIT, dtype=np.int32)
            fl_det_items: list[
                tuple[str, CrforgeToFirstLightAdapter, np.ndarray, np.ndarray]
            ] = []
            fl_det_keys: list[tuple[int, int]] = []
            fl_sto_items: list[
                tuple[str, CrforgeToFirstLightAdapter, np.ndarray, np.ndarray]
            ] = []
            fl_sto_keys: list[tuple[int, int]] = []
            d1_envs: list[int] = []
            d1_seats: list[int] = []
            encoded_rows: dict[tuple[int, int], dict[str, np.ndarray]] = {}

            for seat_i in (0, 1):
                record_seat = seat_i == 0 or cfg.mode == "generalist_b"
                if record_seat:
                    obs_b = vb.observations[active_envs, seat_i]
                    msk_b = vb.masks[active_envs, seat_i]
                    opp_b = vb.observations[active_envs, 1 - seat_i]
                    sids_b = [i * 2 + seat_i for i in active_envs]
                    eb = encoder.encode_batch(
                        obs_b, msk_b, opp_obs=opp_b, opp_tier=3, stream_ids=sids_b
                    )
                    for idx_a, env_i in enumerate(active_envs):
                        encoded_rows[(env_i, seat_i)] = _extract_batch_row_dict(
                            eb, idx_a, include_priv=True
                        )

                for env_i in active_envs:
                    role = slot_seat_role[(env_i, seat_i)]
                    if role == "everlight" and (env_i, seat_i) in slot_sids:
                        item = (
                            slot_sids[(env_i, seat_i)],
                            slot_adapters[(env_i, seat_i)],
                            vb.observations[env_i, seat_i],
                            vb.masks[env_i, seat_i],
                        )
                        cur_ep_tick = int(vb.infos[env_i, tick_col])
                        if bool(cfg.everlight_asym_det):
                            if int(slot_ep_plays[env_i]) == 0 and cur_ep_tick >= 160:
                                use_det_step = False
                            elif cfg.mode == "specialist_a":
                                use_det_step = seat_i == 0
                            else:
                                use_det_step = seat_i == (int(slot_ep_id[env_i]) % 2)
                        else:
                            use_det_step = not bool(cfg.everlight_sample)
                        if use_det_step:
                            fl_det_items.append(item)
                            fl_det_keys.append((env_i, seat_i))
                        else:
                            fl_sto_items.append(item)
                            fl_sto_keys.append((env_i, seat_i))
                    elif role == "search_d1" and teacher_d1 is not None:
                        d1_envs.append(env_i)
                        d1_seats.append(seat_i)
                    else:
                        assert teacher_d0 is not None
                        actions_mat[env_i, seat_i] = int(
                            teacher_d0(
                                vb.observations[env_i, seat_i],
                                vb.masks[env_i, seat_i],
                                rng,
                            )
                        )

            if d1_envs and teacher_d1 is not None:
                d1_acts = teacher_d1.act_batch(
                    vb,
                    np.asarray(d1_envs, dtype=np.int32),
                    np.asarray(d1_seats, dtype=np.int32),
                    rng,
                )
                for env_i, seat_i, act_i in zip(d1_envs, d1_seats, d1_acts, strict=True):
                    if bool(vb.masks[env_i, seat_i, int(act_i)]):
                        actions_mat[env_i, seat_i] = int(act_i)
                    else:
                        actions_mat[env_i, seat_i] = ACTION_WAIT

            if fl_det_items and fl_runner is not None:
                fl_det_acts = fl_runner.step_batch(fl_det_items, sample=False)
                for (env_i, seat_i), act_i in zip(fl_det_keys, fl_det_acts, strict=True):
                    if bool(vb.masks[env_i, seat_i, int(act_i)]):
                        actions_mat[env_i, seat_i] = int(act_i)
                    else:
                        actions_mat[env_i, seat_i] = ACTION_WAIT

            if fl_sto_items and fl_runner is not None:
                fl_sto_acts = fl_runner.step_batch(fl_sto_items, sample=True)
                for (env_i, seat_i), act_i in zip(fl_sto_keys, fl_sto_acts, strict=True):
                    if bool(vb.masks[env_i, seat_i, int(act_i)]):
                        actions_mat[env_i, seat_i] = int(act_i)
                    else:
                        actions_mat[env_i, seat_i] = ACTION_WAIT

            for env_i in active_envs:
                if int(actions_mat[env_i, 0]) > 0 or int(actions_mat[env_i, 1]) > 0:
                    slot_ep_plays[env_i] += 1
                if int(actions_mat[env_i, 0]) >= FIRST_ABILITY_ACTION:
                    ab_plays += 1
                if (
                    cfg.mode == "generalist_b"
                    and int(actions_mat[env_i, 1]) >= FIRST_ABILITY_ACTION
                ):
                    ab_plays += 1

            # Pre-step state for trajectory buffers
            pre_ticks = vb.infos[:, tick_col].copy()
            pre_phi: dict[tuple[int, int], float] = {}
            pre_valid: dict[tuple[int, int], bool] = {}
            for env_i in active_envs:
                for seat_i in (0, 1):
                    if seat_i == 0 or cfg.mode == "generalist_b":
                        pre_phi[(env_i, seat_i)] = float(
                            tower_hp_potential(
                                s, vb.observations[env_i, seat_i], mode=cfg.potential_mode
                            )
                        )
                        pre_valid[(env_i, seat_i)] = bool(vb.masks[env_i, seat_i, 1:].any())

            # Fast-chain support for pending multi-plays without blocking other envs
            vb.actions[:] = actions_mat
            vb.step()

            for env_i in active_envs:
                dt_i = max(1, int(vb.infos[env_i, tick_col]) - int(pre_ticks[env_i]))
                done_i = bool(vb.dones[env_i])
                fault_i = int(vb.infos[env_i, fault_col])
                win_seat = int(vb.infos[env_i, winner_col])

                for seat_i in (0, 1):
                    if seat_i != 0 and cfg.mode != "generalist_b":
                        continue
                    buf = slot_bufs[(env_i, seat_i)]
                    row_d = encoded_rows[(env_i, seat_i)]
                    if buf["obs_keys"] is None:
                        buf["obs_keys"] = list(row_d.keys())
                    buf["rows"].append(row_d)
                    buf["actions"].append(int(actions_mat[env_i, seat_i]))
                    buf["rewards"].append(float(vb.rewards[env_i, seat_i]))
                    buf["dt_ticks"].append(dt_i)
                    buf["dones"].append(1.0 if done_i else 0.0)
                    buf["valid"].append(pre_valid[(env_i, seat_i)])
                    buf["phi_hp"].append(pre_phi[(env_i, seat_i)])

                if done_i or fault_i != 0:
                    collected_eps += 1
                    session_eps += 1
                    if session_eps % 25 == 0 or session_eps == n_envs:
                        elapsed_now = max(1e-3, time.perf_counter() - t_start)
                        rate_m = float(session_eps) * 60.0 / elapsed_now
                        print(
                            f"[ShardCollector] progress: {collected_eps}/{n_episodes_target} eps "
                            f"ab_plays={ab_plays} dropped_stalls={zero_play_dropped} "
                            f"({rate_m:.1f} eps/min, {elapsed_now:.1f}s)",
                            flush=True,
                        )
                    if fault_i != 0:
                        total_faults += 1
                    if win_seat == 0:
                        total_wins += 1

                    if fault_i == 0:
                        seats_to_save = (0, 1) if cfg.mode == "generalist_b" else (0,)
                        for seat_i in seats_to_save:
                            won_s = win_seat == seat_i
                            lost_s = win_seat == (1 - seat_i)
                            if cfg.keep_policy == "winners_only" and not won_s:
                                continue
                            if cfg.keep_policy == "high_margin" and not won_s:
                                continue
                            buf = slot_bufs[(env_i, seat_i)]
                            if not buf["rows"]:
                                continue
                            if (
                                bool(cfg.drop_zero_play_draws)
                                and win_seat not in (0, 1)
                                and len(buf["actions"]) >= 120
                                and sum(1 for a in buf["actions"] if int(a) > 0) <= 2
                            ):
                                zero_play_dropped += 1
                                continue
                            sw = (
                                float(cfg.win_sample_weight)
                                if won_s
                                else (
                                    float(cfg.loss_sample_weight)
                                    if lost_s
                                    else 0.5 * float(cfg.win_sample_weight)
                                )
                            )
                            outcome_t = 1.0 if won_s else (0.0 if lost_s else 0.5)
                            ep_dict: dict[str, Any] = {
                                "obs_keys": buf["obs_keys"],
                                "actions": np.asarray(buf["actions"], dtype=np.int64),
                                "rewards": np.asarray(buf["rewards"], dtype=np.float32),
                                "dt_ticks": np.asarray(buf["dt_ticks"], dtype=np.int32),
                                "dones": np.asarray(buf["dones"], dtype=np.float32),
                                "valid": np.asarray(buf["valid"], dtype=bool),
                                "phi_hp": np.asarray(buf["phi_hp"], dtype=np.float32),
                                "sample_weight": np.full(
                                    len(buf["actions"]), sw, dtype=np.float32
                                ),
                                "outcome_target": outcome_t,
                            }
                            for k in buf["obs_keys"]:
                                ep_dict[k] = np.stack([r[k] for r in buf["rows"]], axis=0)
                            ep_chunks = episode_to_v32_chunks(
                                ep_dict,
                                encoder.card_stats_matrix,
                                seq_len=cfg.seq_len,
                                burn_in=cfg.burn_in,
                                gamma=cfg.gamma,
                                decision_ticks=cfg.decision_ticks,
                                has_priv=True,
                                vocab_names=encoder.vocab_names,
                                mine_contrastive_eq=cfg.mine_contrastive_eq,
                                lethal_eq_hp_threshold=cfg.lethal_eq_hp_threshold,
                                wasteful_eq_hp_threshold=cfg.wasteful_eq_hp_threshold,
                            )
                            shard_chunks.extend(ep_chunks)

                    shard_eps_count += 1
                    if shard_eps_count >= ep_per_shard:
                        _flush_shard(
                            force_drills=(
                                cfg.mode == "specialist_a"
                                and collected_eps >= n_episodes_target
                            )
                        )
                    slot_done[env_i] = True
                    for seat_i in (0, 1):
                        slot_bufs.pop((env_i, seat_i), None)
                        old_sid = slot_sids.pop((env_i, seat_i), None)
                        if old_sid is not None and fl_runner is not None:
                            fl_runner.end_session(old_sid)
                        slot_adapters.pop((env_i, seat_i), None)

            if not bool(np.all(slot_done)):
                for i in range(n_envs):
                    if bool(vb.dones[i]):
                        vb.reset_env(i, int(cfg.seed) + 900_000 + i)

        _flush_shard(force_drills=(cfg.mode == "specialist_a"))
        _write_and_upload_manifest()
        return shard_paths
    finally:
        if teacher_d0 is not None:
            teacher_d0.close()
        if teacher_d1 is not None:
            teacher_d1.close()
        if vb is not None:
            vb.close()
        if fl_runner is not None:
            fl_runner.close()


def _strip_cli_flags(argv: Sequence[str], flags: set[str]) -> list[str]:
    out: list[str] = []
    skip_next = False
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        matched_eq = any(tok.startswith(f"{fl}=") for fl in flags)
        if matched_eq:
            continue
        if tok in flags:
            skip_next = True
            continue
        out.append(tok)
    return out


def _run_parallel_subprocesses(
    module_name: str,
    raw_argv: Sequence[str],
    *,
    num_workers: int,
    out_dir: str,
    per_worker_extra: list[list[str]],
    strip_flags: set[str],
) -> int:
    base_args = _strip_cli_flags(raw_argv, strip_flags)
    procs: list[tuple[int, subprocess.Popen[str]]] = []
    threads: list[threading.Thread] = []
    print_lock = threading.Lock()

    def _pump(w_id: int, pipe: Any) -> None:
        assert pipe is not None
        for line in pipe:
            with print_lock:
                print(f"[W{w_id}] {line}", end="", flush=True)

    for w in range(num_workers):
        w_out = str(Path(out_dir) / f"w{w}")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            module_name,
            *base_args,
            "--out-dir",
            w_out,
            "--worker-id",
            str(w),
            *per_worker_extra[w],
        ]
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        procs.append((w, p))
        t = threading.Thread(target=_pump, args=(w, p.stdout), daemon=True)
        t.start()
        threads.append(t)

    failed_rc = 0
    for w, p in procs:
        rc = p.wait()
        if rc != 0 and failed_rc == 0:
            failed_rc = rc
            print(f"[MultiWorker] Worker {w} exited with status {rc}", flush=True)
    for t in threads:
        t.join(timeout=5.0)
    return failed_rc


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Zero-pro-replay v3.2 multi-deck shard collector")
    parser.add_argument("--config", default=None, help="Optional YAML config path")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=["generalist_b", "specialist_a"], default=None)
    parser.add_argument("--deck-pool", choices=["core", "expanded"], default=None)
    parser.add_argument(
        "--teacher", choices=["everlight", "search_d0", "search_d1", "mixed"], default=None
    )
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--episodes-per-shard", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--everlight-prob", type=float, default=None)
    parser.add_argument("--search-d1-prob", type=float, default=None)
    parser.add_argument("--everlight-device", default=None)
    parser.add_argument(
        "--everlight-asym-det",
        dest="everlight_asym_det",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--no-everlight-asym-det", dest="everlight_asym_det", action="store_false"
    )
    parser.add_argument("--compress", dest="compress", action="store_true", default=None)
    parser.add_argument("--no-compress", dest="compress", action="store_false")
    parser.add_argument("--hf-repo-id", default=None)
    parser.add_argument("--hf-shard-prefix", default=None)
    parser.add_argument("--delete-after-upload", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-id", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(raw_argv)

    cfg = (
        ShardCollectorConfig.from_yaml(args.config)
        if args.config
        else ShardCollectorConfig()
    )
    if args.mode is not None:
        cfg.mode = args.mode
    if args.deck_pool is not None:
        cfg.deck_pool = args.deck_pool
    if args.teacher is not None:
        cfg.teacher = args.teacher
    if args.episodes is not None:
        cfg.episodes_total = int(args.episodes)
    if args.episodes_per_shard is not None:
        cfg.episodes_per_shard = int(args.episodes_per_shard)
    if args.seq_len is not None:
        cfg.seq_len = int(args.seq_len)
    if args.num_envs is not None:
        cfg.num_envs = int(args.num_envs)
    if args.threads is not None:
        cfg.threads = int(args.threads)
    if args.everlight_prob is not None:
        cfg.everlight_prob = float(args.everlight_prob)
    if args.search_d1_prob is not None:
        cfg.search_d1_prob = float(args.search_d1_prob)
    if args.everlight_device is not None:
        cfg.everlight_device = str(args.everlight_device)
    if args.everlight_asym_det is not None:
        cfg.everlight_asym_det = bool(args.everlight_asym_det)
    if args.compress is not None:
        cfg.compress = bool(args.compress)
    if args.hf_repo_id is not None:
        cfg.hf_repo_id = str(args.hf_repo_id)
    if args.hf_shard_prefix is not None:
        cfg.hf_shard_prefix = str(args.hf_shard_prefix)
    if args.delete_after_upload:
        cfg.delete_after_upload = True
    if args.resume:
        cfg.resume = True
    cfg.worker_id = int(args.worker_id)
    if args.seed is not None:
        cfg.seed = int(args.seed)

    if int(args.num_workers) > 1 and cfg.worker_id < 0:
        n_w = int(args.num_workers)
        base_ep, rem = divmod(int(cfg.episodes_total), n_w)
        extras = [
            ["--episodes", str(base_ep + (1 if w < rem else 0))]
            for w in range(n_w)
        ]
        print(
            f"[ShardCollector] Launching {n_w} parallel workers for "
            f"{cfg.episodes_total} total episodes...",
            flush=True,
        )
        return _run_parallel_subprocesses(
            "training.shard_collector",
            raw_argv,
            num_workers=n_w,
            out_dir=args.out_dir,
            per_worker_extra=extras,
            strip_flags={"--num-workers", "--worker-id", "--out-dir", "--episodes"},
        )

    shards = collect_v32_shards(cfg, args.out_dir)
    print(f"[ShardCollector] Wrote {len(shards)} shard(s) to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
