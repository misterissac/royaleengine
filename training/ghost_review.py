"""Self-generated 8x Counterfactual Ghost Review & Contrastive OT Earthquake miner.

Zero external pro replays required: exports Specialist `A`'s own lost `crforge` matches,
resyncs 8 parallel counterfactual branches at the pre-blunder decision tick via
`SnapshotManager.resync_batch_from_replays`, replays against the opponent's frozen
action trace using `RolloutSearchPolicy` + geometric `DoctrinePrior` exploration, and
distills winning / improved counterfactual lines plus contrastive OT `Earthquake` pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from crforge_env import LadderConfig, SideSetup, VectorBattle

from features.card_stats import CardStatsTable, build_is_eq_lut
from features.encoder import ENCODER_VERSION_V32, ObsEncoder
from models import build_model_from_config
from models.entity_spatial_z2 import EntitySpatialZ2Net
from search.rollout_search import RolloutSearchConfig, RolloutSearchPolicy
from sim.action_space import (
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    ARENA_COLS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.crforge_snapshot import SnapshotManager, default_arena
from sim.deck_pool import HOG_26_EQ, DeckSpec, get_deck_pool
from sim.doctrine import compute_doctrine_prior
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.fl_royale_adapter import (
    CrforgeToFirstLightAdapter,
    FirstLightBatchedPolicyOpponent,
    FirstLightCatalogIndex,
    resolve_firstlight_paths,
)
from teachers.search_teacher import SearchTeacher
from training.reward import tower_hp_potential
from training.shard_collector import (
    _extract_batch_row_dict,
    _list_remote_shard_indices,
    _parse_shard_index,
    _resolve_everlight_device,
    _run_parallel_subprocesses,
    _upload_file_to_hf,
    episode_to_v32_chunks,
    pack_v32_shard,
    save_v32_shard,
)


@dataclass
class GhostReviewConfig:
    """Configuration for 8x self-generated counterfactual Ghost Review."""

    num_ghosts: int = 8
    doctrine_fracs: tuple[float, ...] = (0.25, 0.20, 0.35, 0.50, 0.30, 0.40, 0.25, 0.45)
    ghost_temperatures: tuple[float, ...] = (0.0, 0.45, 0.65, 0.85, 0.55, 0.75, 0.95, 0.35)
    search_ghost_indices: tuple[int, ...] = (0, 7)
    use_search_ghosts: bool = True
    search_num_worlds: int = 1
    search_num_candidates: int = 4
    min_phi_improvement: float = 0.05
    ghost_sample_weight: float = 2.0
    negative_eq_sample_weight: float = 1.5
    seq_len: int = 64
    burn_in: int = 8
    gamma: float = 0.998
    decision_ticks: int = 10
    max_ticks: int = 6000
    level: int = 11
    tower_level: int = 11
    threads: int = 4
    potential_mode: str = "hp_point_weighted"
    mine_contrastive_eq: bool = True
    lethal_eq_hp_threshold: float = 0.18
    wasteful_eq_hp_threshold: float = 0.70
    anti_eq_cannon_min_row: int = 12
    pre_blunder_lead_ticks: int = 160
    opp_mode: Literal["everlight", "search_d0", "generalist_b", "mixed"] = "mixed"
    ghost_opp_mode: Literal[
        "adaptive_everlight", "adaptive_generalist", "frozen_trace"
    ] = "frozen_trace"
    require_win: bool = False
    everlight_prob: float = 0.70
    generalist_prob: float = 0.20
    everlight_sample: bool = True
    everlight_device: str = "auto"
    everlight_firstlight_dir: str | None = None
    everlight_checkpoint: str | None = None
    generalist_ckpt: str | None = None
    matches_per_shard: int = 100
    collect_num_envs: int = 8
    compress: bool = False
    hf_repo_id: str = ""
    hf_shard_prefix: str = ""
    delete_after_upload: bool = False
    resume: bool = False
    worker_id: int = -1
    seed: int = 42
    device: str = "cpu"
    tables: str | None = None
    install: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["doctrine_fracs"] = list(self.doctrine_fracs)
        d["ghost_temperatures"] = list(self.ghost_temperatures)
        d["search_ghost_indices"] = list(self.search_ghost_indices)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GhostReviewConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        d = {k: v for k, v in data.items() if k in valid}
        for key in ("doctrine_fracs", "ghost_temperatures"):
            if key in d:
                d[key] = tuple(float(x) for x in d[key])
        if "search_ghost_indices" in d:
            d["search_ghost_indices"] = tuple(int(x) for x in d["search_ghost_indices"])
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GhostReviewConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "ghost_review" in raw and isinstance(raw["ghost_review"], Mapping):
            raw = raw["ghost_review"]
        return cls.from_dict(raw)


@dataclass
class LostMatchRecord:
    """Self-generated lost match with frozen opponent action trace and resync tick."""

    replay_json: str
    deck0: DeckSpec
    deck1: DeckSpec
    opp_action_trace: dict[int, int]
    start_tick: int
    orig_final_phi: float
    orig_crown_diff: int
    orig_lost_chunks: list[dict[str, np.ndarray]] = field(default_factory=list)


@dataclass
class GhostReviewStats:
    """Aggregate telemetry across reviewed lost matches."""

    matches_reviewed: int = 0
    ghosts_per_match: int = 8
    counterfactual_wins: int = 0
    counterfactual_win_rate: float = 0.0
    improved_matches: int = 0
    mean_phi_gain: float = 0.0
    total_cannons: int = 0
    high_anti_eq_cannons: int = 0
    high_anti_eq_cannon_rate: float = 0.0
    lethal_eq_opportunities: int = 0
    lethal_eq_conversions: int = 0
    ot_lethal_eq_rate: float = 0.0
    contrastive_eq_pos: int = 0
    contrastive_eq_neg: int = 0
    chunks_saved: int = 0
    faults: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _model_forward_step(
    model: torch.nn.Module,
    batch_t: dict[str, torch.Tensor],
    hx: torch.Tensor,
    *,
    doctrine_frac: float = 0.0,
) -> tuple[Any, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if isinstance(model, EntitySpatialZ2Net):
        return model.forward_step(
            batch_t,
            hx,
            include_critic_full=False,
            doctrine_frac=float(doctrine_frac),
        )
    return model.forward_step(batch_t, hx, include_critic_full=False)


def _select_pre_blunder_tick(
    ticks: Sequence[int],
    own_hp_sums: Sequence[float],
    lead_ticks: int,
) -> int:
    if len(ticks) < 3:
        return 0
    hp_arr = np.asarray(own_hp_sums, dtype=np.float32)
    drops = hp_arr[:-1] - hp_arr[1:]
    if drops.size == 0 or float(np.max(drops)) <= 0.0:
        return max(0, int(ticks[max(0, len(ticks) // 2)]) - int(lead_ticks))
    worst_idx = int(np.argmax(drops)) + 1
    return max(0, int(ticks[worst_idx]) - int(lead_ticks))


def _spawn_everlight_if_needed(
    cfg: GhostReviewConfig,
) -> tuple[FirstLightBatchedPolicyOpponent | None, FirstLightCatalogIndex | None]:
    """Spawn Everlight subprocess RPC before JVM initialization when configured."""
    if cfg.opp_mode not in ("everlight", "mixed"):
        return None, None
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
        return fl_runner, fl_catalog
    if cfg.opp_mode == "everlight":
        raise FileNotFoundError(f"Everlight checkpoint not found at {fl_ckpt} (dir={fl_dir})")
    return None, None


def _load_generalist_model(
    cfg: GhostReviewConfig,
    dev: torch.device,
) -> torch.nn.Module | None:
    if not cfg.generalist_ckpt or cfg.opp_mode not in ("generalist_b", "mixed"):
        return None
    p = Path(cfg.generalist_ckpt).expanduser().resolve()
    if not p.is_file():
        if cfg.opp_mode == "generalist_b":
            raise FileNotFoundError(f"Generalist checkpoint not found at {p}")
        return None
    ckpt = torch.load(p, map_location=dev, weights_only=False)
    state = (
        ckpt["ema_model_state"]
        if isinstance(ckpt.get("ema_model_state"), dict)
        else ckpt["model_state"]
    )
    csm = np.asarray(ckpt["card_stats_matrix"], dtype=np.float32)
    gen = build_model_from_config(csm, ckpt["model_config"], state).to(dev)
    gen.load_state_dict_compat(state, zero_init_new_branches=False)
    gen.eval()
    return gen


def collect_lost_matches(
    model: torch.nn.Module,
    card_stats_matrix: np.ndarray,
    cfg: GhostReviewConfig,
    *,
    max_matches: int = 16,
    max_episodes: int = 64,
    deck_pool_name: str = "expanded",
    opp_depth: int = 0,
    seed_offset: int = 0,
    fl_runner: FirstLightBatchedPolicyOpponent | None = None,
    fl_catalog: FirstLightCatalogIndex | None = None,
    generalist_model: torch.nn.Module | None = None,
    vb: VectorBattle | None = None,
    num_envs: int | None = None,
    return_played: bool = False,
) -> tuple[list[LostMatchRecord], int] | list[LostMatchRecord]:
    """Play Specialist `A` against Everlight / Generalist B / SearchTeacher and capture losses."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(cfg.install, cfg.tables)
    stats = CardStatsTable(tbl)
    arena = default_arena(tbl)
    dev = torch.device(cfg.device)
    model = model.to(dev).eval()
    use_v32 = bool(getattr(model.config, "use_v32_obs", False))
    use_tower = bool(getattr(model.config, "use_tower_troop_obs", False) or use_v32)

    owns_fl = fl_runner is None
    if owns_fl:
        fl_runner, fl_catalog = _spawn_everlight_if_needed(cfg)
    if generalist_model is None:
        generalist_model = _load_generalist_model(cfg, dev)
    gen_v32 = (
        bool(getattr(generalist_model.config, "use_v32_obs", False))
        if generalist_model is not None
        else False
    )

    decks = get_deck_pool(deck_pool_name)
    rng = np.random.default_rng(int(cfg.seed) + int(seed_offset))
    records: list[LostMatchRecord] = []
    owns_vb = vb is None
    n_envs = (
        int(vb.observations.shape[0])
        if vb is not None
        else max(1, int(num_envs if num_envs is not None else cfg.collect_num_envs))
    )

    def _pick_opp_role() -> str:
        if cfg.opp_mode == "search_d0":
            return "search_d0"
        if cfg.opp_mode == "everlight":
            return "everlight" if fl_runner is not None else "search_d0"
        if cfg.opp_mode == "generalist_b":
            return "generalist_b" if generalist_model is not None else "search_d0"
        p_el = float(cfg.everlight_prob) if fl_runner is not None else 0.0
        p_gen = float(cfg.generalist_prob) if generalist_model is not None else 0.0
        r = float(rng.random())
        if r < p_el:
            return "everlight"
        if r < p_el + p_gen:
            return "generalist_b"
        return "search_d0"

    vb_local: VectorBattle | None = vb
    episodes_played = 0
    try:
        if vb_local is None:
            vb_local = VectorBattle(
                n_envs,
                max(1, min(int(cfg.threads), n_envs)),
                install=inst,
                tables=tbl,
                config=LadderConfig(
                    decision_ticks=int(cfg.decision_ticks),
                    level=int(cfg.level),
                    tower_level=int(cfg.tower_level),
                    max_ticks=int(cfg.max_ticks),
                    arena=arena,
                ),
                jvm_args=default_jvm_args(),
            )
            vb_local.set_autoreset(False)

        s = vb_local.schema
        encoder = ObsEncoder(
            s,
            vb_local.vocabulary,
            stats,
            enable_tower_troop_obs=use_tower or gen_v32,
            enable_v32_obs=use_v32 or gen_v32,
            seed=int(cfg.seed),
        )
        opp_teacher = SearchTeacher(
            depth=int(opp_depth), card_stats=stats, install=inst, tables=tbl
        ).bind(vb_local)

        try:
            tick_col = s.info["tick"]
            winner_col = s.info["winner"]
            fault_col = s.info["fault"]
            c0_col = s.info["crowns_0"]
            c1_col = s.info["crowns_1"]
            own_hp_indices = (
                s.header["own_king_hp"][0],
                s.header["own_left_hp"][0],
                s.header["own_right_hp"][0],
            )
            max_eps = max(1, int(max_episodes))
            episodes_started = 0
            a_wins = 0
            faults = 0
            t_start = time.perf_counter()

            while len(records) < max_matches and episodes_started < max_eps:
                wave_n = min(n_envs, max_eps - episodes_started)
                if wave_n <= 0:
                    break

                slot_done = np.array([i >= wave_n for i in range(n_envs)], dtype=bool)
                seeds: list[int] = []
                decks0_cards: list[list[str]] = []
                decks1_cards: list[list[str]] = []
                slots0_list: list[list[int]] = []
                slots1_list: list[list[int]] = []
                setup0_list: list[SideSetup] = []
                setup1_list: list[SideSetup] = []
                wave_opp_decks: list[DeckSpec] = []
                wave_ep_ids: list[int] = []

                for i in range(n_envs):
                    if i < wave_n:
                        ep_i = episodes_started
                        episodes_started += 1
                        opp_deck = decks[int(rng.integers(len(decks)))]
                        ep_seed = int(cfg.seed) + int(seed_offset) + ep_i * 41 + 3
                    else:
                        ep_i = -1
                        opp_deck = decks[0]
                        ep_seed = int(cfg.seed) + int(seed_offset) + 999_999 + i
                    wave_ep_ids.append(ep_i)
                    wave_opp_decks.append(opp_deck)
                    seeds.append(ep_seed)
                    decks0_cards.append(list(HOG_26_EQ.cards))
                    decks1_cards.append(list(opp_deck.cards))
                    slots0_list.append(list(HOG_26_EQ.slots))
                    slots1_list.append(list(opp_deck.slots))
                    setup0_list.append(SideSetup(towers=HOG_26_EQ.tower_troop))
                    setup1_list.append(SideSetup(towers=opp_deck.tower_troop))

                vb_local.reset(
                    seeds,
                    decks0_cards,
                    decks1_cards,
                    slots0=slots0_list,
                    slots1=slots1_list,
                    setup0=setup0_list,
                    setup1=setup1_list,
                )
                encoder.reset_trackers()
                hx_a = model.init_hidden(n_envs, dev)
                hx_gen = (
                    generalist_model.init_hidden(n_envs, dev)
                    if generalist_model is not None
                    else None
                )

                opp_roles: dict[int, str] = {}
                slot_sids: dict[int, str] = {}
                slot_adapters: dict[int, CrforgeToFirstLightAdapter] = {}
                slot_bufs: dict[int, dict[str, Any]] = {}

                for i in range(wave_n):
                    opp_deck = wave_opp_decks[i]
                    ep_i = wave_ep_ids[i]
                    ep_seed = seeds[i]
                    role = _pick_opp_role()
                    if (
                        role == "everlight"
                        and fl_runner is not None
                        and fl_catalog is not None
                    ):
                        try:
                            sid = f"gr_{seed_offset}_{ep_i}"
                            ad = CrforgeToFirstLightAdapter(
                                fl_catalog,
                                s,
                                vb_local.vocabulary,
                                seat=1,
                                own_deck=opp_deck.cards,
                                own_slots=opp_deck.slots,
                                enemy_deck=HOG_26_EQ.cards,
                                enemy_slots=HOG_26_EQ.slots,
                                own_tower_troop=opp_deck.tower_troop,
                                enemy_tower_troop=HOG_26_EQ.tower_troop,
                                episode_id=sid,
                                seed=ep_seed + 1,
                            )
                            fl_runner.start_session(
                                sid,
                                ad,
                                vb_local.observations[i, 1],
                                vb_local.masks[i, 1],
                            )
                            slot_sids[i] = sid
                            slot_adapters[i] = ad
                        except KeyError:
                            role = "search_d0"
                    opp_roles[i] = role
                    slot_bufs[i] = {
                        "opp_trace": {},
                        "ticks_hist": [],
                        "own_hp_hist": [],
                        "rows": [],
                        "acts": [],
                        "rews": [],
                        "dts": [],
                        "dones": [],
                        "valids": [],
                        "phis": [],
                        "obs_keys": None,
                    }

                try:
                    while not bool(np.all(slot_done)) and len(records) < max_matches:
                        active = [i for i in range(n_envs) if not slot_done[i]]
                        if not active:
                            break

                        eb0 = encoder.encode_batch(
                            vb_local.observations[active, 0],
                            vb_local.masks[active, 0],
                            opp_obs=vb_local.observations[active, 1],
                            opp_tier=2,
                            stream_ids=[i * 2 for i in active],
                        )
                        with torch.inference_mode():
                            dist0, _, _, nhx_a = _model_forward_step(
                                model,
                                eb0.to_torch(dev),
                                hx_a[:, active],
                                doctrine_frac=0.0,
                            )
                            hx_a[:, active] = nhx_a
                            a0_list = model.action_head.greedy(dist0).tolist()

                        actions_mat = np.full((n_envs, 2), ACTION_WAIT, dtype=np.int32)
                        fl_items: list[
                            tuple[str, CrforgeToFirstLightAdapter, np.ndarray, np.ndarray]
                        ] = []
                        fl_env_ids: list[int] = []
                        gen_envs: list[int] = []

                        for pos_i, i in enumerate(active):
                            a0 = int(a0_list[pos_i])
                            if not bool(vb_local.masks[i, 0, a0]):
                                a0 = ACTION_WAIT
                            actions_mat[i, 0] = a0

                            role = opp_roles[i]
                            if (
                                role == "everlight"
                                and fl_runner is not None
                                and i in slot_sids
                                and i in slot_adapters
                            ):
                                fl_items.append(
                                    (
                                        slot_sids[i],
                                        slot_adapters[i],
                                        vb_local.observations[i, 1],
                                        vb_local.masks[i, 1],
                                    )
                                )
                                fl_env_ids.append(i)
                            elif (
                                role == "generalist_b"
                                and generalist_model is not None
                                and hx_gen is not None
                            ):
                                gen_envs.append(i)
                            else:
                                a1 = int(
                                    opp_teacher(
                                        vb_local.observations[i, 1],
                                        vb_local.masks[i, 1],
                                        rng,
                                    )
                                )
                                actions_mat[i, 1] = (
                                    a1 if bool(vb_local.masks[i, 1, a1]) else ACTION_WAIT
                                )

                        if fl_items and fl_runner is not None:
                            fl_acts = fl_runner.step_batch(
                                fl_items, sample=bool(cfg.everlight_sample)
                            )
                            for i, act1 in zip(fl_env_ids, fl_acts, strict=True):
                                a1 = int(act1)
                                actions_mat[i, 1] = (
                                    a1 if bool(vb_local.masks[i, 1, a1]) else ACTION_WAIT
                                )

                        if (
                            gen_envs
                            and generalist_model is not None
                            and hx_gen is not None
                        ):
                            eb1 = encoder.encode_batch(
                                vb_local.observations[gen_envs, 1],
                                vb_local.masks[gen_envs, 1],
                                opp_obs=vb_local.observations[gen_envs, 0],
                                opp_tier=2,
                                stream_ids=[i * 2 + 1 for i in gen_envs],
                            )
                            with torch.inference_mode():
                                dist1, _, _, nhx_gen = _model_forward_step(
                                    generalist_model,
                                    eb1.to_torch(dev),
                                    hx_gen[:, gen_envs],
                                    doctrine_frac=0.0,
                                )
                                hx_gen[:, gen_envs] = nhx_gen
                                g_acts = generalist_model.action_head.greedy(dist1).tolist()
                            for i, act1 in zip(gen_envs, g_acts, strict=True):
                                a1 = int(act1)
                                actions_mat[i, 1] = (
                                    a1 if bool(vb_local.masks[i, 1, a1]) else ACTION_WAIT
                                )

                        pre_ticks: dict[int, int] = {}
                        pre_phi: dict[int, float] = {}
                        pre_valid: dict[int, bool] = {}
                        for pos_i, i in enumerate(active):
                            cur_tick = int(vb_local.infos[i, tick_col])
                            pre_ticks[i] = cur_tick
                            buf = slot_bufs[i]
                            row_d = _extract_batch_row_dict(eb0, pos_i, include_priv=True)
                            if buf["obs_keys"] is None:
                                buf["obs_keys"] = list(row_d.keys())
                            buf["rows"].append(row_d)
                            buf["opp_trace"][cur_tick] = int(actions_mat[i, 1])
                            buf["ticks_hist"].append(cur_tick)
                            buf["own_hp_hist"].append(
                                float(
                                    sum(
                                        int(vb_local.observations[i, 0, k])
                                        for k in own_hp_indices
                                    )
                                )
                            )
                            pre_phi[i] = float(
                                tower_hp_potential(
                                    s, vb_local.observations[i, 0], mode=cfg.potential_mode
                                )
                            )
                            pre_valid[i] = bool(vb_local.masks[i, 0, 1:].any())

                        vb_local.actions[:] = actions_mat
                        vb_local.step()

                        for i in active:
                            buf = slot_bufs[i]
                            done_i = bool(vb_local.dones[i])
                            fault_i = int(vb_local.infos[i, fault_col])
                            dt_i = max(1, int(vb_local.infos[i, tick_col]) - pre_ticks[i])
                            buf["acts"].append(int(actions_mat[i, 0]))
                            buf["rews"].append(float(vb_local.rewards[i, 0]))
                            buf["dts"].append(dt_i)
                            buf["dones"].append(1.0 if done_i else 0.0)
                            buf["valids"].append(pre_valid[i])
                            buf["phis"].append(pre_phi[i])

                            if done_i or fault_i != 0:
                                episodes_played += 1
                                slot_done[i] = True
                                old_sid = slot_sids.pop(i, None)
                                if old_sid is not None and fl_runner is not None:
                                    fl_runner.end_session(old_sid)
                                slot_adapters.pop(i, None)

                                if fault_i != 0:
                                    faults += 1
                                else:
                                    win_seat = int(vb_local.infos[i, winner_col])
                                    if win_seat == 0:
                                        a_wins += 1
                                    crown_diff = int(vb_local.infos[i, c0_col]) - int(
                                        vb_local.infos[i, c1_col]
                                    )
                                    if (win_seat == 1 or crown_diff < 0) and len(
                                        records
                                    ) < max_matches:
                                        # Export replay BEFORE any vb.reset_env on slot i
                                        replay_str = SnapshotManager.export_replay(vb_local, i)
                                        final_phi = float(
                                            tower_hp_potential(
                                                s,
                                                vb_local.observations[i, 0],
                                                mode=cfg.potential_mode,
                                            )
                                        )
                                        start_tick = _select_pre_blunder_tick(
                                            buf["ticks_hist"],
                                            buf["own_hp_hist"],
                                            cfg.pre_blunder_lead_ticks,
                                        )
                                        lost_chunks: list[dict[str, np.ndarray]] = []
                                        obs_keys = buf["obs_keys"]
                                        if (
                                            cfg.mine_contrastive_eq
                                            and obs_keys is not None
                                            and buf["rows"]
                                        ):
                                            ep_dict: dict[str, Any] = {
                                                "obs_keys": obs_keys,
                                                "actions": np.asarray(
                                                    buf["acts"], dtype=np.int64
                                                ),
                                                "rewards": np.asarray(
                                                    buf["rews"], dtype=np.float32
                                                ),
                                                "dt_ticks": np.asarray(
                                                    buf["dts"], dtype=np.int32
                                                ),
                                                "dones": np.asarray(
                                                    buf["dones"], dtype=np.float32
                                                ),
                                                "valid": np.asarray(buf["valids"], dtype=bool),
                                                "phi_hp": np.asarray(
                                                    buf["phis"], dtype=np.float32
                                                ),
                                                "sample_weight": np.full(
                                                    len(buf["acts"]),
                                                    float(cfg.negative_eq_sample_weight),
                                                    dtype=np.float32,
                                                ),
                                                "outcome_target": 0.0,
                                            }
                                            for k in obs_keys:
                                                ep_dict[k] = np.stack(
                                                    [r[k] for r in buf["rows"]], axis=0
                                                )
                                            all_lost = episode_to_v32_chunks(
                                                ep_dict,
                                                card_stats_matrix,
                                                seq_len=cfg.seq_len,
                                                burn_in=cfg.burn_in,
                                                gamma=cfg.gamma,
                                                decision_ticks=cfg.decision_ticks,
                                                has_priv=True,
                                                vocab_names=encoder.vocab_names,
                                                mine_contrastive_eq=True,
                                                lethal_eq_hp_threshold=cfg.lethal_eq_hp_threshold,
                                                wasteful_eq_hp_threshold=cfg.wasteful_eq_hp_threshold,
                                            )
                                            lost_chunks = []
                                            for ch in all_lost:
                                                if "contrastive_eq_sign" in ch and bool(
                                                    np.any(ch["contrastive_eq_sign"] < -0.5)
                                                ):
                                                    ch["sample_weight"] = np.where(
                                                        ch["contrastive_eq_sign"] < -0.5,
                                                        ch["sample_weight"],
                                                        np.float32(0.0),
                                                    )
                                                    lost_chunks.append(ch)
                                        records.append(
                                            LostMatchRecord(
                                                replay_json=replay_str,
                                                deck0=HOG_26_EQ,
                                                deck1=wave_opp_decks[i],
                                                opp_action_trace=buf["opp_trace"],
                                                start_tick=start_tick,
                                                orig_final_phi=final_phi,
                                                orig_crown_diff=crown_diff,
                                                orig_lost_chunks=lost_chunks,
                                            )
                                        )

                                if episodes_played % 16 == 0:
                                    elapsed_s = max(1e-3, time.perf_counter() - t_start)
                                    rate_m = float(episodes_played) * 60.0 / elapsed_s
                                    print(
                                        f"[GhostCollect] ep={episodes_played}/{max_eps} "
                                        f"lost={len(records)}/{max_matches} "
                                        f"a_wr={a_wins}/{episodes_played} faults={faults} "
                                        f"({rate_m:.1f} ep/min, {elapsed_s:.1f}s)",
                                        flush=True,
                                    )

                        if not bool(np.all(slot_done)) and len(records) < max_matches:
                            for i in range(n_envs):
                                if bool(vb_local.dones[i]):
                                    vb_local.reset_env(i, int(cfg.seed) + 900_000 + i)
                finally:
                    if fl_runner is not None:
                        for sid in list(slot_sids.values()):
                            fl_runner.end_session(sid)
                    slot_sids.clear()
                    slot_adapters.clear()

            if episodes_played > 0:
                elapsed_s = max(1e-3, time.perf_counter() - t_start)
                rate_m = float(episodes_played) * 60.0 / elapsed_s
                print(
                    f"[GhostCollect] ep={episodes_played}/{max_eps} "
                    f"lost={len(records)}/{max_matches} "
                    f"a_wr={a_wins}/{episodes_played} faults={faults} "
                    f"({rate_m:.1f} ep/min, {elapsed_s:.1f}s)",
                    flush=True,
                )
        finally:
            opp_teacher.close()
    finally:
        if owns_vb and vb_local is not None:
            vb_local.close()
        if owns_fl and fl_runner is not None:
            fl_runner.close()
    if return_played:
        return records, episodes_played
    return records


def ghost_review_match(
    record: LostMatchRecord,
    model: torch.nn.Module,
    cfg: GhostReviewConfig,
    *,
    vb_ghosts: VectorBattle | None = None,
    encoder: ObsEncoder | None = None,
    opp_fallback: SearchTeacher | None = None,
    search_policy: RolloutSearchPolicy | None = None,
    fl_runner: FirstLightBatchedPolicyOpponent | None = None,
    fl_catalog: FirstLightCatalogIndex | None = None,
    generalist_model: torch.nn.Module | None = None,
) -> tuple[list[dict[str, np.ndarray]], GhostReviewStats]:
    """Run `cfg.num_ghosts` counterfactual branches on one lost match and mine winning chunks."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(cfg.install, cfg.tables)
    arena = default_arena(tbl)
    n_ghosts = max(1, int(cfg.num_ghosts))
    dev = torch.device(cfg.device)
    model = model.to(dev).eval()
    use_v32 = bool(getattr(model.config, "use_v32_obs", False))
    use_tower = bool(getattr(model.config, "use_tower_troop_obs", False) or use_v32)

    owns_vb = vb_ghosts is None
    owns_fallback = opp_fallback is None
    owns_search = (
        search_policy is None
        and cfg.use_search_ghosts
        and len(cfg.search_ghost_indices) > 0
    )

    if vb_ghosts is None:
        vb_ghosts = VectorBattle(
            n_ghosts,
            max(1, min(int(cfg.threads), n_ghosts)),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=int(cfg.decision_ticks),
                level=int(cfg.level),
                tower_level=int(cfg.tower_level),
                max_ticks=int(cfg.max_ticks),
                arena=arena,
            ),
            jvm_args=default_jvm_args(),
        )
        vb_ghosts.set_autoreset(False)

    stats_tbl = CardStatsTable(tbl)
    if encoder is None:
        encoder = ObsEncoder(
            vb_ghosts.schema,
            vb_ghosts.vocabulary,
            stats_tbl,
            enable_tower_troop_obs=use_tower,
            enable_v32_obs=use_v32,
            seed=int(cfg.seed),
        )
    if opp_fallback is None:
        opp_fallback = SearchTeacher(
            depth=0, card_stats=stats_tbl, install=inst, tables=tbl
        ).bind(vb_ghosts)
    if owns_search:
        scfg = RolloutSearchConfig(
            num_worlds=max(1, int(cfg.search_num_worlds)),
            num_candidates=max(2, int(cfg.search_num_candidates)),
            doctrine_frac=float(cfg.doctrine_fracs[0]) if cfg.doctrine_fracs else 0.25,
            scratch_threads=max(1, min(int(cfg.threads), 4)),
        )
        search_policy = RolloutSearchPolicy(
            model, config=scfg, device=dev, install=inst, tables_dir=tbl
        ).bind(vb_ghosts)

    try:
        s = vb_ghosts.schema
        # Reset slots first so decks/setups are cleanly registered, then resync from replay
        vb_ghosts.reset(
            [int(cfg.seed) + g + 1 for g in range(n_ghosts)],
            [list(record.deck0.cards)] * n_ghosts,
            [list(record.deck1.cards)] * n_ghosts,
            slots0=[list(record.deck0.slots)] * n_ghosts,
            slots1=[list(record.deck1.slots)] * n_ghosts,
            setup0=[SideSetup(towers=record.deck0.tower_troop)] * n_ghosts,
            setup1=[SideSetup(towers=record.deck1.tower_troop)] * n_ghosts,
        )
        SnapshotManager.resync_batch_from_replays(
            vb_ghosts,
            list(range(n_ghosts)),
            [record.replay_json] * n_ghosts,
            [int(record.start_tick)] * n_ghosts,
        )
        encoder.reset_trackers()
        if search_policy is not None:
            search_policy.reset_state()

        vocab_list = list(vb_ghosts.vocabulary)
        cannon_vid = vocab_list.index("Cannon") if "Cannon" in vocab_list else -1
        is_eq_lut = build_is_eq_lut(encoder.vocab_names, len(encoder.card_stats_matrix))

        tick_col = s.info["tick"]
        winner_col = s.info["winner"]
        fault_col = s.info["fault"]
        c0_col = s.info["crowns_0"]
        c1_col = s.info["crowns_1"]
        hand_card_idx = np.asarray(s.header["hand_card"], dtype=np.int64)

        rng = np.random.default_rng(int(cfg.seed) + int(record.start_tick))
        hx_all = model.init_hidden(n_ghosts, dev)
        search_set = set(cfg.search_ghost_indices) if cfg.use_search_ghosts else set()
        use_live_el = (
            cfg.ghost_opp_mode == "adaptive_everlight"
            and fl_runner is not None
            and fl_catalog is not None
        )
        use_live_gen = (
            not use_live_el
            and cfg.ghost_opp_mode in ("adaptive_everlight", "adaptive_generalist")
            and generalist_model is not None
        )
        hx_gen_g = (
            generalist_model.init_hidden(n_ghosts, dev)
            if (use_live_gen and generalist_model is not None)
            else None
        )
        opp_fl_sids: dict[int, str] = {}
        opp_fl_adapters: dict[int, CrforgeToFirstLightAdapter] = {}
        if use_live_el and fl_runner is not None and fl_catalog is not None:
            for g in range(n_ghosts):
                sid_g = f"gr_opp_w{cfg.worker_id}_{record.start_tick}_{g}"
                try:
                    ad_g = CrforgeToFirstLightAdapter(
                        fl_catalog,
                        s,
                        vb_ghosts.vocabulary,
                        seat=1,
                        own_deck=record.deck1.cards,
                        own_slots=record.deck1.slots,
                        enemy_deck=record.deck0.cards,
                        enemy_slots=record.deck0.slots,
                        own_tower_troop=record.deck1.tower_troop,
                        enemy_tower_troop=record.deck0.tower_troop,
                        episode_id=sid_g,
                        seed=int(cfg.seed) + g + 1,
                    )
                    fl_runner.start_session(
                        sid_g,
                        ad_g,
                        vb_ghosts.observations[g, 1],
                        vb_ghosts.masks[g, 1],
                    )
                    opp_fl_sids[g] = sid_g
                    opp_fl_adapters[g] = ad_g
                except KeyError:
                    pass

        bufs: list[dict[str, Any]] = [
            {
                "rows": [],
                "actions": [],
                "rewards": [],
                "dt_ticks": [],
                "dones": [],
                "valid": [],
                "phi_hp": [],
                "obs_keys": None,
                "cannons": 0,
                "high_cannons": 0,
                "lethal_eq_opps": 0,
                "lethal_eq_hits": 0,
            }
            for _ in range(n_ghosts)
        ]

        done_flags = np.array([bool(vb_ghosts.dones[g]) for g in range(n_ghosts)], dtype=bool)
        term_fault = [0] * n_ghosts
        term_win = [0] * n_ghosts
        term_cd = [0] * n_ghosts
        term_phi = [0.0] * n_ghosts

        while not bool(np.all(done_flags)):
            active = [g for g in range(n_ghosts) if not done_flags[g]]
            if not active:
                break

            eb = encoder.encode_batch(
                vb_ghosts.observations[active, 0],
                vb_ghosts.masks[active, 0],
                opp_obs=vb_ghosts.observations[active, 1],
                opp_tier=2,
                stream_ids=active,
            )

            actions_mat = np.full((n_ghosts, 2), ACTION_WAIT, dtype=np.int32)
            pre_ticks = vb_ghosts.infos[:, tick_col].copy()
            pre_phi: dict[int, float] = {}
            pre_valid: dict[int, bool] = {}

            # Batch non-search ghosts into ONE forward pass per step
            eb_t_all = eb.to_torch(dev)
            non_search_pairs = [
                (idx_a, g)
                for idx_a, g in enumerate(active)
                if g not in search_set or search_policy is None
            ]
            batched_actions: dict[int, int] = {}
            if non_search_pairs:
                ns_idx = [p[0] for p in non_search_pairs]
                ns_g = [p[1] for p in non_search_pairs]
                sub_t = {
                    k: v[ns_idx]
                    for k, v in eb_t_all.items()
                    if isinstance(v, torch.Tensor)
                }
                with torch.inference_mode():
                    dist_b, _, _, nhx_b = _model_forward_step(
                        model,
                        sub_t,
                        hx_all[:, ns_g],
                        doctrine_frac=0.0,
                    )
                    hx_all[:, ns_g] = nhx_b
                    doc_scales = torch.tensor(
                        [
                            float(cfg.doctrine_fracs[g % len(cfg.doctrine_fracs)])
                            for g in ns_g
                        ],
                        device=dev,
                        dtype=torch.float32,
                    )
                    if isinstance(model, EntitySpatialZ2Net) and bool((doc_scales != 0.0).any()):
                        doc_prior = compute_doctrine_prior(
                            sub_t, model.card_encoder.card_stats, model._doctrine_config
                        )
                        dist_b.tile_logits = (
                            dist_b.tile_logits.float() + doc_scales.view(-1, 1, 1) * doc_prior
                        )
                    greedy_b = model.action_head.greedy(dist_b).tolist()
                    temps = [
                        float(cfg.ghost_temperatures[g % len(cfg.ghost_temperatures)])
                        for g in ns_g
                    ]
                    if any(t > 0.0 for t in temps):
                        for pos_i, (g, t_val) in enumerate(zip(ns_g, temps, strict=True)):
                            if t_val <= 0.0:
                                batched_actions[g] = int(greedy_b[pos_i])
                            else:
                                single_dist = type(dist_b)(
                                    type_logits=dist_b.type_logits[pos_i : pos_i + 1],
                                    slot_logits=dist_b.slot_logits[pos_i : pos_i + 1],
                                    tile_logits=dist_b.tile_logits[pos_i : pos_i + 1],
                                    type_mask=dist_b.type_mask[pos_i : pos_i + 1],
                                    slot_mask=dist_b.slot_mask[pos_i : pos_i + 1],
                                    tile_mask=dist_b.tile_mask[pos_i : pos_i + 1],
                                )
                                a_s, _, _ = model.action_head.sample(
                                    single_dist, temperature=t_val
                                )
                                batched_actions[g] = int(a_s.item())
                    else:
                        for pos_i, g in enumerate(ns_g):
                            batched_actions[g] = int(greedy_b[pos_i])

            opp_batched_actions: dict[int, int] = {}
            if use_live_el and fl_runner is not None:
                el_items_g: list[
                    tuple[str, CrforgeToFirstLightAdapter, np.ndarray, np.ndarray]
                ] = []
                el_gs: list[int] = []
                for g in active:
                    if g in opp_fl_sids and g in opp_fl_adapters:
                        el_items_g.append(
                            (
                                opp_fl_sids[g],
                                opp_fl_adapters[g],
                                vb_ghosts.observations[g, 1],
                                vb_ghosts.masks[g, 1],
                            )
                        )
                        el_gs.append(g)
                if el_items_g:
                    el_acts_g = fl_runner.step_batch(el_items_g, sample=False)
                    for g, act1 in zip(el_gs, el_acts_g, strict=True):
                        opp_batched_actions[g] = int(act1)
            elif use_live_gen and generalist_model is not None and hx_gen_g is not None:
                eb1_g = encoder.encode_batch(
                    vb_ghosts.observations[active, 1],
                    vb_ghosts.masks[active, 1],
                    opp_obs=vb_ghosts.observations[active, 0],
                    opp_tier=2,
                    stream_ids=[n_ghosts + g for g in active],
                )
                with torch.inference_mode():
                    dist1_g, _, _, nhx_gen_g = _model_forward_step(
                        generalist_model,
                        eb1_g.to_torch(dev),
                        hx_gen_g[:, active],
                        doctrine_frac=0.0,
                    )
                    hx_gen_g[:, active] = nhx_gen_g
                    gen_acts_g = generalist_model.action_head.greedy(dist1_g).tolist()
                for g, act1 in zip(active, gen_acts_g, strict=True):
                    opp_batched_actions[g] = int(act1)

            for idx_a, g in enumerate(active):
                row_d = _extract_batch_row_dict(eb, idx_a, include_priv=True)
                if bufs[g]["obs_keys"] is None:
                    bufs[g]["obs_keys"] = list(row_d.keys())
                bufs[g]["rows"].append(row_d)

                cur_obs = vb_ghosts.observations[g, 0]
                cur_mask = vb_ghosts.masks[g, 0]
                pre_phi[g] = float(tower_hp_potential(s, cur_obs, mode=cfg.potential_mode))
                pre_valid[g] = bool(cur_mask[1:].any())

                if g in search_set and search_policy is not None:
                    a0 = int(search_policy.act_with_vb(vb_ghosts, g, 0, rng))
                else:
                    a0 = int(batched_actions[g])
                if not bool(cur_mask[a0]):
                    a0 = ACTION_WAIT

                # Track Cannon anti-EQ & lethal EQ conversion telemetry on played actions
                if ACTION_PLAY_CARD <= a0 < FIRST_ABILITY_ACTION:
                    sl, tile = divmod(a0 - ACTION_PLAY_CARD, NUM_TILES)
                    card_cid = int(cur_obs[hand_card_idx[sl]])
                    if card_cid == cannon_vid and cannon_vid >= 0:
                        row_idx = tile // ARENA_COLS
                        bufs[g]["cannons"] += 1
                        if row_idx >= int(cfg.anti_eq_cannon_min_row):
                            bufs[g]["high_cannons"] += 1

                    # Check if a lethal enemy Princess EQ window existed on this step
                    en_l_hp = float(eb.global_scalars[idx_a, 15])
                    en_r_hp = float(eb.global_scalars[idx_a, 16])
                    has_lethal_win = (0.0 < en_l_hp <= cfg.lethal_eq_hp_threshold) or (
                        0.0 < en_r_hp <= cfg.lethal_eq_hp_threshold
                    )
                    eq_in_hand = any(
                        bool(is_eq_lut[int(eb.hand_ids[idx_a, h_sl])])
                        and bool(eb.slot_mask[idx_a, h_sl])
                        for h_sl in range(HAND_SLOTS)
                    )
                    if has_lethal_win and eq_in_hand:
                        bufs[g]["lethal_eq_opps"] += 1
                        if bool(is_eq_lut[int(eb.hand_ids[idx_a, sl])]):
                            bufs[g]["lethal_eq_hits"] += 1

                # Reactive opponent (Everlight/Generalist B) or frozen trace + SearchTeacher(d=0)
                if g in opp_batched_actions:
                    rec_a1 = int(opp_batched_actions[g])
                    a1 = rec_a1 if bool(vb_ghosts.masks[g, 1, rec_a1]) else ACTION_WAIT
                else:
                    cur_tick = int(vb_ghosts.infos[g, tick_col])
                    rec_a1 = record.opp_action_trace.get(cur_tick)
                    if rec_a1 is not None and bool(vb_ghosts.masks[g, 1, int(rec_a1)]):
                        a1 = int(rec_a1)
                    else:
                        a1 = int(
                            opp_fallback(
                                vb_ghosts.observations[g, 1], vb_ghosts.masks[g, 1], rng
                            )
                        )
                        if not bool(vb_ghosts.masks[g, 1, a1]):
                            a1 = ACTION_WAIT

                actions_mat[g, 0] = a0
                actions_mat[g, 1] = a1

            vb_ghosts.actions[:] = actions_mat
            vb_ghosts.step()

            for g in active:
                done_g = bool(vb_ghosts.dones[g])
                fault_g = int(vb_ghosts.infos[g, fault_col])
                dt_g = max(1, int(vb_ghosts.infos[g, tick_col]) - int(pre_ticks[g]))
                bufs[g]["actions"].append(int(actions_mat[g, 0]))
                bufs[g]["rewards"].append(float(vb_ghosts.rewards[g, 0]))
                bufs[g]["dt_ticks"].append(dt_g)
                bufs[g]["dones"].append(1.0 if done_g else 0.0)
                bufs[g]["valid"].append(pre_valid[g])
                bufs[g]["phi_hp"].append(pre_phi[g])
                if done_g or fault_g != 0:
                    term_fault[g] = fault_g
                    term_win[g] = 1 if int(vb_ghosts.infos[g, winner_col]) == 0 else 0
                    term_cd[g] = int(vb_ghosts.infos[g, c0_col]) - int(
                        vb_ghosts.infos[g, c1_col]
                    )
                    term_phi[g] = float(
                        tower_hp_potential(
                            s, vb_ghosts.observations[g, 0], mode=cfg.potential_mode
                        )
                    )
                    old_opp_sid = opp_fl_sids.pop(g, None)
                    if old_opp_sid is not None and fl_runner is not None:
                        fl_runner.end_session(old_opp_sid)
                    opp_fl_adapters.pop(g, None)
                    done_flags[g] = True

            if not bool(np.all(done_flags)):
                for g in range(n_ghosts):
                    if bool(vb_ghosts.dones[g]):
                        vb_ghosts.reset_env(g, int(cfg.seed) + 800_000 + g)

        # Score each ghost and distill winning or phi-improved counterfactual trajectories
        best_g: int | None = None
        best_key = (-1, -999, -1e9)
        faults = 0
        cf_wins = 0
        total_cannons = 0
        high_cannons = 0
        lethal_opps = 0
        lethal_hits = 0

        for g in range(n_ghosts):
            if term_fault[g] != 0:
                faults += 1
                continue
            win_g = term_win[g]
            cd_g = term_cd[g]
            phi_g = term_phi[g]
            cf_wins += win_g
            total_cannons += bufs[g]["cannons"]
            high_cannons += bufs[g]["high_cannons"]
            lethal_opps += bufs[g]["lethal_eq_opps"]
            lethal_hits += bufs[g]["lethal_eq_hits"]

            key = (win_g, cd_g, phi_g)
            if key > best_key:
                best_key = key
                best_g = g

        saved_chunks: list[dict[str, np.ndarray]] = []
        improved = False
        phi_gain = 0.0
        if best_g is not None:
            best_win, best_cd, best_phi = best_key
            phi_gain = float(best_phi - record.orig_final_phi)
            improved = (
                (best_win == 1)
                if bool(cfg.require_win)
                else ((best_win == 1) or (phi_gain >= float(cfg.min_phi_improvement)))
            )
            if improved and bufs[best_g]["rows"]:
                buf = bufs[best_g]
                ep_dict: dict[str, Any] = {
                    "obs_keys": buf["obs_keys"],
                    "actions": np.asarray(buf["actions"], dtype=np.int64),
                    "rewards": np.asarray(buf["rewards"], dtype=np.float32),
                    "dt_ticks": np.asarray(buf["dt_ticks"], dtype=np.int32),
                    "dones": np.asarray(buf["dones"], dtype=np.float32),
                    "valid": np.asarray(buf["valid"], dtype=bool),
                    "phi_hp": np.asarray(buf["phi_hp"], dtype=np.float32),
                    "sample_weight": np.full(
                        len(buf["actions"]), float(cfg.ghost_sample_weight), dtype=np.float32
                    ),
                    "outcome_target": 1.0 if best_win == 1 else (0.0 if best_cd < 0 else 0.5),
                }
                for k in buf["obs_keys"]:
                    ep_dict[k] = np.stack([r[k] for r in buf["rows"]], axis=0)
                saved_chunks.extend(
                    episode_to_v32_chunks(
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
                )

        # Include mined negative healthy-tower EQ chunks from the original lost match
        if cfg.mine_contrastive_eq and record.orig_lost_chunks:
            saved_chunks.extend(record.orig_lost_chunks)

        ceq_pos = sum(
            int(np.sum(ch["contrastive_eq_sign"] > 0.5))
            for ch in saved_chunks
            if "contrastive_eq_sign" in ch
        )
        ceq_neg = sum(
            int(np.sum(ch["contrastive_eq_sign"] < -0.5))
            for ch in saved_chunks
            if "contrastive_eq_sign" in ch
        )
        match_stats = GhostReviewStats(
            matches_reviewed=1,
            ghosts_per_match=n_ghosts,
            counterfactual_wins=cf_wins,
            counterfactual_win_rate=float(cf_wins) / float(n_ghosts),
            improved_matches=1 if improved else 0,
            mean_phi_gain=phi_gain,
            total_cannons=total_cannons,
            high_anti_eq_cannons=high_cannons,
            high_anti_eq_cannon_rate=(
                float(high_cannons) / float(total_cannons) if total_cannons > 0 else 0.0
            ),
            lethal_eq_opportunities=lethal_opps,
            lethal_eq_conversions=lethal_hits,
            ot_lethal_eq_rate=(
                float(lethal_hits) / float(lethal_opps) if lethal_opps > 0 else 0.0
            ),
            contrastive_eq_pos=ceq_pos,
            contrastive_eq_neg=ceq_neg,
            chunks_saved=len(saved_chunks),
            faults=faults,
        )
        return saved_chunks, match_stats
    finally:
        if fl_runner is not None:
            for sid_g in list(opp_fl_sids.values()):
                fl_runner.end_session(sid_g)
        opp_fl_sids.clear()
        opp_fl_adapters.clear()
        if owns_search and search_policy is not None:
            search_policy.close()
        if owns_fallback and opp_fallback is not None:
            opp_fallback.close()
        if owns_vb and vb_ghosts is not None:
            vb_ghosts.close()


def run_ghost_review(
    ckpt_in: str | Path,
    out_dir: str | Path,
    cfg: GhostReviewConfig,
    *,
    records: Sequence[LostMatchRecord] | None = None,
    max_matches: int = 16,
    max_episodes: int = 64,
    deck_pool_name: str = "expanded",
) -> tuple[Path | None, GhostReviewStats]:
    """Run 8x Ghost Review across lost matches and save `v3.2` counterfactual shard(s)."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(cfg.install, cfg.tables)
    stats_tbl = CardStatsTable(tbl)
    arena = default_arena(tbl)
    dev = torch.device(cfg.device)
    if dev.type == "cuda":
        torch.cuda.set_device(0 if dev.index is None else dev.index)
    if int(cfg.worker_id) >= 0:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    ckpt = torch.load(Path(ckpt_in).expanduser().resolve(), map_location=dev, weights_only=False)
    state = (
        ckpt["ema_model_state"]
        if isinstance(ckpt.get("ema_model_state"), dict)
        else ckpt["model_state"]
    )

    fl_runner: FirstLightBatchedPolicyOpponent | None = None
    fl_catalog: FirstLightCatalogIndex | None = None
    if records is None or cfg.ghost_opp_mode == "adaptive_everlight":
        need_el_spawn = (
            cfg.opp_mode in ("everlight", "mixed")
            or cfg.ghost_opp_mode == "adaptive_everlight"
        )
        if need_el_spawn:
            orig_opp_mode = cfg.opp_mode
            if orig_opp_mode not in ("everlight", "mixed"):
                cfg.opp_mode = "mixed"
            fl_runner, fl_catalog = _spawn_everlight_if_needed(cfg)
            cfg.opp_mode = orig_opp_mode

    try:
        if "card_stats_matrix" in ckpt:
            card_stats_matrix = np.asarray(ckpt["card_stats_matrix"], dtype=np.float32)
        else:
            with VectorBattle(
                1, 1, install=inst, tables=tbl, jvm_args=default_jvm_args()
            ) as vb_tmp:
                card_stats_matrix = stats_tbl.build_vocab_matrix(vb_tmp.vocabulary)

        model = build_model_from_config(card_stats_matrix, ckpt["model_config"], state).to(dev)
        model.load_state_dict_compat(state, zero_init_new_branches=False)
        model.eval()
        need_gen = (
            records is None and cfg.opp_mode in ("generalist_b", "mixed")
        ) or cfg.ghost_opp_mode in ("adaptive_everlight", "adaptive_generalist")
        generalist_model = _load_generalist_model(cfg, dev) if need_gen else None

        out_path = Path(out_dir).expanduser().resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        hf_repo_id = (cfg.hf_repo_id or os.environ.get("HF_REPO_ID", "")).strip()
        hf_prefix = cfg.hf_shard_prefix.strip("/")
        use_hf = bool(hf_repo_id and hf_prefix and hf_token)

        worker_id = int(cfg.worker_id)
        eff_seed = int(cfg.seed) + (worker_id * 100_003 if worker_id >= 0 else 0)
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

        matches_per_shard = max(1, int(cfg.matches_per_shard))
        resumed_matches = (
            min(max_matches, start_shard_idx * matches_per_shard)
            if (records is None and cfg.resume)
            else 0
        )
        agg = GhostReviewStats(ghosts_per_match=int(cfg.num_ghosts))
        stats_name = (
            f"ghost_review_stats_w{worker_id}.json"
            if worker_id >= 0
            else "ghost_review_stats.json"
        )
        stats_path = out_path / stats_name

        if records is None and cfg.resume and resumed_matches >= max_matches:
            print(
                f"[GhostReview] Resume found {start_shard_idx} shard(s) covering "
                f"{resumed_matches}/{max_matches} matches; nothing left to review.",
                flush=True,
            )
            stats_path.write_text(json.dumps(agg.to_dict(), indent=2), encoding="utf-8")
            existing = sorted(p for p in out_path.glob("ghost_shard_*.pt*") if p.is_file())
            return (existing[-1] if existing else None), agg

        n_ghosts = max(1, int(cfg.num_ghosts))
        use_v32 = bool(getattr(model.config, "use_v32_obs", False))
        use_tower = bool(getattr(model.config, "use_tower_troop_obs", False) or use_v32)
        ext = ".pt.gz" if cfg.compress else ".pt"
        next_shard_idx = start_shard_idx
        last_shard_path: Path | None = None
        phi_gains: list[float] = []
        t_start = time.perf_counter()

        def _flush_ghost_chunks(
            buf_chunks: list[dict[str, np.ndarray]], *, single_legacy: bool = False
        ) -> None:
            nonlocal next_shard_idx, last_shard_path
            if not buf_chunks:
                return
            if single_legacy and not cfg.compress and not use_hf and next_shard_idx == 0:
                sp = out_path / "ghost_review_shard.pt"
            elif worker_id >= 0:
                sp = out_path / f"ghost_shard_w{worker_id}_{next_shard_idx:04d}{ext}"
            else:
                sp = out_path / f"ghost_shard_{next_shard_idx:04d}{ext}"
            next_shard_idx += 1
            meta = {
                "encoder_version": ENCODER_VERSION_V32,
                "source": "ghost_review_8x",
                "seq_len": int(cfg.seq_len),
                "burn_in": int(cfg.burn_in),
                "num_chunks": len(buf_chunks),
                "card_stats_matrix": card_stats_matrix,
            }
            save_v32_shard(
                pack_v32_shard(buf_chunks, metadata=meta), sp, compress=bool(cfg.compress)
            )
            last_shard_path = sp
            agg.chunks_saved += len(buf_chunks)
            print(
                f"[GhostReview] Saved {sp.name} ({len(buf_chunks)} chunks, "
                f"matches={agg.matches_reviewed}, {time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )
            if use_hf:
                remote_p = _upload_file_to_hf(
                    sp,
                    repo_id=hf_repo_id,
                    remote_prefix=hf_prefix,
                    token=hf_token,
                    commit_message=f"Upload 8x Ghost Review {sp.name}",
                )
                print(f"[GhostReview] Uploaded hf://{hf_repo_id}/{remote_p}", flush=True)
                if cfg.delete_after_upload and sp.is_file():
                    sp.unlink()

        with VectorBattle(
            n_ghosts,
            max(1, min(int(cfg.threads), n_ghosts)),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=int(cfg.decision_ticks),
                level=int(cfg.level),
                tower_level=int(cfg.tower_level),
                max_ticks=int(cfg.max_ticks),
                arena=arena,
            ),
            jvm_args=default_jvm_args(),
        ) as vb_g:
            vb_g.set_autoreset(False)
            encoder = ObsEncoder(
                vb_g.schema,
                vb_g.vocabulary,
                stats_tbl,
                enable_tower_troop_obs=use_tower,
                enable_v32_obs=use_v32,
                seed=int(cfg.seed),
            )
            opp_fb = SearchTeacher(
                depth=0, card_stats=stats_tbl, install=inst, tables=tbl
            ).bind(vb_g)
            search_pol: RolloutSearchPolicy | None = None
            if cfg.use_search_ghosts and cfg.search_ghost_indices:
                scfg = RolloutSearchConfig(
                    num_worlds=max(1, int(cfg.search_num_worlds)),
                    num_candidates=max(2, int(cfg.search_num_candidates)),
                    doctrine_frac=float(cfg.doctrine_fracs[0]) if cfg.doctrine_fracs else 0.25,
                    scratch_threads=max(1, min(int(cfg.threads), 4)),
                )
                search_pol = RolloutSearchPolicy(
                    model, config=scfg, device=dev, install=inst, tables_dir=tbl
                ).bind(vb_g)

            def _review_wave(wave_recs: Sequence[LostMatchRecord], *, single_legacy: bool) -> None:
                wave_chunks: list[dict[str, np.ndarray]] = []
                for rec in wave_recs:
                    ch, st = ghost_review_match(
                        rec,
                        model,
                        cfg,
                        vb_ghosts=vb_g,
                        encoder=encoder,
                        opp_fallback=opp_fb,
                        search_policy=search_pol,
                        fl_runner=fl_runner,
                        fl_catalog=fl_catalog,
                        generalist_model=generalist_model,
                    )
                    wave_chunks.extend(ch)
                    agg.matches_reviewed += st.matches_reviewed
                    agg.counterfactual_wins += st.counterfactual_wins
                    agg.improved_matches += st.improved_matches
                    phi_gains.append(st.mean_phi_gain)
                    agg.total_cannons += st.total_cannons
                    agg.high_anti_eq_cannons += st.high_anti_eq_cannons
                    agg.lethal_eq_opportunities += st.lethal_eq_opportunities
                    agg.lethal_eq_conversions += st.lethal_eq_conversions
                    agg.contrastive_eq_pos += st.contrastive_eq_pos
                    agg.contrastive_eq_neg += st.contrastive_eq_neg
                    agg.faults += st.faults
                    if agg.matches_reviewed % 10 == 0 or agg.matches_reviewed == max_matches:
                        cf_wr = float(agg.counterfactual_wins) / float(
                            max(1, agg.matches_reviewed) * n_ghosts
                        )
                        hi_c = (
                            float(agg.high_anti_eq_cannons) / float(agg.total_cannons)
                            if agg.total_cannons > 0
                            else 0.0
                        )
                        ot_eq = (
                            float(agg.lethal_eq_conversions) / float(agg.lethal_eq_opportunities)
                            if agg.lethal_eq_opportunities > 0
                            else 0.0
                        )
                        print(
                            f"[GhostReview] reviewed={agg.matches_reviewed}/{max_matches} "
                            f"cf_wr={cf_wr:.1%} "
                            f"improved={agg.improved_matches}/{agg.matches_reviewed} "
                            f"hi_cannon={hi_c:.1%} ot_eq={ot_eq:.1%} "
                            f"({time.perf_counter() - t_start:.1f}s)",
                            flush=True,
                        )
                _flush_ghost_chunks(wave_chunks, single_legacy=single_legacy)

            try:
                if records is not None:
                    single_legacy = len(records) <= matches_per_shard
                    for start_i in range(0, len(records), matches_per_shard):
                        _review_wave(
                            records[start_i : start_i + matches_per_shard],
                            single_legacy=single_legacy,
                        )
                else:
                    matches_remaining = max(0, int(max_matches) - resumed_matches)
                    if resumed_matches > 0:
                        episodes_remaining = max(
                            1,
                            int(
                                np.ceil(
                                    int(max_episodes)
                                    * matches_remaining
                                    / max(1, int(max_matches))
                                )
                            ),
                        )
                    else:
                        episodes_remaining = max(1, int(max_episodes))
                    wave_idx = start_shard_idx
                    while matches_remaining > 0 and episodes_remaining > 0:
                        w_matches = min(matches_per_shard, matches_remaining)
                        ratio_eps = int(
                            np.ceil(episodes_remaining * w_matches / max(1, matches_remaining))
                        )
                        w_eps = min(episodes_remaining, max(w_matches * 4, ratio_eps))
                        collect_out = collect_lost_matches(
                            model,
                            card_stats_matrix,
                            cfg,
                            max_matches=w_matches,
                            max_episodes=w_eps,
                            deck_pool_name=deck_pool_name,
                            seed_offset=(eff_seed - int(cfg.seed)) + wave_idx * 10007,
                            fl_runner=fl_runner,
                            fl_catalog=fl_catalog,
                            generalist_model=generalist_model,
                            vb=vb_g,
                            return_played=True,
                        )
                        assert isinstance(collect_out, tuple)
                        wave_recs, played_eps = collect_out
                        episodes_remaining -= max(1, played_eps)
                        if not wave_recs:
                            wave_idx += 1
                            continue
                        _review_wave(wave_recs, single_legacy=False)
                        matches_remaining -= len(wave_recs)
                        wave_idx += 1
            finally:
                if search_pol is not None:
                    search_pol.close()
                opp_fb.close()

        n_m = max(1, agg.matches_reviewed)
        agg.counterfactual_win_rate = float(agg.counterfactual_wins) / float(n_m * n_ghosts)
        agg.mean_phi_gain = float(np.mean(phi_gains)) if phi_gains else 0.0
        agg.high_anti_eq_cannon_rate = (
            float(agg.high_anti_eq_cannons) / float(agg.total_cannons)
            if agg.total_cannons > 0
            else 0.0
        )
        agg.ot_lethal_eq_rate = (
            float(agg.lethal_eq_conversions) / float(agg.lethal_eq_opportunities)
            if agg.lethal_eq_opportunities > 0
            else 0.0
        )

        stats_path.write_text(json.dumps(agg.to_dict(), indent=2), encoding="utf-8")
        if use_hf:
            _upload_file_to_hf(
                stats_path,
                repo_id=hf_repo_id,
                remote_prefix=hf_prefix,
                token=hf_token,
                commit_message="Upload 8x Ghost Review stats",
            )
        return last_shard_path, agg
    finally:
        if fl_runner is not None:
            fl_runner.close()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Self-generated 8x Counterfactual Ghost Review")
    parser.add_argument("--ckpt-in", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-matches", type=int, default=16)
    parser.add_argument("--max-episodes", type=int, default=64)
    parser.add_argument("--deck-pool", choices=["core", "expanded"], default="expanded")
    parser.add_argument("--num-ghosts", type=int, default=None)
    parser.add_argument(
        "--opp-mode",
        choices=["everlight", "search_d0", "generalist_b", "mixed"],
        default=None,
    )
    parser.add_argument(
        "--ghost-opp-mode",
        choices=["adaptive_everlight", "adaptive_generalist", "frozen_trace"],
        default=None,
    )
    parser.add_argument(
        "--require-win", dest="require_win", action="store_true", default=None
    )
    parser.add_argument(
        "--no-require-win", dest="require_win", action="store_false"
    )
    parser.add_argument("--generalist-ckpt", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--everlight-device", default=None)
    parser.add_argument(
        "--everlight-sample", dest="everlight_sample", action="store_true", default=None
    )
    parser.add_argument(
        "--no-everlight-sample", dest="everlight_sample", action="store_false"
    )
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--matches-per-shard", type=int, default=None)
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

    cfg = GhostReviewConfig.from_yaml(args.config) if args.config else GhostReviewConfig()
    if args.num_ghosts is not None:
        cfg.num_ghosts = int(args.num_ghosts)
    if args.opp_mode is not None:
        cfg.opp_mode = args.opp_mode
    if args.ghost_opp_mode is not None:
        cfg.ghost_opp_mode = args.ghost_opp_mode
    if args.require_win is not None:
        cfg.require_win = bool(args.require_win)
    if args.generalist_ckpt is not None:
        cfg.generalist_ckpt = str(args.generalist_ckpt)
    if args.device is not None:
        cfg.device = str(args.device)
    if args.everlight_device is not None:
        cfg.everlight_device = str(args.everlight_device)
    if args.everlight_sample is not None:
        cfg.everlight_sample = bool(args.everlight_sample)
    if args.max_ticks is not None:
        cfg.max_ticks = int(args.max_ticks)
    if args.threads is not None:
        cfg.threads = int(args.threads)
    if args.matches_per_shard is not None:
        cfg.matches_per_shard = int(args.matches_per_shard)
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
        m_base, m_rem = divmod(int(args.max_matches), n_w)
        e_base, e_rem = divmod(int(args.max_episodes), n_w)
        extras = [
            [
                "--max-matches",
                str(m_base + (1 if w < m_rem else 0)),
                "--max-episodes",
                str(e_base + (1 if w < e_rem else 0)),
            ]
            for w in range(n_w)
        ]
        print(
            f"[GhostReview] Launching {n_w} parallel workers for "
            f"{args.max_matches} target matches...",
            flush=True,
        )
        return _run_parallel_subprocesses(
            "training.ghost_review",
            raw_argv,
            num_workers=n_w,
            out_dir=args.out_dir,
            per_worker_extra=extras,
            strip_flags={
                "--num-workers",
                "--worker-id",
                "--out-dir",
                "--max-matches",
                "--max-episodes",
            },
        )

    shard_p, stats = run_ghost_review(
        args.ckpt_in,
        args.out_dir,
        cfg,
        max_matches=int(args.max_matches),
        max_episodes=int(args.max_episodes),
        deck_pool_name=args.deck_pool,
    )
    print(
        f"[GhostReview] matches={stats.matches_reviewed} improved={stats.improved_matches} "
        f"chunks={stats.chunks_saved} shard={shard_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
