"""Supervised behavioral cloning (BC) warm-start from `SearchTeacher(depth=0)` trajectories."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as torch_dist
from crforge_env import ScriptedBot, random_opponent, wait_opponent
from torch import nn

from features.card_stats import STAT_NAMES, CardStatsTable, hero_or_evo_base_name
from features.encoder import ENCODER_VERSION, ObsEncoder, encode_opp_tier
from features.mirror import mirror_actions_np, mirror_dict_np, mirror_dict_torch
from models.action_heads import ActionDist
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from sim.action_space import (
    ACTION_ABILITY_0,
    ACTION_ABILITY_1,
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    ARENA_COLS,
    ARENA_ROWS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.crforge_env import CrforgeVecEnv, EnvConfig
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, DeckSpec
from sim.delay_wrapper import DelayWrapperConfig
from teachers.search_teacher import SearchTeacher

from .reward import RewardConfig, RewardShaper

_ENCODER_KEYS: tuple[str, ...] = (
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
    "priv_scalars",
    "priv_hand_ids",
    "priv_next_id",
    "priv_queue_ids",
    "priv_deck_ids",
    "priv_ability_ids",
)
_ACTOR_OBS_KEYS: tuple[str, ...] = tuple(k for k in _ENCODER_KEYS if not k.startswith("priv_"))


def is_action_legal_for_factorized_masks(
    act: int,
    type_mask: np.ndarray,
    slot_mask: np.ndarray,
    tile_mask: np.ndarray,
) -> bool:
    """Return True iff `act` is permitted by `(type_mask, slot_mask, tile_mask)`."""
    a = int(act)
    if a == ACTION_WAIT:
        return bool(type_mask[ACTION_WAIT])
    if ACTION_PLAY_CARD <= a < FIRST_ABILITY_ACTION:
        slot, tile = divmod(a - ACTION_PLAY_CARD, NUM_TILES)
        return (
            0 <= slot < HAND_SLOTS
            and 0 <= tile < NUM_TILES
            and bool(type_mask[ACTION_PLAY_CARD])
            and bool(slot_mask[slot])
            and bool(tile_mask[slot, tile])
        )
    if a == FIRST_ABILITY_ACTION:
        return bool(type_mask[ACTION_ABILITY_0])
    if a == FIRST_ABILITY_ACTION + 1:
        return bool(type_mask[ACTION_ABILITY_1])
    return False


def actions_legal_mask(
    acts: np.ndarray,
    type_mask: np.ndarray,
    slot_mask: np.ndarray,
    tile_mask: np.ndarray,
) -> np.ndarray:
    """Vectorized legality check for flat actions against factorized action masks."""
    acts_arr = np.asarray(acts, dtype=np.int64)
    tm = np.asarray(type_mask, dtype=bool)
    sm = np.asarray(slot_mask, dtype=bool)
    tlm = np.asarray(tile_mask, dtype=bool)
    legal = np.zeros(acts_arr.shape, dtype=bool)

    wait_m = acts_arr == ACTION_WAIT
    if np.any(wait_m):
        legal[wait_m] = tm[..., ACTION_WAIT][wait_m]

    ab0_m = acts_arr == FIRST_ABILITY_ACTION
    if np.any(ab0_m):
        legal[ab0_m] = tm[..., ACTION_ABILITY_0][ab0_m]

    ab1_m = acts_arr == (FIRST_ABILITY_ACTION + 1)
    if np.any(ab1_m):
        legal[ab1_m] = tm[..., ACTION_ABILITY_1][ab1_m]

    play_m = (acts_arr >= ACTION_PLAY_CARD) & (acts_arr < FIRST_ABILITY_ACTION)
    if np.any(play_m):
        rel = acts_arr[play_m] - ACTION_PLAY_CARD
        slots = rel // NUM_TILES
        tiles = rel % NUM_TILES
        in_range = (slots >= 0) & (slots < HAND_SLOTS) & (tiles >= 0) & (tiles < NUM_TILES)
        play_ok = np.zeros_like(rel, dtype=bool)
        if np.any(in_range):
            tm_play = tm[..., ACTION_PLAY_CARD][play_m][in_range]
            sm_sub = sm[play_m][in_range]
            tlm_sub = tlm[play_m][in_range]
            idx_r = np.arange(int(in_range.sum()), dtype=np.int64)
            sl_r = slots[in_range]
            tl_r = tiles[in_range]
            play_ok[in_range] = tm_play & sm_sub[idx_r, sl_r] & tlm_sub[idx_r, sl_r, tl_r]
        legal[play_m] = play_ok
    return legal


def masked_centered_logit_mse(
    mir_logits: torch.Tensor,
    cur_logits: torch.Tensor,
    mask: torch.Tensor,
    *,
    peak_weight: float = 0.10,
) -> torch.Tensor:
    """Compute shift-invariant centered MSE blended with probability-weighted peak-tile MSE."""
    cur_f = cur_logits.float()
    mir_f = mir_logits.float()
    m_f = mask.to(dtype=torch.float32)
    zeros = torch.zeros_like(cur_f)
    safe_cur = torch.where(mask, cur_f, zeros)
    safe_mir = torch.where(mask, mir_f, zeros)
    n_legal = m_f.sum(dim=-1, keepdim=True)
    denom = n_legal.clamp_min(1.0)
    cur_mean = (safe_cur * m_f).sum(dim=-1, keepdim=True) / denom
    mir_mean = (safe_mir * m_f).sum(dim=-1, keepdim=True) / denom
    diff = torch.where(mask, (safe_cur - cur_mean) - (safe_mir - mir_mean), zeros)
    diff_sq = diff * diff
    uniform_mse = 0.5 * diff_sq.sum(dim=-1) / denom.squeeze(-1)
    pw = float(np.clip(peak_weight, 0.0, 1.0))
    if pw > 0.0:
        p_cur = torch.where(
            mask,
            torch.softmax(cur_f.detach().masked_fill(~mask, -1e9), dim=-1),
            zeros,
        )
        p_mir = torch.where(
            mask,
            torch.softmax(mir_f.detach().masked_fill(~mask, -1e9), dim=-1),
            zeros,
        )
        p_mix = 0.5 * (p_cur + p_mir)
        peak_mse = 0.5 * (p_mix * diff_sq).sum(dim=-1)
        mse = (1.0 - pw) * uniform_mse + pw * peak_mse
    else:
        mse = uniform_mse
    return torch.where(n_legal.squeeze(-1) >= 2.0, mse, torch.zeros_like(mse))


@dataclass
class BCWarmstartConfig:
    """Configuration for collecting SearchTeacher episodes and supervised BC pretraining."""

    enabled: bool = False
    episodes: int = 160
    epochs: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_episodes: int = 16
    seq_len: int = 32
    value_coef: float = 0.5
    v_obs_coef: float = 0.5
    p_win_coef: float = 0.50
    type_loss_weight: float = 2.0
    slot_loss_weight: float = 1.5
    tile_loss_weight: float = 0.25
    type_play_pos_weight: float = 1.5
    slot_label_smoothing: float = 0.05
    max_grad_norm: float = 2.0
    mirror_augment: bool = True
    bc_mirror_logit_mse_coef: float = 0.015
    bc_mirror_tile_peak_weight: float = 0.10
    bc_mirror_tile_weight: float = 0.25
    opponent_mix: dict[str, float] = field(
        default_factory=lambda: {"random": 0.30, "scripted": 0.45, "search_d0": 0.25}
    )
    teacher_depth: int = 0
    teacher_d1_prob: float = 0.40
    teacher_d1_horizon_ticks: int = 25
    use_meta_pool: bool = True

    # Environment defaults (overridden by PPOConfig when triggered inside PPO warm-start)
    num_envs: int = 16
    threads: int = 4
    decision_ticks: int = 10
    fast_chain_ticks: int = 1
    max_fast_chain: int = 3
    level: int = 11
    tower_level: int = 11
    max_ticks: int | None = None
    inactivity_limit_seconds: float = 15.0
    inactivity_mode: str = "penalty"
    force_opening_play: bool = True
    opening_trigger_elixir: float = 9.5
    opening_cycle_max_cost: int = 3
    extra_delay_enabled: bool = False
    extra_delay_min_ticks: int = 3
    extra_delay_max_ticks: int = 7
    jvm_heap: str = "2g"
    gamma: float = 0.998
    seed: int = 42
    install: str | None = None
    tables: str | None = None
    out_path: str = "runs/bc_init.pt"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BCWarmstartConfig:
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        if "opponent_mix" in filtered and isinstance(filtered["opponent_mix"], dict):
            filtered["opponent_mix"] = {
                str(k): float(v) for k, v in filtered["opponent_mix"].items()
            }
        return cls(**filtered)


def _normalize_mix(mix: dict[str, float]) -> tuple[list[str], np.ndarray]:
    items = [(str(k), max(0.0, float(v))) for k, v in mix.items() if float(v) > 0.0]
    if not items:
        return ["random"], np.asarray([1.0], dtype=np.float64)
    names = [k for k, _ in items]
    probs = np.asarray([v for _, v in items], dtype=np.float64)
    probs /= probs.sum()
    return names, probs


def _build_opp_callables(vb: Any, card_stats: CardStatsTable | None = None) -> dict[str, Any]:
    return {
        "random": random_opponent,
        "wait": wait_opponent,
        "scripted": ScriptedBot().bind(vb),
        "search_d0": SearchTeacher(depth=0, card_stats=card_stats).bind(vb),
    }


def _episode_from_buffer(
    buf: dict[str, Any],
    *,
    gamma: float,
    decision_ticks: int,
    winner: int,
    own_seat: int,
    draw_code: int,
    opp_kind: str,
) -> dict[str, Any]:
    t_len = len(buf["actions"])
    rew_arr = np.asarray(buf["rewards"], dtype=np.float32)
    dt_arr = np.asarray(buf["dt_ticks"], dtype=np.int32)
    done_arr = np.asarray(buf["dones"], dtype=np.float32)
    forced_arr = np.asarray(buf["forced"], dtype=bool)
    valid_arr = ~forced_arr

    base_ticks = float(max(1, int(decision_ticks)))
    returns = np.zeros(t_len, dtype=np.float32)
    g = 0.0
    for t in range(t_len - 1, -1, -1):
        dt_r = float(max(1, int(dt_arr[t]))) / base_ticks
        g_t = float(gamma) ** dt_r
        g = float(rew_arr[t]) + g_t * (0.0 if done_arr[t] > 0.5 else g)
        returns[t] = g

    ep: dict[str, Any] = {k: np.stack(buf[k], axis=0) for k in _ENCODER_KEYS}
    ep["actions"] = np.asarray(buf["actions"], dtype=np.int64)
    ep["returns"] = returns
    ep["dones"] = done_arr
    ep["valid"] = valid_arr
    ep["opp_kind"] = opp_kind
    ep["outcome"] = (
        "win" if winner == own_seat else ("loss" if winner == (1 - own_seat) else "draw")
    )
    ep["won"] = 1.0 if winner == own_seat else 0.0
    ep_outcome_target = (
        1.0 if winner == own_seat else (0.0 if winner == (1 - own_seat) else 0.5)
    )
    ep["outcomes"] = np.full(t_len, ep_outcome_target, dtype=np.float32)
    return ep


_COMPACT_DTYPES: dict[str, Any] = {
    "grid_base": np.float16,
    "grid_friendly_ids": np.int16,
    "grid_enemy_ids": np.int16,
}
_RUNTIME_DTYPES: dict[str, Any] = {
    "grid_base": np.float32,
    "grid_friendly_ids": np.int64,
    "grid_enemy_ids": np.int64,
}


def mirror_episode(ep: dict[str, Any]) -> dict[str, Any]:
    """Create the exact left-right horizontally mirrored twin of a teacher episode."""
    ep_up = dict(ep)
    for k, dt in _RUNTIME_DTYPES.items():
        if k in ep_up:
            ep_up[k] = np.asarray(ep_up[k], dtype=dt)
    mirrored = mirror_dict_np(ep_up, mask=None)
    mirrored["actions"] = mirror_actions_np(ep["actions"])
    mirrored["returns"] = np.array(ep["returns"], copy=True)
    mirrored["dones"] = np.array(ep["dones"], copy=True)
    mirrored["valid"] = np.array(ep["valid"], copy=True)
    mirrored["opp_kind"] = ep["opp_kind"]
    mirrored["outcome"] = ep["outcome"]
    mirrored["won"] = ep["won"]
    if "outcomes" in ep:
        mirrored["outcomes"] = np.array(ep["outcomes"], copy=True)
    return mirrored


def augment_episodes_with_mirror(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Double episode dataset by pairing each episode with its left-right mirrored copy."""
    augmented: list[dict[str, Any]] = []
    for ep in episodes:
        augmented.append(ep)
        augmented.append(mirror_episode(ep))
    return augmented


def _make_empty_buf() -> dict[str, Any]:
    buf: dict[str, Any] = {k: [] for k in _ENCODER_KEYS}
    buf["actions"] = []
    buf["rewards"] = []
    buf["dt_ticks"] = []
    buf["dones"] = []
    buf["forced"] = []
    return buf


def _append_step(
    buf: dict[str, Any],
    enc_batch: Any,
    row: int,
    action: int,
) -> int:
    for k in _ENCODER_KEYS:
        arr = np.asarray(getattr(enc_batch, k)[row])
        dt = _COMPACT_DTYPES.get(k)
        if dt is not None:
            buf[k].append(arr.astype(dt, copy=True))
        else:
            buf[k].append(np.array(arr, copy=True))
    buf["actions"].append(int(action))
    buf["rewards"].append(0.0)
    buf["dt_ticks"].append(0)
    buf["dones"].append(0.0)
    buf["forced"].append(False)
    return len(buf["actions"]) - 1


def collect_teacher_episodes(
    cfg: BCWarmstartConfig,
    *,
    env: CrforgeVecEnv | None = None,
    encoder: ObsEncoder | None = None,
    reward_cfg: RewardConfig | None = None,
    opp_decks: Sequence[DeckSpec] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect full-game trajectories using `SearchTeacher` vs mixed opponents."""
    if cfg.episodes <= 0:
        return [], {"raw_episodes": 0, "win_rate": 0.0, "play_rate": 0.0}

    t0 = time.time()
    owns_env = env is None
    if env is None:
        env_cfg = EnvConfig(
            num_envs=cfg.num_envs,
            threads=cfg.threads,
            decision_ticks=cfg.decision_ticks,
            fast_chain_ticks=cfg.fast_chain_ticks,
            max_fast_chain=cfg.max_fast_chain,
            level=cfg.level,
            tower_level=cfg.tower_level,
            max_ticks=cfg.max_ticks,
            inactivity_limit_seconds=cfg.inactivity_limit_seconds,
            inactivity_mode=cfg.inactivity_mode,
            force_opening_play=cfg.force_opening_play,
            opening_trigger_elixir=cfg.opening_trigger_elixir,
            opening_cycle_max_cost=cfg.opening_cycle_max_cost,
            delay=DelayWrapperConfig(
                enabled=cfg.extra_delay_enabled,
                min_ticks=cfg.extra_delay_min_ticks,
                max_ticks=cfg.extra_delay_max_ticks,
                decision_ticks=cfg.decision_ticks,
            ),
            jvm_heap=cfg.jvm_heap,
            seed=cfg.seed,
            install=cfg.install,
            tables=cfg.tables,
        )
        env = CrforgeVecEnv(env_cfg)

    if encoder is None:
        card_stats = CardStatsTable(env.tables_dir)
        encoder = ObsEncoder(env.schema, env.vb.vocabulary, card_stats)

    reward_shaper = RewardShaper(env.schema, env.num_envs, reward_cfg or RewardConfig())
    teacher = SearchTeacher(
        depth=cfg.teacher_depth,
        horizon_ticks=int(cfg.teacher_d1_horizon_ticks) if cfg.teacher_depth == 1 else 25,
        card_stats=encoder.card_stats,
    ).bind(env.vb)
    use_d1_mix = cfg.teacher_depth == 0 and float(cfg.teacher_d1_prob) > 0.0
    teacher_d1 = (
        SearchTeacher(
            depth=1,
            horizon_ticks=int(cfg.teacher_d1_horizon_ticks),
            card_stats=encoder.card_stats,
        ).bind(env.vb)
        if use_d1_mix
        else None
    )
    opp_fns = _build_opp_callables(env.vb, encoder.card_stats)
    opp_names, opp_probs = _normalize_mix(cfg.opponent_mix)
    ab_cmd_idx = np.asarray(env.schema.header["ability_command_ticks"], dtype=np.int64)
    ab_slots = min(env.schema.ability_slots, len(ab_cmd_idx))

    opp_pool: Sequence[DeckSpec] = (
        opp_decks
        if opp_decks is not None
        else (META_OPPONENT_DECKS if cfg.use_meta_pool else ())
    )
    obs0, _, own_seats = env.reset_from_pool(
        seed=cfg.seed,
        own_deck=HOG_26_EQ,
        opp_decks=opp_pool,
        mirror_prob=0.0,
        swap_seats_odd=True,
    )
    reward_shaper.reset(obs0)

    num_envs = env.num_envs
    rng = np.random.default_rng(cfg.seed + 777)
    teacher_rngs = [np.random.default_rng(cfg.seed + 1000 + i) for i in range(num_envs)]
    opp_rngs = [np.random.default_rng(cfg.seed + 2000 + i) for i in range(num_envs)]
    env_opp_kind = [str(rng.choice(opp_names, p=opp_probs)) for _ in range(num_envs)]
    env_use_d1 = [
        bool(rng.random() < float(cfg.teacher_d1_prob)) if teacher_d1 is not None else False
        for _ in range(num_envs)
    ]

    vb_ticks = env.vb_decision_ticks
    macro_ticks = max(1, int(cfg.decision_ticks))
    sub_steps = max(1, macro_ticks // vb_ticks)
    max_chain = min(max(1, int(cfg.max_fast_chain)), sub_steps)
    winner_idx = env.schema.info["winner"]

    ep_bufs = [_make_empty_buf() for _ in range(num_envs)]
    completed: list[dict[str, Any]] = []
    d1_episodes = 0
    total_decisions = 0
    total_plays = 0
    total_forced = 0

    delay_feat = env.delay_buffer.pending_features()
    max_outer_steps = max(500, int(cfg.episodes) * 2000)

    try:
        for _ in range(max_outer_steps):
            if len(completed) >= cfg.episodes:
                break

            open_idx = np.full(num_envs, -1, dtype=np.int32)
            last_non_wait = np.zeros(num_envs, dtype=bool)
            window_closed = np.zeros(num_envs, dtype=bool)

            obs_all = env.observations
            masks_all = env.masks
            valid_envs = np.flatnonzero(~env.resetting)

            full_actions = np.zeros((num_envs, 2), dtype=np.int32)
            if len(valid_envs) > 0:
                seats_v = own_seats[valid_envs]
                tiers_v = np.asarray(
                    [encode_opp_tier(env_opp_kind[int(ei)]) for ei in valid_envs], dtype=np.int64
                )
                enc_v = encoder.encode_batch(
                    obs_all[valid_envs, seats_v],
                    masks_all[valid_envs, seats_v],
                    delay_pending=delay_feat[valid_envs, seats_v],
                    opp_obs=obs_all[valid_envs, 1 - seats_v],
                    opp_tier=tiers_v,
                    stream_ids=valid_envs * 2 + seats_v,
                )
                if cfg.teacher_depth > 0:
                    acts_v = teacher.act_batch(env.vb, valid_envs, seats_v, teacher_rngs[0])
                elif teacher_d1 is not None:
                    d1_mask = np.asarray([env_use_d1[int(ei)] for ei in valid_envs], dtype=bool)
                    d1_map: dict[int, int] = {}
                    if np.any(d1_mask):
                        d1_envs = valid_envs[d1_mask]
                        d1_acts = teacher_d1.act_batch(
                            env.vb, d1_envs, seats_v[d1_mask], teacher_rngs[0]
                        )
                        d1_map = {
                            int(ei): int(act_v)
                            for ei, act_v in zip(d1_envs, d1_acts, strict=True)
                        }
                    acts_v = None
                else:
                    d1_map = {}
                    acts_v = None
                for row, env_i in enumerate(valid_envs):
                    seat_i = int(own_seats[env_i])
                    opp_s = 1 - seat_i
                    if acts_v is not None:
                        act_i = int(acts_v[row])
                    elif int(env_i) in d1_map:
                        act_i = d1_map[int(env_i)]
                    else:
                        act_i = int(
                            teacher(
                                obs_all[env_i, seat_i],
                                masks_all[env_i, seat_i],
                                teacher_rngs[env_i],
                            )
                        )
                    open_idx[env_i] = _append_step(ep_bufs[env_i], enc_v, row, act_i)
                    full_actions[env_i, seat_i] = act_i
                    total_decisions += 1
                    if act_i != ACTION_WAIT:
                        total_plays += 1
                    opp_fn = opp_fns[env_opp_kind[env_i]]
                    full_actions[env_i, opp_s] = int(
                        opp_fn(obs_all[env_i, opp_s], masks_all[env_i, opp_s], opp_rngs[env_i])
                    )

            res = env.step(full_actions)
            delay_feat = res.delay_pending
            shaped_rewards, _ = reward_shaper.step(
                res.observations,
                res.rewards,
                res.dones,
                res.truncated,
                res.faults,
                res.reset_flags,
                res.elixir_leaked,
                res.inactivity_stall,
                high_elixir_wait=res.high_elixir_wait,
            )

            for env_i in range(num_envs):
                if not bool(res.valid_mask[env_i]) or open_idx[env_i] < 0:
                    window_closed[env_i] = True
                    last_non_wait[env_i] = False
                    continue
                seat_i = int(own_seats[env_i])
                idx = int(open_idx[env_i])
                forced_i = bool(res.forced_action[env_i, seat_i])
                done_i = bool(res.dones[env_i])
                ep_bufs[env_i]["rewards"][idx] += float(shaped_rewards[env_i, seat_i])
                ep_bufs[env_i]["dt_ticks"][idx] += int(res.dt_ticks)
                if done_i:
                    ep_bufs[env_i]["dones"][idx] = 1.0
                if forced_i:
                    ep_bufs[env_i]["forced"][idx] = True
                    total_forced += 1
                if done_i:
                    window_closed[env_i] = True
                    last_non_wait[env_i] = False
                    if (
                        int(res.faults[env_i]) == 0
                        and not bool(res.truncated[env_i])
                        and len(ep_bufs[env_i]["actions"]) > 0
                    ):
                        winner = int(res.infos[env_i, winner_idx])
                        if env_use_d1[env_i]:
                            d1_episodes += 1
                        completed.append(
                            _episode_from_buffer(
                                ep_bufs[env_i],
                                gamma=cfg.gamma,
                                decision_ticks=cfg.decision_ticks,
                                winner=winner,
                                own_seat=seat_i,
                                draw_code=env.schema.winner_draw,
                                opp_kind=env_opp_kind[env_i],
                            )
                        )
                    ep_bufs[env_i] = _make_empty_buf()
                    env_opp_kind[env_i] = str(rng.choice(opp_names, p=opp_probs))
                    env_use_d1[env_i] = (
                        bool(rng.random() < float(cfg.teacher_d1_prob))
                        if teacher_d1 is not None
                        else False
                    )
                else:
                    last_non_wait[env_i] = (full_actions[env_i, seat_i] != ACTION_WAIT) and (
                        not forced_i
                    )

            for k in range(1, sub_steps):
                if len(completed) >= cfg.episodes:
                    break
                full_actions = np.zeros((num_envs, 2), dtype=np.int32)
                if k < max_chain and np.any(last_non_wait & (~window_closed)):
                    obs_sub = env.observations
                    masks_sub = env.masks
                    resetting_now = env.resetting
                    active_list: list[int] = []
                    for env_i in np.flatnonzero(last_non_wait & (~window_closed)):
                        seat_i = int(own_seats[env_i])
                        if resetting_now[env_i]:
                            continue
                        has_play = bool(
                            masks_sub[env_i, seat_i, 1:FIRST_ABILITY_ACTION].any()
                        )
                        has_ab = any(
                            bool(masks_sub[env_i, seat_i, FIRST_ABILITY_ACTION + ab_k])
                            and int(obs_sub[env_i, seat_i, ab_cmd_idx[ab_k]]) <= 0
                            for ab_k in range(ab_slots)
                        )
                        if has_play or has_ab:
                            active_list.append(int(env_i))
                    active_envs = np.asarray(active_list, dtype=np.int64)
                else:
                    active_envs = np.empty(0, dtype=np.int64)

                next_non_wait = np.zeros(num_envs, dtype=bool)
                if len(active_envs) > 0:
                    seats_a = own_seats[active_envs]
                    tiers_a = np.asarray(
                        [encode_opp_tier(env_opp_kind[int(ei)]) for ei in active_envs],
                        dtype=np.int64,
                    )
                    enc_sub = encoder.encode_batch(
                        obs_sub[active_envs, seats_a],
                        masks_sub[active_envs, seats_a],
                        delay_pending=delay_feat[active_envs, seats_a],
                        opp_obs=obs_sub[active_envs, 1 - seats_a],
                        opp_tier=tiers_a,
                        stream_ids=active_envs * 2 + seats_a,
                    )
                    if cfg.teacher_depth > 0:
                        acts_a = teacher.act_batch(env.vb, active_envs, seats_a, teacher_rngs[0])
                        d1_sub_map: dict[int, int] = {}
                    elif teacher_d1 is not None:
                        d1_sub_mask = np.asarray(
                            [env_use_d1[int(ei)] for ei in active_envs], dtype=bool
                        )
                        d1_sub_map = {}
                        if np.any(d1_sub_mask):
                            d1_sub_envs = active_envs[d1_sub_mask]
                            d1_sub_acts = teacher_d1.act_batch(
                                env.vb, d1_sub_envs, seats_a[d1_sub_mask], teacher_rngs[0]
                            )
                            d1_sub_map = {
                                int(ei): int(act_v)
                                for ei, act_v in zip(d1_sub_envs, d1_sub_acts, strict=True)
                            }
                        acts_a = None
                    else:
                        d1_sub_map = {}
                        acts_a = None
                    for row, env_i in enumerate(active_envs):
                        seat_i = int(own_seats[env_i])
                        if acts_a is not None:
                            act_j = int(acts_a[row])
                        elif int(env_i) in d1_sub_map:
                            act_j = d1_sub_map[int(env_i)]
                        else:
                            act_j = int(
                                teacher(
                                    obs_sub[env_i, seat_i],
                                    masks_sub[env_i, seat_i],
                                    teacher_rngs[env_i],
                                )
                            )
                        open_idx[env_i] = _append_step(ep_bufs[env_i], enc_sub, row, act_j)
                        full_actions[env_i, seat_i] = act_j
                        total_decisions += 1
                        if act_j != ACTION_WAIT:
                            total_plays += 1
                            next_non_wait[env_i] = True
                last_non_wait = next_non_wait

                res = env.step(full_actions)
                delay_feat = res.delay_pending
                shaped_rewards, _ = reward_shaper.step(
                    res.observations,
                    res.rewards,
                    res.dones,
                    res.truncated,
                    res.faults,
                    res.reset_flags,
                    res.elixir_leaked,
                    res.inactivity_stall,
                    high_elixir_wait=res.high_elixir_wait,
                )

                for env_i in range(num_envs):
                    if (
                        window_closed[env_i]
                        or not bool(res.valid_mask[env_i])
                        or open_idx[env_i] < 0
                    ):
                        last_non_wait[env_i] = False
                        continue
                    seat_i = int(own_seats[env_i])
                    idx = int(open_idx[env_i])
                    forced_i = bool(res.forced_action[env_i, seat_i])
                    done_i = bool(res.dones[env_i])
                    ep_bufs[env_i]["rewards"][idx] += float(shaped_rewards[env_i, seat_i])
                    ep_bufs[env_i]["dt_ticks"][idx] += int(res.dt_ticks)
                    if done_i:
                        ep_bufs[env_i]["dones"][idx] = 1.0
                    if forced_i:
                        ep_bufs[env_i]["forced"][idx] = True
                        total_forced += 1
                    if done_i:
                        window_closed[env_i] = True
                        last_non_wait[env_i] = False
                        if (
                            int(res.faults[env_i]) == 0
                            and not bool(res.truncated[env_i])
                            and len(ep_bufs[env_i]["actions"]) > 0
                        ):
                            winner = int(res.infos[env_i, winner_idx])
                            if env_use_d1[env_i]:
                                d1_episodes += 1
                            completed.append(
                                _episode_from_buffer(
                                    ep_bufs[env_i],
                                    gamma=cfg.gamma,
                                    decision_ticks=cfg.decision_ticks,
                                    winner=winner,
                                    own_seat=seat_i,
                                    draw_code=env.schema.winner_draw,
                                    opp_kind=env_opp_kind[env_i],
                                )
                            )
                        ep_bufs[env_i] = _make_empty_buf()
                        env_opp_kind[env_i] = str(rng.choice(opp_names, p=opp_probs))
                        env_use_d1[env_i] = (
                            bool(rng.random() < float(cfg.teacher_d1_prob))
                            if teacher_d1 is not None
                            else False
                        )
                    elif forced_i:
                        last_non_wait[env_i] = False
    finally:
        teacher.close()
        if teacher_d1 is not None:
            teacher_d1.close()
        if owns_env:
            env.close()

    completed = completed[: cfg.episodes]
    wins = sum(1 for e in completed if e["outcome"] == "win")
    by_opp: dict[str, list[float]] = {}
    for e in completed:
        by_opp.setdefault(str(e["opp_kind"]), []).append(float(e["won"]))
    stats: dict[str, Any] = {
        "raw_episodes": len(completed),
        "d1_episodes": d1_episodes,
        "wins": wins,
        "win_rate": float(wins / max(1, len(completed))),
        "play_rate": float(total_plays / max(1, total_decisions)),
        "forced_rate": float(total_forced / max(1, total_decisions)),
        "mean_ep_len": float(
            np.mean([len(e["actions"]) for e in completed]) if completed else 0.0
        ),
        "elapsed_s": float(time.time() - t0),
    }
    for k, vals in by_opp.items():
        stats[f"win_rate_{k}"] = float(np.mean(vals))
        stats[f"episodes_{k}"] = len(vals)
    return completed, stats


def _plan_streams(
    raw_episodes: list[dict[str, Any]],
    ep_specs: list[tuple[int, bool]],
    batch_episodes: int,
    rng: np.random.Generator,
) -> tuple[list[list[tuple[int, bool, int, int]]], int]:
    """Plan shuffled `(ep_idx, do_mirror, start_t, end_t)` intervals across `B` balanced streams."""
    bsz = min(max(1, int(batch_episodes)), len(ep_specs))
    perm = rng.permutation(len(ep_specs))
    stream_plans: list[list[tuple[int, bool, int, int]]] = [[] for _ in range(bsz)]
    stream_lens = [0 for _ in range(bsz)]
    for idx in perm:
        ep_idx, do_mirror = ep_specs[int(idx)]
        b = int(np.argmin(stream_lens))
        st = stream_lens[b]
        en = st + len(raw_episodes[ep_idx]["actions"])
        stream_plans[b].append((ep_idx, do_mirror, st, en))
        stream_lens[b] = en
    return stream_plans, max(stream_lens)


def _extract_stream_chunk(
    raw_episodes: list[dict[str, Any]],
    stream_plans: list[list[tuple[int, bool, int, int]]],
    t0: int,
    t1: int,
    *,
    cursors: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Materialize one `(cur_t, B, ...)` training chunk with on-the-fly mirroring."""
    cur_t = t1 - t0
    bsz = len(stream_plans)
    ex = raw_episodes[0]
    chunk: dict[str, np.ndarray] = {}
    for k in _ENCODER_KEYS:
        arr = ex[k]
        dt = _RUNTIME_DTYPES.get(k, arr.dtype)
        chunk[k] = np.zeros((cur_t, bsz, *arr.shape[1:]), dtype=dt)
    chunk["type_mask"][..., 0] = True
    chunk["slot_mask"][..., 0] = True
    chunk["tile_mask"][..., 0] = True

    chunk["actions"] = np.zeros((cur_t, bsz), dtype=np.int64)
    chunk["returns"] = np.zeros((cur_t, bsz), dtype=np.float32)
    chunk["outcomes"] = np.zeros((cur_t, bsz), dtype=np.float32)
    chunk["dones"] = np.ones((cur_t, bsz), dtype=np.float32)
    chunk["valid"] = np.zeros((cur_t, bsz), dtype=bool)

    for b in range(bsz):
        plan = stream_plans[b]
        j = cursors[b] if cursors is not None else 0
        while j < len(plan) and plan[j][3] <= t0:
            j += 1
        if cursors is not None:
            cursors[b] = j
        while j < len(plan) and plan[j][2] < t1:
            ep_idx, do_mirror, st, en = plan[j]
            ov_s = max(t0, st)
            ov_e = min(t1, en)
            dst = slice(ov_s - t0, ov_e - t0)
            src = slice(ov_s - st, ov_e - st)
            ep = raw_episodes[ep_idx]
            if do_mirror:
                sl_dict = {
                    k: (
                        ep[k][src].astype(_RUNTIME_DTYPES[k], copy=False)
                        if k in _RUNTIME_DTYPES
                        else ep[k][src]
                    )
                    for k in _ENCODER_KEYS
                }
                mir_dict = mirror_dict_np(sl_dict, mask=None)
                for k in _ENCODER_KEYS:
                    chunk[k][dst, b] = mir_dict[k]
                chunk["actions"][dst, b] = mirror_actions_np(ep["actions"][src])
            else:
                for k in _ENCODER_KEYS:
                    chunk[k][dst, b] = ep[k][src]
                chunk["actions"][dst, b] = ep["actions"][src]
            chunk["returns"][dst, b] = ep["returns"][src]
            if "outcomes" in ep:
                chunk["outcomes"][dst, b] = ep["outcomes"][src]
            else:
                chunk["outcomes"][dst, b] = float(ep.get("won", 0.0))
            chunk["dones"][dst, b] = ep["dones"][src]
            chunk["valid"][dst, b] = ep["valid"][src]
            j += 1
    return chunk


def _dist_fp32(dist: ActionDist) -> ActionDist:
    return ActionDist(
        type_logits=dist.type_logits.float(),
        slot_logits=dist.slot_logits.float(),
        tile_logits=dist.tile_logits.float(),
        type_mask=dist.type_mask,
        slot_mask=dist.slot_mask,
        tile_mask=dist.tile_mask,
    )


def extract_bc_aux_chunks(
    raw_episodes: list[dict[str, Any]],
    card_stats_matrix: np.ndarray,
    *,
    seq_len: int = 32,
    max_chunks: int = 128,
    seed: int = 0,
    sb_cap_frac: float = 0.65,
    spell_quota_frac: float = 0.40,
    wincon_bldg_quota_frac: float = 0.20,
    ability_quota_frac: float = 0.0,
    burn_in: int = 0,
) -> list[dict[str, np.ndarray]]:
    """Select compact BC chunks with stratified spell, wincon/bldg, and ability quotas."""
    if max_chunks <= 0 or not raw_episodes:
        return []
    sl = max(1, int(seq_len))
    eff_burn_in = min(max(0, int(burn_in)), sl // 2)
    i_bldg = STAT_NAMES.index("is_building")
    i_spell = STAT_NAMES.index("is_spell")
    i_wincon = STAT_NAMES.index("targets_buildings_only")
    i_ability = STAT_NAMES.index("has_ability")
    is_bldg_lut = np.asarray(card_stats_matrix[:, i_bldg], dtype=np.float32) > 0.5
    is_spell_lut = np.asarray(card_stats_matrix[:, i_spell], dtype=np.float32) > 0.5
    is_wincon_lut = np.asarray(card_stats_matrix[:, i_wincon], dtype=np.float32) > 0.5
    is_ability_lut = np.asarray(card_stats_matrix[:, i_ability], dtype=np.float32) > 0.5
    n_vocab = max(1, len(is_spell_lut))

    candidates: list[
        tuple[
            int,
            int,
            int,
            int,
            int,
            int,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ] = []
    cand_id = 0
    for ep_idx, ep in enumerate(raw_episodes):
        acts_ep = ep["actions"]
        valid_ep = ep["valid"]
        hand_ids_ep = ep["hand_ids"]
        ep_len = len(acts_ep)
        for t0 in range(0, ep_len, sl):
            t1 = min(ep_len, t0 + sl)
            valid_sl = np.asarray(valid_ep[t0:t1], dtype=bool)
            acts_sl = np.asarray(acts_ep[t0:t1], dtype=np.int64)
            if "type_mask" in ep and "slot_mask" in ep and "tile_mask" in ep:
                legal_sl = actions_legal_mask(
                    acts_sl,
                    ep["type_mask"][t0:t1],
                    ep["slot_mask"][t0:t1],
                    ep["tile_mask"][t0:t1],
                )
                valid_sl = valid_sl & legal_sl
                acts_sl = np.where(legal_sl, acts_sl, ACTION_WAIT)
            if not np.any(valid_sl[eff_burn_in:]):
                continue
            is_play_sl = valid_sl & (acts_sl >= ACTION_PLAY_CARD) & (acts_sl < FIRST_ABILITY_ACTION)
            is_spell_play = np.zeros(len(acts_sl), dtype=bool)
            is_bldg_play = np.zeros(len(acts_sl), dtype=bool)
            is_wincon_play = np.zeros(len(acts_sl), dtype=bool)
            is_ability_play = np.zeros(len(acts_sl), dtype=bool)
            if np.any(is_play_sl):
                play_idx = np.flatnonzero(is_play_sl)
                slots = np.clip(
                    (acts_sl[play_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1
                )
                cids = np.clip(hand_ids_ep[t0:t1][play_idx, slots], 0, n_vocab - 1)
                is_spell_play[play_idx] = is_spell_lut[cids]
                is_bldg_play[play_idx] = is_bldg_lut[cids]
                is_wincon_play[play_idx] = is_wincon_lut[cids]
                is_ability_play[play_idx] = is_ability_lut[cids]
            is_wb_play = is_wincon_play | is_bldg_play
            is_sb_play = is_spell_play | is_wb_play
            spell_cnt = int(is_spell_play[eff_burn_in:].sum())
            wb_cnt = int(is_wb_play[eff_burn_in:].sum())
            ab_cnt = int(is_ability_play[eff_burn_in:].sum())
            n_play = int(is_play_sl[eff_burn_in:].sum())
            candidates.append(
                (
                    cand_id,
                    ep_idx,
                    t0,
                    t1,
                    spell_cnt,
                    wb_cnt,
                    ab_cnt,
                    n_play,
                    is_spell_play,
                    is_wb_play,
                    is_sb_play,
                    is_ability_play,
                )
            )
            cand_id += 1

    if not candidates:
        return []

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(candidates))
    shuffled = [candidates[int(i)] for i in perm]

    spell_cands = sorted(
        (c for c in shuffled if c[4] > 0), key=lambda c: (c[4], c[5]), reverse=True
    )
    spell_target = min(
        max_chunks,
        math.ceil(float(np.clip(spell_quota_frac, 0.0, 1.0)) * max_chunks),
    )
    selected = list(spell_cands[:spell_target])
    used = {c[0] for c in selected}

    wb_cands = sorted(
        (c for c in shuffled if c[0] not in used and c[5] > 0),
        key=lambda c: c[5],
        reverse=True,
    )
    wb_target = min(
        max_chunks - len(selected),
        math.ceil(float(np.clip(wincon_bldg_quota_frac, 0.0, 1.0)) * max_chunks),
    )
    selected.extend(wb_cands[:wb_target])
    used = {c[0] for c in selected}

    ab_cands = sorted(
        (c for c in shuffled if c[0] not in used and c[6] > 0),
        key=lambda c: c[6],
        reverse=True,
    )
    ab_target = min(
        max_chunks - len(selected),
        math.ceil(float(np.clip(ability_quota_frac, 0.0, 1.0)) * max_chunks),
    )
    selected.extend(ab_cands[:ab_target])
    used = {c[0] for c in selected}

    # Fill general troop chunks (up to remaining capacity)
    for c in shuffled:
        if len(selected) >= max_chunks:
            break
        if c[0] not in used and c[4] == 0 and c[5] == 0 and c[7] > 0:
            selected.append(c)
            used.add(c[0])

    # Backfill if fewer than max_chunks (prefer spell -> wincon/bldg -> ability -> any remaining)
    for pool in (spell_cands, wb_cands, ab_cands, shuffled):
        for c in pool:
            if len(selected) >= max_chunks:
                break
            if c[0] not in used:
                selected.append(c)
                used.add(c[0])

    chunks: list[dict[str, np.ndarray]] = []
    for _, ep_idx, t0, t1, _, _, _, _, is_spell_sl, is_wb_sl, is_sb_sl, is_ab_sl in selected:
        ep = raw_episodes[ep_idx]
        cur_len = t1 - t0
        chunk: dict[str, np.ndarray] = {}
        for k in _ACTOR_OBS_KEYS:
            src = ep[k][t0:t1]
            dt = _COMPACT_DTYPES.get(k, src.dtype)
            arr = np.zeros((sl, *src.shape[1:]), dtype=dt)
            arr[:cur_len] = src
            if cur_len < sl and k in ("type_mask", "slot_mask", "tile_mask"):
                arr[cur_len:, ..., 0] = True
            chunk[k] = arr
        acts_arr = np.zeros(sl, dtype=np.int64)
        raw_acts_sl = np.asarray(ep["actions"][t0:t1], dtype=np.int64)
        raw_valid_sl = np.asarray(ep["valid"][t0:t1], dtype=bool)
        if "type_mask" in ep and "slot_mask" in ep and "tile_mask" in ep:
            legal_mask_sl = actions_legal_mask(
                raw_acts_sl,
                ep["type_mask"][t0:t1],
                ep["slot_mask"][t0:t1],
                ep["tile_mask"][t0:t1],
            )
            raw_acts_sl = np.where(legal_mask_sl, raw_acts_sl, ACTION_WAIT)
            raw_valid_sl = raw_valid_sl & legal_mask_sl
        acts_arr[:cur_len] = raw_acts_sl
        dones_arr = np.ones(sl, dtype=np.float32)
        dones_arr[:cur_len] = ep["dones"][t0:t1]
        valid_arr = np.zeros(sl, dtype=bool)
        valid_arr[:cur_len] = raw_valid_sl
        spell_arr = np.zeros(sl, dtype=bool)
        spell_arr[:cur_len] = is_spell_sl
        wb_arr = np.zeros(sl, dtype=bool)
        wb_arr[:cur_len] = is_wb_sl
        sb_arr = np.zeros(sl, dtype=bool)
        sb_arr[:cur_len] = is_sb_sl
        ab_arr = np.zeros(sl, dtype=bool)
        ab_arr[:cur_len] = is_ab_sl
        chunk["actions"] = acts_arr
        chunk["dones"] = dones_arr
        chunk["valid"] = valid_arr
        chunk["is_spell_play"] = spell_arr
        chunk["is_wincon_bldg_play"] = wb_arr
        chunk["is_sb_play"] = sb_arr
        chunk["is_ability_play"] = ab_arr
        chunks.append(chunk)
    return chunks


_TARGETED_D1_KEY_CARDS: frozenset[str] = frozenset(
    {
        "GoblinBarrel",
        "Musketeer",
        "Cannon",
        "Tesla",
        "Xbow",
        "Mortar",
        "Elixir Collector",
        "GoblinDrill",
        "InfernoTower",
        "Giant",
        "Golem",
        "Pekka",
        "Balloon",
        "LavaHound",
        "GoblinGiant",
    }
)


def collect_targeted_d1_aux_chunks(
    env: CrforgeVecEnv,
    encoder: ObsEncoder,
    *,
    num_episodes: int = 24,
    max_chunks: int = 32,
    seq_len: int = 32,
    burn_in: int = 8,
    seed: int = 123,
    decision_ticks: int = 10,
    fast_chain_ticks: int = 1,
    max_fast_chain: int = 3,
    gamma: float = 0.998,
    reward_cfg: RewardConfig | None = None,
    teacher_depth: int = 1,
    horizon_ticks: int = 25,
    spell_quota_frac: float = 0.65,
    wincon_bldg_quota_frac: float = 0.35,
    ability_quota_frac: float = 0.0,
) -> list[dict[str, np.ndarray]]:
    """Collect targeted `SearchTeacher(d=0/1)` replay chunks vs spell/building-heavy meta decks."""
    if int(num_episodes) <= 0 or int(max_chunks) <= 0:
        return []
    targeted_decks = [
        d for d in META_OPPONENT_DECKS if any(c in _TARGETED_D1_KEY_CARDS for c in d.cards)
    ]
    if not targeted_decks:
        targeted_decks = list(META_OPPONENT_DECKS)
    bc_cfg = BCWarmstartConfig(
        episodes=int(num_episodes),
        num_envs=env.num_envs,
        threads=env.config.threads,
        decision_ticks=int(decision_ticks),
        fast_chain_ticks=int(fast_chain_ticks),
        max_fast_chain=int(max_fast_chain),
        level=env.config.level,
        tower_level=env.config.tower_level,
        max_ticks=env.config.max_ticks,
        inactivity_limit_seconds=env.config.inactivity_limit_seconds,
        inactivity_mode=env.config.inactivity_mode,
        force_opening_play=env.config.force_opening_play,
        opening_trigger_elixir=env.config.opening_trigger_elixir,
        opening_cycle_max_cost=env.config.opening_cycle_max_cost,
        extra_delay_enabled=env.config.delay.enabled,
        extra_delay_min_ticks=env.config.delay.min_ticks,
        extra_delay_max_ticks=env.config.delay.max_ticks,
        use_meta_pool=True,
        gamma=float(gamma),
        teacher_depth=int(teacher_depth),
        teacher_d1_prob=0.0,
        teacher_d1_horizon_ticks=int(horizon_ticks),
        opponent_mix={"scripted": 0.5, "search_d0": 0.5},
        seed=int(seed),
    )
    raw_eps, _ = collect_teacher_episodes(
        bc_cfg,
        env=env,
        encoder=encoder,
        reward_cfg=reward_cfg,
        opp_decks=targeted_decks,
    )
    return extract_bc_aux_chunks(
        raw_eps,
        encoder.card_stats_matrix,
        seq_len=int(seq_len),
        max_chunks=int(max_chunks),
        seed=int(seed),
        spell_quota_frac=float(spell_quota_frac),
        wincon_bldg_quota_frac=float(wincon_bldg_quota_frac),
        ability_quota_frac=float(ability_quota_frac),
        burn_in=int(burn_in),
    )


def collect_spell_micro_drill_aux_chunks(
    encoder: ObsEncoder,
    *,
    seq_len: int = 32,
    burn_in: int = 8,
    drill_categories: Sequence[str] = ("B_barb_barrel", "F_hog_eq_offense"),
    targeted_drill_ids: Sequence[str] = (),
    targeted_drill_repeats: int = 1,
    install: str | Path | None = None,
    tables: str | Path | None = None,
    seed: int = 2025,
) -> list[dict[str, np.ndarray]]:
    """Collect reference spell/offense micro-drill chunks aligned with GRU burn-in reset."""
    from crforge_env import LadderConfig, VectorBattle

    from eval.micro_tests import MicroTestSuite, _find_card_slot, _nearest_open_tile
    from sim.crforge_snapshot import SnapshotManager
    from sim.jvm_utils import default_jvm_args

    suite = MicroTestSuite(install=install, tables=tables)
    cat_set = set(drill_categories)
    target_set = set(targeted_drill_ids)
    n_repeats = max(1, int(targeted_drill_repeats))
    selected = []
    for d in suite.drills:
        if d.category in cat_set or d.drill_id in target_set:
            reps = n_repeats if d.drill_id in target_set else 1
            for _ in range(reps):
                selected.append(d)
    if not selected:
        return []

    sl = max(1, int(seq_len))
    eff_burn_in = min(max(0, int(burn_in)), sl // 2)
    i_bldg = STAT_NAMES.index("is_building")
    i_spell = STAT_NAMES.index("is_spell")
    i_wincon = STAT_NAMES.index("targets_buildings_only")
    i_ability = STAT_NAMES.index("has_ability")
    is_bldg_lut = np.asarray(encoder.card_stats_matrix[:, i_bldg], dtype=np.float32) > 0.5
    is_spell_lut = np.asarray(encoder.card_stats_matrix[:, i_spell], dtype=np.float32) > 0.5
    is_wincon_lut = np.asarray(encoder.card_stats_matrix[:, i_wincon], dtype=np.float32) > 0.5
    is_ability_lut = np.asarray(encoder.card_stats_matrix[:, i_ability], dtype=np.float32) > 0.5
    n_vocab = max(1, len(is_spell_lut))
    vocab_names = getattr(encoder, "vocab_names", None)
    if vocab_names is None:
        is_eq_lut = np.zeros(n_vocab, dtype=bool)
    else:
        is_eq_lut = np.asarray(
            [hero_or_evo_base_name(str(n)) == "Earthquake" for n in vocab_names], dtype=bool
        )
        if len(is_eq_lut) < n_vocab:
            is_eq_lut = np.pad(is_eq_lut, (0, n_vocab - len(is_eq_lut)), constant_values=False)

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

            chunk: dict[str, np.ndarray] = {}
            acts_arr = np.zeros(sl, dtype=np.int64)
            dones_arr = np.ones(sl, dtype=np.float32)
            valid_arr = np.zeros(sl, dtype=bool)
            hand_ids_arr: np.ndarray | None = None
            max_t = min(sl, eff_burn_in + int(spec.eval_steps))
            last_t = -1

            for t in range(eff_burn_in, max_t):
                if vb.dones[0]:
                    break
                step_i = t - eff_burn_in
                cur_obs = vb.observations[0, 0]
                cur_mask = vb.masks[0, 0]
                enc_step = encoder.encode_batch(
                    vb.observations[0:1, 0],
                    vb.masks[0:1, 0],
                    stream_ids=np.array([0], dtype=np.int64),
                )
                if not chunk:
                    drill_keys = list(_ACTOR_OBS_KEYS)
                    if enc_step.tower_archetype_ids is not None:
                        drill_keys.extend(
                            [
                                "tower_archetype_ids",
                                "tower_spec_stats",
                                "tower_princess_dyn",
                                "tower_king_dyn",
                                "tower_spatial",
                            ]
                        )
                    for k in drill_keys:
                        src0 = getattr(enc_step, k)[0]
                        dt = _COMPACT_DTYPES.get(k, src0.dtype)
                        arr = np.zeros((sl, *src0.shape), dtype=dt)
                        if k in ("type_mask", "slot_mask", "tile_mask"):
                            arr[:, ..., 0] = True
                        chunk[k] = arr
                    hand_ids_arr = chunk["hand_ids"]

                for k in (
                    list(_ACTOR_OBS_KEYS)
                    + (
                        [
                            "tower_archetype_ids",
                            "tower_spec_stats",
                            "tower_princess_dyn",
                            "tower_king_dyn",
                            "tower_spatial",
                        ]
                        if enc_step.tower_archetype_ids is not None
                        else []
                    )
                ):
                    src = getattr(enc_step, k)[0]
                    dt = _COMPACT_DTYPES.get(k, src.dtype)
                    chunk[k][t] = np.asarray(src, dtype=dt)

                a0 = int(ref_pol(cur_obs, cur_mask, rng))
                is_legal = is_action_legal_for_factorized_masks(
                    a0,
                    enc_step.type_mask[0],
                    enc_step.slot_mask[0],
                    enc_step.tile_mask[0],
                )
                acts_arr[t] = a0 if is_legal else ACTION_WAIT
                dones_arr[t] = 0.0
                valid_arr[t] = is_legal
                last_t = t

                a1 = ACTION_WAIT
                if step_i in followup_map:
                    f_card, f_tile = followup_map[step_i]
                    f_sl = _find_card_slot(vb.observations[0, 1], s, name_to_id[f_card])
                    if f_sl is not None:
                        cand = _nearest_open_tile(vb.masks[0, 1], s, f_sl, f_tile[0], f_tile[1])
                        if cand is not None:
                            a1 = cand

                vb.actions[0, 0] = a0
                vb.actions[0, 1] = a1
                vb.step()
                if vb.dones[0]:
                    dones_arr[t] = 1.0
                    break

            if not chunk or hand_ids_arr is None or last_t < eff_burn_in:
                continue
            dones_arr[last_t] = 1.0

            is_play_sl = (
                valid_arr & (acts_arr >= ACTION_PLAY_CARD) & (acts_arr < FIRST_ABILITY_ACTION)
            )
            is_ab_act_sl = valid_arr & (acts_arr >= FIRST_ABILITY_ACTION)
            if (
                int(is_play_sl[eff_burn_in:].sum()) <= 0
                and int(is_ab_act_sl[eff_burn_in:].sum()) <= 0
            ):
                continue
            is_spell_play = np.zeros(sl, dtype=bool)
            is_eq_play = np.zeros(sl, dtype=bool)
            is_bldg_play = np.zeros(sl, dtype=bool)
            is_wincon_play = np.zeros(sl, dtype=bool)
            is_ability_play = np.zeros(sl, dtype=bool)
            play_idx = np.flatnonzero(is_play_sl)
            if len(play_idx) > 0:
                slots = np.clip(
                    (acts_arr[play_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1
                )
                cids = np.clip(hand_ids_arr[play_idx, slots], 0, n_vocab - 1)
                is_spell_play[play_idx] = is_spell_lut[cids]
                is_eq_play[play_idx] = is_eq_lut[cids]
                is_bldg_play[play_idx] = is_bldg_lut[cids]
                is_wincon_play[play_idx] = is_wincon_lut[cids]
                is_ability_play[play_idx] = is_ability_lut[cids]
            is_ability_play = is_ability_play | is_ab_act_sl
            is_wb_play = is_wincon_play | is_bldg_play
            is_sb_play = is_spell_play | is_wb_play

            chunk["actions"] = acts_arr
            chunk["dones"] = dones_arr
            chunk["valid"] = valid_arr
            chunk["is_spell_play"] = is_spell_play
            chunk["is_eq_play"] = is_eq_play
            chunk["is_wincon_bldg_play"] = is_wb_play
            chunk["is_sb_play"] = is_sb_play
            chunk["is_ability_play"] = is_ability_play
            chunk["is_micro_drill"] = np.ones(sl, dtype=bool)
            chunks.append(chunk)
    return chunks


def collect_win_filtered_everlight_bc_aux_chunks(
    encoder: ObsEncoder,
    everlight_opponent: Any,
    everlight_catalog: Any | None = None,
    *,
    num_episodes: int = 16,
    max_chunks: int = 16,
    seq_len: int = 32,
    burn_in: int = 8,
    decision_ticks: int = 10,
    fast_chain_ticks: int = 1,
    max_fast_chain: int = 3,
    level: int = 11,
    tower_level: int = 11,
    threads: int = 2,
    seed: int = 40_000,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> tuple[list[dict[str, np.ndarray]], dict[str, int]]:
    """Collect win-filtered Everlight HOG_26_EQ games vs SearchTeacher(d=0) for bc_aux."""
    from crforge_env import LadderConfig, SideSetup, VectorBattle

    from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
    from teachers.fl_royale_adapter import CrforgeToFirstLightAdapter, FirstLightCatalogIndex

    if int(num_episodes) <= 0 or int(max_chunks) <= 0 or everlight_opponent is None:
        return [], {"episodes": 0, "wins": 0, "chunks": 0}

    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    fl_catalog = everlight_catalog or FirstLightCatalogIndex(
        getattr(everlight_opponent, "firstlight_dir", None)
    )
    eps = max(1, int(num_episodes))
    batch_envs = min(8, eps)
    use_chain = 0 < int(fast_chain_ticks) < int(decision_ticks)
    vb_ticks = int(fast_chain_ticks) if use_chain else int(decision_ticks)
    sub_steps = max(1, int(decision_ticks) // vb_ticks)
    max_ch = min(max(1, int(max_fast_chain)), sub_steps)

    teacher_d0 = SearchTeacher(depth=0, card_stats=encoder.card_stats, install=inst, tables=tbl)
    opp_rngs = [np.random.default_rng(int(seed) + 100 + i) for i in range(batch_envs)]
    winning_episodes: list[dict[str, Any]] = []
    total_eps = 0

    try:
        with VectorBattle(
            batch_envs,
            min(max(1, int(threads)), batch_envs),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=vb_ticks,
                level=int(level),
                tower_level=int(tower_level),
                max_ticks=0,
            ),
            jvm_args=default_jvm_args(),
        ) as vb:
            vb.set_autoreset(True)
            teacher_d0.bind(vb)
            s = vb.schema
            vocab = vb.vocabulary
            winner_idx = s.info["winner"]
            fault_idx = s.info["fault"]

            for start_ep in range(0, eps, batch_envs):
                n_chunk = min(batch_envs, eps - start_ep)
                seeds_list: list[int] = []
                d0_list: list[list[str]] = []
                d1_list: list[list[str]] = []
                sl0_list: list[list[int]] = []
                sl1_list: list[list[int]] = []
                st0_list: list[SideSetup] = []
                st1_list: list[SideSetup] = []
                fl_seats = np.zeros(batch_envs, dtype=np.int32)
                for i in range(batch_envs):
                    ep_idx = start_ep + (i if i < n_chunk else 0)
                    f_seat = ep_idx % 2
                    fl_seats[i] = f_seat
                    opp_deck = META_OPPONENT_DECKS[ep_idx % len(META_OPPONENT_DECKS)]
                    seeds_list.append(int(seed) + ep_idx)
                    if f_seat == 0:
                        d0_list.append(list(HOG_26_EQ.cards))
                        sl0_list.append(list(HOG_26_EQ.slots))
                        st0_list.append(SideSetup(towers=HOG_26_EQ.tower_troop))
                        d1_list.append(list(opp_deck.cards))
                        sl1_list.append(list(opp_deck.slots))
                        st1_list.append(SideSetup(towers=opp_deck.tower_troop))
                    else:
                        d0_list.append(list(opp_deck.cards))
                        sl0_list.append(list(opp_deck.slots))
                        st0_list.append(SideSetup(towers=opp_deck.tower_troop))
                        d1_list.append(list(HOG_26_EQ.cards))
                        sl1_list.append(list(HOG_26_EQ.slots))
                        st1_list.append(SideSetup(towers=HOG_26_EQ.tower_troop))

                encoder.reset_trackers()
                vb.reset(
                    seeds_list,
                    d0_list,
                    d1_list,
                    slots0=sl0_list,
                    slots1=sl1_list,
                    setup0=st0_list,
                    setup1=st1_list,
                )
                done_ep = np.zeros(batch_envs, dtype=bool)
                done_ep[n_chunk:] = True
                tick_in_window = 0
                ep_bufs: list[dict[str, Any]] = [
                    {**{k: [] for k in _ACTOR_OBS_KEYS}, "actions": [], "dones": [], "valid": []}
                    for _ in range(n_chunk)
                ]
                fl_adapters: dict[int, Any] = {}
                for i in range(n_chunk):
                    f_seat = int(fl_seats[i])
                    sid = f"el_win_bc_{i}"
                    adapter = CrforgeToFirstLightAdapter(
                        fl_catalog,
                        s,
                        vocab,
                        seat=f_seat,
                        own_deck=d0_list[i] if f_seat == 0 else d1_list[i],
                        own_slots=sl0_list[i] if f_seat == 0 else sl1_list[i],
                        enemy_deck=d1_list[i] if f_seat == 0 else d0_list[i],
                        enemy_slots=sl1_list[i] if f_seat == 0 else sl0_list[i],
                        own_tower_troop=st0_list[i].towers if f_seat == 0 else st1_list[i].towers,
                        enemy_tower_troop=st1_list[i].towers if f_seat == 0 else st0_list[i].towers,
                        episode_id=f"el_win_bc_{seed}_{start_ep + i}",
                        seed=int(seed + start_ep + i),
                    )
                    fl_adapters[i] = adapter
                    everlight_opponent.start_session(
                        sid, adapter, vb.observations[i, f_seat], vb.masks[i, f_seat]
                    )

                try:
                    while not bool(done_ep.all()):
                        active = np.flatnonzero(~done_ep)
                        full_actions = np.zeros((batch_envs, 2), dtype=np.int32)
                        if tick_in_window == 0:
                            fl_items = [
                                (
                                    f"el_win_bc_{int(i)}",
                                    fl_adapters[int(i)],
                                    vb.observations[int(i), int(fl_seats[int(i)])],
                                    vb.masks[int(i), int(fl_seats[int(i)])],
                                )
                                for i in active
                            ]
                            fl_acts = everlight_opponent.step_batch(fl_items, sample=False)
                            enc = encoder.encode_batch(
                                vb.observations[active, fl_seats[active]],
                                vb.masks[active, fl_seats[active]],
                                stream_ids=active * 2 + fl_seats[active],
                            )
                            for k_idx, i in enumerate(active):
                                env_i = int(i)
                                f_seat = int(fl_seats[env_i])
                                o_seat = 1 - f_seat
                                fl_act = int(fl_acts[k_idx])
                                full_actions[env_i, f_seat] = fl_act
                                full_actions[env_i, o_seat] = int(
                                    teacher_d0(
                                        vb.observations[env_i, o_seat],
                                        vb.masks[env_i, o_seat],
                                        opp_rngs[env_i],
                                    )
                                )
                                buf = ep_bufs[env_i]
                                for key in _ACTOR_OBS_KEYS:
                                    arr = np.asarray(getattr(enc, key)[k_idx])
                                    dt = _COMPACT_DTYPES.get(key)
                                    buf[key].append(
                                        arr.astype(dt, copy=True)
                                        if dt is not None
                                        else np.array(arr, copy=True)
                                    )
                                is_legal = is_action_legal_for_factorized_masks(
                                    fl_act,
                                    enc.type_mask[k_idx],
                                    enc.slot_mask[k_idx],
                                    enc.tile_mask[k_idx],
                                )
                                buf["actions"].append(fl_act if is_legal else ACTION_WAIT)
                                buf["dones"].append(0.0)
                                buf["valid"].append(is_legal)
                        elif use_chain and tick_in_window < max_ch:
                            pass
                        vb.step(full_actions)
                        tick_in_window = (tick_in_window + 1) % sub_steps
                        for i in active:
                            if bool(vb.dones[i]):
                                env_i = int(i)
                                done_ep[env_i] = True
                                total_eps += 1
                                buf = ep_bufs[env_i]
                                if buf["dones"]:
                                    buf["dones"][-1] = 1.0
                                winner = int(vb.infos[env_i, winner_idx])
                                fault = int(vb.infos[env_i, fault_idx])
                                if (
                                    fault == 0
                                    and winner == int(fl_seats[env_i])
                                    and len(buf["actions"]) > 0
                                ):
                                    winning_episodes.append(
                                        {
                                            **{
                                                key: np.stack(buf[key], axis=0)
                                                for key in _ACTOR_OBS_KEYS
                                            },
                                            "actions": np.asarray(buf["actions"], dtype=np.int64),
                                            "dones": np.asarray(buf["dones"], dtype=np.float32),
                                            "valid": np.asarray(buf["valid"], dtype=bool),
                                        }
                                    )
                                everlight_opponent.end_session(f"el_win_bc_{env_i}")
                finally:
                    for i in range(n_chunk):
                        everlight_opponent.end_session(f"el_win_bc_{int(i)}")
    finally:
        teacher_d0.close()

    if not winning_episodes:
        return [], {"episodes": total_eps, "wins": 0, "chunks": 0}

    chunks = extract_bc_aux_chunks(
        winning_episodes,
        encoder.card_stats_matrix,
        seq_len=int(seq_len),
        max_chunks=int(max_chunks),
        seed=int(seed) + 29,
        spell_quota_frac=0.45,
        wincon_bldg_quota_frac=0.35,
        ability_quota_frac=0.20,
        burn_in=int(burn_in),
    )
    vocab_names = getattr(encoder, "vocab_names", None)
    n_vocab = len(encoder.card_stats_matrix)
    if vocab_names is not None:
        is_eq_lut = np.asarray(
            [hero_or_evo_base_name(str(n)) == "Earthquake" for n in vocab_names], dtype=bool
        )
        if len(is_eq_lut) < n_vocab:
            is_eq_lut = np.pad(is_eq_lut, (0, n_vocab - len(is_eq_lut)), constant_values=False)
    else:
        is_eq_lut = np.zeros(n_vocab, dtype=bool)
    for ch in chunks:
        acts = ch["actions"]
        v_sl = ch["valid"]
        p_sl = v_sl & (acts >= ACTION_PLAY_CARD) & (acts < FIRST_ABILITY_ACTION)
        is_eq_sl = np.zeros(len(acts), dtype=bool)
        if np.any(p_sl):
            p_idx = np.flatnonzero(p_sl)
            slots = np.clip((acts[p_idx] - ACTION_PLAY_CARD) // NUM_TILES, 0, HAND_SLOTS - 1)
            cids = np.clip(ch["hand_ids"][p_idx, slots], 0, n_vocab - 1)
            is_eq_sl[p_idx] = is_eq_lut[cids]
        ch["is_eq_play"] = is_eq_sl
        ch["is_el_win_bc"] = np.ones(len(acts), dtype=bool)
    chunks.sort(
        key=lambda ch: (
            int(ch["is_eq_play"].sum()),
            int(ch["is_spell_play"].sum()),
            int(ch["is_wincon_bldg_play"].sum()),
        ),
        reverse=True,
    )
    chunks = chunks[: int(max_chunks)]
    return chunks, {
        "episodes": total_eps,
        "wins": len(winning_episodes),
        "chunks": len(chunks),
    }


def collect_onpolicy_el_loss_d1_aux_chunks(
    model: DilatedResNetGRU,
    encoder: ObsEncoder,
    everlight_opponent: Any,
    everlight_catalog: Any | None,
    device: torch.device,
    *,
    num_episodes: int = 8,
    max_chunks: int = 24,
    seq_len: int = 32,
    burn_in: int = 8,
    decision_ticks: int = 10,
    fast_chain_ticks: int = 1,
    max_fast_chain: int = 3,
    level: int = 11,
    tower_level: int = 11,
    horizon_ticks: int = 60,
    max_candidates: int = 4,
    relabel_stride: int = 2,
    spell_quota_frac: float = 0.50,
    wincon_bldg_quota_frac: float = 0.30,
    ability_quota_frac: float = 0.20,
    use_amp: bool = False,
    threads: int = 2,
    seed: int = 30_000,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> tuple[list[dict[str, np.ndarray]], dict[str, int]]:
    """Run on-policy games vs Everlight and relabel losing states with `SearchTeacher(d=1)`."""
    from crforge_env import LadderConfig, SideSetup, VectorBattle

    from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
    from teachers.fl_royale_adapter import CrforgeToFirstLightAdapter, FirstLightCatalogIndex

    if int(num_episodes) <= 0 or int(max_chunks) <= 0 or everlight_opponent is None:
        return [], {"episodes": 0, "losses": 0, "chunks": 0}

    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    fl_catalog = everlight_catalog or FirstLightCatalogIndex(
        getattr(everlight_opponent, "firstlight_dir", None)
    )
    eps = max(1, int(num_episodes))
    batch_envs = min(8, eps)
    use_chain = 0 < int(fast_chain_ticks) < int(decision_ticks)
    vb_ticks = int(fast_chain_ticks) if use_chain else int(decision_ticks)
    sub_steps = max(1, int(decision_ticks) // vb_ticks)
    max_ch = min(max(1, int(max_fast_chain)), sub_steps)
    stride = max(1, int(relabel_stride))
    amp_enabled = bool(use_amp and device.type == "cuda")

    was_training = model.training
    model.eval()
    teacher_d1 = SearchTeacher(
        depth=1,
        max_candidates=max(1, int(max_candidates)),
        horizon_ticks=max(5, int(horizon_ticks)),
        card_stats=encoder.card_stats,
        install=inst,
        tables=tbl,
    )
    teacher_rng = np.random.default_rng(int(seed) + 41)
    losing_episodes: list[dict[str, Any]] = []
    total_eps = 0

    try:
        with VectorBattle(
            batch_envs,
            min(max(1, int(threads)), batch_envs),
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=vb_ticks,
                level=int(level),
                tower_level=int(tower_level),
                max_ticks=0,
            ),
            jvm_args=default_jvm_args(),
        ) as vb:
            vb.set_autoreset(True)
            teacher_d1.bind(vb)
            s = vb.schema
            vocab = vb.vocabulary
            ab_cmd_idx = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)
            ab_slots = min(s.ability_slots, len(ab_cmd_idx))
            winner_idx = s.info["winner"]

            for start_ep in range(0, eps, batch_envs):
                n_chunk = min(batch_envs, eps - start_ep)
                seeds_list: list[int] = []
                d0_list: list[list[str]] = []
                d1_list: list[list[str]] = []
                sl0_list: list[list[int]] = []
                sl1_list: list[list[int]] = []
                st0_list: list[SideSetup] = []
                st1_list: list[SideSetup] = []
                cand_seats = np.zeros(batch_envs, dtype=np.int32)
                for i in range(batch_envs):
                    ep_idx = start_ep + (i if i < n_chunk else 0)
                    c_seat = ep_idx % 2
                    cand_seats[i] = c_seat
                    opp_deck = META_OPPONENT_DECKS[ep_idx % len(META_OPPONENT_DECKS)]
                    seeds_list.append(int(seed) + ep_idx)
                    if c_seat == 0:
                        d0_list.append(list(HOG_26_EQ.cards))
                        sl0_list.append(list(HOG_26_EQ.slots))
                        st0_list.append(SideSetup(towers=HOG_26_EQ.tower_troop))
                        d1_list.append(list(opp_deck.cards))
                        sl1_list.append(list(opp_deck.slots))
                        st1_list.append(SideSetup(towers=opp_deck.tower_troop))
                    else:
                        d0_list.append(list(opp_deck.cards))
                        sl0_list.append(list(opp_deck.slots))
                        st0_list.append(SideSetup(towers=opp_deck.tower_troop))
                        d1_list.append(list(HOG_26_EQ.cards))
                        sl1_list.append(list(HOG_26_EQ.slots))
                        st1_list.append(SideSetup(towers=HOG_26_EQ.tower_troop))

                vb.reset(
                    seeds_list,
                    d0_list,
                    d1_list,
                    slots0=sl0_list,
                    slots1=sl1_list,
                    setup0=st0_list,
                    setup1=st1_list,
                )
                hx = model.init_hidden(batch_envs, device)
                done_ep = np.zeros(batch_envs, dtype=bool)
                done_ep[n_chunk:] = True
                tick_in_window = 0
                macro_step = np.zeros(batch_envs, dtype=np.int64)
                cand_chain_cnt = np.zeros(batch_envs, dtype=np.int32)
                cand_last_nw = np.zeros(batch_envs, dtype=bool)

                ep_bufs: list[dict[str, Any]] = [
                    {**{k: [] for k in _ACTOR_OBS_KEYS}, "actions": [], "dones": [], "valid": []}
                    for _ in range(n_chunk)
                ]
                fl_adapters: dict[int, Any] = {}
                for i in range(n_chunk):
                    o_seat = 1 - int(cand_seats[i])
                    sid = f"el_relabel_{i}"
                    adapter = CrforgeToFirstLightAdapter(
                        fl_catalog,
                        s,
                        vocab,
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
                        episode_id=f"el_relabel_{seed}_{start_ep + i}",
                        seed=int(seed + start_ep + i),
                    )
                    fl_adapters[i] = adapter
                    everlight_opponent.start_session(
                        sid, adapter, vb.observations[i, o_seat], vb.masks[i, o_seat]
                    )

                try:
                    while not bool(done_ep.all()):
                        active = np.flatnonzero(~done_ep)
                        full_actions = np.zeros((batch_envs, 2), dtype=np.int32)
                        if tick_in_window == 0:
                            cand_chain_cnt[active] = 0
                            cand_last_nw[active] = False
                            fl_items = [
                                (
                                    f"el_relabel_{int(i)}",
                                    fl_adapters[int(i)],
                                    vb.observations[int(i), 1 - int(cand_seats[int(i)])],
                                    vb.masks[int(i), 1 - int(cand_seats[int(i)])],
                                )
                                for i in active
                            ]
                            fl_acts = everlight_opponent.step_batch(fl_items, sample=False)
                            for i, act_v in zip(active, fl_acts, strict=True):
                                full_actions[int(i), 1 - int(cand_seats[int(i)])] = int(act_v)

                            enc = encoder.encode_batch(
                                vb.observations[active, cand_seats[active]],
                                vb.masks[active, cand_seats[active]],
                                stream_ids=active * 2 + cand_seats[active],
                            )
                            with torch.no_grad():
                                with torch.autocast(
                                    device_type=device.type, enabled=amp_enabled
                                ):
                                    dist, _, _, next_hx = model.forward_step(
                                        enc.to_torch(device),
                                        hx[:, active],
                                        include_critic_full=False,
                                    )
                                acts = model.action_head.greedy(dist).cpu().numpy().astype(np.int32)
                            hx[:, active] = next_hx.float()

                            # Relabel selected active macro steps with SearchTeacher(d=1)
                            relabel_pos: list[int] = []
                            for k_idx, i in enumerate(active):
                                if (int(macro_step[i]) % stride) == 0 and bool(
                                    enc.type_mask[k_idx, 1:].any()
                                ):
                                    relabel_pos.append(k_idx)
                            t_acts_map: dict[int, int] = {}
                            if relabel_pos:
                                rel_envs = active[np.asarray(relabel_pos, dtype=np.int64)]
                                rel_seats = cand_seats[rel_envs]
                                t_acts = teacher_d1.act_batch(
                                    vb, rel_envs, rel_seats, teacher_rng
                                )
                                for r_k, t_a in zip(relabel_pos, t_acts, strict=True):
                                    t_acts_map[int(active[r_k])] = int(t_a)

                            for k_idx, i in enumerate(active):
                                env_i = int(i)
                                buf = ep_bufs[env_i]
                                for key in _ACTOR_OBS_KEYS:
                                    arr = np.asarray(getattr(enc, key)[k_idx])
                                    dt = _COMPACT_DTYPES.get(key)
                                    buf[key].append(
                                        arr.astype(dt, copy=True)
                                        if dt is not None
                                        else np.array(arr, copy=True)
                                    )
                                in_map = env_i in t_acts_map
                                t_act = t_acts_map.get(env_i, ACTION_WAIT)
                                is_legal = in_map and is_action_legal_for_factorized_masks(
                                    t_act,
                                    enc.type_mask[k_idx],
                                    enc.slot_mask[k_idx],
                                    enc.tile_mask[k_idx],
                                )
                                buf["actions"].append(t_act if is_legal else ACTION_WAIT)
                                buf["dones"].append(0.0)
                                buf["valid"].append(bool(is_legal))
                                macro_step[env_i] += 1

                                act_i = int(acts[k_idx])
                                full_actions[env_i, int(cand_seats[env_i])] = act_i
                                if act_i != ACTION_WAIT:
                                    cand_last_nw[env_i] = True
                                    cand_chain_cnt[env_i] = 1
                        else:
                            chain_list: list[int] = []
                            if use_chain:
                                for i in active:
                                    c_seat = int(cand_seats[i])
                                    has_ch = bool(
                                        vb.masks[i, c_seat, 1:FIRST_ABILITY_ACTION].any()
                                    ) or any(
                                        bool(vb.masks[i, c_seat, FIRST_ABILITY_ACTION + k])
                                        and int(vb.observations[i, c_seat, ab_cmd_idx[k]]) <= 0
                                        for k in range(ab_slots)
                                    )
                                    if cand_last_nw[i] and cand_chain_cnt[i] < max_ch and has_ch:
                                        chain_list.append(int(i))
                                    else:
                                        cand_last_nw[i] = False
                            if chain_list:
                                ch_arr = np.asarray(chain_list, dtype=np.int64)
                                enc_ch = encoder.encode_batch(
                                    vb.observations[ch_arr, cand_seats[ch_arr]],
                                    vb.masks[ch_arr, cand_seats[ch_arr]],
                                    stream_ids=ch_arr * 2 + cand_seats[ch_arr],
                                )
                                with torch.no_grad():
                                    with torch.autocast(
                                        device_type=device.type, enabled=amp_enabled
                                    ):
                                        dist_ch, _, _, next_hx_ch = model.forward_step(
                                            enc_ch.to_torch(device),
                                            hx[:, ch_arr],
                                            include_critic_full=False,
                                        )
                                    acts_ch = (
                                        model.action_head.greedy(dist_ch)
                                        .cpu()
                                        .numpy()
                                        .astype(np.int32)
                                    )
                                hx[:, ch_arr] = next_hx_ch.float()
                                for k_idx, i in enumerate(ch_arr):
                                    act_i = int(acts_ch[k_idx])
                                    full_actions[i, int(cand_seats[i])] = act_i
                                    if act_i != ACTION_WAIT:
                                        cand_chain_cnt[i] += 1
                                    else:
                                        cand_last_nw[i] = False

                        vb.step(full_actions)
                        tick_in_window = (tick_in_window + 1) % sub_steps
                        for i in active:
                            if bool(vb.dones[i]):
                                env_i = int(i)
                                done_ep[env_i] = True
                                total_eps += 1
                                buf = ep_bufs[env_i]
                                if buf["dones"]:
                                    buf["dones"][-1] = 1.0
                                winner = int(vb.infos[env_i, winner_idx])
                                if winner != int(cand_seats[env_i]) and len(buf["actions"]) > 0:
                                    losing_episodes.append(
                                        {
                                            **{
                                                key: np.stack(buf[key], axis=0)
                                                for key in _ACTOR_OBS_KEYS
                                            },
                                            "actions": np.asarray(buf["actions"], dtype=np.int64),
                                            "dones": np.asarray(buf["dones"], dtype=np.float32),
                                            "valid": np.asarray(buf["valid"], dtype=bool),
                                        }
                                    )
                                everlight_opponent.end_session(f"el_relabel_{env_i}")
                finally:
                    for i in range(n_chunk):
                        everlight_opponent.end_session(f"el_relabel_{int(i)}")
    finally:
        teacher_d1.close()
        model.train(was_training)

    if not losing_episodes:
        return [], {"episodes": total_eps, "losses": 0, "chunks": 0}

    chunks = extract_bc_aux_chunks(
        losing_episodes,
        encoder.card_stats_matrix,
        seq_len=int(seq_len),
        max_chunks=int(max_chunks),
        seed=int(seed) + 19,
        spell_quota_frac=float(spell_quota_frac),
        wincon_bldg_quota_frac=float(wincon_bldg_quota_frac),
        ability_quota_frac=float(ability_quota_frac),
        burn_in=int(burn_in),
    )
    for ch in chunks:
        ch["is_el_relabel"] = np.ones(int(seq_len), dtype=bool)
    return chunks, {
        "episodes": total_eps,
        "losses": len(losing_episodes),
        "chunks": len(chunks),
    }


def _dist_info() -> tuple[int, int]:
    if torch_dist.is_available() and torch_dist.is_initialized():
        return torch_dist.get_rank(), torch_dist.get_world_size()
    return 0, 1


def _broadcast_model(model: nn.Module, src: int = 0) -> None:
    if not (
        torch_dist.is_available()
        and torch_dist.is_initialized()
        and torch_dist.get_world_size() > 1
    ):
        return
    for p in model.parameters():
        torch_dist.broadcast(p.data, src=src)


def _sync_model_grads(model: nn.Module, world_size: int) -> None:
    if world_size <= 1 or not (torch_dist.is_available() and torch_dist.is_initialized()):
        return
    inv = 1.0 / float(world_size)
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        else:
            p.grad.mul_(inv)
        torch_dist.all_reduce(p.grad, op=torch_dist.ReduceOp.SUM)


def train_bc_warmstart(
    cfg: BCWarmstartConfig,
    *,
    model: DilatedResNetGRU | None = None,
    model_config: DilatedResNetGRUConfig | None = None,
    env: CrforgeVecEnv | None = None,
    encoder: ObsEncoder | None = None,
    reward_cfg: RewardConfig | None = None,
    out_path: str | Path | None = None,
    device: str | torch.device = "auto",
    aux_max_chunks: int = 0,
    aux_seq_len: int | None = None,
    aux_sb_cap_frac: float = 0.65,
    aux_spell_quota_frac: float = 0.40,
    aux_wincon_bldg_quota_frac: float = 0.20,
    aux_burn_in: int = 0,
) -> dict[str, Any]:
    """Run SearchTeacher collection and supervised stateful BPTT BC pretraining."""
    rank, world_size = _dist_info()
    is_dist = world_size > 1
    is_main = rank == 0

    if device == "auto":
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0")) if is_dist else 0
            dev = torch.device(f"cuda:{local_rank}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    collect_cfg = (
        dataclasses.replace(
            cfg,
            episodes=max(1, math.ceil(int(cfg.episodes) / world_size)),
            seed=int(cfg.seed) + 100_000 * rank,
        )
        if is_dist
        else cfg
    )

    owns_env = env is None
    if env is None:
        env_cfg = EnvConfig(
            num_envs=collect_cfg.num_envs,
            threads=collect_cfg.threads,
            decision_ticks=collect_cfg.decision_ticks,
            fast_chain_ticks=collect_cfg.fast_chain_ticks,
            max_fast_chain=collect_cfg.max_fast_chain,
            level=collect_cfg.level,
            tower_level=collect_cfg.tower_level,
            max_ticks=collect_cfg.max_ticks,
            inactivity_limit_seconds=collect_cfg.inactivity_limit_seconds,
            inactivity_mode=collect_cfg.inactivity_mode,
            force_opening_play=collect_cfg.force_opening_play,
            opening_trigger_elixir=collect_cfg.opening_trigger_elixir,
            opening_cycle_max_cost=collect_cfg.opening_cycle_max_cost,
            delay=DelayWrapperConfig(
                enabled=collect_cfg.extra_delay_enabled,
                min_ticks=collect_cfg.extra_delay_min_ticks,
                max_ticks=collect_cfg.extra_delay_max_ticks,
                decision_ticks=collect_cfg.decision_ticks,
            ),
            jvm_heap=collect_cfg.jvm_heap,
            seed=collect_cfg.seed,
            install=collect_cfg.install,
            tables=collect_cfg.tables,
        )
        env = CrforgeVecEnv(env_cfg)

    try:
        if encoder is None:
            card_stats = CardStatsTable(env.tables_dir)
            encoder = ObsEncoder(env.schema, env.vb.vocabulary, card_stats)

        if model is None:
            mcfg = model_config or DilatedResNetGRUConfig()
            model = DilatedResNetGRU(encoder.card_stats_matrix, mcfg).to(dev)
        else:
            model = model.to(dev)
        if is_dist:
            _broadcast_model(model, src=0)

        raw_episodes, collect_stats = collect_teacher_episodes(
            collect_cfg, env=env, encoder=encoder, reward_cfg=reward_cfg
        )
        if not raw_episodes:
            raise RuntimeError("collect_teacher_episodes returned 0 completed episodes")

        ep_specs: list[tuple[int, bool]] = [(i, False) for i in range(len(raw_episodes))]
        if collect_cfg.mirror_augment:
            ep_specs.extend((i, True) for i in range(len(raw_episodes)))
        total_ep_views = len(ep_specs)
        total_steps_approx = sum(len(raw_episodes[i]["actions"]) for i, _ in ep_specs)
        target_bsz = (
            max(1, int(cfg.batch_episodes) // world_size)
            if is_dist
            else int(cfg.batch_episodes)
        )
        bsz = min(max(1, target_bsz), total_ep_views)
        est_chunks_per_epoch = max(
            1, math.ceil(total_steps_approx / max(1, bsz * int(cfg.seq_len)))
        )
        if is_dist:
            est_t = torch.tensor([est_chunks_per_epoch], dtype=torch.long, device=dev)
            torch_dist.all_reduce(est_t, op=torch_dist.ReduceOp.MIN)
            est_chunks_per_epoch = max(1, int(est_t.item()))
        total_optim_steps = max(1, int(cfg.epochs) * est_chunks_per_epoch)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_optim_steps, eta_min=0.1 * cfg.lr
        )
        rng = np.random.default_rng(cfg.seed + 999 + 100_000 * rank)
        seq_len = max(1, int(cfg.seq_len))
        optim_step = 0

        if is_main:
            print(
                f"[BC] collected={len(raw_episodes)} eps/rank ({total_ep_views} post-mirror/rank, "
                f"world={world_size}, teacher_wr={collect_stats['win_rate'] * 100:.1f}%, "
                f"play={collect_stats['play_rate'] * 100:.1f}%, "
                f"forced={collect_stats['forced_rate'] * 100:.2f}%, "
                f"{collect_stats['elapsed_s']:.1f}s)",
                flush=True,
            )

        epoch_history: list[dict[str, float]] = []
        mir_coef = float(cfg.bc_mirror_logit_mse_coef)
        for epoch in range(1, max(1, int(cfg.epochs)) + 1):
            ep_t0 = time.time()
            model.train()
            stream_plans, t_max = _plan_streams(raw_episodes, ep_specs, bsz, rng)
            cursors = [0] * bsz
            hx = model.init_hidden(bsz, dev)
            mir_hx = model.init_hidden(bsz, dev) if mir_coef > 0.0 else None

            sum_loss = 0.0
            sum_type = 0.0
            sum_slot = 0.0
            sum_tile = 0.0
            sum_mir = 0.0
            sum_vf = 0.0
            sum_vo = 0.0
            sum_pwin = 0.0
            n_chunks = 0

            local_chunks = max(1, math.ceil(t_max / seq_len))
            if is_dist:
                lc_t = torch.tensor([local_chunks], dtype=torch.long, device=dev)
                torch_dist.all_reduce(lc_t, op=torch_dist.ReduceOp.MIN)
                sync_chunks = max(1, int(lc_t.item()))
            else:
                sync_chunks = local_chunks

            for c_idx in range(sync_chunks):
                t0 = c_idx * seq_len
                t1 = min(t_max, t0 + seq_len)
                cur_t = t1 - t0
                chunk = _extract_stream_chunk(
                    raw_episodes, stream_plans, t0, t1, cursors=cursors
                )
                seq_obs = {k: torch.from_numpy(chunk[k]).to(dev) for k in _ENCODER_KEYS}
                acts_t = torch.from_numpy(chunk["actions"]).to(dev)
                rets_t = torch.from_numpy(chunk["returns"]).to(dev)
                outcomes_t = torch.from_numpy(chunk["outcomes"]).to(dev)
                dones_t = torch.from_numpy(chunk["dones"]).to(dev)
                valid_t = torch.from_numpy(chunk["valid"]).to(dev)

                dist_raw, v_obs_t, v_full_t, next_hx = model.forward_sequence(
                    seq_obs, hx, dones_t, include_critic_full=True
                )
                p_win_logit_t = model.last_p_win_logit()
                hx = next_hx.detach()
                mir_raw: ActionDist | None = None
                if mir_coef > 0.0 and mir_hx is not None:
                    with torch.no_grad():
                        mir_seq_obs = mirror_dict_torch(seq_obs)
                        mir_raw, _, _, next_mir_hx = model.forward_sequence(
                            mir_seq_obs, mir_hx, dones_t, include_critic_full=False
                        )
                        mir_hx = next_mir_hx.detach()

                if not bool(valid_t.any()):
                    if is_dist:
                        optimizer.zero_grad(set_to_none=False)
                        _sync_model_grads(model, world_size)
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        optimizer.step()
                        if optim_step < total_optim_steps:
                            scheduler.step()
                            optim_step += 1
                    continue

                dist_f = _dist_fp32(dist_raw)
                acts_flat = acts_t.reshape(cur_t * bsz)
                valid_flat = valid_t.reshape(cur_t * bsz)
                rets_flat = rets_t.reshape(cur_t * bsz).float()
                vo_flat = v_obs_t.reshape(cur_t * bsz).float()
                assert v_full_t is not None
                vf_flat = v_full_t.reshape(cur_t * bsz).float()

                _, lp_t_ch, lp_s_ch, lp_tl_ch, _, _, _ = (
                    model.action_head.evaluate_actions_parts(dist_f, acts_flat)
                )

                valid_f = valid_flat.float()
                valid_cnt = valid_f.sum().clamp_min(1.0)
                policy_valid = valid_flat & (dist_f.type_mask.sum(dim=-1) > 1)
                if bool(policy_valid.any()):
                    pv_f = policy_valid.float()
                    is_play_card = (acts_flat >= ACTION_PLAY_CARD) & (
                        acts_flat < FIRST_ABILITY_ACTION
                    )
                    pos_w = torch.where(
                        is_play_card,
                        torch.full_like(pv_f, float(cfg.type_play_pos_weight)),
                        torch.ones_like(pv_f),
                    )
                    w_type = pv_f * pos_w
                    type_nll = (-lp_t_ch * w_type).sum() / w_type.sum().clamp_min(1.0)
                else:
                    type_nll = torch.zeros((), device=dev, dtype=torch.float32)

                is_play = valid_flat & (acts_flat >= ACTION_PLAY_CARD) & (
                    acts_flat < FIRST_ABILITY_ACTION
                )
                slot_multi = is_play & (dist_f.slot_mask.sum(dim=-1) > 1)
                if bool(slot_multi.any()):
                    sm_f = slot_multi.float()
                    eps_ls = float(cfg.slot_label_smoothing)
                    if eps_ls > 0.0:
                        _, lp_slot_all, _ = model.action_head._log_probs(dist_f)
                        safe_lp_s = torch.where(
                            dist_f.slot_mask, lp_slot_all, torch.zeros_like(lp_slot_all)
                        )
                        mean_legal_lp = safe_lp_s.sum(dim=-1) / dist_f.slot_mask.float().sum(
                            dim=-1
                        ).clamp_min(1.0)
                        slot_loss_vec = -((1.0 - eps_ls) * lp_s_ch + eps_ls * mean_legal_lp)
                    else:
                        slot_loss_vec = -lp_s_ch
                    slot_nll = (slot_loss_vec * sm_f).sum() / sm_f.sum().clamp_min(1.0)
                else:
                    slot_nll = torch.zeros((), device=dev, dtype=torch.float32)

                if bool(is_play.any()):
                    pl_f = is_play.float()
                    tile_nll = (-lp_tl_ch * pl_f).sum() / pl_f.sum().clamp_min(1.0)
                else:
                    tile_nll = torch.zeros((), device=dev, dtype=torch.float32)

                if mir_coef > 0.0 and mir_raw is not None:
                    mir_dist = _dist_fp32(mir_raw)
                    mir_tl_unflip = (
                        mir_dist.tile_logits.reshape(-1, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
                        .flip(-1)
                        .reshape(-1, HAND_SLOTS, NUM_TILES)
                    )
                    if bool(policy_valid.any()):
                        pv_f = policy_valid.float()
                        mir_type_vec = masked_centered_logit_mse(
                            mir_dist.type_logits,
                            dist_f.type_logits,
                            dist_f.type_mask,
                            peak_weight=0.0,
                        )
                        mir_type = (mir_type_vec * pv_f).sum() / pv_f.sum().clamp_min(1.0)
                    else:
                        mir_type = torch.zeros((), device=dev, dtype=torch.float32)
                    play_legal = valid_flat & dist_f.type_mask[:, ACTION_PLAY_CARD]
                    slot_multi_legal = play_legal & (dist_f.slot_mask.sum(dim=-1) > 1)
                    if bool(slot_multi_legal.any()):
                        sml_f = slot_multi_legal.float()
                        mir_slot_vec = masked_centered_logit_mse(
                            mir_dist.slot_logits,
                            dist_f.slot_logits,
                            dist_f.slot_mask,
                            peak_weight=0.0,
                        )
                        mir_slot = (mir_slot_vec * sml_f).sum() / sml_f.sum().clamp_min(1.0)
                    else:
                        mir_slot = torch.zeros((), device=dev, dtype=torch.float32)
                    if bool(is_play.any()):
                        pl_f = is_play.float()
                        _, lp_slot_cur_all, _ = model.action_head._log_probs(dist_f)
                        p_cur_slot = torch.where(
                            dist_f.slot_mask,
                            lp_slot_cur_all.detach().exp(),
                            torch.zeros_like(lp_slot_cur_all),
                        )
                        tile_mse_per_slot = masked_centered_logit_mse(
                            mir_tl_unflip,
                            dist_f.tile_logits,
                            dist_f.tile_mask,
                            peak_weight=float(cfg.bc_mirror_tile_peak_weight),
                        )
                        mir_tile_row = (p_cur_slot * tile_mse_per_slot).sum(dim=-1)
                        mir_tile = (mir_tile_row * pl_f).sum() / pl_f.sum().clamp_min(1.0)
                    else:
                        mir_tile = torch.zeros((), device=dev, dtype=torch.float32)
                    mir_loss = (
                        mir_type
                        + 0.5 * mir_slot
                        + float(cfg.bc_mirror_tile_weight) * mir_tile
                    )
                else:
                    mir_loss = torch.zeros((), device=dev, dtype=torch.float32)

                rets_obs = rets_flat.clamp(-1.0, 1.0)
                vf_loss = 0.5 * ((vf_flat - rets_flat).pow(2) * valid_f).sum() / valid_cnt
                vo_loss = 0.5 * ((vo_flat - rets_obs).pow(2) * valid_f).sum() / valid_cnt
                outcomes_flat = outcomes_t.reshape(cur_t * bsz).float()
                p_win_logit_flat = p_win_logit_t.reshape(cur_t * bsz).float()
                p_win_bce = nn.functional.binary_cross_entropy_with_logits(
                    p_win_logit_flat, outcomes_flat, reduction="none"
                )
                p_win_loss = (p_win_bce * valid_f).sum() / valid_cnt

                loss = (
                    cfg.type_loss_weight * type_nll
                    + cfg.slot_loss_weight * slot_nll
                    + cfg.tile_loss_weight * tile_nll
                    + mir_coef * mir_loss
                    + cfg.value_coef * vf_loss
                    + cfg.v_obs_coef * vo_loss
                    + float(cfg.p_win_coef) * p_win_loss
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if is_dist:
                    _sync_model_grads(model, world_size)
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                nonfinite = (~torch.isfinite(grad_norm)).to(device=dev, dtype=torch.int32)
                if is_dist:
                    torch_dist.all_reduce(nonfinite, op=torch_dist.ReduceOp.MAX)
                if int(nonfinite.item()) > 0:
                    optimizer.zero_grad(set_to_none=True)
                else:
                    optimizer.step()
                if optim_step < total_optim_steps:
                    scheduler.step()
                    optim_step += 1

                sum_loss += float(loss.item())
                sum_type += float(type_nll.item())
                sum_slot += float(slot_nll.item())
                sum_tile += float(tile_nll.item())
                sum_mir += float(mir_loss.item())
                sum_vf += float(vf_loss.item())
                sum_vo += float(vo_loss.item())
                sum_pwin += float(p_win_loss.item())
                n_chunks += 1

            if is_dist:
                _broadcast_model(model, src=0)

            denom = max(1, n_chunks)
            ep_metrics = {
                "epoch": float(epoch),
                "loss": sum_loss / denom,
                "type_nll": sum_type / denom,
                "slot_nll": sum_slot / denom,
                "tile_nll": sum_tile / denom,
                "mir_loss": sum_mir / denom,
                "vf_loss": sum_vf / denom,
                "vo_loss": sum_vo / denom,
                "p_win_loss": sum_pwin / denom,
                "elapsed_s": float(time.time() - ep_t0),
            }
            epoch_history.append(ep_metrics)
            if is_main:
                mir_str = f" mir={ep_metrics['mir_loss']:.3f}" if mir_coef > 0.0 else ""
                print(
                    f"[BC epoch {epoch}/{cfg.epochs}] "
                    f"loss={ep_metrics['loss']:.4f} "
                    f"type_nll={ep_metrics['type_nll']:.3f} "
                    f"slot_nll={ep_metrics['slot_nll']:.3f} "
                    f"tile_nll={ep_metrics['tile_nll']:.3f}"
                    f"{mir_str} "
                    f"vf={ep_metrics['vf_loss']:.3f} vo={ep_metrics['vo_loss']:.3f} "
                    f"pw={ep_metrics['p_win_loss']:.3f} "
                    f"({ep_metrics['elapsed_s']:.1f}s)",
                    flush=True,
                )

        raw_out = out_path if out_path is not None else cfg.out_path
        target_ckpt = Path(raw_out).expanduser().resolve()
        if is_main:
            target_ckpt.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "model_state": model.state_dict(),
                "model_config": model.config.to_dict(),
                "bc_config": asdict(cfg),
                "vocab_names": list(env.vocab_names),
                "metadata": env.vb.metadata,
                "encoder_version": ENCODER_VERSION,
                "update": 0,
                "env_steps": 0,
                "metrics": {
                    "bc_teacher_wr": float(collect_stats["win_rate"]),
                    "bc_final_loss": float(epoch_history[-1]["loss"]),
                    "bc_type_nll": float(epoch_history[-1]["type_nll"]),
                    "bc_slot_nll": float(epoch_history[-1]["slot_nll"]),
                    "bc_tile_nll": float(epoch_history[-1]["tile_nll"]),
                    "bc_mir_loss": float(epoch_history[-1]["mir_loss"]),
                    "bc_p_win_loss": float(epoch_history[-1]["p_win_loss"]),
                },
            }
            torch.save(payload, target_ckpt)
        if is_dist:
            torch_dist.barrier()
        aux_chunks: list[dict[str, np.ndarray]] = []
        if int(aux_max_chunks) > 0:
            aux_chunks = extract_bc_aux_chunks(
                raw_episodes,
                encoder.card_stats_matrix,
                seq_len=int(aux_seq_len or cfg.seq_len),
                max_chunks=int(aux_max_chunks),
                seed=int(cfg.seed) + 17 + 100_000 * rank,
                sb_cap_frac=float(aux_sb_cap_frac),
                spell_quota_frac=float(aux_spell_quota_frac),
                wincon_bldg_quota_frac=float(aux_wincon_bldg_quota_frac),
                burn_in=int(aux_burn_in),
            )
        del raw_episodes
        gc.collect()
        return {
            "checkpoint_path": str(target_ckpt),
            "collect_stats": collect_stats,
            "epochs": epoch_history,
            "total_episodes": total_ep_views,
            "aux_chunks": aux_chunks,
        }
    finally:
        if owns_env:
            env.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SearchTeacher BC warm-start for RoyaleEngine")
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--decision-ticks", type=int, default=10)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=str, default="runs/bc_init.pt")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    cfg = BCWarmstartConfig(
        enabled=True,
        episodes=args.episodes,
        epochs=args.epochs,
        lr=args.lr,
        decision_ticks=args.decision_ticks,
        num_envs=args.num_envs,
        threads=args.threads,
        seed=args.seed,
        out_path=args.out,
    )
    mcfg = DilatedResNetGRUConfig.smoke() if args.smoke else DilatedResNetGRUConfig()
    mcfg.wait_bias = 0.0
    train_bc_warmstart(cfg, model_config=mcfg, out_path=args.out, device=args.device)


if __name__ == "__main__":
    main()
