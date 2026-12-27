"""Automated evaluation gauntlet, unified policy wrappers, and anchored Elo tracker."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from crforge_env import LadderConfig, SideSetup, VectorBattle

from features.card_stats import CardStatsTable, hero_or_evo_base_name
from features.encoder import ObsEncoder
from features.mirror import mirror_actions_np, mirror_encoder_batch_np
from models import build_model_from_config
from models.action_heads import ActionDist
from models.dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from models.entity_spatial_z2 import EntitySpatialZ2Config, EntitySpatialZ2Net
from sim.action_space import (
    ACTION_ABILITY_0,
    ACTION_ABILITY_1,
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    ARENA_COLS,
    ARENA_ROWS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_ACTION_TYPES,
    NUM_TILES,
    TOTAL_ACTIONS,
)
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, DeckSpec
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


def _logsumexp_1d(vals: np.ndarray) -> float:
    m = float(np.max(vals))
    return m + float(np.log(np.sum(np.exp(vals - m))))


def _hierarchical_greedy_from_flat_lp(
    flat_lp: np.ndarray,
    type_mask: np.ndarray,
    slot_mask: np.ndarray,
    tile_mask: np.ndarray,
) -> int:
    """Select hierarchical greedy (`type -> slot -> tile`) from flat ONNX log-probs."""
    type_scores = np.full(NUM_ACTION_TYPES, -1e9, dtype=np.float64)
    if type_mask[ACTION_WAIT]:
        type_scores[ACTION_WAIT] = float(flat_lp[0])
    if type_mask[ACTION_ABILITY_0]:
        type_scores[ACTION_ABILITY_0] = float(flat_lp[FIRST_ABILITY_ACTION])
    if type_mask[ACTION_ABILITY_1]:
        type_scores[ACTION_ABILITY_1] = float(flat_lp[FIRST_ABILITY_ACTION + 1])

    play_lps = flat_lp[1:FIRST_ABILITY_ACTION].reshape(HAND_SLOTS, NUM_TILES).astype(np.float64)
    slot_scores = np.full(HAND_SLOTS, -1e9, dtype=np.float64)
    if type_mask[ACTION_PLAY_CARD]:
        for sl in range(HAND_SLOTS):
            if slot_mask[sl]:
                legal_t = play_lps[sl, tile_mask[sl]]
                if legal_t.size > 0:
                    slot_scores[sl] = _logsumexp_1d(legal_t)
        legal_slots = slot_scores[slot_mask]
        if legal_slots.size > 0:
            type_scores[ACTION_PLAY_CARD] = _logsumexp_1d(legal_slots)

    best_type = int(np.argmax(type_scores))
    if best_type == ACTION_WAIT:
        return ACTION_WAIT
    if best_type == ACTION_ABILITY_0:
        return FIRST_ABILITY_ACTION
    if best_type == ACTION_ABILITY_1:
        return FIRST_ABILITY_ACTION + 1

    best_slot = int(np.argmax(slot_scores))
    masked_tiles = np.where(tile_mask[best_slot], play_lps[best_slot], -1e9)
    best_tile = int(np.argmax(masked_tiles))
    return 1 + best_slot * NUM_TILES + best_tile

ANCHOR_RATINGS: dict[str, float] = {
    "wait": 600.0,
    "random": 800.0,
    "scripted": 1100.0,
    "search_d0": 1250.0,
    "search_d1": 1450.0,
    "everlight": 1800.0,
}

_MIRROR_ACTION_PERM = np.asarray(
    mirror_actions_np(np.arange(TOTAL_ACTIONS, dtype=np.int64)), dtype=np.int64
)


def _factored_mirror_avg_probs(
    action_head: Any,
    dist: ActionDist,
    dist_mir: ActionDist,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average factorized head probabilities `(type, slot, tile)` across mirrored twins."""
    lp_t0, lp_s0, lp_tl0 = action_head._log_probs(dist)
    lp_t1, lp_s1, lp_tl1 = action_head._log_probs(dist_mir)
    bsz = lp_tl1.shape[0]
    lp_tl1_unflip = (
        lp_tl1.reshape(bsz, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
        .flip(-1)
        .reshape(bsz, HAND_SLOTS, NUM_TILES)
    )
    p_t0 = torch.where(dist.type_mask, lp_t0.exp(), torch.zeros_like(lp_t0))
    p_t1 = torch.where(dist_mir.type_mask, lp_t1.exp(), torch.zeros_like(lp_t1))
    p_s0 = torch.where(dist.slot_mask, lp_s0.exp(), torch.zeros_like(lp_s0))
    p_s1 = torch.where(dist_mir.slot_mask, lp_s1.exp(), torch.zeros_like(lp_s1))
    p_tl0 = torch.where(dist.tile_mask, lp_tl0.exp(), torch.zeros_like(lp_tl0))
    p_tl1 = torch.where(dist.tile_mask, lp_tl1_unflip.exp(), torch.zeros_like(lp_tl1_unflip))
    return 0.5 * (p_t0 + p_t1), 0.5 * (p_s0 + p_s1), 0.5 * (p_tl0 + p_tl1)


def _greedy_from_factored_probs(
    p_type: torch.Tensor,
    p_slot: torch.Tensor,
    p_tile: torch.Tensor,
    type_mask: torch.Tensor,
    slot_mask: torch.Tensor,
    tile_mask: torch.Tensor,
) -> torch.Tensor:
    """Select hierarchical greedy (`type -> slot -> tile`) from averaged factored probs."""
    bsz = p_type.shape[0]
    b_idx = torch.arange(bsz, device=p_type.device)
    a_type = p_type.masked_fill(~type_mask.bool(), -1.0).argmax(dim=-1)
    slot = p_slot.masked_fill(~slot_mask.bool(), -1.0).argmax(dim=-1)
    tile_m = tile_mask.bool()[b_idx, slot]
    tile = p_tile[b_idx, slot].masked_fill(~tile_m, -1.0).argmax(dim=-1)

    raw_action = torch.zeros(bsz, dtype=torch.long, device=p_type.device)
    raw_action = torch.where(
        a_type == ACTION_PLAY_CARD, 1 + slot * NUM_TILES + tile, raw_action
    )
    raw_action = torch.where(
        a_type == ACTION_ABILITY_0,
        torch.full_like(raw_action, FIRST_ABILITY_ACTION),
        raw_action,
    )
    raw_action = torch.where(
        a_type == ACTION_ABILITY_1,
        torch.full_like(raw_action, FIRST_ABILITY_ACTION + 1),
        raw_action,
    )
    return raw_action


def _factorize_flat_lp_np(
    flat_lp: np.ndarray,
    type_mask: np.ndarray,
    slot_mask: np.ndarray,
    tile_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract factored `(p_type, p_slot, p_tile)` probabilities from flat 2,307 log-probs."""
    type_scores = np.full(NUM_ACTION_TYPES, -1e9, dtype=np.float64)
    if type_mask[ACTION_WAIT]:
        type_scores[ACTION_WAIT] = float(flat_lp[0])
    if type_mask[ACTION_ABILITY_0]:
        type_scores[ACTION_ABILITY_0] = float(flat_lp[FIRST_ABILITY_ACTION])
    if type_mask[ACTION_ABILITY_1]:
        type_scores[ACTION_ABILITY_1] = float(flat_lp[FIRST_ABILITY_ACTION + 1])

    play_lps = flat_lp[1:FIRST_ABILITY_ACTION].reshape(HAND_SLOTS, NUM_TILES).astype(np.float64)
    slot_scores = np.full(HAND_SLOTS, -1e9, dtype=np.float64)
    p_tile = np.zeros((HAND_SLOTS, NUM_TILES), dtype=np.float64)
    for sl in range(HAND_SLOTS):
        if slot_mask[sl]:
            m_sl = tile_mask[sl]
            legal_t = play_lps[sl, m_sl]
            if legal_t.size > 0:
                lse_t = _logsumexp_1d(legal_t)
                slot_scores[sl] = lse_t
                p_tile[sl, m_sl] = np.exp(legal_t - lse_t)
    p_slot = np.zeros(HAND_SLOTS, dtype=np.float64)
    if bool(np.any(slot_mask)):
        legal_s = slot_scores[slot_mask]
        lse_s = _logsumexp_1d(legal_s)
        p_slot[slot_mask] = np.exp(legal_s - lse_s)
        if type_mask[ACTION_PLAY_CARD]:
            type_scores[ACTION_PLAY_CARD] = lse_s

    p_type = np.zeros(NUM_ACTION_TYPES, dtype=np.float64)
    if bool(np.any(type_mask)):
        legal_ty = type_scores[type_mask]
        lse_ty = _logsumexp_1d(legal_ty)
        p_type[type_mask] = np.exp(legal_ty - lse_ty)
    return p_type, p_slot, p_tile


def _factored_probs_to_flat_np(
    p_type: np.ndarray,
    p_slot: np.ndarray,
    p_tile: np.ndarray,
) -> np.ndarray:
    """Reconstruct 2,307-way probabilities from factored head probabilities."""
    flat = np.zeros(TOTAL_ACTIONS, dtype=np.float64)
    flat[ACTION_WAIT] = float(p_type[ACTION_WAIT])
    flat[1:FIRST_ABILITY_ACTION] = (
        float(p_type[ACTION_PLAY_CARD]) * p_slot[:, None] * p_tile
    ).reshape(-1)
    flat[FIRST_ABILITY_ACTION] = float(p_type[ACTION_ABILITY_0])
    flat[FIRST_ABILITY_ACTION + 1] = float(p_type[ACTION_ABILITY_1])
    return flat


def _greedy_from_factored_probs_np(
    p_type: np.ndarray,
    p_slot: np.ndarray,
    p_tile: np.ndarray,
    type_mask: np.ndarray,
    slot_mask: np.ndarray,
    tile_mask: np.ndarray,
) -> int:
    """Select hierarchical greedy (`type -> slot -> tile`) from NumPy factored probabilities."""
    best_type = int(np.argmax(np.where(type_mask, p_type, -1.0)))
    if best_type == ACTION_WAIT:
        return ACTION_WAIT
    if best_type == ACTION_ABILITY_0:
        return FIRST_ABILITY_ACTION
    if best_type == ACTION_ABILITY_1:
        return FIRST_ABILITY_ACTION + 1
    best_slot = int(np.argmax(np.where(slot_mask, p_slot, -1.0)))
    best_tile = int(np.argmax(np.where(tile_mask[best_slot], p_tile[best_slot], -1.0)))
    return 1 + best_slot * NUM_TILES + best_tile


def _has_non_pending_fast_chain(
    obs: np.ndarray, mask: np.ndarray, ab_cmd_idx: np.ndarray, ab_slots: int
) -> bool:
    if bool(mask[1:FIRST_ABILITY_ACTION].any()):
        return True
    for k in range(ab_slots):
        if bool(mask[FIRST_ABILITY_ACTION + k]) and int(obs[ab_cmd_idx[k]]) <= 0:
            return True
    return False


def has_hand_pending_wakeup(
    prev_pending: np.ndarray,
    cur_pending: np.ndarray,
    mask: np.ndarray,
) -> bool:
    """Return True if any hand slot transitioned `pending 1 -> 0` and is now legally playable."""
    cleared = np.asarray(prev_pending, dtype=bool) & (~np.asarray(cur_pending, dtype=bool))
    if not np.any(cleared):
        return False
    for sl in np.flatnonzero(cleared):
        s_i = int(sl)
        if 0 <= s_i < HAND_SLOTS and bool(
            mask[1 + s_i * NUM_TILES : 1 + (s_i + 1) * NUM_TILES].any()
        ):
            return True
    return False


class PolicyWrapper:
    """Unified `policy(obs, mask, rng) -> int` wrapper for PyTorch, ONNX, and callable bots."""

    def __init__(
        self,
        backend: str,
        *,
        model: DilatedResNetGRU | EntitySpatialZ2Net | None = None,
        ckpt_path: str | Path | None = None,
        onnx_path: str | Path | None = None,
        callable_fn: Callable[[np.ndarray, np.ndarray, np.random.Generator], int] | None = None,
        device: str | torch.device = "cpu",
        deterministic: bool = True,
        mirror_average: bool = True,
        tables_dir: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.device = torch.device(device)
        self.deterministic = bool(deterministic)
        self.mirror_average = bool(mirror_average)
        self.tables_dir = tables_dir
        self._model = model
        self._ckpt_path = Path(ckpt_path).expanduser().resolve() if ckpt_path else None
        self._onnx_path = Path(onnx_path).expanduser().resolve() if onnx_path else None
        self._callable = callable_fn

        self._ort_session = None
        self._encoder: ObsEncoder | None = None
        self._hx_torch: torch.Tensor | None = None
        self._hx_mir_torch: torch.Tensor | None = None
        self._hx_batch_slots: dict[int, torch.Tensor] = {}
        self._hx_mir_batch_slots: dict[int, torch.Tensor] = {}
        self._hx_np: np.ndarray | None = None
        self._hx_mir_np: np.ndarray | None = None
        self.last_v_obs: float | None = None
        self.last_p_win: float | None = None

        if self.backend == "onnx":
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError("onnxruntime is required for ONNX evaluation") from exc
            if self._onnx_path is None or not self._onnx_path.is_file():
                raise FileNotFoundError(f"ONNX file not found: {self._onnx_path}")
            self._ort_session = ort.InferenceSession(
                str(self._onnx_path), providers=["CPUExecutionProvider"]
            )
            self._ort_input_names = frozenset(
                inp.name for inp in self._ort_session.get_inputs()
            )
        else:
            self._ort_input_names = frozenset()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: str = "cpu",
        deterministic: bool = True,
        mirror_average: bool = True,
    ) -> PolicyWrapper:
        return cls(
            "torch",
            ckpt_path=ckpt_path,
            device=device,
            deterministic=deterministic,
            mirror_average=mirror_average,
        )

    @classmethod
    def from_onnx(
        cls,
        onnx_path: str | Path,
        *,
        deterministic: bool = True,
        mirror_average: bool = True,
    ) -> PolicyWrapper:
        return cls(
            "onnx",
            onnx_path=onnx_path,
            deterministic=deterministic,
            mirror_average=mirror_average,
        )

    @classmethod
    def from_model(
        cls,
        model: DilatedResNetGRU | EntitySpatialZ2Net,
        *,
        device: str = "cpu",
        deterministic: bool = True,
        mirror_average: bool = True,
        tables_dir: str | Path | None = None,
    ) -> PolicyWrapper:
        return cls(
            "torch",
            model=model,
            device=device,
            deterministic=deterministic,
            mirror_average=mirror_average,
            tables_dir=tables_dir,
        )

    @classmethod
    def from_callable(
        cls, fn: Callable[[np.ndarray, np.ndarray, np.random.Generator], int]
    ) -> PolicyWrapper:
        return cls("callable", callable_fn=fn)

    @property
    def supports_fast_chain(self) -> bool:
        """Whether this policy can chain rapid 50 ms follow-up actions cleanly."""
        return self.backend in ("torch", "onnx")

    def bind(self, vb: VectorBattle) -> PolicyWrapper:
        """Bind to a `VectorBattle` (loading encoder & checkpoint weights if needed)."""
        if self.backend == "callable":
            bind_fn = getattr(self._callable, "bind", None)
            if callable(bind_fn):
                bind_fn(vb)
            return self

        _, tbl = resolve_crforge_paths(tables=self.tables_dir)
        stats = CardStatsTable(tbl)
        ckpt: dict[str, Any] | None = None
        use_tower_obs = False
        use_v32_obs = False
        if self.backend == "torch":
            if self._model is None:
                if self._ckpt_path is None:
                    raise ValueError("torch PolicyWrapper requires either `model` or `ckpt_path`")
                ckpt = torch.load(self._ckpt_path, map_location=self.device, weights_only=False)
                state_preview = (
                    ckpt["ema_model_state"]
                    if isinstance(ckpt.get("ema_model_state"), dict)
                    else ckpt["model_state"]
                )
                raw_mcfg = ckpt["model_config"]
                is_v32 = (
                    str(raw_mcfg.get("arch", "")).strip().lower() == "entity_spatial_z2"
                    or bool(raw_mcfg.get("use_v32_obs", False))
                )
                if is_v32:
                    mcfg: DilatedResNetGRUConfig | EntitySpatialZ2Config = (
                        EntitySpatialZ2Config.from_checkpoint(raw_mcfg, state_preview)
                    )
                    use_v32_obs = True
                    use_tower_obs = True
                else:
                    mcfg = DilatedResNetGRUConfig.from_checkpoint(raw_mcfg, state_preview)
                    use_tower_obs = bool(mcfg.use_tower_troop_obs)
            else:
                use_v32_obs = bool(getattr(self._model.config, "use_v32_obs", False))
                use_tower_obs = bool(
                    getattr(self._model.config, "use_tower_troop_obs", False) or use_v32_obs
                )
        self._encoder = ObsEncoder(
            vb.schema,
            vb.vocabulary,
            stats,
            enable_tower_troop_obs=use_tower_obs,
            enable_v32_obs=use_v32_obs,
        )

        if self.backend == "torch":
            if self._model is None:
                assert ckpt is not None
                state = (
                    ckpt["ema_model_state"]
                    if isinstance(ckpt.get("ema_model_state"), dict)
                    else ckpt["model_state"]
                )
                self._model = build_model_from_config(
                    self._encoder.card_stats_matrix, ckpt["model_config"], state
                ).to(self.device)
                self._model.load_state_dict_compat(state, zero_init_new_branches=False)
            self._model.eval()
        self.reset_state()
        return self

    def reset_state(self) -> None:
        """Reset recurrent hidden state at the start of an episode."""
        self.last_v_obs = None
        self.last_p_win = None
        if self._encoder is not None:
            self._encoder.reset_trackers()
        self._hx_batch_slots.clear()
        self._hx_mir_batch_slots.clear()
        if self.backend == "torch" and self._model is not None:
            self._hx_torch = self._model.init_hidden(1, self.device)
            self._hx_mir_torch = self._model.init_hidden(1, self.device)
        elif self.backend == "onnx" and self._ort_session is not None:
            hx_in = next(i for i in self._ort_session.get_inputs() if i.name == "hx")
            gru_dim = int(hx_in.shape[-1])
            self._hx_np = np.zeros((1, 1, gru_dim), dtype=np.float32)
            self._hx_mir_np = np.zeros((1, 1, gru_dim), dtype=np.float32)

    @staticmethod
    def _onnx_inputs(
        batch: Any, hx: np.ndarray, allowed_names: frozenset[str] | None = None
    ) -> dict[str, Any]:
        feeds = {
            "grid_base": batch.grid_base,
            "grid_friendly_ids": batch.grid_friendly_ids,
            "grid_enemy_ids": batch.grid_enemy_ids,
            "global_scalars": batch.global_scalars,
            "hand_meta": batch.hand_meta,
            "hand_ids": batch.hand_ids,
            "next_id": batch.next_id,
            "queue_ids": batch.queue_ids,
            "ability_champ_ids": batch.ability_champ_ids,
            "enemy_seen_ids": batch.enemy_seen_ids,
            "enemy_seen_meta": batch.enemy_seen_meta,
            "self_cycle_ids": batch.self_cycle_ids,
            "self_cycle_meta": batch.self_cycle_meta,
            "type_mask": batch.type_mask,
            "slot_mask": batch.slot_mask,
            "tile_mask": batch.tile_mask,
            "hx": hx,
        }
        if allowed_names:
            return {k: v for k, v in feeds.items() if k in allowed_names}
        return feeds

    def __call__(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> int:
        if self.backend == "callable":
            assert self._callable is not None
            return int(self._callable(observation, mask, rng))

        if self._encoder is None:
            raise RuntimeError("PolicyWrapper must be bound via `bind(vector)` before calling")

        batch = self._encoder.encode_batch(observation, mask)
        if self.backend == "torch":
            assert self._model is not None
            if self._hx_torch is None:
                self._hx_torch = self._model.init_hidden(1, self.device)
            if self._hx_mir_torch is None:
                self._hx_mir_torch = self._model.init_hidden(1, self.device)
            t_batch = batch.to_torch(self.device)
            with torch.no_grad():
                dist, v_obs, _, next_hx = self._model.forward_step(
                    t_batch, self._hx_torch, include_critic_full=False
                )
                p_win0 = float(self._model.last_p_win().item())
                if self.mirror_average:
                    mir_batch = mirror_encoder_batch_np(batch)
                    dist_mir, v_obs_mir, _, next_hx_mir = self._model.forward_step(
                        mir_batch.to_torch(self.device),
                        self._hx_mir_torch,
                        include_critic_full=False,
                    )
                    p_win1 = float(self._model.last_p_win().item())
                    self._hx_torch = next_hx
                    self._hx_mir_torch = next_hx_mir
                    self.last_v_obs = 0.5 * (float(v_obs.item()) + float(v_obs_mir.item()))
                    self.last_p_win = 0.5 * (p_win0 + p_win1)
                    p_type, p_slot, p_tile = _factored_mirror_avg_probs(
                        self._model.action_head, dist, dist_mir
                    )
                    if self.deterministic:
                        return int(
                            _greedy_from_factored_probs(
                                p_type,
                                p_slot,
                                p_tile,
                                dist.type_mask,
                                dist.slot_mask,
                                dist.tile_mask,
                            ).item()
                        )
                    p_avg = _factored_probs_to_flat_np(
                        p_type[0].cpu().numpy().astype(np.float64),
                        p_slot[0].cpu().numpy().astype(np.float64),
                        p_tile[0].cpu().numpy().astype(np.float64),
                    )
                    probs = np.where(mask.astype(bool), p_avg, 0.0)
                    s = probs.sum()
                    if s <= 0.0:
                        return 0
                    return int(rng.choice(len(probs), p=probs / s))

                if self.deterministic:
                    act = int(self._model.action_head.greedy(dist).item())
                else:
                    act_t, _, _ = self._model.action_head.sample(dist)
                    act = int(act_t.item())
            self._hx_torch = next_hx
            self.last_v_obs = float(v_obs.item())
            self.last_p_win = p_win0
            return act

        # ONNX Runtime inference
        assert self._ort_session is not None
        if self._hx_np is None or self._hx_mir_np is None:
            self.reset_state()
        assert self._hx_np is not None and self._hx_mir_np is not None
        flat_lp, v_obs, next_hx = self._ort_session.run(
            None, self._onnx_inputs(batch, self._hx_np, self._ort_input_names)
        )
        self._hx_np = next_hx
        if self.mirror_average:
            mir_batch = mirror_encoder_batch_np(batch)
            flat_lp_mir, v_obs_mir, next_hx_mir = self._ort_session.run(
                None, self._onnx_inputs(mir_batch, self._hx_mir_np, self._ort_input_names)
            )
            self._hx_mir_np = next_hx_mir
            self.last_v_obs = 0.5 * (float(v_obs[0]) + float(v_obs_mir[0]))
            lp0 = flat_lp[0].astype(np.float64)
            lp1 = flat_lp_mir[0].astype(np.float64)[_MIRROR_ACTION_PERM]
            p_t0, p_s0, p_tl0 = _factorize_flat_lp_np(
                lp0, batch.type_mask[0], batch.slot_mask[0], batch.tile_mask[0]
            )
            p_t1, p_s1, p_tl1 = _factorize_flat_lp_np(
                lp1, batch.type_mask[0], batch.slot_mask[0], batch.tile_mask[0]
            )
            p_type = 0.5 * (p_t0 + p_t1)
            p_slot = 0.5 * (p_s0 + p_s1)
            p_tile = 0.5 * (p_tl0 + p_tl1)
            if self.deterministic:
                return _greedy_from_factored_probs_np(
                    p_type,
                    p_slot,
                    p_tile,
                    batch.type_mask[0],
                    batch.slot_mask[0],
                    batch.tile_mask[0],
                )
            p_avg = _factored_probs_to_flat_np(p_type, p_slot, p_tile)
            probs = np.where(mask.astype(bool), p_avg, 0.0)
            s = probs.sum()
            if s <= 0.0:
                return 0
            return int(rng.choice(len(probs), p=probs / s))

        self.last_v_obs = float(v_obs[0])
        if self.deterministic:
            return _hierarchical_greedy_from_flat_lp(
                flat_lp[0], batch.type_mask[0], batch.slot_mask[0], batch.tile_mask[0]
            )
        logits = flat_lp[0].astype(np.float64)
        logits = np.where(mask.astype(bool), logits - logits.max(), -1e9)
        probs = np.exp(logits)
        probs = np.where(mask.astype(bool), probs, 0.0)
        s = probs.sum()
        if s <= 0.0:
            return 0
        probs /= s
        return int(rng.choice(len(probs), p=probs))

    def act_batch(
        self,
        observations: np.ndarray,
        masks: np.ndarray,
        stream_ids: Sequence[int],
        rngs: Sequence[np.random.Generator],
    ) -> np.ndarray:
        """Select actions for a batch of active stream IDs with per-stream recurrent state."""
        sids = [int(s) for s in stream_ids]
        n = len(sids)
        if n == 0:
            return np.empty(0, dtype=np.int32)
        if observations.shape[0] != n or masks.shape[0] != n or len(rngs) != n:
            raise ValueError(
                f"Batch dimension mismatch: obs={observations.shape[0]}, "
                f"masks={masks.shape[0]}, stream_ids={n}, rngs={len(rngs)}"
            )

        if self.backend != "torch":
            return np.asarray(
                [int(self(observations[k], masks[k], rngs[k])) for k in range(n)],
                dtype=np.int32,
            )

        if self._encoder is None or self._model is None:
            raise RuntimeError("PolicyWrapper must be bound via `bind(vector)` before calling")

        batch = self._encoder.encode_batch(observations, masks, stream_ids=sids)
        hx_list: list[torch.Tensor] = []
        for sid in sids:
            h_i = self._hx_batch_slots.get(sid)
            if h_i is None:
                h_i = self._model.init_hidden(1, self.device)
            hx_list.append(h_i)
        hx = torch.cat(hx_list, dim=1)

        t_batch = batch.to_torch(self.device)
        with torch.no_grad():
            dist, v_obs, _, next_hx = self._model.forward_step(
                t_batch, hx, include_critic_full=False
            )
            p_win0 = self._model.last_p_win()
            for k, sid in enumerate(sids):
                self._hx_batch_slots[sid] = next_hx[:, k : k + 1]

            if self.mirror_average:
                hx_mir_list: list[torch.Tensor] = []
                for sid in sids:
                    hm_i = self._hx_mir_batch_slots.get(sid)
                    if hm_i is None:
                        hm_i = self._model.init_hidden(1, self.device)
                    hx_mir_list.append(hm_i)
                hx_mir = torch.cat(hx_mir_list, dim=1)
                mir_batch = mirror_encoder_batch_np(batch)
                dist_mir, v_obs_mir, _, next_hx_mir = self._model.forward_step(
                    mir_batch.to_torch(self.device), hx_mir, include_critic_full=False
                )
                p_win1 = self._model.last_p_win()
                for k, sid in enumerate(sids):
                    self._hx_mir_batch_slots[sid] = next_hx_mir[:, k : k + 1]

                self.last_v_obs = float(0.5 * (v_obs[-1].item() + v_obs_mir[-1].item()))
                self.last_p_win = float(0.5 * (p_win0[-1].item() + p_win1[-1].item()))
                p_type, p_slot, p_tile = _factored_mirror_avg_probs(
                    self._model.action_head, dist, dist_mir
                )
                if self.deterministic:
                    acts = _greedy_from_factored_probs(
                        p_type,
                        p_slot,
                        p_tile,
                        dist.type_mask,
                        dist.slot_mask,
                        dist.tile_mask,
                    )
                    return acts.cpu().numpy().astype(np.int32)

                p_type_np = p_type.cpu().numpy().astype(np.float64)
                p_slot_np = p_slot.cpu().numpy().astype(np.float64)
                p_tile_np = p_tile.cpu().numpy().astype(np.float64)
                out = np.zeros(n, dtype=np.int32)
                for k in range(n):
                    p_avg = _factored_probs_to_flat_np(p_type_np[k], p_slot_np[k], p_tile_np[k])
                    probs = np.where(masks[k].astype(bool), p_avg, 0.0)
                    s = probs.sum()
                    out[k] = 0 if s <= 0.0 else int(rngs[k].choice(len(probs), p=probs / s))
                return out

            self.last_v_obs = float(v_obs[-1].item())
            self.last_p_win = float(p_win0[-1].item())
            if self.deterministic:
                acts = self._model.action_head.greedy(dist)
            else:
                acts, _, _ = self._model.action_head.sample(dist)
            return acts.cpu().numpy().astype(np.int32)


@dataclass
class MatchupStats:
    """Win/loss/draw totals against one opponent."""

    opponent: str
    episodes: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    truncated: int = 0
    faults: int = 0
    illegal: int = 0

    @property
    def score_rate(self) -> float:
        """Expected score `(wins + 0.5 * draws) / max(1, episodes - truncated)`."""
        decided = max(1, self.episodes - self.truncated)
        return (self.wins + 0.5 * self.draws) / float(decided)

    @property
    def win_rate(self) -> float:
        return self.wins / float(max(1, self.episodes))


@dataclass
class GauntletReport:
    """Aggregate gauntlet metrics + estimated anchored Elo."""

    elo: float
    overall_win_rate: float
    overall_score_rate: float
    total_episodes: int
    total_faults: int
    matchups: dict[str, MatchupStats] = field(default_factory=dict)
    micro_pass_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "elo": round(self.elo, 1),
            "overall_win_rate": round(self.overall_win_rate, 4),
            "overall_score_rate": round(self.overall_score_rate, 4),
            "total_episodes": self.total_episodes,
            "total_faults": self.total_faults,
            "micro_pass_rate": self.micro_pass_rate,
            "matchups": {k: asdict(v) for k, v in self.matchups.items()},
        }


class EloTracker:
    """Computes logistic MLE Elo against fixed anchor opponents and logs history."""

    def __init__(self, anchors: Mapping[str, float] | None = None) -> None:
        self.anchors = dict(anchors or ANCHOR_RATINGS)

    def estimate_elo(
        self,
        matchups: Mapping[str, MatchupStats],
        *,
        prior_elo: float = 1000.0,
        prior_weight: float = 1.0,
    ) -> float:
        """Estimate candidate Elo by maximizing regularized binomial log-likelihood."""
        observations: list[tuple[float, float, float]] = []
        for name, st in matchups.items():
            anchor = self.anchors.get(name)
            decided = st.wins + st.losses + st.draws
            if anchor is None or decided <= 0:
                continue
            score = st.wins + 0.5 * st.draws
            observations.append((anchor, float(score), float(decided)))

        if not observations:
            return prior_elo

        # Grid + Newton/bisection over [-200, 3500]
        def _grad(r: float) -> float:
            g = -prior_weight * (r - prior_elo) / (400.0 * 400.0)
            scale = math.log(10.0) / 400.0
            for opp_r, s, n in observations:
                p = 1.0 / (1.0 + 10.0 ** ((opp_r - r) / 400.0))
                g += scale * (s - n * p)
            return g

        lo, hi = 0.0, 3200.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if _grad(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    @staticmethod
    def append_history(history_path: str | Path, record: Mapping[str, Any]) -> None:
        p = Path(history_path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(record)) + "\n")


def run_gauntlet(
    candidate: Any,
    opponents: Mapping[str, Any],
    *,
    episodes_per_opponent: int = 8,
    own_deck: DeckSpec = HOG_26_EQ,
    opp_decks: Sequence[DeckSpec] = META_OPPONENT_DECKS,
    seed: int = 10_000,
    max_ticks: int | None = None,
    decision_ticks: int = 5,
    fast_chain_ticks: int = 1,
    max_fast_chain: int = 3,
    hand_pending_wakeup: bool = False,
    install: str | Path | None = None,
    tables: str | Path | None = None,
    elo_tracker: EloTracker | None = None,
) -> GauntletReport:
    """Evaluate `candidate` against a dictionary of named opponents across balanced seats."""
    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    tracker = elo_tracker or EloTracker()
    matchup_results: dict[str, MatchupStats] = {}

    use_chain = bool(getattr(candidate, "supports_fast_chain", False)) and (
        0 < int(fast_chain_ticks) < int(decision_ticks)
    )
    vb_ticks = int(fast_chain_ticks) if use_chain else int(decision_ticks)
    sub_steps = max(1, int(decision_ticks) // vb_ticks)
    max_ch = min(max(1, int(max_fast_chain)), sub_steps)
    ladder_max_ticks = 0 if (max_ticks is None or int(max_ticks) <= 0) else int(max_ticks)

    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=vb_ticks, max_ticks=ladder_max_ticks),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.set_autoreset(False)
        s = vb.schema
        ab_cmd_idx = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)
        ab_slots = min(s.ability_slots, len(ab_cmd_idx))
        hand_pending_idx = np.asarray(s.header["hand_pending"], dtype=np.int64)
        cand_bind = getattr(candidate, "bind", None)
        if callable(cand_bind):
            cand_bind(vb)

        for opp_idx, (opp_name, opp_pol) in enumerate(opponents.items()):
            opp_bind = getattr(opp_pol, "bind", None)
            if callable(opp_bind):
                opp_bind(vb)
            stats = MatchupStats(opponent=opp_name)

            for ep in range(episodes_per_opponent):
                cand_seat = ep % 2
                opp_deck = opp_decks[ep % len(opp_decks)] if len(opp_decks) > 0 else own_deck
                ep_seed = seed + opp_idx * 1000 + ep
                rng0 = np.random.default_rng(ep_seed * 2)
                rng1 = np.random.default_rng(ep_seed * 2 + 1)

                for p in (candidate, opp_pol):
                    rst = getattr(p, "reset_state", None)
                    if callable(rst):
                        rst()

                if cand_seat == 0:
                    d0, sl0 = own_deck.cards, own_deck.slots
                    st0 = SideSetup(towers=own_deck.tower_troop)
                    d1, sl1 = opp_deck.cards, opp_deck.slots
                    st1 = SideSetup(towers=opp_deck.tower_troop)
                else:
                    d0, sl0 = opp_deck.cards, opp_deck.slots
                    st0 = SideSetup(towers=opp_deck.tower_troop)
                    d1, sl1 = own_deck.cards, own_deck.slots
                    st1 = SideSetup(towers=own_deck.tower_troop)

                vb.reset(
                    [ep_seed],
                    list(d0),
                    list(d1),
                    slots0=list(sl0),
                    slots1=list(sl1),
                    setup0=st0,
                    setup1=st1,
                )

                tick_in_window = 0
                cand_chain_count = 0
                cand_last_non_wait = False
                prev_hand_pending = np.zeros(HAND_SLOTS, dtype=bool)
                while not vb.dones[0]:
                    opp_seat = 1 - cand_seat
                    if tick_in_window == 0:
                        cand_chain_count = 0
                        cand_last_non_wait = False
                        prev_hand_pending = (
                            vb.observations[0, cand_seat, hand_pending_idx] > 0
                        )
                        a_opp = int(
                            opp_pol(vb.observations[0, opp_seat], vb.masks[0, opp_seat], rng1)
                        )
                        a_cand = int(
                            candidate(vb.observations[0, cand_seat], vb.masks[0, cand_seat], rng0)
                        )
                        if a_cand != ACTION_WAIT:
                            cand_last_non_wait = True
                            cand_chain_count = 1
                    else:
                        a_opp = ACTION_WAIT
                        cur_hp = vb.observations[0, cand_seat, hand_pending_idx] > 0
                        pending_wake = (
                            bool(hand_pending_wakeup)
                            and use_chain
                            and cand_chain_count < max_ch
                            and has_hand_pending_wakeup(
                                prev_hand_pending, cur_hp, vb.masks[0, cand_seat]
                            )
                        )
                        chain_wake = (
                            use_chain
                            and cand_last_non_wait
                            and cand_chain_count < max_ch
                            and _has_non_pending_fast_chain(
                                vb.observations[0, cand_seat],
                                vb.masks[0, cand_seat],
                                ab_cmd_idx,
                                ab_slots,
                            )
                        )
                        prev_hand_pending = cur_hp
                        if pending_wake or chain_wake:
                            a_cand = int(
                                candidate(
                                    vb.observations[0, cand_seat], vb.masks[0, cand_seat], rng0
                                )
                            )
                            if a_cand != ACTION_WAIT:
                                cand_chain_count += 1
                                cand_last_non_wait = True
                            else:
                                cand_last_non_wait = False
                                if pending_wake:
                                    cand_chain_count += 1
                        else:
                            a_cand = ACTION_WAIT
                            cand_last_non_wait = False

                    vb.actions[0, cand_seat] = a_cand
                    vb.actions[0, opp_seat] = a_opp
                    vb.step()
                    tick_in_window = (tick_in_window + 1) % sub_steps

                info = vb.info(0)
                stats.episodes += 1
                stats.illegal += int(info[f"illegal_{cand_seat}"])
                if int(info["fault"]) != 0:
                    stats.faults += 1
                winner = int(info["winner"])
                if winner == cand_seat:
                    stats.wins += 1
                elif winner == (1 - cand_seat):
                    stats.losses += 1
                elif winner == s.winner_draw:
                    stats.draws += 1
                else:
                    stats.truncated += 1

            matchup_results[opp_name] = stats

    tot_ep = sum(m.episodes for m in matchup_results.values())
    tot_w = sum(m.wins for m in matchup_results.values())
    tot_d = sum(m.draws for m in matchup_results.values())
    tot_tr = sum(m.truncated for m in matchup_results.values())
    tot_f = sum(m.faults for m in matchup_results.values())
    elo = tracker.estimate_elo(matchup_results)
    return GauntletReport(
        elo=elo,
        overall_win_rate=tot_w / float(max(1, tot_ep)),
        overall_score_rate=(tot_w + 0.5 * tot_d) / float(max(1, tot_ep - tot_tr)),
        total_episodes=tot_ep,
        total_faults=tot_f,
        matchups=matchup_results,
    )


def _greedy_actions_with_mirror_avg(
    model: DilatedResNetGRU,
    enc: Any,
    hx_orig: torch.Tensor,
    hx_mir: torch.Tensor | None,
    device: torch.device,
    amp_enabled: bool,
    mirror_average: bool,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor | None]:
    """Run deterministic policy forward pass (optionally mirror-averaged) for a batch."""
    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            dist, _, _, next_hx = model.forward_step(
                enc.to_torch(device), hx_orig, include_critic_full=False
            )
            if not mirror_average or hx_mir is None:
                acts = model.action_head.greedy(dist).cpu().numpy().astype(np.int32)
                return acts, next_hx.float(), hx_mir

            mir_enc = mirror_encoder_batch_np(enc)
            dist_mir, _, _, next_hx_mir = model.forward_step(
                mir_enc.to_torch(device), hx_mir, include_critic_full=False
            )
        p_type, p_slot, p_tile = _factored_mirror_avg_probs(
            model.action_head, dist, dist_mir
        )
        acts = (
            _greedy_from_factored_probs(
                p_type, p_slot, p_tile, dist.type_mask, dist.slot_mask, dist.tile_mask
            )
            .cpu()
            .numpy()
            .astype(np.int32)
        )
    return acts, next_hx.float(), next_hx_mir.float()


def _sample_actions_temp(
    model: DilatedResNetGRU,
    enc: Any,
    hx_orig: torch.Tensor,
    device: torch.device,
    amp_enabled: bool,
    temperature: float,
) -> tuple[np.ndarray, torch.Tensor]:
    """Sample policy actions at `temperature > 0` for diagnostic eval runs."""
    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            dist, _, _, next_hx = model.forward_step(
                enc.to_torch(device), hx_orig, include_critic_full=False
            )
        acts_t, _, _ = model.action_head.sample(dist, temperature=float(temperature))
        acts = acts_t.cpu().numpy().astype(np.int32)
    return acts, next_hx.float()


def run_fast_det_eval(
    model: DilatedResNetGRU,
    encoder: ObsEncoder,
    card_stats: CardStatsTable,
    device: torch.device,
    *,
    episodes_per_opponent: int = 8,
    decision_ticks: int = 10,
    fast_chain_ticks: int = 1,
    max_fast_chain: int = 3,
    hand_pending_wakeup: bool = False,
    level: int = 11,
    tower_level: int = 11,
    seed: int = 20_000,
    use_amp: bool = False,
    threads: int = 2,
    mirror_average: bool = True,
    d1_episodes: int = 0,
    d1_max_candidates: int = 4,
    d1_horizon_ticks: int = 10,
    everlight_episodes: int = 0,
    everlight_mirror_frac: float = 0.0,
    everlight_opponent: Any | None = None,
    everlight_catalog: Any | None = None,
    eval_micro_tests: bool = False,
    micro_penalty_threshold: float = 0.75,
    micro_penalty: float = 0.0,
    wait10_penalty_threshold: float = 0.02,
    wait10_penalty: float = 0.0,
    wait10_min_clean_samples: int = 20,
    wait10_unconditional_threshold: float = 0.005,
    raw_everlight_model: DilatedResNetGRU | None = None,
    everlight_temp_eval: float = 0.0,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> dict[str, float]:
    """Run a fast vectorized deterministic mini-gauntlet vs Scripted, SearchTeacher, & drills."""
    from crforge_env import ScriptedBot

    from teachers.search_teacher import SearchTeacher

    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    eps = max(1, int(episodes_per_opponent))
    d1_eps = max(0, int(d1_episodes))
    el_eps = max(0, int(everlight_episodes)) if everlight_opponent is not None else 0
    batch_envs = min(8, max(eps, d1_eps, el_eps))
    use_chain = 0 < int(fast_chain_ticks) < int(decision_ticks)
    vb_ticks = int(fast_chain_ticks) if use_chain else int(decision_ticks)
    sub_steps = max(1, int(decision_ticks) // vb_ticks)
    max_ch = min(max(1, int(max_fast_chain)), sub_steps)
    amp_enabled = bool(use_amp and device.type == "cuda")

    was_training = model.training
    model.eval()
    teacher_d0 = SearchTeacher(depth=0, card_stats=card_stats)
    teacher_d1 = (
        SearchTeacher(
            depth=1,
            max_candidates=int(d1_max_candidates),
            horizon_ticks=int(d1_horizon_ticks),
            card_stats=card_stats,
        )
        if d1_eps > 0
        else None
    )
    opponents: list[tuple[str, Any, int]] = [
        ("scripted", ScriptedBot(), eps),
        ("search_d0", teacher_d0, eps),
    ]
    if teacher_d1 is not None:
        opponents.append(("search_d1", teacher_d1, d1_eps))
    el_meta_eps = 0
    el_mir_eps = 0
    if el_eps > 0 and everlight_opponent is not None:
        el_mir_eps = int(round(el_eps * float(np.clip(everlight_mirror_frac, 0.0, 1.0))))
        el_meta_eps = el_eps - el_mir_eps
        if el_meta_eps > 0:
            opponents.append(("everlight", everlight_opponent, el_meta_eps))
        if el_mir_eps > 0:
            opponents.append(("everlight_mirror", everlight_opponent, el_mir_eps))

    fl_catalog = everlight_catalog
    if el_eps > 0 and everlight_opponent is not None and fl_catalog is None:
        from teachers.fl_royale_adapter import FirstLightCatalogIndex

        fl_catalog = FirstLightCatalogIndex(getattr(everlight_opponent, "firstlight_dir", None))

    wr_by_opp: dict[str, float] = {}
    hog_card_counts: dict[str, int] = {c: 0 for c in HOG_26_EQ.cards}
    wait10_count = 0
    wait10_total = 0
    wait10_clean_count = 0
    wait10_clean_total = 0
    eval_decision_steps = 0
    wr_el_raw = 0.0
    wr_el_t05 = 0.0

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
            s = vb.schema
            ab_cmd_idx = np.asarray(s.header["ability_command_ticks"], dtype=np.int64)
            ab_slots = min(s.ability_slots, len(ab_cmd_idx))
            hand_card_idx = np.asarray(s.header["hand_card"], dtype=np.int64)
            hand_pending_idx = np.asarray(s.header["hand_pending"], dtype=np.int64)
            elixir_idx = s.header["elixir"][0]
            elixir_scale = float(s.scales.get("elixir_scale", 10_000))
            pending_count_idx = s.header["pending_count"][0]
            vocab = vb.vocabulary
            winner_idx = s.info["winner"]

            def _eval_loop(
                eval_m: DilatedResNetGRU,
                opp_idx_v: int,
                opp_name_v: str,
                opp_pol_v: Any,
                opp_eps_v: int,
                *,
                mir_avg_v: bool,
                track_w10: bool,
                track_c: bool,
                temperature: float = 0.0,
                opp_deck_override: DeckSpec | None = None,
            ) -> float:
                nonlocal wait10_count, wait10_total, wait10_clean_count, wait10_clean_total
                nonlocal eval_decision_steps
                opp_bind = getattr(opp_pol_v, "bind", None)
                if callable(opp_bind):
                    opp_bind(vb)
                wins_v = 0
                is_d1 = opp_name_v == "search_d1"
                is_el = opp_name_v in ("everlight", "everlight_mirror")
                for start_ep in range(0, opp_eps_v, batch_envs):
                    n_chunk = min(batch_envs, opp_eps_v - start_ep)
                    seeds_list: list[int] = []
                    d0_list: list[list[str]] = []
                    d1_list: list[list[str]] = []
                    sl0_list: list[list[int]] = []
                    sl1_list: list[list[int]] = []
                    st0_list: list[SideSetup] = []
                    st1_list: list[SideSetup] = []
                    cand_seats = np.zeros(batch_envs, dtype=np.int32)
                    opp_rngs = [
                        np.random.default_rng(seed + opp_idx_v * 1000 + start_ep + i)
                        for i in range(batch_envs)
                    ]

                    for i in range(batch_envs):
                        ep = start_ep + (i if i < n_chunk else 0)
                        c_seat = ep % 2
                        cand_seats[i] = c_seat
                        opp_deck = (
                            opp_deck_override
                            if opp_deck_override is not None
                            else META_OPPONENT_DECKS[ep % len(META_OPPONENT_DECKS)]
                        )
                        seeds_list.append(seed + opp_idx_v * 1000 + ep)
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
                    hx = eval_m.init_hidden(batch_envs, device)
                    hx_mir = (
                        eval_m.init_hidden(batch_envs, device)
                        if (mir_avg_v and float(temperature) <= 0.0)
                        else None
                    )
                    done_ep = np.zeros(batch_envs, dtype=bool)
                    done_ep[n_chunk:] = True
                    tick_in_window = 0
                    cand_chain_cnt = np.zeros(batch_envs, dtype=np.int32)
                    cand_last_nw = np.zeros(batch_envs, dtype=bool)
                    prev_hand_pending = np.zeros((batch_envs, HAND_SLOTS), dtype=bool)

                    fl_adapters: dict[int, Any] = {}
                    if is_el:
                        from teachers.fl_royale_adapter import CrforgeToFirstLightAdapter

                        assert fl_catalog is not None
                        for i in range(n_chunk):
                            o_seat = 1 - int(cand_seats[i])
                            sid = f"det_eval_{i}"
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
                                episode_id=f"det_eval_{opp_name_v}_{seed}_{start_ep + i}",
                                seed=int(seed + opp_idx_v * 1000 + start_ep + i),
                            )
                            fl_adapters[i] = adapter
                            opp_pol_v.start_session(
                                sid,
                                adapter,
                                vb.observations[i, o_seat],
                                vb.masks[i, o_seat],
                            )

                    try:
                        while not bool(done_ep[:n_chunk].all()):
                            active = np.flatnonzero(~done_ep)
                            full_actions = np.zeros((batch_envs, 2), dtype=np.int32)
                            if tick_in_window == 0:
                                cand_chain_cnt[active] = 0
                                cand_last_nw[active] = False
                                if is_d1:
                                    opp_seats_act = 1 - cand_seats[active]
                                    opp_acts = opp_pol_v.act_batch(
                                        vb, active, opp_seats_act, opp_rngs[0]
                                    )
                                    for k_idx, i in enumerate(active):
                                        full_actions[i, int(opp_seats_act[k_idx])] = int(
                                            opp_acts[k_idx]
                                        )
                                elif is_el:
                                    fl_items = [
                                        (
                                            f"det_eval_{int(i)}",
                                            fl_adapters[int(i)],
                                            vb.observations[int(i), 1 - int(cand_seats[int(i)])],
                                            vb.masks[int(i), 1 - int(cand_seats[int(i)])],
                                        )
                                        for i in active
                                    ]
                                    fl_acts = opp_pol_v.step_batch(fl_items, sample=False)
                                    for i, act_v in zip(active, fl_acts, strict=True):
                                        full_actions[int(i), 1 - int(cand_seats[int(i)])] = int(
                                            act_v
                                        )
                                else:
                                    for i in active:
                                        o_seat = 1 - int(cand_seats[i])
                                        full_actions[i, o_seat] = int(
                                            opp_pol_v(
                                                vb.observations[i, o_seat],
                                                vb.masks[i, o_seat],
                                                opp_rngs[i],
                                            )
                                        )
                                enc = encoder.encode_batch(
                                    vb.observations[active, cand_seats[active]],
                                    vb.masks[active, cand_seats[active]],
                                    stream_ids=active * 2 + cand_seats[active],
                                )
                                if float(temperature) > 0.0:
                                    acts, next_hx = _sample_actions_temp(
                                        eval_m,
                                        enc,
                                        hx[:, active],
                                        device,
                                        amp_enabled,
                                        float(temperature),
                                    )
                                    next_hx_mir = None
                                else:
                                    acts, next_hx, next_hx_mir = _greedy_actions_with_mirror_avg(
                                        eval_m,
                                        enc,
                                        hx[:, active],
                                        hx_mir[:, active] if hx_mir is not None else None,
                                        device,
                                        amp_enabled,
                                        mir_avg_v,
                                    )
                                hx[:, active] = next_hx
                                if hx_mir is not None and next_hx_mir is not None:
                                    hx_mir[:, active] = next_hx_mir
                                for k_idx, i in enumerate(active):
                                    act_i = int(acts[k_idx])
                                    c_seat = int(cand_seats[i])
                                    full_actions[i, c_seat] = act_i
                                    prev_hand_pending[i] = (
                                        vb.observations[i, c_seat, hand_pending_idx] > 0
                                    )
                                    if track_w10:
                                        eval_decision_steps += 1
                                        elx_v = (
                                            float(vb.observations[i, c_seat, elixir_idx])
                                            / elixir_scale
                                        )
                                        if elx_v >= 9.95 and bool(
                                            vb.masks[i, c_seat, 1:FIRST_ABILITY_ACTION].any()
                                        ):
                                            wait10_total += 1
                                            if act_i == ACTION_WAIT:
                                                wait10_count += 1
                                            if (
                                                int(
                                                    vb.observations[
                                                        i, c_seat, pending_count_idx
                                                    ]
                                                )
                                                == 0
                                            ):
                                                wait10_clean_total += 1
                                                if act_i == ACTION_WAIT:
                                                    wait10_clean_count += 1
                                    if track_c and 1 <= act_i < FIRST_ABILITY_ACTION:
                                        sl = (act_i - 1) // NUM_TILES
                                        cid = int(vb.observations[i, c_seat, hand_card_idx[sl]])
                                        if 0 <= cid < len(vocab):
                                            cname = hero_or_evo_base_name(vocab[cid])
                                            if cname in hog_card_counts:
                                                hog_card_counts[cname] += 1
                                    if act_i != ACTION_WAIT:
                                        cand_last_nw[i] = True
                                        cand_chain_cnt[i] = 1
                            else:
                                chain_list: list[int] = []
                                wake_by_pending: set[int] = set()
                                if use_chain:
                                    for i in active:
                                        c_seat = int(cand_seats[i])
                                        cur_hp = (
                                            vb.observations[i, c_seat, hand_pending_idx] > 0
                                        )
                                        pending_wake = (
                                            bool(hand_pending_wakeup)
                                            and cand_chain_cnt[i] < max_ch
                                            and has_hand_pending_wakeup(
                                                prev_hand_pending[i],
                                                cur_hp,
                                                vb.masks[i, c_seat],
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
                                        prev_hand_pending[i] = cur_hp
                                        if pending_wake or chain_wake:
                                            chain_list.append(int(i))
                                            if pending_wake:
                                                wake_by_pending.add(int(i))
                                        else:
                                            cand_last_nw[i] = False
                                if chain_list:
                                    ch_arr = np.asarray(chain_list, dtype=np.int64)
                                    enc_ch = encoder.encode_batch(
                                        vb.observations[ch_arr, cand_seats[ch_arr]],
                                        vb.masks[ch_arr, cand_seats[ch_arr]],
                                        stream_ids=ch_arr * 2 + cand_seats[ch_arr],
                                    )
                                    if float(temperature) > 0.0:
                                        acts_ch, next_hx_ch = _sample_actions_temp(
                                            eval_m,
                                            enc_ch,
                                            hx[:, ch_arr],
                                            device,
                                            amp_enabled,
                                            float(temperature),
                                        )
                                        next_hx_mir_ch = None
                                    else:
                                        acts_ch, next_hx_ch, next_hx_mir_ch = (
                                            _greedy_actions_with_mirror_avg(
                                                eval_m,
                                                enc_ch,
                                                hx[:, ch_arr],
                                                hx_mir[:, ch_arr] if hx_mir is not None else None,
                                                device,
                                                amp_enabled,
                                                mir_avg_v,
                                            )
                                        )
                                    hx[:, ch_arr] = next_hx_ch
                                    if hx_mir is not None and next_hx_mir_ch is not None:
                                        hx_mir[:, ch_arr] = next_hx_mir_ch
                                    for k_idx, i in enumerate(ch_arr):
                                        act_i = int(acts_ch[k_idx])
                                        c_seat = int(cand_seats[i])
                                        full_actions[i, c_seat] = act_i
                                        if track_c and 1 <= act_i < FIRST_ABILITY_ACTION:
                                            sl = (act_i - 1) // NUM_TILES
                                            cid = int(vb.observations[i, c_seat, hand_card_idx[sl]])
                                            if 0 <= cid < len(vocab):
                                                cname = hero_or_evo_base_name(vocab[cid])
                                                if cname in hog_card_counts:
                                                    hog_card_counts[cname] += 1
                                        if act_i != ACTION_WAIT:
                                            cand_chain_cnt[i] += 1
                                            cand_last_nw[i] = True
                                        else:
                                            cand_last_nw[i] = False
                                            if int(i) in wake_by_pending:
                                                cand_chain_cnt[i] += 1

                            vb.step(full_actions)
                            tick_in_window = (tick_in_window + 1) % sub_steps
                            for i in active:
                                if bool(vb.dones[i]):
                                    done_ep[i] = True
                                    cand_last_nw[i] = False
                                    cand_chain_cnt[i] = 0
                                    prev_hand_pending[i] = False
                                    if int(vb.infos[i, winner_idx]) == int(cand_seats[i]):
                                        wins_v += 1
                                    if is_el:
                                        opp_pol_v.end_session(f"det_eval_{int(i)}")
                    finally:
                        if is_el:
                            for i in range(n_chunk):
                                opp_pol_v.end_session(f"det_eval_{int(i)}")
                return float(wins_v) / float(opp_eps_v)

            for opp_idx, (opp_name, opp_pol, opp_eps) in enumerate(opponents):
                wr_by_opp[opp_name] = _eval_loop(
                    model,
                    opp_idx,
                    opp_name,
                    opp_pol,
                    opp_eps,
                    mir_avg_v=mirror_average,
                    track_w10=True,
                    track_c=opp_name in ("scripted", "search_d0"),
                    opp_deck_override=(HOG_26_EQ if opp_name == "everlight_mirror" else None),
                )

            el_diag_name = "everlight" if el_meta_eps > 0 else "everlight_mirror"
            el_diag_eps = el_meta_eps if el_meta_eps > 0 else el_mir_eps
            el_diag_deck = None if el_meta_eps > 0 else HOG_26_EQ
            if (
                raw_everlight_model is not None
                and el_diag_eps > 0
                and everlight_opponent is not None
            ):
                raw_was_training = raw_everlight_model.training
                raw_everlight_model.eval()
                try:
                    el_opp_idx = next(
                        idx for idx, (nm, _, _) in enumerate(opponents) if nm == el_diag_name
                    )
                    wr_el_raw = _eval_loop(
                        raw_everlight_model,
                        el_opp_idx,
                        el_diag_name,
                        everlight_opponent,
                        el_diag_eps,
                        mir_avg_v=False,
                        track_w10=False,
                        track_c=False,
                        opp_deck_override=el_diag_deck,
                    )
                finally:
                    raw_everlight_model.train(raw_was_training)

            if (
                float(everlight_temp_eval) > 0.0
                and el_diag_eps > 0
                and everlight_opponent is not None
            ):
                el_opp_idx = next(
                    idx for idx, (nm, _, _) in enumerate(opponents) if nm == el_diag_name
                )
                with torch.random.fork_rng(
                    devices=[device] if device.type == "cuda" else []
                ):
                    torch.manual_seed(int(seed) + 777)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(int(seed) + 777)
                    wr_el_t05 = _eval_loop(
                        model,
                        el_opp_idx,
                        el_diag_name,
                        everlight_opponent,
                        el_diag_eps,
                        mir_avg_v=False,
                        track_w10=False,
                        track_c=False,
                        temperature=float(everlight_temp_eval),
                        opp_deck_override=el_diag_deck,
                    )
    finally:
        teacher_d0.close()
        if teacher_d1 is not None:
            teacher_d1.close()

    micro_pass_rate = 0.0
    try:
        if eval_micro_tests:
            from eval.micro_tests import MicroTestSuite

            suite = MicroTestSuite(install=inst, tables=tbl)
            pol_micro = PolicyWrapper.from_model(
                model,
                device=str(device),
                deterministic=True,
                mirror_average=mirror_average,
                tables_dir=tbl,
            )
            micro_res = suite.run(pol_micro)
            micro_pass_rate = float(micro_res.pass_rate)
    finally:
        model.train(was_training)

    wr_s = wr_by_opp.get("scripted", 0.0)
    wr_t = wr_by_opp.get("search_d0", 0.0)
    wr_d1 = wr_by_opp.get("search_d1", 0.0)
    wr_el_meta = wr_by_opp.get("everlight", 0.0)
    wr_el_mirror = wr_by_opp.get("everlight_mirror", 0.0)
    if el_meta_eps > 0 and el_mir_eps > 0:
        wr_el = (wr_el_meta * float(el_meta_eps) + wr_el_mirror * float(el_mir_eps)) / float(
            el_meta_eps + el_mir_eps
        )
    elif el_mir_eps > 0:
        wr_el = wr_el_mirror
    else:
        wr_el = wr_el_meta
    has_el = el_eps > 0 and everlight_opponent is not None
    active_cards = sum(1 for v in hog_card_counts.values() if v > 0)
    if has_el:
        wr_score = (
            (0.20 * wr_s + 0.20 * wr_t + 0.25 * wr_d1 + 0.35 * wr_el)
            if d1_eps > 0
            else (0.325 * wr_s + 0.325 * wr_t + 0.35 * wr_el)
        )
    else:
        wr_score = (
            (0.35 * wr_s + 0.25 * wr_t + 0.40 * wr_d1)
            if d1_eps > 0
            else (0.5 * wr_s + 0.5 * wr_t)
        )
    base_score = (0.80 * wr_score + 0.20 * micro_pass_rate) if eval_micro_tests else wr_score
    composite_score = base_score + 0.05 * (float(active_cards) / float(len(HOG_26_EQ.cards)))
    if (
        eval_micro_tests
        and float(micro_penalty) > 0.0
        and micro_pass_rate < float(micro_penalty_threshold)
    ):
        composite_score -= float(micro_penalty)
    wait10_rate = float(wait10_count) / float(max(1, wait10_total))
    wait10_clean_rate = (
        float(wait10_clean_count) / float(wait10_clean_total)
        if wait10_clean_total > 0
        else 0.0
    )
    wait10_uncond_rate = (
        float(wait10_clean_count) / float(max(1, eval_decision_steps))
        if eval_decision_steps > 0
        else 0.0
    )
    min_cln_n = max(1, int(wait10_min_clean_samples))
    uncond_thr = float(wait10_unconditional_threshold)
    wait10_triggered = (
        wait10_clean_total >= min_cln_n and wait10_clean_rate > float(wait10_penalty_threshold)
    ) or (
        uncond_thr > 0.0 and eval_decision_steps > 0 and wait10_uncond_rate > uncond_thr
    )
    if float(wait10_penalty) > 0.0 and wait10_triggered:
        composite_score -= float(wait10_penalty)

    return {
        "det_wr_scripted": wr_s,
        "det_wr_search_d0": wr_t,
        "det_wr_search_d1": wr_d1,
        "det_wr_everlight": wr_el,
        "det_wr_everlight_meta": wr_el_meta,
        "det_wr_everlight_mirror": wr_el_mirror,
        "det_wr_everlight_raw": float(wr_el_raw),
        "det_wr_everlight_t05": float(wr_el_t05),
        "det_wait10_rate": wait10_rate,
        "det_wait10_count": float(wait10_count),
        "det_wait10_total": float(wait10_total),
        "det_wait10_clean_rate": wait10_clean_rate,
        "det_wait10_clean_count": float(wait10_clean_count),
        "det_wait10_clean_total": float(wait10_clean_total),
        "det_eval_decision_steps": float(eval_decision_steps),
        "det_wait10_uncond_rate": wait10_uncond_rate,
        "det_wait10_triggered": 1.0 if wait10_triggered else 0.0,
        "det_min_wr": min(wr_s, wr_t),
        "det_mean_wr": 0.5 * (wr_s + wr_t),
        "det_micro_pass_rate": micro_pass_rate,
        "det_active_cards": float(active_cards),
        "det_hog_plays": float(hog_card_counts.get("HogRider", 0)),
        "det_eq_plays": float(hog_card_counts.get("Earthquake", 0)),
        "det_log_plays": float(hog_card_counts.get("BarbLog", 0)),
        "det_composite_score": composite_score,
        "det_episodes": float(2 * eps + d1_eps + (el_eps if has_el else 0)),
    }


def run_self_cycle_ablation_probe(
    model: DilatedResNetGRU,
    encoder: ObsEncoder,
    device: torch.device | str = "cpu",
    *,
    steps: int = 120,
    seed: int = 7777,
    own_deck: DeckSpec = HOG_26_EQ,
    opp_deck: DeckSpec = META_OPPONENT_DECKS[0],
    decision_ticks: int = 10,
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> dict[str, float]:
    """Sequential-rollout ablation comparing intact `self_cycle_meta` vs zeroed `self_cycle_meta`.

    Measures how strongly the policy depends on `SelfCycleTracker` (`cards_until_hand` &
    `pos_known`) along a live episode trajectory without breaking hidden-state continuity.
    """
    from crforge_env import ScriptedBot

    ensure_java_home()
    inst, tbl = resolve_crforge_paths(install, tables)
    dev = torch.device(device)
    was_training = model.training
    model.eval()

    proj_l2 = 0.0
    sc_proj = getattr(model, "self_cycle_proj", None)
    if sc_proj is not None:
        with torch.no_grad():
            sq = sum(float(p.detach().float().pow(2).sum().item()) for p in sc_proj.parameters())
            proj_l2 = math.sqrt(max(0.0, sq))

    known_cycle_steps = 0
    total_steps = 0
    delta_slot_sum = 0.0
    tv_slot_sum = 0.0
    tv_type_sum = 0.0
    slot_flips = 0
    multi_slot_steps = 0

    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=int(decision_ticks), max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.set_autoreset(False)
        bot = ScriptedBot().bind(vb)
        rng_opp = np.random.default_rng(int(seed) + 1)
        encoder.reset_trackers()
        vb.reset(
            [int(seed)],
            list(own_deck.cards),
            list(opp_deck.cards),
            slots0=list(own_deck.slots),
            slots1=list(opp_deck.slots),
            setup0=SideSetup(towers=own_deck.tower_troop),
            setup1=SideSetup(towers=opp_deck.tower_troop),
        )
        hx = model.init_hidden(1, dev)

        try:
            for _ in range(int(steps)):
                if bool(vb.dones[0]):
                    break
                enc_intact = encoder.encode_batch(
                    vb.observations[0:1, 0],
                    vb.masks[0:1, 0],
                    stream_ids=np.asarray([0], dtype=np.int64),
                )
                t_intact = enc_intact.to_torch(dev)
                t_ablated = dict(t_intact)
                t_ablated["self_cycle_meta"] = torch.zeros_like(t_intact["self_cycle_meta"])

                with torch.no_grad():
                    dist_on, _, _, next_hx = model.forward_step(
                        t_intact, hx, include_critic_full=False
                    )
                    dist_off, _, _, _ = model.forward_step(
                        t_ablated, hx, include_critic_full=False
                    )
                    lp_t_on, lp_s_on, _ = model.action_head._log_probs(dist_on)
                    lp_t_off, lp_s_off, _ = model.action_head._log_probs(dist_off)

                    sc_meta = t_intact["self_cycle_meta"]
                    # cards_until_hand > 0 means tracked out-of-hand card; idx 0 is pos_known
                    has_known_cycle = bool((sc_meta[0, :, 0] > 0.5).any())
                    if has_known_cycle:
                        known_cycle_steps += 1

                    slot_diff = (dist_on.slot_logits - dist_off.slot_logits).abs()
                    s_mask = dist_on.slot_mask
                    if bool(s_mask.any()):
                        delta_slot_sum += float(slot_diff[s_mask].mean().item())
                    p_s_on = torch.where(s_mask, lp_s_on.exp(), torch.zeros_like(lp_s_on))
                    p_s_off = torch.where(s_mask, lp_s_off.exp(), torch.zeros_like(lp_s_off))
                    tv_slot_sum += float(0.5 * (p_s_on - p_s_off).abs().sum().item())

                    p_t_on = torch.where(
                        dist_on.type_mask, lp_t_on.exp(), torch.zeros_like(lp_t_on)
                    )
                    p_t_off = torch.where(
                        dist_off.type_mask, lp_t_off.exp(), torch.zeros_like(lp_t_off)
                    )
                    tv_type_sum += float(0.5 * (p_t_on - p_t_off).abs().sum().item())

                    if int(s_mask.sum().item()) >= 2:
                        multi_slot_steps += 1
                        if int(torch.argmax(p_s_on[0]).item()) != int(
                            torch.argmax(p_s_off[0]).item()
                        ):
                            slot_flips += 1

                    act_0 = int(model.action_head.greedy(dist_on)[0].item())

                hx = next_hx.float()
                total_steps += 1
                act_1 = int(bot(vb.observations[0, 1], vb.masks[0, 1], rng_opp))
                vb.step(np.asarray([[act_0, act_1]], dtype=np.int32))
        finally:
            model.train(was_training)

    denom = float(max(1, total_steps))
    return {
        "steps": float(total_steps),
        "known_cycle_steps": float(known_cycle_steps),
        "mean_abs_delta_slot_logits": delta_slot_sum / denom,
        "mean_tv_slot": tv_slot_sum / denom,
        "mean_tv_type": tv_type_sum / denom,
        "slot_flip_rate": float(slot_flips) / float(max(1, multi_slot_steps)),
        "self_cycle_proj_l2": float(proj_l2),
    }
