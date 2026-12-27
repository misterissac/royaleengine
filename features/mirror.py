"""Exact left-right horizontal arena mirroring for observations and actions."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from features.encoder import (
    ABILITY_CTX_START,
    ABILITY_SLOT_DIM,
    EXTRA_PENDING_OFFSET,
    GRID_V32_DX_CHANNEL,
    MAX_ENTITY_TOKENS_V32,
    NATIVE_PENDING_OFFSET,
    PRIV_PENDING_OFFSET,
)
from sim.action_space import (
    ACTION_PLAY_CARD,
    ARENA_COLS,
    ARENA_ROWS,
    FIRST_ABILITY_ACTION,
    NUM_TILES,
)
from sim.delay_wrapper import (
    EXTRA_PENDING_COL_IDX,
    EXTRA_PENDING_TYPE_START,
    EXTRA_PENDING_VALID_IDX,
)

if TYPE_CHECKING:
    from features.encoder import EncoderBatch

_DX_CHANNEL = 9
_OWN_LEFT_TOWER_IDX = 12
_OWN_RIGHT_TOWER_IDX = 13
_ENEMY_LEFT_TOWER_IDX = 15
_ENEMY_RIGHT_TOWER_IDX = 16
_NATIVE_PENDING_OFFSET = NATIVE_PENDING_OFFSET
_NATIVE_PENDING_SLOTS = 4
_NATIVE_PENDING_STRIDE = 4
_EXTRA_PENDING_VALID_IDX = EXTRA_PENDING_OFFSET + EXTRA_PENDING_VALID_IDX
_EXTRA_PENDING_PLAY_IDX = EXTRA_PENDING_OFFSET + EXTRA_PENDING_TYPE_START + ACTION_PLAY_CARD
_EXTRA_PENDING_COL_IDX = EXTRA_PENDING_OFFSET + EXTRA_PENDING_COL_IDX
_ABILITY_UNIT_OFFSET = ABILITY_CTX_START
_ABILITY_UNIT_SLOTS = 2
_ABILITY_UNIT_STRIDE = ABILITY_SLOT_DIM
_PRIV_PENDING_OFFSET = PRIV_PENDING_OFFSET
_PRIV_PENDING_SLOTS = 4
_PRIV_PENDING_STRIDE = 4
_TOWER_SWAP_54_NP = np.array(
    [0, 2, 1, 3, 5, 4, *range(6, MAX_ENTITY_TOKENS_V32)], dtype=np.int64
)
_TOWER_SWAP_54_LIST = _TOWER_SWAP_54_NP.tolist()


def mirror_actions_np(actions: np.ndarray | int) -> np.ndarray | int:
    """Horizontally mirror flat action IDs (`0..2306`), leaving WAIT and abilities unchanged."""
    if isinstance(actions, (int, np.integer)):
        act = int(actions)
        if ACTION_PLAY_CARD <= act < FIRST_ABILITY_ACTION:
            rel = act - ACTION_PLAY_CARD
            slot = rel // NUM_TILES
            tile = rel % NUM_TILES
            row, col = divmod(tile, ARENA_COLS)
            mirrored_tile = row * ARENA_COLS + (ARENA_COLS - 1 - col)
            return ACTION_PLAY_CARD + slot * NUM_TILES + mirrored_tile
        return act

    arr = np.asarray(actions, dtype=np.int64)
    is_play = (arr >= ACTION_PLAY_CARD) & (arr < FIRST_ABILITY_ACTION)
    safe_rel = np.where(is_play, arr - ACTION_PLAY_CARD, 0)
    slot = safe_rel // NUM_TILES
    tile = safe_rel % NUM_TILES
    row = tile // ARENA_COLS
    col = tile % ARENA_COLS
    mirrored_tile = row * ARENA_COLS + (ARENA_COLS - 1 - col)
    mirrored_play = ACTION_PLAY_CARD + slot * NUM_TILES + mirrored_tile
    return np.ascontiguousarray(np.where(is_play, mirrored_play, arr))


def mirror_actions_torch(actions: torch.Tensor) -> torch.Tensor:
    """Horizontally mirror a PyTorch tensor of flat action IDs (`0..2306`)."""
    is_play = (actions >= ACTION_PLAY_CARD) & (actions < FIRST_ABILITY_ACTION)
    safe_rel = torch.where(is_play, actions - ACTION_PLAY_CARD, torch.zeros_like(actions))
    slot = torch.div(safe_rel, NUM_TILES, rounding_mode="floor")
    tile = safe_rel % NUM_TILES
    row = torch.div(tile, ARENA_COLS, rounding_mode="floor")
    col = tile % ARENA_COLS
    mirrored_tile = row * ARENA_COLS + (ARENA_COLS - 1 - col)
    mirrored_play = ACTION_PLAY_CARD + slot * NUM_TILES + mirrored_tile
    return torch.where(is_play, mirrored_play, actions)


def _mirror_grid_base(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr[..., ::-1], copy=True, order="C")
    dx = out[..., _DX_CHANNEL, :, :]
    out[..., _DX_CHANNEL, :, :] = np.where(dx != 0.0, -dx, 0.0)
    return out


def _mirror_id_grid(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr[..., ::-1])


def _mirror_tile_mask(arr: np.ndarray) -> np.ndarray:
    *prefix, slots, n_tiles = arr.shape
    reshaped = arr.reshape(*prefix, slots, ARENA_ROWS, ARENA_COLS)[..., ::-1]
    return np.ascontiguousarray(reshaped.reshape(*prefix, slots, n_tiles))


def _mirror_global_scalars(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True, order="C")
    own_left = out[..., _OWN_LEFT_TOWER_IDX].copy()
    out[..., _OWN_LEFT_TOWER_IDX] = out[..., _OWN_RIGHT_TOWER_IDX]
    out[..., _OWN_RIGHT_TOWER_IDX] = own_left

    enemy_left = out[..., _ENEMY_LEFT_TOWER_IDX].copy()
    out[..., _ENEMY_LEFT_TOWER_IDX] = out[..., _ENEMY_RIGHT_TOWER_IDX]
    out[..., _ENEMY_RIGHT_TOWER_IDX] = enemy_left

    for k in range(_NATIVE_PENDING_SLOTS):
        a_i = _NATIVE_PENDING_OFFSET + _NATIVE_PENDING_STRIDE * k
        x_i = a_i + 1
        out[..., x_i] = np.where(out[..., a_i] > 0.5, 1.0 - out[..., x_i], 0.0)

    is_extra_play = (out[..., _EXTRA_PENDING_VALID_IDX] > 0.5) & (
        out[..., _EXTRA_PENDING_PLAY_IDX] > 0.5
    )
    out[..., _EXTRA_PENDING_COL_IDX] = np.where(
        is_extra_play,
        1.0 - out[..., _EXTRA_PENDING_COL_IDX],
        out[..., _EXTRA_PENDING_COL_IDX],
    )

    for k in range(_ABILITY_UNIT_SLOTS):
        al_i = _ABILITY_UNIT_OFFSET + _ABILITY_UNIT_STRIDE * k + 1
        x_i = al_i + 1
        out[..., x_i] = np.where(out[..., al_i] > 0.5, 1.0 - out[..., x_i], 0.0)
    return out


def _mirror_priv_scalars(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True, order="C")
    for k in range(_PRIV_PENDING_SLOTS):
        a_i = _PRIV_PENDING_OFFSET + _PRIV_PENDING_STRIDE * k
        x_i = a_i + 1
        out[..., x_i] = np.where(out[..., a_i] > 0.5, 1.0 - out[..., x_i], 0.0)
    return out


def _mirror_tower_princess_dyn(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True, order="C")
    return np.ascontiguousarray(out[..., [1, 0, 3, 2], :])


def _mirror_tower_spatial(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr[..., ::-1])


def _mirror_grid_v32(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr[..., ::-1], copy=True, order="C")
    dx = out[..., GRID_V32_DX_CHANNEL, :, :]
    out[..., GRID_V32_DX_CHANNEL, :, :] = np.where(dx != 0.0, -dx, 0.0)
    return out


def _mirror_entity_1d(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.take(arr, _TOWER_SWAP_54_NP, axis=-1))


def _mirror_entity_2d(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.take(arr, _TOWER_SWAP_54_NP, axis=-2))


def _mirror_entity_pos(arr: np.ndarray) -> np.ndarray:
    out = np.array(np.take(arr, _TOWER_SWAP_54_NP, axis=-2), copy=True, order="C")
    out[..., 0] = 1.0 - out[..., 0]
    return out


def _mirror_entity_dir(arr: np.ndarray) -> np.ndarray:
    out = np.array(np.take(arr, _TOWER_SWAP_54_NP, axis=-2), copy=True, order="C")
    return np.where(out != 0.0, -out, np.float32(0.0))


def _mirror_enemy_play_meta(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True, order="C")
    out[..., 3] = 1.0 - out[..., 3]
    return out


_FIELD_MIRRORS = {
    "grid_base": _mirror_grid_base,
    "grid_friendly_ids": _mirror_id_grid,
    "grid_enemy_ids": _mirror_id_grid,
    "global_scalars": _mirror_global_scalars,
    "tile_mask": _mirror_tile_mask,
    "priv_scalars": _mirror_priv_scalars,
    "tower_princess_dyn": _mirror_tower_princess_dyn,
    "tower_spatial": _mirror_tower_spatial,
    "grid_v32": _mirror_grid_v32,
    "entity_ids": _mirror_entity_1d,
    "entity_mask": _mirror_entity_1d,
    "entity_pos": _mirror_entity_pos,
    "entity_dir": _mirror_entity_dir,
    "entity_feats": _mirror_entity_2d,
    "entity_state_ids": _mirror_entity_1d,
    "entity_buff_ids": _mirror_entity_2d,
    "enemy_play_meta": _mirror_enemy_play_meta,
}


def mirror_dict_np(
    obs_dict: dict[str, Any],
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return a shallow-copied feature dict with left-right mirrored spatial/scalar tensors.

    When `mask` (`(B,)` boolean array) is supplied, only batch elements where `mask` is
    `True` are mirrored along axis 0.
    """
    out = dict(obs_dict)
    if mask is None:
        for key, fn in _FIELD_MIRRORS.items():
            val = obs_dict.get(key)
            if val is not None:
                out[key] = fn(val)
        return out

    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim != 1:
        raise ValueError(f"Expected 1-D boolean mask, got shape {mask_arr.shape}")
    if not np.any(mask_arr):
        return out
    if np.all(mask_arr):
        return mirror_dict_np(obs_dict, mask=None)

    for key, fn in _FIELD_MIRRORS.items():
        val = obs_dict.get(key)
        if val is not None:
            copied = np.array(val, copy=True, order="C")
            copied[mask_arr] = fn(copied[mask_arr])
            out[key] = copied
    return out


def mirror_encoder_batch_np(
    batch: EncoderBatch,
    mask: np.ndarray | None = None,
) -> EncoderBatch:
    """Horizontally mirror spatial and directional fields of an `EncoderBatch`."""
    if mask is None:
        updates: dict[str, Any] = {
            "grid_base": _mirror_grid_base(batch.grid_base),
            "grid_friendly_ids": _mirror_id_grid(batch.grid_friendly_ids),
            "grid_enemy_ids": _mirror_id_grid(batch.grid_enemy_ids),
            "global_scalars": _mirror_global_scalars(batch.global_scalars),
            "tile_mask": _mirror_tile_mask(batch.tile_mask),
        }
        if batch.priv_scalars is not None:
            updates["priv_scalars"] = _mirror_priv_scalars(batch.priv_scalars)
        if batch.tower_princess_dyn is not None:
            updates["tower_princess_dyn"] = _mirror_tower_princess_dyn(batch.tower_princess_dyn)
        if batch.tower_spatial is not None:
            updates["tower_spatial"] = _mirror_tower_spatial(batch.tower_spatial)
        if batch.grid_v32 is not None:
            updates["grid_v32"] = _mirror_grid_v32(batch.grid_v32)
        if batch.entity_ids is not None:
            updates["entity_ids"] = _mirror_entity_1d(batch.entity_ids)
        if batch.entity_mask is not None:
            updates["entity_mask"] = _mirror_entity_1d(batch.entity_mask)
        if batch.entity_pos is not None:
            updates["entity_pos"] = _mirror_entity_pos(batch.entity_pos)
        if batch.entity_dir is not None:
            updates["entity_dir"] = _mirror_entity_dir(batch.entity_dir)
        if batch.entity_feats is not None:
            updates["entity_feats"] = _mirror_entity_2d(batch.entity_feats)
        if batch.entity_state_ids is not None:
            updates["entity_state_ids"] = _mirror_entity_1d(batch.entity_state_ids)
        if batch.entity_buff_ids is not None:
            updates["entity_buff_ids"] = _mirror_entity_2d(batch.entity_buff_ids)
        if batch.enemy_play_meta is not None:
            updates["enemy_play_meta"] = _mirror_enemy_play_meta(batch.enemy_play_meta)
        return replace(batch, **updates)

    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim != 1:
        raise ValueError(f"Expected 1-D boolean mask, got shape {mask_arr.shape}")
    if not np.any(mask_arr):
        return batch
    if np.all(mask_arr):
        return mirror_encoder_batch_np(batch, mask=None)

    updates = {}
    for key, fn in _FIELD_MIRRORS.items():
        val = getattr(batch, key, None)
        if val is not None:
            copied = np.array(val, copy=True, order="C")
            copied[mask_arr] = fn(copied[mask_arr])
            updates[key] = copied
    return replace(batch, **updates)


def mirror_dict_torch(obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Horizontally mirror spatial and scalar PyTorch tensors `(..., C, 32, 18)` / `(..., D)`."""
    out = dict(obs_dict)
    if "grid_base" in obs_dict:
        gb = obs_dict["grid_base"].flip(-1).clone()
        dx = gb[..., _DX_CHANNEL, :, :]
        gb[..., _DX_CHANNEL, :, :] = torch.where(dx != 0.0, -dx, torch.zeros_like(dx))
        out["grid_base"] = gb
    if "grid_friendly_ids" in obs_dict:
        out["grid_friendly_ids"] = obs_dict["grid_friendly_ids"].flip(-1)
    if "grid_enemy_ids" in obs_dict:
        out["grid_enemy_ids"] = obs_dict["grid_enemy_ids"].flip(-1)
    if "tile_mask" in obs_dict:
        tm = obs_dict["tile_mask"]
        *prefix, slots, n_tiles = tm.shape
        out["tile_mask"] = tm.reshape(*prefix, slots, ARENA_ROWS, ARENA_COLS).flip(-1).reshape(
            *prefix, slots, n_tiles
        )
    if "global_scalars" in obs_dict:
        gs = obs_dict["global_scalars"].clone()
        own_l = gs[..., _OWN_LEFT_TOWER_IDX].clone()
        gs[..., _OWN_LEFT_TOWER_IDX] = gs[..., _OWN_RIGHT_TOWER_IDX]
        gs[..., _OWN_RIGHT_TOWER_IDX] = own_l
        en_l = gs[..., _ENEMY_LEFT_TOWER_IDX].clone()
        gs[..., _ENEMY_LEFT_TOWER_IDX] = gs[..., _ENEMY_RIGHT_TOWER_IDX]
        gs[..., _ENEMY_RIGHT_TOWER_IDX] = en_l
        for k in range(_NATIVE_PENDING_SLOTS):
            a_i = _NATIVE_PENDING_OFFSET + _NATIVE_PENDING_STRIDE * k
            x_i = a_i + 1
            gs[..., x_i] = torch.where(
                gs[..., a_i] > 0.5, 1.0 - gs[..., x_i], torch.zeros_like(gs[..., x_i])
            )
        is_extra = (gs[..., _EXTRA_PENDING_VALID_IDX] > 0.5) & (
            gs[..., _EXTRA_PENDING_PLAY_IDX] > 0.5
        )
        gs[..., _EXTRA_PENDING_COL_IDX] = torch.where(
            is_extra, 1.0 - gs[..., _EXTRA_PENDING_COL_IDX], gs[..., _EXTRA_PENDING_COL_IDX]
        )
        for k in range(_ABILITY_UNIT_SLOTS):
            al_i = _ABILITY_UNIT_OFFSET + _ABILITY_UNIT_STRIDE * k + 1
            x_i = al_i + 1
            gs[..., x_i] = torch.where(
                gs[..., al_i] > 0.5, 1.0 - gs[..., x_i], torch.zeros_like(gs[..., x_i])
            )
        out["global_scalars"] = gs
    if "priv_scalars" in obs_dict:
        ps = obs_dict["priv_scalars"].clone()
        for k in range(_PRIV_PENDING_SLOTS):
            a_i = _PRIV_PENDING_OFFSET + _PRIV_PENDING_STRIDE * k
            x_i = a_i + 1
            ps[..., x_i] = torch.where(
                ps[..., a_i] > 0.5, 1.0 - ps[..., x_i], torch.zeros_like(ps[..., x_i])
            )
        out["priv_scalars"] = ps
    if "tower_princess_dyn" in obs_dict:
        out["tower_princess_dyn"] = obs_dict["tower_princess_dyn"].index_select(
            -2, torch.tensor([1, 0, 3, 2], device=obs_dict["tower_princess_dyn"].device)
        )
    if "tower_spatial" in obs_dict:
        out["tower_spatial"] = obs_dict["tower_spatial"].flip(-1)
    if "grid_v32" in obs_dict:
        gv = obs_dict["grid_v32"].flip(-1).clone()
        dx = gv[..., GRID_V32_DX_CHANNEL, :, :]
        gv[..., GRID_V32_DX_CHANNEL, :, :] = torch.where(dx != 0.0, -dx, torch.zeros_like(dx))
        out["grid_v32"] = gv
    if any(
        k in obs_dict
        for k in (
            "entity_ids",
            "entity_mask",
            "entity_pos",
            "entity_dir",
            "entity_feats",
            "entity_state_ids",
            "entity_buff_ids",
        )
    ):
        ref_t = next(
            obs_dict[k]
            for k in (
                "entity_ids",
                "entity_mask",
                "entity_pos",
                "entity_dir",
                "entity_feats",
                "entity_state_ids",
                "entity_buff_ids",
            )
            if k in obs_dict
        )
        swap_idx = torch.tensor(_TOWER_SWAP_54_LIST, dtype=torch.long, device=ref_t.device)
        for k in ("entity_ids", "entity_mask", "entity_state_ids"):
            if k in obs_dict:
                out[k] = obs_dict[k].index_select(-1, swap_idx)
        for k in ("entity_feats", "entity_buff_ids"):
            if k in obs_dict:
                out[k] = obs_dict[k].index_select(-2, swap_idx)
        if "entity_pos" in obs_dict:
            ep = obs_dict["entity_pos"].index_select(-2, swap_idx).clone()
            ep[..., 0] = 1.0 - ep[..., 0]
            out["entity_pos"] = ep
        if "entity_dir" in obs_dict:
            ed = obs_dict["entity_dir"].index_select(-2, swap_idx)
            out["entity_dir"] = torch.where(ed != 0.0, -ed, torch.zeros_like(ed))
    if "enemy_play_meta" in obs_dict:
        epm = obs_dict["enemy_play_meta"].clone()
        epm[..., 3] = 1.0 - epm[..., 3]
        out["enemy_play_meta"] = epm
    return out
