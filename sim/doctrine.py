"""Annealable geometric doctrine prior for spatial tile selection (100% card-name agnostic)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sim.action_space import ARENA_COLS, ARENA_ROWS, HAND_SLOTS, NUM_TILES


@dataclass(frozen=True)
class DoctrineConfig:
    """Hyperparameters for the Z2-equivariant geometric `DoctrinePrior`."""

    anti_eq_bonus: float = 0.8
    spell_overlap_penalty: float = 0.9
    lane_pull_bonus: float = 0.35
    lethal_spell_bonus: float = 1.2
    spell_building_value_bonus: float = 0.5
    king_wake_penalty: float = 1.0
    eq_radius_tiles: float = 3.5


def _arena_geometry(device: torch.device) -> tuple[torch.Tensor, ...]:
    """Return cached/constructed `(32, 18)` tile center & tower-distance tensors on `device`."""
    rows = (torch.arange(ARENA_ROWS, device=device, dtype=torch.float32) + 0.5).view(
        ARENA_ROWS, 1
    ).expand(ARENA_ROWS, ARENA_COLS)
    cols = (torch.arange(ARENA_COLS, device=device, dtype=torch.float32) + 0.5).view(
        1, ARENA_COLS
    ).expand(ARENA_ROWS, ARENA_COLS)

    def _dist(r0: float, c0: float) -> torch.Tensor:
        return torch.sqrt((rows - r0) ** 2 + (cols - c0) ** 2 + 1e-8)

    d_own_l = _dist(6.5, 3.5)
    d_own_r = _dist(6.5, 14.5)
    d_en_l = _dist(25.5, 3.5)
    d_en_r = _dist(25.5, 14.5)
    d_en_k = _dist(29.0, 9.0)
    return rows, cols, d_own_l, d_own_r, d_en_l, d_en_r, d_en_k


def compute_doctrine_prior(
    batch: dict[str, torch.Tensor],
    card_stats_matrix: torch.Tensor,
    config: DoctrineConfig | None = None,
) -> torch.Tensor:
    """Compute strictly Z2-equivariant `(B, 4, 576)` float32 spatial logit offsets.

    Uses only normalized card stats (`is_building`, `is_spell`, `splash_radius`,
    `crown_tower_dmg_ratio`) and observable board state (`global_scalars`, `hand_ids`,
    `enemy_seen_ids`, `grid_base`, optional `grid_v32`). Never hardcodes card names.
    """
    cfg = config or DoctrineConfig()
    gs = batch["global_scalars"].float()
    hand_ids = batch["hand_ids"].long()
    device = gs.device
    bsz = int(hand_ids.shape[0])

    stats = card_stats_matrix.to(device=device, dtype=torch.float32)
    h_stats = stats[hand_ids.clamp(0, stats.shape[0] - 1)]  # (B, 4, 24)
    is_building = h_stats[:, :, 14] > 0.5  # (B, 4)
    is_spell = h_stats[:, :, 15] > 0.5  # (B, 4)
    splash_tiles = (h_stats[:, :, 9] * 5000.0) / 1000.0  # (B, 4) in tiles
    crown_ratio = h_stats[:, :, 16]  # (B, 4)

    _, cols, d_own_l, d_own_r, d_en_l, d_en_r, d_en_k = _arena_geometry(device)
    rows = (torch.arange(ARENA_ROWS, device=device, dtype=torch.float32) + 0.5).view(
        ARENA_ROWS, 1
    ).expand(ARENA_ROWS, ARENA_COLS)

    own_l_alive = gs[:, 12] > 0.0
    own_r_alive = gs[:, 13] > 0.0
    own_any_alive = own_l_alive | own_r_alive

    en_l_hp = gs[:, 15]
    en_r_hp = gs[:, 16]
    en_l_alive = en_l_hp > 0.0
    en_r_alive = en_r_hp > 0.0
    en_king_awake = gs[:, 18] > 0.5

    # Detect whether enemy has revealed a direct-damage spell with >= ~2.25-tile radius
    seen_ids = batch["enemy_seen_ids"].long().clamp(0, stats.shape[0] - 1)
    s_stats = stats[seen_ids]  # (B, 8, 24)
    enemy_has_big_spell = (
        (s_stats[:, :, 15] > 0.5)
        & (s_stats[:, :, 9] >= 0.45)
        & (s_stats[:, :, 16] > 0.0)
    ).any(dim=1)  # (B,)
    eq_scale = torch.where(enemy_has_big_spell, 1.0, 0.5).view(bsz, 1, 1)

    # 1. Defensive building anti-EQ / double-cover spacing & opposite-center lane pull
    two_rad = 2.0 * float(cfg.eq_radius_tiles)
    near_own_l = (d_own_l <= two_rad).unsqueeze(0) & own_l_alive.view(bsz, 1, 1)
    near_own_r = (d_own_r <= two_rad).unsqueeze(0) & own_r_alive.view(bsz, 1, 1)
    near_own_princess = (near_own_l | near_own_r).float()

    high_center_zone = ((rows >= 12.0) & (rows <= 15.0) & (cols >= 7.0) & (cols <= 11.0)).float()
    high_center = high_center_zone.unsqueeze(0) * own_any_alive.view(bsz, 1, 1).float()

    bldg_prior = eq_scale * (
        float(cfg.anti_eq_bonus) * high_center
        - float(cfg.spell_overlap_penalty) * near_own_princess
    )

    # Symmetric lane pull toward opposite center column based on enemy ground threat (rows 10..20)
    grid_base = batch["grid_base"].float()
    enemy_mid = grid_base[:, 1, 10:21, :]  # (B, 11, 18)
    left_threat = enemy_mid[:, :, :9].sum(dim=(1, 2))
    right_threat = enemy_mid[:, :, 9:].sum(dim=(1, 2))
    left_dom = (left_threat > right_threat + 0.1).float().view(bsz, 1, 1)
    right_dom = (right_threat > left_threat + 0.1).float().view(bsz, 1, 1)
    col_right_center = ((rows >= 11.0) & (rows <= 15.0) & (cols >= 9.0) & (cols <= 11.0)).float()
    col_left_center = ((rows >= 11.0) & (rows <= 15.0) & (cols >= 7.0) & (cols <= 9.0)).float()
    bldg_prior = bldg_prior + float(cfg.lane_pull_bonus) * (
        left_dom * col_right_center.unsqueeze(0) + right_dom * col_left_center.unsqueeze(0)
    )

    # 2. Direct-damage spell lethal finish, enemy-building value, & King-wake safety
    en_l_low = en_l_alive & (en_l_hp <= 0.18)
    en_r_low = en_r_alive & (en_r_hp <= 0.18)

    rad_b4 = splash_tiles.clamp(min=0.0).view(bsz, HAND_SLOTS, 1, 1)
    has_rad = (splash_tiles > 0.2).view(bsz, HAND_SLOTS, 1, 1)
    hit_en_l = (d_en_l.view(1, 1, ARENA_ROWS, ARENA_COLS) <= rad_b4) & has_rad
    hit_en_r = (d_en_r.view(1, 1, ARENA_ROWS, ARENA_COLS) <= rad_b4) & has_rad
    hit_en_k = (d_en_k.view(1, 1, ARENA_ROWS, ARENA_COLS) <= rad_b4) & has_rad

    lethal_mask = (
        (hit_en_l & en_l_low.view(bsz, 1, 1, 1)) | (hit_en_r & en_r_low.view(bsz, 1, 1, 1))
    ).float()

    # Enemy building + tower overlap value (prefer grid_v32 ch 7 if available, else zero)
    if "grid_v32" in batch and batch["grid_v32"] is not None:
        en_bldg_map = batch["grid_v32"][:, 7].float()  # (B, 32, 18)
    else:
        en_bldg_map = torch.zeros((bsz, ARENA_ROWS, ARENA_COLS), device=device, dtype=torch.float32)

    # Convolve/pool enemy building presence locally around each tile (3x3 max as fast radius proxy)
    en_bldg_prox = torch.nn.functional.max_pool2d(
        en_bldg_map.unsqueeze(1), kernel_size=5, stride=1, padding=2
    ).squeeze(1)  # (B, 32, 18)
    tower_overlap = (
        (hit_en_l & en_l_alive.view(bsz, 1, 1, 1)) | (hit_en_r & en_r_alive.view(bsz, 1, 1, 1))
    ).float()
    bldg_value_mask = tower_overlap * en_bldg_prox.unsqueeze(1)

    both_en_princess_up = en_l_alive & en_r_alive & (~en_king_awake)
    king_wake_mask = (hit_en_k & both_en_princess_up.view(bsz, 1, 1, 1)).float()

    is_dmg_spell = (is_spell & (crown_ratio > 0.0) & (splash_tiles > 0.2)).view(
        bsz, HAND_SLOTS, 1, 1
    )
    spell_prior = is_dmg_spell.float() * (
        float(cfg.lethal_spell_bonus) * lethal_mask
        + float(cfg.spell_building_value_bonus) * bldg_value_mask
        - float(cfg.king_wake_penalty) * king_wake_mask
    )

    out = is_building.view(bsz, HAND_SLOTS, 1, 1).float() * bldg_prior.unsqueeze(1) + spell_prior
    return out.reshape(bsz, HAND_SLOTS, NUM_TILES)
