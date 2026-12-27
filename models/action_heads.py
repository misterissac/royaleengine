"""Autoregressive 3-stage factorized action heads with strict per-slot legality masking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as nn_f

from features.encoder import ABILITY_CTX_DIM, CORE_GLOBAL_CTX_DIM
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
)

from .z2_layers import RegConv2d, RegGroupNorm, RegLinear, reg_invariant_pool

TYPE_GLOBAL_CTX_DIM = CORE_GLOBAL_CTX_DIM + ABILITY_CTX_DIM  # 19 + 46 = 65


def _autocast_device_type(device: torch.device) -> str:
    return (
        device.type
        if device.type in ("cuda", "cpu", "mps", "xpu", "hpu", "xla")
        else "cpu"
    )


def _masked_log_softmax(
    logits: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute numerically safe FP32 log-softmax over `mask`, avoiding FP16 overflow & NaNs."""
    logits_f = logits.float()
    m = mask.bool()
    has_any = m.any(dim=dim, keepdim=True)
    safe_mask = torch.where(has_any, m, torch.ones_like(m))
    masked_logits = logits_f.masked_fill(~safe_mask, -1e9)
    log_probs = nn_f.log_softmax(masked_logits, dim=dim)
    log_probs = torch.where(m, log_probs, torch.full_like(log_probs, -1e9))
    return log_probs, has_any.squeeze(dim)


def _scale_grad(x: torch.Tensor, scale: float, training: bool) -> torch.Tensor:
    """Multiply backward gradient wrt `x` by `scale` during training without changing forward."""
    if not training or scale == 1.0:
        return x
    return x * scale + x.detach() * (1.0 - scale)


def _masked_entropy(log_probs: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute Shannon entropy in FP32 over masked distribution with zero NaN risk."""
    lp = log_probs.float()
    m = mask.bool()
    has_any = m.any(dim=dim)
    safe_lp = torch.where(m, lp, torch.zeros_like(lp))
    probs = torch.where(m, lp.exp(), torch.zeros_like(lp))
    ent = -(probs * safe_lp).sum(dim=dim)
    return torch.where(has_any, ent, torch.zeros_like(ent))


@dataclass
class ActionDist:
    """Factorized action distribution tensors for one batch `(B, ...)`."""

    type_logits: torch.Tensor  # (B, 4)
    slot_logits: torch.Tensor  # (B, 4)
    tile_logits: torch.Tensor  # (B, 4, 576)
    type_mask: torch.Tensor  # (B, 4) bool
    slot_mask: torch.Tensor  # (B, 4) bool
    tile_mask: torch.Tensor  # (B, 4, 576) bool


class _BaseFactorizedActionHead(nn.Module):
    """Shared factorized distribution math (`type -> slot -> tile`) for policy heads."""

    def _log_probs(
        self, dist: ActionDist
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lp_type, _ = _masked_log_softmax(dist.type_logits, dist.type_mask, dim=-1)
        lp_slot, _ = _masked_log_softmax(dist.slot_logits, dist.slot_mask, dim=-1)
        lp_tile, _ = _masked_log_softmax(dist.tile_logits, dist.tile_mask, dim=-1)
        return lp_type, lp_slot, lp_tile

    def flat_log_probs(self, dist: ActionDist) -> torch.Tensor:
        """Return exact joint log-probabilities over all 2,307 flat crforge actions."""
        lp_type, lp_slot, lp_tile = self._log_probs(dist)
        bsz = lp_type.shape[0]
        lp_wait = lp_type[:, ACTION_WAIT : ACTION_WAIT + 1]
        lp_play_tiles = (
            lp_type[:, ACTION_PLAY_CARD : ACTION_PLAY_CARD + 1, None]
            + lp_slot[:, :, None]
            + lp_tile
        ).reshape(bsz, HAND_SLOTS * NUM_TILES)
        lp_ab0 = lp_type[:, ACTION_ABILITY_0 : ACTION_ABILITY_0 + 1]
        lp_ab1 = lp_type[:, ACTION_ABILITY_1 : ACTION_ABILITY_1 + 1]
        flat = torch.cat([lp_wait, lp_play_tiles, lp_ab0, lp_ab1], dim=-1)
        return torch.clamp(flat, min=-1e9)

    def entropy_components(
        self,
        lp_type: torch.Tensor,
        lp_slot: torch.Tensor,
        lp_tile: torch.Tensor,
        dist: ActionDist,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return decoupled `(h_type, h_slot, h_tile)` over legal play states."""
        h_type = _masked_entropy(lp_type, dist.type_mask, dim=-1)
        play_legal = dist.type_mask[:, ACTION_PLAY_CARD]
        h_slot = torch.where(
            play_legal,
            _masked_entropy(lp_slot, dist.slot_mask, dim=-1),
            torch.zeros_like(h_type),
        )
        h_tile_per_slot = _masked_entropy(lp_tile, dist.tile_mask, dim=-1)  # (B, 4)
        p_slot_det = torch.where(
            dist.slot_mask, lp_slot.detach().exp(), torch.zeros_like(lp_slot)
        )
        h_tile = torch.where(
            play_legal,
            (p_slot_det * h_tile_per_slot).sum(dim=-1),
            torch.zeros_like(h_type),
        )
        return h_type, h_slot, h_tile

    def hierarchical_entropy(
        self,
        lp_type: torch.Tensor,
        lp_slot: torch.Tensor,
        lp_tile: torch.Tensor,
        dist: ActionDist,
    ) -> torch.Tensor:
        """Compute balanced decoupled policy entropy `H_type + 0.15*H_slot + 0.005*H_tile`."""
        h_type, h_slot, h_tile = self.entropy_components(lp_type, lp_slot, lp_tile, dist)
        return h_type + 0.15 * h_slot + 0.005 * h_tile

    def _sample_core(
        self, dist: ActionDist, *, temperature: float = 1.0
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        t = float(temperature)
        if t != 1.0:
            inv_t = 1.0 / max(1e-4, t)
            scaled_dist = ActionDist(
                type_logits=dist.type_logits * inv_t,
                slot_logits=dist.slot_logits * inv_t,
                tile_logits=dist.tile_logits * inv_t,
                type_mask=dist.type_mask,
                slot_mask=dist.slot_mask,
                tile_mask=dist.tile_mask,
            )
            lp_type, lp_slot, lp_tile = self._log_probs(scaled_dist)
        else:
            lp_type, lp_slot, lp_tile = self._log_probs(dist)
        bsz = lp_type.shape[0]
        b_idx = torch.arange(bsz, device=lp_type.device)

        a_type = Categorical(logits=lp_type).sample()
        safe_slot_lp = torch.where(
            dist.slot_mask.any(dim=-1, keepdim=True),
            lp_slot,
            torch.zeros_like(lp_slot),
        )
        slot = Categorical(logits=safe_slot_lp).sample()

        chosen_tile_lp = lp_tile[b_idx, slot]
        chosen_tile_mask = dist.tile_mask[b_idx, slot]
        safe_tile_lp = torch.where(
            chosen_tile_mask.any(dim=-1, keepdim=True),
            chosen_tile_lp,
            torch.zeros_like(chosen_tile_lp),
        )
        tile = Categorical(logits=safe_tile_lp).sample()

        raw_action = torch.zeros(bsz, dtype=torch.long, device=lp_type.device)
        is_play = a_type == ACTION_PLAY_CARD
        raw_action = torch.where(is_play, 1 + slot * NUM_TILES + tile, raw_action)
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

        lp_t_ch = lp_type[b_idx, a_type]
        lp_s_ch = torch.where(is_play, lp_slot[b_idx, slot], torch.zeros_like(lp_t_ch))
        lp_tl_ch = torch.where(is_play, chosen_tile_lp[b_idx, tile], torch.zeros_like(lp_t_ch))
        return raw_action, lp_t_ch, lp_s_ch, lp_tl_ch, lp_type, lp_slot, lp_tile

    def sample(
        self, dist: ActionDist, *, temperature: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample legal flat actions `(B,)` and return `(actions, log_probs, entropy)`."""
        raw_action, lp_t, lp_s, lp_tl, lp_type, lp_slot, lp_tile = self._sample_core(
            dist, temperature=temperature
        )
        entropy = self.hierarchical_entropy(lp_type, lp_slot, lp_tile, dist)
        return raw_action, lp_t + lp_s + lp_tl, entropy

    def sample_with_parts(
        self, dist: ActionDist
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample legal actions returning `(action, joint_lp, lp_type, lp_slot, lp_tile)`."""
        raw_action, lp_t, lp_s, lp_tl, _, _, _ = self._sample_core(dist)
        return raw_action, lp_t + lp_s + lp_tl, lp_t, lp_s, lp_tl

    def greedy(self, dist: ActionDist) -> torch.Tensor:
        """Select legal flat action via hierarchical argmax (`type -> slot -> tile`)."""
        lp_type, lp_slot, lp_tile = self._log_probs(dist)
        bsz = lp_type.shape[0]
        b_idx = torch.arange(bsz, device=lp_type.device)

        a_type = lp_type.argmax(dim=-1)
        slot = lp_slot.argmax(dim=-1)
        tile = lp_tile[b_idx, slot].argmax(dim=-1)

        raw_action = torch.zeros(bsz, dtype=torch.long, device=lp_type.device)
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

    def evaluate_actions_parts(
        self, dist: ActionDist, raw_actions: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return `(joint_lp, lp_type, lp_slot, lp_tile, h_type, h_slot, h_tile)`."""
        lp_type, lp_slot, lp_tile = self._log_probs(dist)
        bsz = raw_actions.shape[0]
        b_idx = torch.arange(bsz, device=raw_actions.device)

        acts = raw_actions.long()
        is_play = (acts >= 1) & (acts < FIRST_ABILITY_ACTION)
        is_ab0 = acts == FIRST_ABILITY_ACTION
        is_ab1 = acts == (FIRST_ABILITY_ACTION + 1)

        a_type = torch.where(
            is_ab0,
            torch.full_like(acts, ACTION_ABILITY_0),
            torch.where(
                is_ab1,
                torch.full_like(acts, ACTION_ABILITY_1),
                torch.where(is_play, torch.full_like(acts, ACTION_PLAY_CARD), 0),
            ),
        )
        rel = (acts - 1).clamp(min=0, max=HAND_SLOTS * NUM_TILES - 1)
        slot = rel // NUM_TILES
        tile = rel % NUM_TILES

        lp_t_ch = lp_type[b_idx, a_type]
        lp_s_ch = torch.where(is_play, lp_slot[b_idx, slot], torch.zeros_like(lp_t_ch))
        lp_tl_ch = torch.where(is_play, lp_tile[b_idx, slot, tile], torch.zeros_like(lp_t_ch))
        h_type, h_slot, h_tile = self.entropy_components(lp_type, lp_slot, lp_tile, dist)
        return lp_t_ch + lp_s_ch + lp_tl_ch, lp_t_ch, lp_s_ch, lp_tl_ch, h_type, h_slot, h_tile

    def evaluate_actions_detailed(
        self, dist: ActionDist, raw_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log-probs and decoupled entropy components `(lp, h_type, h_slot, h_tile)`."""
        joint_lp, _, _, _, h_type, h_slot, h_tile = self.evaluate_actions_parts(dist, raw_actions)
        return joint_lp, h_type, h_slot, h_tile

    def evaluate_actions(
        self, dist: ActionDist, raw_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate exact factorized log-prob and balanced entropy for `raw_actions`."""
        log_prob, h_type, h_slot, h_tile = self.evaluate_actions_detailed(dist, raw_actions)
        return log_prob, h_type + 0.15 * h_slot + 0.005 * h_tile


class FactorizedActionHead(_BaseFactorizedActionHead):
    """3-stage autoregressive policy head: ActionType(4) -> CardSlot(4) -> FiLM Spatial(18x32)."""

    def __init__(
        self,
        gru_dim: int,
        spatial_channels: int,
        *,
        card_feat_dim: int = 40,
        hand_meta_dim: int = 6,
        tile_hidden: int = 32,
        tile_prior_rank: int = 4,
        spatial_grad_scale: float = 0.40,
        wait_bias: float = 1.0,
        z2_equivariant: bool = False,
    ) -> None:
        super().__init__()
        self.gru_dim = gru_dim
        self.spatial_channels = spatial_channels
        self.card_feat_dim = card_feat_dim
        self.hand_meta_dim = hand_meta_dim
        self.tile_hidden = tile_hidden
        self.spatial_grad_scale = float(spatial_grad_scale)
        self.z2_equivariant = bool(z2_equivariant)

        cond_dim = gru_dim + card_feat_dim + hand_meta_dim
        hand_summary_dim = 2 * hand_meta_dim + 2

        # Stage 1: Action type (WAIT, PLAY_CARD, CHAMP_ABILITY_0, CHAMP_ABILITY_1)
        # Conditioned on normalized GRU state + match/elixir/tower/ability ctx + hand summary
        self.type_norm = nn.LayerNorm(gru_dim)
        self.type_mlp = nn.Sequential(
            nn.Linear(gru_dim + TYPE_GLOBAL_CTX_DIM + hand_summary_dim, 64),
            nn.SiLU(),
        )
        self.type_head = nn.Linear(64, NUM_ACTION_TYPES)
        nn.init.orthogonal_(self.type_head.weight, gain=0.05)
        nn.init.zeros_(self.type_head.bias)
        with torch.no_grad():
            self.type_head.bias[ACTION_WAIT] = float(wait_bias)

        # Stage 2: Permutation-equivariant DeepSets card slot head (0..3)
        slot_hidden = 64
        self.slot_enc = nn.Sequential(
            nn.Linear(cond_dim, slot_hidden),
            nn.SiLU(),
        )
        self.slot_head = nn.Sequential(
            nn.Linear(slot_hidden * 3, slot_hidden),
            nn.SiLU(),
            nn.Linear(slot_hidden, 1),
        )
        nn.init.orthogonal_(self.slot_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.slot_head[-1].bias)

        # Strictly left-right symmetric normalized arena CoordConv grid: (1, 4, 32, 18)
        ys = (
            torch.linspace(-1.0, 1.0, ARENA_ROWS).view(ARENA_ROWS, 1).expand(ARENA_ROWS, ARENA_COLS)
        )
        xs = (
            torch.linspace(-1.0, 1.0, ARENA_COLS).view(1, ARENA_COLS).expand(ARENA_ROWS, ARENA_COLS)
        )
        abs_x = xs.abs()
        rows_f = torch.arange(ARENA_ROWS, dtype=torch.float32)
        river_prox = (
            (1.0 - (rows_f - 15.5).abs() / 15.5)
            .view(ARENA_ROWS, 1)
            .expand(ARENA_ROWS, ARENA_COLS)
        )
        cols_f = torch.arange(ARENA_COLS, dtype=torch.float32)
        lane_dist = torch.minimum((cols_f - 3.0).abs(), (cols_f - 14.0).abs())
        bridge_prox = (1.0 - (lane_dist / 6.0).clamp(0.0, 1.0)).view(1, ARENA_COLS) * river_prox
        coord_grid = torch.stack([ys, abs_x, river_prox, bridge_prox], dim=0).unsqueeze(0)
        self.register_buffer("coord_grid", coord_grid, persistent=False)

        # Stage 3: FiLM-conditioned spatial head + strictly symmetric rank-16 spatial prior
        self.spatial_proj = nn.Conv2d(spatial_channels + 4, tile_hidden, kernel_size=1)
        self.slot_film = nn.Linear(cond_dim, 2 * tile_hidden)
        nn.init.orthogonal_(self.slot_film.weight, gain=0.1)
        nn.init.zeros_(self.slot_film.bias)
        gn_groups = 4 if tile_hidden % 4 == 0 else (2 if tile_hidden % 2 == 0 else 1)
        self.tile_pre = nn.Sequential(
            nn.GroupNorm(gn_groups, tile_hidden),
            nn.SiLU(),
        )
        self.tile_conv = nn.Sequential(
            nn.Conv2d(tile_hidden + 1, tile_hidden, kernel_size=3, padding=1),
            nn.GroupNorm(gn_groups, tile_hidden),
            nn.SiLU(),
            nn.Conv2d(tile_hidden, tile_hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(tile_hidden, 1, kernel_size=1),
        )
        nn.init.orthogonal_(self.tile_conv[-1].weight, gain=0.1)
        nn.init.zeros_(self.tile_conv[-1].bias)

        self.tile_prior_rank = int(tile_prior_rank)
        if self.tile_prior_rank > 0:
            self.tile_prior_proj = nn.Linear(cond_dim, self.tile_prior_rank)
            nn.init.orthogonal_(self.tile_prior_proj.weight, gain=0.05)
            nn.init.zeros_(self.tile_prior_proj.bias)
            self.tile_prior_basis = nn.Parameter(
                torch.empty(self.tile_prior_rank, ARENA_ROWS, ARENA_COLS // 2)
            )
            nn.init.orthogonal_(self.tile_prior_basis.view(self.tile_prior_rank, -1), gain=0.1)
        else:
            self.tile_prior_proj = None
            self.tile_prior_basis = None
        self.register_buffer(
            "_prior_mirror_cols",
            torch.arange(ARENA_COLS // 2 - 1, -1, -1, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        gru_out: torch.Tensor,
        spatial_map: torch.Tensor,
        hand_card_feats: torch.Tensor,
        hand_meta: torch.Tensor,
        type_mask: torch.Tensor,
        slot_mask: torch.Tensor,
        tile_mask: torch.Tensor,
        *,
        global_ctx: torch.Tensor | None = None,
    ) -> ActionDist:
        """Compute factorized masked logits for all three stages."""
        bsz = gru_out.shape[0]
        if global_ctx is None:
            global_ctx = torch.zeros(
                (bsz, TYPE_GLOBAL_CTX_DIM), device=gru_out.device, dtype=gru_out.dtype
            )
        hm = hand_meta.to(dtype=gru_out.dtype)
        hm_mean = hm.mean(dim=1)
        hm_max = hm.amax(dim=1)
        hm_min_cost = hm[:, :, 0].amin(dim=1, keepdim=True)
        hm_legal = hm[:, :, 4] > 0.5
        hm_min_legal_cost = torch.where(
            hm_legal, hm[:, :, 0], torch.ones_like(hm[:, :, 0])
        ).amin(dim=1, keepdim=True)
        hm_summary = torch.cat([hm_mean, hm_max, hm_min_cost, hm_min_legal_cost], dim=-1)
        type_in = torch.cat(
            [
                self.type_norm(gru_out),
                global_ctx.to(dtype=gru_out.dtype),
                hm_summary,
            ],
            dim=-1,
        )
        type_logits = self.type_head(self.type_mlp(type_in))

        gru_exp = gru_out.unsqueeze(1).expand(-1, HAND_SLOTS, -1)
        slot_cond = torch.cat([gru_exp, hand_card_feats, hand_meta], dim=-1)  # (B, 4, cond_dim)
        slot_h = self.slot_enc(slot_cond)
        slot_h_mean = slot_h.mean(dim=1, keepdim=True).expand_as(slot_h)
        slot_h_max = slot_h.amax(dim=1, keepdim=True).expand_as(slot_h)
        slot_logits = self.slot_head(
            torch.cat([slot_h, slot_h_mean, slot_h_max], dim=-1)
        ).squeeze(-1)  # (B, 4)

        # FiLM modulate CoordConv-augmented spatial feature map per hand slot: (B*4, C, 32, 18)
        spatial_tile = _scale_grad(spatial_map, self.spatial_grad_scale, self.training)
        slot_cond_tile = _scale_grad(slot_cond, self.spatial_grad_scale, self.training)
        coord = self.coord_grid.expand(bsz, -1, -1, -1).to(dtype=spatial_map.dtype)
        base_feat = self.spatial_proj(torch.cat([spatial_tile, coord], dim=1))
        base_exp = (
            base_feat.unsqueeze(1)
            .expand(-1, HAND_SLOTS, -1, -1, -1)
            .reshape(bsz * HAND_SLOTS, self.tile_hidden, ARENA_ROWS, ARENA_COLS)
        )
        gamma_beta = self.slot_film(slot_cond_tile).reshape(
            bsz * HAND_SLOTS, 2 * self.tile_hidden, 1, 1
        )
        gamma, beta = gamma_beta.chunk(2, dim=1)
        modulated = (1.0 + gamma) * base_exp + beta
        slot_tmask = tile_mask.reshape(bsz * HAND_SLOTS, 1, ARENA_ROWS, ARENA_COLS).to(
            dtype=modulated.dtype
        )
        tile_in = torch.cat([self.tile_pre(modulated), slot_tmask], dim=1)
        if self.z2_equivariant:
            h_t = tile_in
            for layer in self.tile_conv:
                if isinstance(layer, nn.Conv2d):
                    w = layer.weight
                    if w.shape[-1] > 1:
                        w = 0.5 * (w + w.flip(-1))
                    h_t = nn_f.conv2d(
                        h_t,
                        w,
                        bias=layer.bias,
                        stride=layer.stride,
                        padding=layer.padding,
                        dilation=layer.dilation,
                        groups=layer.groups,
                    )
                else:
                    h_t = layer(h_t)
            conv_logits = h_t.reshape(bsz, HAND_SLOTS, NUM_TILES)
        else:
            conv_logits = self.tile_conv(tile_in).reshape(bsz, HAND_SLOTS, NUM_TILES)
        if self.tile_prior_proj is not None and self.tile_prior_basis is not None:
            full_basis = torch.cat(
                [self.tile_prior_basis, self.tile_prior_basis[:, :, self._prior_mirror_cols]],
                dim=-1,
            ).reshape(self.tile_prior_rank, NUM_TILES)
            prior_logits = torch.matmul(self.tile_prior_proj(slot_cond_tile), full_basis)
            tile_logits = conv_logits + prior_logits.to(dtype=conv_logits.dtype)
        else:
            tile_logits = conv_logits

        return ActionDist(
            type_logits=type_logits,
            slot_logits=slot_logits,
            tile_logits=tile_logits,
            type_mask=type_mask.bool(),
            slot_mask=slot_mask.bool(),
            tile_mask=tile_mask.bool(),
        )


class SpatialPointerActionHead(_BaseFactorizedActionHead):
    """FP32 Z2-equivariant FiLM + Scaled Dot-Product Spatial Pointer head (`1.0x` spatial grad)."""

    def __init__(
        self,
        gru_half: int,
        global_half: int,
        spatial_half: int,
        *,
        card_feat_dim: int = 40,
        hand_meta_dim: int = 6,
        tile_hidden: int = 64,
        spatial_grad_scale: float = 1.0,
        wait_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.gru_half = int(gru_half)
        self.global_half = int(global_half)
        self.spatial_half = int(spatial_half)
        self.card_feat_dim = int(card_feat_dim)
        self.hand_meta_dim = int(hand_meta_dim)
        self.tile_hidden = int(tile_hidden)
        self.spatial_grad_scale = float(spatial_grad_scale)

        inv_dim = 2 * self.gru_half + 2 * self.global_half
        cond_half = self.gru_half + self.global_half + self.card_feat_dim + self.hand_meta_dim
        hand_summary_dim = 2 * self.hand_meta_dim + 2

        # Stage 1: Action type conditioned on Z2-invariant GRU + trunk-skip global + hand summary
        self.type_gru_norm = nn.LayerNorm(2 * self.gru_half)
        self.type_glob_norm = nn.LayerNorm(2 * self.global_half)
        self.type_mlp = nn.Sequential(
            nn.Linear(inv_dim + TYPE_GLOBAL_CTX_DIM + hand_summary_dim, 96),
            nn.SiLU(),
        )
        self.type_head = nn.Linear(96, NUM_ACTION_TYPES)
        nn.init.orthogonal_(self.type_head.weight, gain=0.05)
        nn.init.zeros_(self.type_head.bias)
        with torch.no_grad():
            self.type_head.bias[ACTION_WAIT] = float(wait_bias)

        # Stage 2: Permutation-equivariant DeepSets card slot head (0..3)
        slot_hidden = 96
        self.slot_enc = nn.Sequential(
            nn.Linear(inv_dim + self.card_feat_dim + self.hand_meta_dim, slot_hidden),
            nn.SiLU(),
        )
        self.slot_head = nn.Sequential(
            nn.Linear(slot_hidden * 3, slot_hidden),
            nn.SiLU(),
            nn.Linear(slot_hidden, 1),
        )
        nn.init.orthogonal_(self.slot_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.slot_head[-1].bias)

        # Regular-Rep CoordConv (5 channels per half): [y, +-x, |x|, river_prox, bridge_prox]
        ys = (
            torch.linspace(-1.0, 1.0, ARENA_ROWS).view(ARENA_ROWS, 1).expand(ARENA_ROWS, ARENA_COLS)
        )
        xs = (
            torch.linspace(-1.0, 1.0, ARENA_COLS).view(1, ARENA_COLS).expand(ARENA_ROWS, ARENA_COLS)
        )
        abs_x = xs.abs()
        rows_f = torch.arange(ARENA_ROWS, dtype=torch.float32)
        river_prox = (
            (1.0 - (rows_f - 15.5).abs() / 15.5)
            .view(ARENA_ROWS, 1)
            .expand(ARENA_ROWS, ARENA_COLS)
        )
        cols_f = torch.arange(ARENA_COLS, dtype=torch.float32)
        lane_dist = torch.minimum((cols_f - 3.0).abs(), (cols_f - 14.0).abs())
        bridge_prox = (1.0 - (lane_dist / 6.0).clamp(0.0, 1.0)).view(1, ARENA_COLS) * river_prox
        coord_pos = torch.stack([ys, xs, abs_x, river_prox, bridge_prox], dim=0)
        coord_neg = torch.stack([ys, -xs, abs_x, river_prox, bridge_prox], dim=0)
        self.register_buffer(
            "coord_pos", coord_pos.unsqueeze(0), persistent=False
        )  # (1, 5, 32, 18)
        self.register_buffer(
            "coord_neg", coord_neg.unsqueeze(0), persistent=False
        )  # (1, 5, 32, 18)

        # Stage 3: FP32 FiLM + Scaled Dot-Product Spatial Pointer (Regular-Rep Z2 equivariant)
        self.spatial_key_proj = nn.Sequential(
            RegConv2d(self.spatial_half + 5, self.tile_hidden, kernel_size=1),
            RegGroupNorm(4, self.tile_hidden),
            nn.SiLU(),
            RegConv2d(self.tile_hidden, self.tile_hidden, kernel_size=3, padding=1),
            RegGroupNorm(4, self.tile_hidden),
            nn.SiLU(),
        )
        self.slot_film = RegLinear(cond_half, 2 * self.tile_hidden)
        nn.init.orthogonal_(self.slot_film.weight_a, gain=0.05)
        nn.init.orthogonal_(self.slot_film.weight_b, gain=0.05)
        if self.slot_film.bias is not None:
            nn.init.zeros_(self.slot_film.bias)

        self.tile_refine = nn.Sequential(
            RegConv2d(self.tile_hidden, self.tile_hidden, kernel_size=3, padding=1),
            RegGroupNorm(4, self.tile_hidden),
        )
        self.slot_query = RegLinear(cond_half, self.tile_hidden)
        nn.init.orthogonal_(self.slot_query.weight_a, gain=0.01)
        nn.init.orthogonal_(self.slot_query.weight_b, gain=0.01)
        if self.slot_query.bias is not None:
            nn.init.zeros_(self.slot_query.bias)

    def forward(
        self,
        gru_out: torch.Tensor,
        spatial_map: torch.Tensor,
        hand_card_feats: torch.Tensor,
        hand_meta: torch.Tensor,
        type_mask: torch.Tensor,
        slot_mask: torch.Tensor,
        tile_mask: torch.Tensor,
        *,
        global_ctx: torch.Tensor | None = None,
        global_skip: torch.Tensor | None = None,
        doctrine_prior: torch.Tensor | None = None,
        doctrine_frac: float = 0.0,
    ) -> ActionDist:
        """Compute Z2-equivariant factorized logits with FP32 dot-product spatial pointer."""
        bsz = gru_out.shape[0]
        if global_ctx is None:
            global_ctx = torch.zeros(
                (bsz, TYPE_GLOBAL_CTX_DIM), device=gru_out.device, dtype=gru_out.dtype
            )
        if global_skip is None:
            global_skip = torch.zeros(
                (bsz, 2 * self.global_half), device=gru_out.device, dtype=gru_out.dtype
            )

        h_inv = reg_invariant_pool(gru_out, dim=-1)
        g_inv = reg_invariant_pool(global_skip, dim=-1)

        hm = hand_meta.to(dtype=gru_out.dtype)
        hm_mean = hm.mean(dim=1)
        hm_max = hm.amax(dim=1)
        hm_min_cost = hm[:, :, 0].amin(dim=1, keepdim=True)
        hm_legal = hm[:, :, 4] > 0.5
        hm_min_legal_cost = torch.where(
            hm_legal, hm[:, :, 0], torch.ones_like(hm[:, :, 0])
        ).amin(dim=1, keepdim=True)
        hm_summary = torch.cat([hm_mean, hm_max, hm_min_cost, hm_min_legal_cost], dim=-1)

        type_in = torch.cat(
            [
                self.type_gru_norm(h_inv),
                self.type_glob_norm(g_inv),
                global_ctx.to(dtype=gru_out.dtype),
                hm_summary,
            ],
            dim=-1,
        )
        type_logits = self.type_head(self.type_mlp(type_in))

        inv_exp = torch.cat([h_inv, g_inv], dim=-1).unsqueeze(1).expand(-1, HAND_SLOTS, -1)
        slot_in = torch.cat([inv_exp, hand_card_feats.to(dtype=gru_out.dtype), hm], dim=-1)
        slot_h = self.slot_enc(slot_in)
        slot_h_mean = slot_h.mean(dim=1, keepdim=True).expand_as(slot_h)
        slot_h_max = slot_h.amax(dim=1, keepdim=True).expand_as(slot_h)
        slot_logits = self.slot_head(
            torch.cat([slot_h, slot_h_mean, slot_h_max], dim=-1)
        ).squeeze(-1)

        # Stage 3 Spatial Pointer strictly in FP32 with unthrottled (1.0x) gradient
        with torch.amp.autocast(
            device_type=_autocast_device_type(spatial_map.device), enabled=False
        ):
            sp_f = _scale_grad(spatial_map.float(), self.spatial_grad_scale, self.training)
            sp_pos, sp_neg = sp_f.chunk(2, dim=1)
            cp = self.coord_pos.expand(bsz, -1, -1, -1).float()
            cn = self.coord_neg.expand(bsz, -1, -1, -1).float()
            sp_aug = torch.cat([sp_pos, cp, sp_neg, cn], dim=1)
            keys = self.spatial_key_proj(sp_aug)  # (B, 2*tile_hidden, 32, 18)

            h_pos, h_neg = gru_out.float().chunk(2, dim=-1)
            g_pos, g_neg = global_skip.float().chunk(2, dim=-1)
            hf_f = hand_card_feats.float()
            hm_f = hand_meta.float()
            hg_pos = torch.cat([h_pos, g_pos], dim=-1).unsqueeze(1).expand(-1, HAND_SLOTS, -1)
            hg_neg = torch.cat([h_neg, g_neg], dim=-1).unsqueeze(1).expand(-1, HAND_SLOTS, -1)
            cond_pos = torch.cat([hg_pos, hf_f, hm_f], dim=-1)
            cond_neg = torch.cat([hg_neg, hf_f, hm_f], dim=-1)
            cond_reg = _scale_grad(
                torch.cat([cond_pos, cond_neg], dim=-1),
                self.spatial_grad_scale,
                self.training,
            )

            film_out = self.slot_film(cond_reg)  # (B, 4, 4*tile_hidden)
            film_pos, film_neg = film_out.chunk(2, dim=-1)
            gamma_p, beta_p = film_pos.chunk(2, dim=-1)
            gamma_n, beta_n = film_neg.chunk(2, dim=-1)
            gamma = torch.cat([gamma_p, gamma_n], dim=-1).reshape(
                bsz * HAND_SLOTS, 2 * self.tile_hidden, 1, 1
            )
            beta = torch.cat([beta_p, beta_n], dim=-1).reshape(
                bsz * HAND_SLOTS, 2 * self.tile_hidden, 1, 1
            )

            keys_exp = (
                keys.unsqueeze(1)
                .expand(-1, HAND_SLOTS, -1, -1, -1)
                .reshape(bsz * HAND_SLOTS, 2 * self.tile_hidden, ARENA_ROWS, ARENA_COLS)
            )
            k_mod = nn_f.silu((1.0 + gamma) * keys_exp + beta)
            k_mod = (k_mod + self.tile_refine(k_mod)).reshape(
                bsz, HAND_SLOTS, 2 * self.tile_hidden, ARENA_ROWS, ARENA_COLS
            )

            queries = self.slot_query(cond_reg)  # (B, 4, 2*tile_hidden)
            scale = 1.0 / math.sqrt(2.0 * float(self.tile_hidden))
            tile_logits = (
                (queries.unsqueeze(-1).unsqueeze(-1) * k_mod).sum(dim=2).reshape(
                    bsz, HAND_SLOTS, NUM_TILES
                )
                * scale
            )
            if doctrine_prior is not None and float(doctrine_frac) != 0.0:
                tile_logits = tile_logits + float(doctrine_frac) * doctrine_prior.float()

        return ActionDist(
            type_logits=type_logits,
            slot_logits=slot_logits,
            tile_logits=tile_logits,
            type_mask=type_mask.bool(),
            slot_mask=slot_mask.bool(),
            tile_mask=tile_mask.bool(),
        )
