"""Phase B1 Backbone: EntitySpatialZ2Net (`ObsEncoder v3.2` + Regular-Z2 + GRU)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_f
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from features.encoder import (
    ABILITY_CTX_END,
    ABILITY_CTX_START,
    CORE_GLOBAL_CTX_DIM,
    ENEMY_PLAY_META_DIM,
    ENEMY_SEEN_META_DIM,
    ENTITY_BUFF_VOCAB_SIZE,
    ENTITY_DIR_DIM,
    ENTITY_INV_FEAT_DIM,
    ENTITY_NUM_STATES,
    GLOBAL_SCALAR_DIM,
    GRID_BASE_CHANNELS,
    GRID_V32_CHANNELS,
    GRID_V32_DX_CHANNEL,
    HAND_META_DIM,
    PRIV_SCALAR_DIM,
    SELF_CYCLE_META_DIM,
)
from features.mirror import mirror_dict_torch
from features.tower_troop import (
    NUM_TOWER_ARCHETYPES,
    TOWER_KING_DYN_DIM,
    TOWER_PRINCESS_DYN_DIM,
    TOWER_SPATIAL_CHANNELS,
    TOWER_SPEC_STAT_DIM,
)
from sim.action_space import ARENA_COLS, ARENA_ROWS
from sim.doctrine import DoctrineConfig, compute_doctrine_prior

from .action_heads import ActionDist, SpatialPointerActionHead
from .critic import ResidualDualCriticHead
from .dilated_resnet_gru import CardDualEncoder
from .z2_layers import (
    RegConv2d,
    RegGroupNorm,
    RegLayerNorm,
    RegLinear,
    reg_invariant_pool,
    swap_reg_halves,
)

_GRID_BASE_DX_CHANNEL = 9


def _autocast_device_type(device: torch.device) -> str:
    return (
        device.type
        if device.type in ("cuda", "cpu", "mps", "xpu", "hpu", "xla")
        else "cpu"
    )


def bilinear_scatter_fp32(
    tok_feats: torch.Tensor,
    entity_pos: torch.Tensor,
    entity_mask: torch.Tensor,
) -> torch.Tensor:
    """Bilinearly scatter `(B, N, C)` entity features in FP32 onto `(B, C, 32, 18)`."""
    with torch.amp.autocast(
        device_type=_autocast_device_type(tok_feats.device), enabled=False
    ):
        feats = tok_feats.float()
        pos = entity_pos.float()
        mask_f = entity_mask.float().unsqueeze(-1)  # (B, N, 1)
        bsz, n_tok, n_ch = feats.shape

        u = pos[..., 0] * float(ARENA_COLS) - 0.5
        v = pos[..., 1] * float(ARENA_ROWS) - 0.5
        c0_f = torch.floor(u)
        r0_f = torch.floor(v)
        wc1 = (u - c0_f).clamp(0.0, 1.0)
        wc0 = 1.0 - wc1
        wr1 = (v - r0_f).clamp(0.0, 1.0)
        wr0 = 1.0 - wr1

        c0 = c0_f.long().clamp(0, ARENA_COLS - 1)
        c1 = (c0_f.long() + 1).clamp(0, ARENA_COLS - 1)
        r0 = r0_f.long().clamp(0, ARENA_ROWS - 1)
        r1 = (r0_f.long() + 1).clamp(0, ARENA_ROWS - 1)

        masked_feats = feats * mask_f
        n_tiles = ARENA_ROWS * ARENA_COLS
        grid = torch.zeros((bsz, n_tiles, n_ch), dtype=torch.float32, device=feats.device)

        for r_idx, wr in ((r0, wr0), (r1, wr1)):
            for c_idx, wc in ((c0, wc0), (c1, wc1)):
                w = (wr * wc).unsqueeze(-1)  # (B, N, 1)
                idx = (r_idx * ARENA_COLS + c_idx).unsqueeze(-1).expand(bsz, n_tok, n_ch)
                grid.scatter_add_(1, idx, masked_feats * w)

        return grid.permute(0, 2, 1).reshape(bsz, n_ch, ARENA_ROWS, ARENA_COLS)


class RegEntityAttentionBlock(nn.Module):
    """Exact Z2-equivariant Pre-Norm Self-Attention + FFN over 54 entity tokens."""

    def __init__(
        self,
        d_half: int,
        num_heads_half: int,
        *,
        rel_bias_hidden: int = 16,
    ) -> None:
        super().__init__()
        self.d_half = int(d_half)
        self.num_heads_half = int(num_heads_half)
        if self.d_half % self.num_heads_half != 0:
            raise ValueError(
                f"d_half ({d_half}) must be divisible by num_heads_half ({num_heads_half})"
            )
        self.head_dim = self.d_half // self.num_heads_half

        self.norm1 = RegLayerNorm(self.d_half)
        self.qkv_proj = RegLinear(self.d_half, 3 * self.d_half)
        self.out_proj = RegLinear(self.d_half, self.d_half)
        self.rel_bias_mlp = nn.Sequential(
            nn.Linear(5, rel_bias_hidden),
            nn.SiLU(),
            nn.Linear(rel_bias_hidden, self.num_heads_half),
        )

        self.norm2 = RegLayerNorm(self.d_half)
        self.ffn_in = RegLinear(self.d_half, 2 * self.d_half)
        self.ffn_out = RegLinear(2 * self.d_half, self.d_half)

    def _attend_half(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_bias: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_tok, _ = q.shape
        qh = q.view(bsz, n_tok, self.num_heads_half, self.head_dim).permute(0, 2, 1, 3)
        kh = k.view(bsz, n_tok, self.num_heads_half, self.head_dim).permute(0, 2, 1, 3)
        vh = v.view(bsz, n_tok, self.num_heads_half, self.head_dim).permute(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale + rel_bias.permute(0, 3, 1, 2)
        km = key_mask[:, None, None, :].bool()
        has_any = km.any(dim=-1, keepdim=True)
        safe_km = torch.where(has_any, km, torch.ones_like(km))
        scores = scores.masked_fill(~safe_km, -1e4)
        attn = nn_f.softmax(scores.float(), dim=-1).to(dtype=vh.dtype)
        attn = torch.where(km, attn, torch.zeros_like(attn))
        out = torch.matmul(attn, vh).permute(0, 2, 1, 3).reshape(bsz, n_tok, self.d_half)
        return out

    def forward(
        self,
        x: torch.Tensor,
        entity_pos: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = entity_mask.to(dtype=x.dtype).unsqueeze(-1)
        h = self.norm1(x)
        qkv = self.qkv_proj(h)  # (B, N, 6 * d_half)
        qkv_pos, qkv_neg = qkv.chunk(2, dim=-1)
        qp, kp, vp = qkv_pos.chunk(3, dim=-1)
        qn, kn, vn = qkv_neg.chunk(3, dim=-1)

        px = entity_pos[..., 0]
        py = entity_pos[..., 1]
        dx = px.unsqueeze(2) - px.unsqueeze(1)
        dy = py.unsqueeze(2) - py.unsqueeze(1)
        abs_dx = dx.abs()
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        rel_pos = torch.stack([dy, abs_dx, dist, dx, -dx], dim=-1).to(dtype=x.dtype)
        rel_neg = torch.stack([dy, abs_dx, dist, -dx, dx], dim=-1).to(dtype=x.dtype)
        bias_pos = self.rel_bias_mlp(rel_pos)
        bias_neg = self.rel_bias_mlp(rel_neg)

        att_pos = self._attend_half(qp, kp, vp, bias_pos, entity_mask)
        att_neg = self._attend_half(qn, kn, vn, bias_neg, entity_mask)
        x = (x + self.out_proj(torch.cat([att_pos, att_neg], dim=-1))) * mask_f
        x = (x + self.ffn_out(nn_f.silu(self.ffn_in(self.norm2(x))))) * mask_f
        return x


class RegDilatedFiLMResBlock(nn.Module):
    """Exact 1x-FLOP Regular-Rep Z2 dilated residual block with Regular-Rep FiLM."""

    def __init__(self, channels_half: int, global_half: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = RegConv2d(
            channels_half, channels_half, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm1 = RegGroupNorm(8, channels_half)
        self.film = RegLinear(global_half, 2 * channels_half)
        self.act = nn.SiLU()
        self.conv2 = RegConv2d(channels_half, channels_half, kernel_size=3, padding=1)
        self.norm2 = RegGroupNorm(8, channels_half)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(x))
        film_out = self.film(g)  # (B, 4 * channels_half)
        f_pos, f_neg = film_out.chunk(2, dim=-1)
        gamma_p, beta_p = f_pos.chunk(2, dim=-1)
        gamma_n, beta_n = f_neg.chunk(2, dim=-1)
        gamma = torch.cat([gamma_p, gamma_n], dim=-1).unsqueeze(-1).unsqueeze(-1)
        beta = torch.cat([beta_p, beta_n], dim=-1).unsqueeze(-1).unsqueeze(-1)
        h = self.act((1.0 + gamma) * h + beta)
        h = self.norm2(self.conv2(h))
        return self.act(x + h)


class EquivariantZ2GRU(nn.Module):
    """FP32 Lane-Aware Z2-Equivariant GRU preserving `(h+, h-)` left/right lane memory."""

    def __init__(self, in_half: int, hidden_half: int) -> None:
        super().__init__()
        self.in_half = int(in_half)
        self.hidden_half = int(hidden_half)
        self.ih_proj = RegLinear(self.in_half, 3 * self.hidden_half)
        self.hh_zr = RegLinear(self.hidden_half, 2 * self.hidden_half)
        self.hh_n = RegLinear(self.hidden_half, self.hidden_half)

    def forward(
        self,
        x_seq: torch.Tensor,
        hx0: torch.Tensor,
        dones_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll `(T, B, 2*in_half)` in FP32, resetting `hx` after `dones_seq[t, b] == 1`."""
        with torch.amp.autocast(
            device_type=_autocast_device_type(x_seq.device), enabled=False
        ):
            x_f = x_seq.float()
            hx = hx0.squeeze(0).float()
            t_len, bsz, _ = x_f.shape

            ih_all = self.ih_proj(x_f)  # (T, B, 6*hidden_half)
            ih_pos, ih_neg = ih_all.chunk(2, dim=-1)
            iz_p, ir_p, in_p = ih_pos.chunk(3, dim=-1)
            iz_n, ir_n, in_n = ih_neg.chunk(3, dim=-1)
            iz = torch.cat([iz_p, iz_n], dim=-1)
            ir = torch.cat([ir_p, ir_n], dim=-1)
            i_n = torch.cat([in_p, in_n], dim=-1)

            done_f = dones_seq.float() if dones_seq is not None else None
            outs: list[torch.Tensor] = []
            for t in range(t_len):
                hzr = self.hh_zr(hx)
                hzr_p, hzr_n = hzr.chunk(2, dim=-1)
                hz_p, hr_p = hzr_p.chunk(2, dim=-1)
                hz_n, hr_n = hzr_n.chunk(2, dim=-1)
                hz = torch.cat([hz_p, hz_n], dim=-1)
                hr = torch.cat([hr_p, hr_n], dim=-1)

                z = torch.sigmoid(iz[t] + hz)
                r = torch.sigmoid(ir[t] + hr)
                n = torch.tanh(i_n[t] + self.hh_n(r * hx))
                hx = (1.0 - z) * n + z * hx
                outs.append(hx)
                if done_f is not None:
                    reset_mask = (1.0 - done_f[t]).view(bsz, 1)
                    hx = hx * reset_mask

            return torch.stack(outs, dim=0), hx.unsqueeze(0)


@dataclass
class EntitySpatialZ2Config:
    """Hyperparameters for `EntitySpatialZ2Net` (`v3.2`, ~7.5M default / ~0.9M smoke)."""

    arch: str = "entity_spatial_z2"
    entity_dim_half: int = 64
    entity_layers: int = 2
    entity_heads_half: int = 2
    scatter_half: int = 32
    channels_half: int = 112
    num_blocks: int = 8
    dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4, 1, 2)
    global_half: int = 160
    gru_half: int = 256
    pool_half: int = 32
    hand_embed_dim: int = 96
    id_emb_dim: int = 16
    id_dropout_p: float = 0.0
    tile_hidden: int = 64
    spatial_grad_scale: float = 1.0
    wait_bias: float = 0.0
    critic_hidden: int = 256
    v_scale: float = 1.5
    detach_v_obs: bool = True
    use_tower_troop_obs: bool = True
    use_v32_obs: bool = True
    use_self_cycle_obs: bool = True
    exact_z2_equivariant: bool = True
    grad_checkpoint_blocks: bool = False
    cnn_chunk_size: int = 256
    doctrine_frac: float = 0.0

    @property
    def gru_dim(self) -> int:
        return 2 * int(self.gru_half)

    @classmethod
    def smoke(cls) -> EntitySpatialZ2Config:
        """Compact preset for fast M1 Air unit tests and local validation."""
        return cls(
            entity_dim_half=32,
            entity_layers=2,
            entity_heads_half=2,
            scatter_half=16,
            channels_half=32,
            num_blocks=3,
            dilations=(1, 2, 4),
            global_half=64,
            gru_half=64,
            pool_half=16,
            hand_embed_dim=48,
            id_emb_dim=16,
            tile_hidden=32,
            critic_hidden=64,
        )

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["dilations"] = list(self.dilations)
        d["gru_dim"] = self.gru_dim
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> EntitySpatialZ2Config:
        valid = {f.name for f in fields(cls)}
        d = {k: v for k, v in data.items() if k in valid}
        if "dilations" in d:
            d["dilations"] = tuple(int(x) for x in d["dilations"])  # type: ignore[arg-type]
        return cls(**d)  # type: ignore[arg-type]

    @classmethod
    def from_checkpoint(
        cls,
        data: Mapping[str, object],
        state_dict: Mapping[str, object] | None = None,
    ) -> EntitySpatialZ2Config:
        del state_dict
        return cls.from_dict(data)


class EntitySpatialZ2Net(nn.Module):
    """Phase B1 `v3.2` Backbone: Entity Attention + Bilinear Scatter + 1x Regular-Z2 + GRU."""

    def __init__(
        self,
        card_stats_matrix: np.ndarray,
        config: EntitySpatialZ2Config | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EntitySpatialZ2Config()
        c = self.config

        self.card_encoder = CardDualEncoder(
            card_stats_matrix,
            id_emb_dim=c.id_emb_dim,
            id_dropout_p=c.id_dropout_p,
        )
        d_card = self.card_encoder.out_dim  # 40

        # 1. Pre-Scatter Entity Encoder & Regular-Rep Self-Attention
        self.state_emb = nn.Embedding(ENTITY_NUM_STATES, 8, padding_idx=0)
        self.buff_emb = nn.Embedding(ENTITY_BUFF_VOCAB_SIZE, 8, padding_idx=0)
        nn.init.normal_(self.state_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.buff_emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.state_emb.weight[0].zero_()
            self.buff_emb.weight[0].zero_()

        # inv: card(40) + state(8) + buff(8) + feats(36) + y(1) = 93
        # dir: x(1) + (1-x)(1) + dir_pos(4) + dir_neg(4) = 10 -> total 103
        ent_in_dim = d_card + 8 + 8 + ENTITY_INV_FEAT_DIM + 1 + 2 + 2 * ENTITY_DIR_DIM
        self.entity_in_enc = nn.Sequential(
            nn.Linear(ent_in_dim, c.entity_dim_half),
            nn.SiLU(),
            nn.LayerNorm(c.entity_dim_half),
        )
        self.entity_blocks = nn.ModuleList(
            [
                RegEntityAttentionBlock(c.entity_dim_half, c.entity_heads_half)
                for _ in range(c.entity_layers)
            ]
        )
        self.entity_scatter_proj = RegLinear(c.entity_dim_half, c.scatter_half)

        # 2. Regular-Rep Spatial Stem & Dilated ResNet
        # Per half: grid_base(24) + grid_v32(10) + tower_spatial(4) + scatter(scatter_half)
        spatial_in_half = (
            GRID_BASE_CHANNELS
            + GRID_V32_CHANNELS
            + TOWER_SPATIAL_CHANNELS
            + c.scatter_half
        )
        self.spatial_stem = nn.Sequential(
            RegConv2d(spatial_in_half, c.channels_half, kernel_size=1),
            RegGroupNorm(8, c.channels_half),
            nn.SiLU(),
            RegConv2d(c.channels_half, c.channels_half, kernel_size=3, padding=1),
            RegGroupNorm(8, c.channels_half),
            nn.SiLU(),
        )

        # 3. 1D Global, Hand, Enemy-Seen, Self-Cycle, Enemy-Play, & Tower Encoders
        self.hand_slot_enc = nn.Sequential(
            nn.Linear(d_card + HAND_META_DIM, c.hand_embed_dim),
            nn.SiLU(),
            nn.Linear(c.hand_embed_dim, c.hand_embed_dim),
            nn.SiLU(),
        )
        self.enemy_seen_enc = nn.Sequential(
            nn.Linear(d_card + ENEMY_SEEN_META_DIM, c.hand_embed_dim),
            nn.SiLU(),
            nn.Linear(c.hand_embed_dim, c.hand_embed_dim),
            nn.SiLU(),
        )
        ep_dim = max(32, c.hand_embed_dim // 2)
        self.enemy_play_enc = nn.Sequential(
            nn.Linear(d_card + ENEMY_PLAY_META_DIM, ep_dim),
            nn.SiLU(),
            nn.Linear(ep_dim, ep_dim),
            nn.SiLU(),
        )

        in_global = GLOBAL_SCALAR_DIM + 4 * c.hand_embed_dim + 4 * d_card + 2 * ep_dim
        self.global_encoder = nn.Sequential(
            nn.LayerNorm(in_global),
            nn.Linear(in_global, c.global_half),
            nn.SiLU(),
            nn.Linear(c.global_half, c.global_half),
            nn.SiLU(),
        )

        sc_dim = max(32, ((c.hand_embed_dim * 2) // 3) // 8 * 8)
        self.self_cycle_enc = nn.Sequential(
            nn.Linear(d_card + SELF_CYCLE_META_DIM, sc_dim),
            nn.SiLU(),
            nn.Linear(sc_dim, sc_dim),
            nn.SiLU(),
        )
        self.self_cycle_proj = nn.Sequential(
            nn.LayerNorm(2 * sc_dim),
            nn.Linear(2 * sc_dim, c.global_half),
        )

        t_emb_dim = 16
        self.tower_arch_emb = nn.Embedding(NUM_TOWER_ARCHETYPES, t_emb_dim)
        nn.init.normal_(self.tower_arch_emb.weight, mean=0.0, std=0.05)
        tower_in_dim = (
            2 * (t_emb_dim + TOWER_SPEC_STAT_DIM)
            + 4 * TOWER_PRINCESS_DYN_DIM
            + 2 * TOWER_KING_DYN_DIM
        )
        self.tower_ctx_enc = nn.Sequential(
            nn.LayerNorm(tower_in_dim),
            nn.Linear(tower_in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, c.global_half),
        )

        dilations = c.dilations
        if len(dilations) < c.num_blocks:
            dilations = tuple(dilations[i % len(dilations)] for i in range(c.num_blocks))
        self.blocks = nn.ModuleList(
            [
                RegDilatedFiLMResBlock(c.channels_half, c.global_half, dilations[i])
                for i in range(c.num_blocks)
            ]
        )

        # 4. Lane-Aware Spatial Summary & FP32 Equivariant GRU
        self.pool_proj = RegConv2d(c.channels_half, c.pool_half, kernel_size=1)
        self.macro_pool = nn.AdaptiveAvgPool2d((4, 2))
        gru_in_half = 2 * c.channels_half + 8 * c.pool_half + c.global_half
        self.gru = EquivariantZ2GRU(gru_in_half, c.gru_half)

        # 5. Spatial Pointer Action Head & Residual Dual Critic
        self.action_head = SpatialPointerActionHead(
            c.gru_half,
            c.global_half,
            c.channels_half,
            card_feat_dim=d_card,
            hand_meta_dim=HAND_META_DIM,
            tile_hidden=c.tile_hidden,
            spatial_grad_scale=c.spatial_grad_scale,
            wait_bias=c.wait_bias,
        )
        self.critic_head = ResidualDualCriticHead(
            2 * c.gru_half + 2 * c.global_half,
            card_feat_dim=d_card,
            priv_scalar_dim=PRIV_SCALAR_DIM,
            hidden_dim=c.critic_hidden,
            v_scale=c.v_scale,
        )
        self._doctrine_config = DoctrineConfig()
        self._last_p_win_logit: torch.Tensor | None = None

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def init_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.config.gru_dim, dtype=torch.float32, device=device)

    def last_p_win_logit(self) -> torch.Tensor:
        if self._last_p_win_logit is None:
            raise RuntimeError("last_p_win_logit() called before forward_step/forward_sequence")
        return self._last_p_win_logit

    def last_p_win(self) -> torch.Tensor:
        return torch.sigmoid(self.last_p_win_logit())

    def load_state_dict_compat(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        zero_init_new_branches: bool = False,
    ) -> None:
        del zero_init_new_branches
        self.load_state_dict(state_dict, strict=True)

    def _mean_card_set(self, ids: torch.Tensor) -> torch.Tensor:
        present = (ids > 0).to(torch.float32).unsqueeze(-1)
        feats = self.card_encoder(ids)
        return (feats * present).sum(dim=-2) / present.sum(dim=-2).clamp(min=1.0)

    def _encode_global_half(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode 1D global/hand/seen/enemy-play/self-cycle/tower context `(N, global_half)`."""
        hand_feats = self.card_encoder(batch["hand_ids"])  # (N, 4, 40)
        hand_enc = self.hand_slot_enc(
            torch.cat([hand_feats, batch["hand_meta"].to(dtype=hand_feats.dtype)], dim=-1)
        )
        hand_set = torch.cat([hand_enc.mean(dim=1), hand_enc.amax(dim=1)], dim=-1)
        next_feat = self.card_encoder(batch["next_id"])
        queue_mean = self._mean_card_set(batch["queue_ids"])
        ab_feats = self.card_encoder(batch["ability_champ_ids"]).flatten(1)

        seen_ids = batch["enemy_seen_ids"]
        seen_feats = self.card_encoder(seen_ids)
        seen_meta = batch["enemy_seen_meta"].to(dtype=seen_feats.dtype)
        seen_h = self.enemy_seen_enc(torch.cat([seen_feats, seen_meta], dim=-1))
        seen_present = (seen_ids > 0).to(dtype=seen_h.dtype).unsqueeze(-1)
        seen_count = seen_present.sum(dim=1)
        seen_mean = (seen_h * seen_present).sum(dim=1) / seen_count.clamp(min=1.0)
        seen_max_raw = torch.where(
            seen_present > 0.5, seen_h, torch.full_like(seen_h, -1e4)
        ).amax(dim=1)
        seen_max = torch.where(seen_count > 0.5, seen_max_raw, torch.zeros_like(seen_max_raw))
        seen_set = torch.cat([seen_mean, seen_max], dim=-1)

        ep_ids = batch["enemy_play_ids"]
        ep_feats = self.card_encoder(ep_ids)
        ep_meta = batch["enemy_play_meta"].to(dtype=ep_feats.dtype)
        ep_h = self.enemy_play_enc(torch.cat([ep_feats, ep_meta], dim=-1))
        ep_present = (ep_ids > 0).to(dtype=ep_h.dtype).unsqueeze(-1)
        ep_count = ep_present.sum(dim=1)
        ep_mean = (ep_h * ep_present).sum(dim=1) / ep_count.clamp(min=1.0)
        ep_max_raw = torch.where(
            ep_present > 0.5, ep_h, torch.full_like(ep_h, -1e4)
        ).amax(dim=1)
        ep_max = torch.where(ep_count > 0.5, ep_max_raw, torch.zeros_like(ep_max_raw))
        ep_set = torch.cat([ep_mean, ep_max], dim=-1)

        global_in = torch.cat(
            [
                batch["global_scalars"],
                hand_set,
                next_feat,
                queue_mean,
                ab_feats,
                seen_set,
                ep_set,
            ],
            dim=-1,
        )
        g = self.global_encoder(global_in)

        sc_ids = batch["self_cycle_ids"]
        sc_feats = self.card_encoder(sc_ids)
        sc_meta = batch["self_cycle_meta"].to(dtype=sc_feats.dtype)
        sc_h = self.self_cycle_enc(torch.cat([sc_feats, sc_meta], dim=-1))
        sc_present = (sc_ids > 0).to(dtype=sc_h.dtype).unsqueeze(-1)
        sc_count = sc_present.sum(dim=1)
        sc_mean = (sc_h * sc_present).sum(dim=1) / sc_count.clamp(min=1.0)
        sc_max_raw = torch.where(
            sc_present > 0.5, sc_h, torch.full_like(sc_h, -1e4)
        ).amax(dim=1)
        sc_max = torch.where(sc_count > 0.5, sc_max_raw, torch.zeros_like(sc_max_raw))
        sc_set = torch.cat([sc_mean, sc_max], dim=-1)
        g = g + self.self_cycle_proj(sc_set).to(dtype=g.dtype)

        if "tower_archetype_ids" in batch and batch["tower_archetype_ids"] is not None:
            t_arch = self.tower_arch_emb(
                batch["tower_archetype_ids"].long().clamp(0, NUM_TOWER_ARCHETYPES - 1)
            )
            t_spec = batch["tower_spec_stats"].to(dtype=t_arch.dtype)
            t_side = torch.cat([t_arch, t_spec], dim=-1).flatten(1)
            pdyn = batch["tower_princess_dyn"].to(dtype=t_arch.dtype).flatten(1)
            kdyn = batch["tower_king_dyn"].to(dtype=t_arch.dtype).flatten(1)
            tower_in = torch.cat([t_side, pdyn, kdyn], dim=-1)
            g = g + self.tower_ctx_enc(tower_in).to(dtype=g.dtype)

        return g, hand_feats

    def _run_spatial_blocks(self, spatial: torch.Tensor, g_reg: torch.Tensor) -> torch.Tensor:
        use_ckpt = self.config.grad_checkpoint_blocks and self.training and spatial.requires_grad
        if not use_ckpt:
            for block in self.blocks:
                spatial = block(spatial, g_reg)
            return spatial

        chunk = max(1, int(self.config.cnn_chunk_size))
        bsz = int(spatial.shape[0])
        if bsz <= chunk:
            for block in self.blocks:
                spatial = grad_checkpoint(block, spatial, g_reg, use_reentrant=False)
            return spatial

        outs: list[torch.Tensor] = []
        for start in range(0, bsz, chunk):
            end = min(bsz, start + chunk)
            sp_c = spatial[start:end]
            g_c = g_reg[start:end]
            for block in self.blocks:
                sp_c = grad_checkpoint(block, sp_c, g_c, use_reentrant=False)
            outs.append(sp_c)
        return torch.cat(outs, dim=0)

    def _encode_trunk(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `(N, ...)` inputs into `(gru_in_reg, spatial_reg, g_reg, hand_feats)`."""
        bsz = int(batch["global_scalars"].shape[0])
        mir_1d = mirror_dict_torch(
            {
                k: batch[k]
                for k in (
                    "global_scalars",
                    "tower_princess_dyn",
                    "enemy_play_meta",
                )
                if k in batch and batch[k] is not None
            }
        )
        cat_1d: dict[str, torch.Tensor] = {}
        for k in (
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
            "enemy_play_ids",
            "enemy_play_meta",
            "tower_archetype_ids",
            "tower_spec_stats",
            "tower_princess_dyn",
            "tower_king_dyn",
        ):
            if k in batch and batch[k] is not None:
                v_orig = batch[k]
                v_mir = mir_1d.get(k, v_orig)
                cat_1d[k] = torch.cat([v_orig, v_mir], dim=0)

        g_cat, hf_cat = self._encode_global_half(cat_1d)
        g_pos, g_neg = g_cat[:bsz], g_cat[bsz:]
        g_reg = torch.cat([g_pos, g_neg], dim=-1)
        hand_feats = hf_cat[:bsz]

        # Pre-Scatter Entity Attention + Bilinear FP32 Scatter
        ent_ids = batch["entity_ids"].long()
        ent_mask = batch["entity_mask"].bool()
        ent_pos = batch["entity_pos"].to(dtype=hand_feats.dtype)
        ent_dir = batch["entity_dir"].to(dtype=hand_feats.dtype)
        ent_feats = batch["entity_feats"].to(dtype=hand_feats.dtype)
        st_ids = batch["entity_state_ids"].long().clamp(0, ENTITY_NUM_STATES - 1)
        bf_ids = batch["entity_buff_ids"].long().clamp(0, ENTITY_BUFF_VOCAB_SIZE - 1)

        ent_card = self.card_encoder(ent_ids)
        st_emb = self.state_emb(st_ids)
        bf_emb = self.buff_emb(bf_ids).sum(dim=-2)  # (B, 54, 8)
        x_pos = ent_pos[..., 0:1]
        y_pos = ent_pos[..., 1:2]
        x_neg = 1.0 - x_pos
        inv_tok = torch.cat([ent_card, st_emb, bf_emb, ent_feats, y_pos], dim=-1)

        tok_in_pos = torch.cat([inv_tok, x_pos, x_neg, ent_dir, -ent_dir], dim=-1)
        tok_in_neg = torch.cat([inv_tok, x_neg, x_pos, -ent_dir, ent_dir], dim=-1)
        tok_in_pair = torch.cat([tok_in_pos, tok_in_neg], dim=0)
        tok_h_pair = self.entity_in_enc(tok_in_pair)
        tok_h = torch.cat([tok_h_pair[:bsz], tok_h_pair[bsz:]], dim=-1)
        tok_h = tok_h * ent_mask.to(dtype=tok_h.dtype).unsqueeze(-1)

        for e_block in self.entity_blocks:
            tok_h = e_block(tok_h, ent_pos, ent_mask)

        scatter_tok = self.entity_scatter_proj(tok_h)
        scatter_grid = bilinear_scatter_fp32(scatter_tok, ent_pos, ent_mask).to(
            dtype=hand_feats.dtype
        )
        sc_pos, sc_neg = scatter_grid.chunk(2, dim=1)

        # Pair grid_base (+dx vs -dx), grid_v32 (+ray_dx vs -ray_dx), & tower_spatial
        gb_pos = batch["grid_base"]
        gb_neg = gb_pos.clone()
        gb_neg[:, _GRID_BASE_DX_CHANNEL] = torch.where(
            gb_neg[:, _GRID_BASE_DX_CHANNEL] != 0.0,
            -gb_neg[:, _GRID_BASE_DX_CHANNEL],
            torch.zeros_like(gb_neg[:, _GRID_BASE_DX_CHANNEL]),
        )

        gv_pos = batch["grid_v32"]
        gv_neg = gv_pos.clone()
        gv_neg[:, GRID_V32_DX_CHANNEL] = torch.where(
            gv_neg[:, GRID_V32_DX_CHANNEL] != 0.0,
            -gv_neg[:, GRID_V32_DX_CHANNEL],
            torch.zeros_like(gv_neg[:, GRID_V32_DX_CHANNEL]),
        )

        if "tower_spatial" in batch and batch["tower_spatial"] is not None:
            ts = batch["tower_spatial"].to(dtype=gb_pos.dtype)
        else:
            ts = torch.zeros(
                (bsz, TOWER_SPATIAL_CHANNELS, ARENA_ROWS, ARENA_COLS),
                dtype=gb_pos.dtype,
                device=gb_pos.device,
            )

        spatial_in = torch.cat([gb_pos, gv_pos, ts, sc_pos, gb_neg, gv_neg, ts, sc_neg], dim=1)
        spatial = self.spatial_stem(spatial_in)
        spatial = self._run_spatial_blocks(spatial, g_reg)

        # Lane-preserving Regular-Rep spatial summary for EquivariantZ2GRU
        sp_mean = spatial.mean(dim=(2, 3))
        sp_max = spatial.amax(dim=(2, 3))
        sp_mean_p, sp_mean_n = sp_mean.chunk(2, dim=-1)
        sp_max_p, sp_max_n = sp_max.chunk(2, dim=-1)

        macro = self.macro_pool(self.pool_proj(spatial))  # (B, 2*pool_half, 4, 2)
        m_pos, m_neg = macro.chunk(2, dim=1)
        macro_pos = torch.cat([m_pos[:, :, :, 0], m_pos[:, :, :, 1]], dim=1).flatten(1)
        macro_neg = torch.cat([m_neg[:, :, :, 1], m_neg[:, :, :, 0]], dim=1).flatten(1)

        gru_in_pos = torch.cat([sp_mean_p, sp_max_p, macro_pos, g_pos], dim=-1)
        gru_in_neg = torch.cat([sp_mean_n, sp_max_n, macro_neg, g_neg], dim=-1)
        gru_in = torch.cat([gru_in_pos, gru_in_neg], dim=-1)
        return gru_in, spatial, g_reg, hand_feats

    def _encode_priv_cards(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        priv_hand_feats = self.card_encoder(batch["priv_hand_ids"])
        priv_hand_present = (batch["priv_hand_ids"] > 0).to(priv_hand_feats.dtype).unsqueeze(-1)
        priv_hand_mean = (priv_hand_feats * priv_hand_present).sum(dim=1) / priv_hand_present.sum(
            dim=1
        ).clamp(min=1.0)
        priv_hand_max = (priv_hand_feats * priv_hand_present).amax(dim=1)
        priv_next = self.card_encoder(batch["priv_next_id"])
        priv_queue = self._mean_card_set(batch["priv_queue_ids"])
        priv_deck = self._mean_card_set(batch["priv_deck_ids"])
        priv_ab = self.card_encoder(batch["priv_ability_ids"]).flatten(1)
        return torch.cat(
            [priv_hand_mean, priv_hand_max, priv_next, priv_queue, priv_deck, priv_ab], dim=-1
        )

    @staticmethod
    def _type_global_ctx(global_scalars: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                global_scalars[:, :CORE_GLOBAL_CTX_DIM],
                global_scalars[:, ABILITY_CTX_START:ABILITY_CTX_END],
            ],
            dim=-1,
        )

    def _type_global_ctx_sym(self, global_scalars: torch.Tensor) -> torch.Tensor:
        ctx = self._type_global_ctx(global_scalars)
        mir_gs = mirror_dict_torch({"global_scalars": global_scalars})["global_scalars"]
        return 0.5 * (ctx + self._type_global_ctx(mir_gs))

    def _compute_heads(
        self,
        flat_batch: dict[str, torch.Tensor],
        gru_out: torch.Tensor,
        spatial: torch.Tensor,
        g_reg: torch.Tensor,
        hand_feats: torch.Tensor,
        *,
        include_critic_full: bool,
        doctrine_frac: float | None = None,
    ) -> tuple[ActionDist, torch.Tensor, torch.Tensor | None]:
        d_frac = (
            float(self.config.doctrine_frac) if doctrine_frac is None else float(doctrine_frac)
        )
        doc_prior = (
            compute_doctrine_prior(flat_batch, self.card_encoder.card_stats, self._doctrine_config)
            if d_frac != 0.0
            else None
        )
        dist = self.action_head(
            gru_out,
            spatial,
            hand_feats,
            flat_batch["hand_meta"],
            flat_batch["type_mask"],
            flat_batch["slot_mask"],
            flat_batch["tile_mask"],
            global_ctx=self._type_global_ctx_sym(flat_batch["global_scalars"]),
            global_skip=g_reg,
            doctrine_prior=doc_prior,
            doctrine_frac=d_frac,
        )
        h_inv = torch.cat(
            [reg_invariant_pool(gru_out, dim=-1), reg_invariant_pool(g_reg, dim=-1)], dim=-1
        )
        obs_in = h_inv.detach() if self.config.detach_v_obs else h_inv
        self._last_p_win_logit = self.critic_head.forward_p_win_logit(obs_in)
        if include_critic_full and "priv_scalars" in flat_batch:
            priv_cards = self._encode_priv_cards(flat_batch)
            v_full, v_obs = self.critic_head.forward_full(
                h_inv,
                flat_batch["priv_scalars"],
                priv_cards,
                detach_v_obs=self.config.detach_v_obs,
            )
        else:
            v_obs = self.critic_head.forward_obs(obs_in)
            v_full = None
        return dist, v_obs, v_full

    def forward_step(
        self,
        batch: dict[str, torch.Tensor],
        hx: torch.Tensor,
        *,
        include_critic_full: bool = False,
        doctrine_frac: float | None = None,
    ) -> tuple[ActionDist, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Single-step forward `(B, ...)` with `(1, B, gru_dim)` hidden state."""
        gru_in, spatial, g_reg, hand_feats = self._encode_trunk(batch)
        gru_out_seq, next_hx = self.gru(gru_in.unsqueeze(0), hx)
        gru_out = gru_out_seq.squeeze(0)
        dist, v_obs, v_full = self._compute_heads(
            batch,
            gru_out,
            spatial,
            g_reg,
            hand_feats,
            include_critic_full=include_critic_full,
            doctrine_frac=doctrine_frac,
        )
        return dist, v_obs, v_full, next_hx

    def forward_value_step(
        self,
        batch: dict[str, torch.Tensor],
        hx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step value-only forward `(B, ...)` returning `(v_obs, p_win, next_hx)`."""
        gru_in, _, g_reg, _ = self._encode_trunk(batch)
        gru_out_seq, next_hx = self.gru(gru_in.unsqueeze(0), hx)
        gru_out = gru_out_seq.squeeze(0)
        h_inv = torch.cat(
            [reg_invariant_pool(gru_out, dim=-1), reg_invariant_pool(g_reg, dim=-1)], dim=-1
        )
        obs_in = h_inv.detach() if self.config.detach_v_obs else h_inv
        p_win_logit = self.critic_head.forward_p_win_logit(obs_in)
        self._last_p_win_logit = p_win_logit
        v_obs = self.critic_head.forward_obs(obs_in)
        return v_obs, torch.sigmoid(p_win_logit), next_hx

    def forward_sequence(
        self,
        seq_batch: dict[str, torch.Tensor],
        hx0: torch.Tensor,
        dones_seq: torch.Tensor,
        *,
        include_critic_full: bool = True,
        doctrine_frac: float | None = None,
    ) -> tuple[ActionDist, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Sequence forward over `(T, B, ...)` tensors, resetting `(h+, h-)` on `dones_seq`."""
        t_len, bsz = dones_seq.shape[:2]
        flat_batch = {k: v.reshape(t_len * bsz, *v.shape[2:]) for k, v in seq_batch.items()}
        gru_in_flat, spatial_flat, g_reg_flat, hand_feats_flat = self._encode_trunk(flat_batch)
        gru_in_seq = gru_in_flat.reshape(t_len, bsz, -1)
        gru_out_seq, hx = self.gru(gru_in_seq, hx0, dones_seq=dones_seq)
        gru_out_flat = gru_out_seq.reshape(t_len * bsz, -1)
        dist, v_obs, v_full = self._compute_heads(
            flat_batch,
            gru_out_flat,
            spatial_flat,
            g_reg_flat,
            hand_feats_flat,
            include_critic_full=include_critic_full,
            doctrine_frac=doctrine_frac,
        )
        return dist, v_obs, v_full, hx


__all__ = [
    "EntitySpatialZ2Config",
    "EntitySpatialZ2Net",
    "EquivariantZ2GRU",
    "RegDilatedFiLMResBlock",
    "RegEntityAttentionBlock",
    "bilinear_scatter_fp32",
    "swap_reg_halves",
]
