"""Backbone A: Dilated ResNet + FiLM Conditioning + Temporal GRU (~1.8M-2.5M params)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch import nn

from features.card_stats import NUM_CARD_STATS
from features.encoder import (
    ABILITY_CTX_END,
    ABILITY_CTX_START,
    CORE_GLOBAL_CTX_DIM,
    ENEMY_SEEN_META_DIM,
    GLOBAL_SCALAR_DIM,
    GRID_BASE_CHANNELS,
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

from .action_heads import ActionDist, FactorizedActionHead
from .critic import DualCriticHead


class CardDualEncoder(nn.Module):
    """Combines fixed 24-dim table stats with learned 16-dim ID embeddings (+ ID dropout)."""

    def __init__(
        self,
        card_stats_matrix: np.ndarray,
        *,
        id_emb_dim: int = 16,
        id_dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        stats = torch.as_tensor(card_stats_matrix, dtype=torch.float32)
        if stats.ndim != 2 or stats.shape[1] != NUM_CARD_STATS:
            raise ValueError(f"Expected card_stats_matrix (V+1, 24), got {tuple(stats.shape)}")
        self.vocab_plus_one = stats.shape[0]
        self.id_emb_dim = int(id_emb_dim)
        self.id_dropout_p = float(id_dropout_p)
        self.out_dim = NUM_CARD_STATS + self.id_emb_dim

        self.register_buffer("card_stats", stats, persistent=True)
        self.id_embedding = nn.Embedding(self.vocab_plus_one, self.id_emb_dim, padding_idx=0)
        nn.init.normal_(self.id_embedding.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.id_embedding.weight[0].zero_()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Encode integer IDs `(...,)` (0=none, vocab_id+1 otherwise) to `(..., 40)`."""
        clamped = ids.long().clamp(0, self.vocab_plus_one - 1)
        stats = self.card_stats[clamped]
        emb = self.id_embedding(clamped)
        if self.training and self.id_dropout_p > 0.0:
            # Drop the entire learned ID vector with inverted scaling so E[emb] matches eval()
            if self.id_dropout_p >= 1.0:
                emb = torch.zeros_like(emb)
            else:
                keep_prob = 1.0 - self.id_dropout_p
                keep_shape = (*emb.shape[:-1], 1)
                keep = (torch.rand(keep_shape, device=emb.device) < keep_prob).to(emb.dtype)
                emb = emb * (keep / keep_prob)
        return torch.cat([stats, emb], dim=-1)


class DilatedFiLMResBlock(nn.Module):
    """Residual 2D conv block with dilated receptive field and global FiLM modulation."""

    def __init__(self, channels: int, global_dim: int, dilation: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 4
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.film = nn.Linear(global_dim, 2 * channels)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(x))
        gamma, beta = self.film(g).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.act((1.0 + gamma) * h + beta)
        h = self.norm2(self.conv2(h))
        return self.act(x + h)


@dataclass
class DilatedResNetGRUConfig:
    """Hyperparameters for `DilatedResNetGRU` (~2.3M default, ~0.4M smoke)."""

    channels: int = 96
    num_blocks: int = 6
    dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4)
    global_dim: int = 192
    gru_dim: int = 256
    id_emb_dim: int = 16
    id_dropout_p: float = 0.0
    tile_hidden: int = 32
    tile_prior_rank: int = 4
    spatial_grad_scale: float = 0.40
    critic_hidden: int = 128
    wait_bias: float = 1.0
    pool_channels: int = 32
    hand_embed_dim: int = 64
    detach_v_obs: bool = True
    use_tower_troop_obs: bool = False
    z2_equivariant: bool = False
    use_self_cycle_obs: bool = True

    @classmethod
    def smoke(cls) -> DilatedResNetGRUConfig:
        """Compact preset for fast M1 Air local tests and <1h smoke verification."""
        return cls(
            channels=48,
            num_blocks=3,
            dilations=(1, 2, 4),
            global_dim=96,
            gru_dim=128,
            id_emb_dim=16,
            id_dropout_p=0.0,
            tile_hidden=24,
            tile_prior_rank=4,
            spatial_grad_scale=0.40,
            critic_hidden=64,
            wait_bias=1.0,
            pool_channels=24,
            hand_embed_dim=48,
            detach_v_obs=True,
        )

    @classmethod
    def scaled_tpu_v31(cls) -> DilatedResNetGRUConfig:
        """Scaled ~6.3M Z2-equivariant v3.1 preset for TPU v5e-8 ExIt training."""
        return cls(
            channels=144,
            num_blocks=8,
            dilations=(1, 2, 4, 1, 2, 4, 1, 2),
            global_dim=256,
            gru_dim=384,
            id_emb_dim=16,
            id_dropout_p=0.0,
            tile_hidden=48,
            tile_prior_rank=8,
            spatial_grad_scale=0.40,
            critic_hidden=192,
            wait_bias=0.0,
            pool_channels=48,
            hand_embed_dim=96,
            detach_v_obs=True,
            use_tower_troop_obs=True,
            z2_equivariant=True,
        )

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["dilations"] = list(self.dilations)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> DilatedResNetGRUConfig:
        valid = {f.name for f in fields(cls)}
        d = {k: v for k, v in data.items() if k in valid}
        if "dilations" in d:
            d["dilations"] = tuple(int(x) for x in d["dilations"])  # type: ignore[arg-type]
        return cls(**d)  # type: ignore[arg-type]

    @classmethod
    def from_checkpoint(
        cls,
        data: dict[str, object],
        state_dict: Mapping[str, object] | None = None,
    ) -> DilatedResNetGRUConfig:
        """Reconstruct config from checkpoint metadata, inferring legacy self-cycle absence."""
        cfg = cls.from_dict(data)
        if "use_self_cycle_obs" not in data:
            has_sc = state_dict is not None and any(
                str(k).startswith("self_cycle_") for k in state_dict.keys()
            )
            cfg.use_self_cycle_obs = bool(has_sc)
        return cfg


class _OnnxExportWrapper(nn.Module):
    """Stateless-tensor wrapper exporting greedy/policy log-probs + V_obs + next_hx to ONNX."""

    def __init__(self, model: DilatedResNetGRU) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        grid_base: torch.Tensor,
        grid_friendly_ids: torch.Tensor,
        grid_enemy_ids: torch.Tensor,
        global_scalars: torch.Tensor,
        hand_meta: torch.Tensor,
        hand_ids: torch.Tensor,
        next_id: torch.Tensor,
        queue_ids: torch.Tensor,
        ability_champ_ids: torch.Tensor,
        enemy_seen_ids: torch.Tensor,
        enemy_seen_meta: torch.Tensor,
        self_cycle_ids: torch.Tensor,
        self_cycle_meta: torch.Tensor,
        type_mask: torch.Tensor,
        slot_mask: torch.Tensor,
        tile_mask: torch.Tensor,
        hx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = {
            "grid_base": grid_base,
            "grid_friendly_ids": grid_friendly_ids,
            "grid_enemy_ids": grid_enemy_ids,
            "global_scalars": global_scalars,
            "hand_meta": hand_meta,
            "hand_ids": hand_ids,
            "next_id": next_id,
            "queue_ids": queue_ids,
            "ability_champ_ids": ability_champ_ids,
            "enemy_seen_ids": enemy_seen_ids,
            "enemy_seen_meta": enemy_seen_meta,
            "self_cycle_ids": self_cycle_ids,
            "self_cycle_meta": self_cycle_meta,
            "type_mask": type_mask,
            "slot_mask": slot_mask,
            "tile_mask": tile_mask,
        }
        dist, v_obs, _, next_hx = self.model.forward_step(batch, hx, include_critic_full=False)
        flat_lp = self.model.action_head.flat_log_probs(dist)
        return flat_lp, v_obs, next_hx


class DilatedResNetGRU(nn.Module):
    """Default Backbone A: dilated 18x32 spatial ResNet + FiLM + GRU + dual CTDE critics."""

    def __init__(
        self,
        card_stats_matrix: np.ndarray,
        config: DilatedResNetGRUConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or DilatedResNetGRUConfig()
        c = self.config

        self.card_encoder = CardDualEncoder(
            card_stats_matrix,
            id_emb_dim=c.id_emb_dim,
            id_dropout_p=c.id_dropout_p,
        )
        d_card = self.card_encoder.out_dim  # 40

        # Spatial input: 24 base + 40 friendly + 40 enemy = 104
        in_spatial = GRID_BASE_CHANNELS + 2 * d_card
        self.spatial_stem = nn.Sequential(
            nn.Conv2d(in_spatial, c.channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(c.channels, c.channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        # Optional v3.1 zero-init Tower-Troop Context + Spatial Gauge Overlay
        if c.use_tower_troop_obs:
            t_emb_dim = 16
            self.tower_arch_emb = nn.Embedding(NUM_TOWER_ARCHETYPES, t_emb_dim)
            nn.init.normal_(self.tower_arch_emb.weight, mean=0.0, std=0.05)
            tower_in_dim = (
                2 * (t_emb_dim + TOWER_SPEC_STAT_DIM)
                + 2 * (3 * TOWER_PRINCESS_DYN_DIM)
                + 2 * TOWER_KING_DYN_DIM
            )
            self.tower_ctx_enc = nn.Sequential(
                nn.LayerNorm(tower_in_dim),
                nn.Linear(tower_in_dim, 64),
                nn.SiLU(),
                nn.Linear(64, c.global_dim),
            )
            nn.init.zeros_(self.tower_ctx_enc[-1].weight)
            nn.init.zeros_(self.tower_ctx_enc[-1].bias)
            self.spatial_tower_proj = nn.Conv2d(TOWER_SPATIAL_CHANNELS, c.channels, kernel_size=1)
            nn.init.zeros_(self.spatial_tower_proj.weight)
            nn.init.zeros_(self.spatial_tower_proj.bias)
        else:
            self.tower_arch_emb = None
            self.tower_ctx_enc = None
            self.spatial_tower_proj = None

        # Permutation-invariant DeepSets hand encoder (mean + max pool over 4 hand slots)
        self.hand_slot_enc = nn.Sequential(
            nn.Linear(d_card + HAND_META_DIM, c.hand_embed_dim),
            nn.SiLU(),
            nn.Linear(c.hand_embed_dim, c.hand_embed_dim),
            nn.SiLU(),
        )

        # Permutation-invariant DeepSets encoder for seen enemy cards + cycle distance metadata
        self.enemy_seen_enc = nn.Sequential(
            nn.Linear(d_card + ENEMY_SEEN_META_DIM, c.hand_embed_dim),
            nn.SiLU(),
            nn.Linear(c.hand_embed_dim, c.hand_embed_dim),
            nn.SiLU(),
        )

        # Global input: 110 scalars + hand(2*E) + next(40) + queue(40) + ab(2*40) + seen(2*E)
        in_global = GLOBAL_SCALAR_DIM + 4 * c.hand_embed_dim + 4 * d_card
        self.global_encoder = nn.Sequential(
            nn.LayerNorm(in_global),
            nn.Linear(in_global, c.global_dim),
            nn.SiLU(),
            nn.Linear(c.global_dim, c.global_dim),
            nn.SiLU(),
        )

        # Permutation-invariant DeepSets encoder for own card cycle + cards_until_hand metadata
        if c.use_self_cycle_obs:
            sc_dim = max(32, ((c.hand_embed_dim * 2) // 3) // 8 * 8)
            self.self_cycle_enc: nn.Sequential | None = nn.Sequential(
                nn.Linear(d_card + SELF_CYCLE_META_DIM, sc_dim),
                nn.SiLU(),
                nn.Linear(sc_dim, sc_dim),
                nn.SiLU(),
            )
            self.self_cycle_proj: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(2 * sc_dim),
                nn.Linear(2 * sc_dim, c.global_dim),
            )
        else:
            self.self_cycle_enc = None
            self.self_cycle_proj = None

        dilations = c.dilations
        if len(dilations) < c.num_blocks:
            dilations = tuple(dilations[i % len(dilations)] for i in range(c.num_blocks))
        self.blocks = nn.ModuleList(
            [
                DilatedFiLMResBlock(c.channels, c.global_dim, dilations[i])
                for i in range(c.num_blocks)
            ]
        )

        # Compact spatial summary for GRU: mean/max (2*C) + 4x2 downsampled pool (8*pool_channels)
        self.pool_proj = nn.Conv2d(c.channels, c.pool_channels, kernel_size=1)
        self.macro_pool = nn.AdaptiveAvgPool2d((4, 2))
        gru_in = 2 * c.channels + 8 * c.pool_channels + c.global_dim
        self.gru = nn.GRU(gru_in, c.gru_dim, batch_first=False)

        self.action_head = FactorizedActionHead(
            c.gru_dim,
            c.channels,
            card_feat_dim=d_card,
            hand_meta_dim=HAND_META_DIM,
            tile_hidden=c.tile_hidden,
            tile_prior_rank=c.tile_prior_rank,
            spatial_grad_scale=c.spatial_grad_scale,
            wait_bias=c.wait_bias,
            z2_equivariant=c.z2_equivariant,
        )
        self.critic_head = DualCriticHead(
            c.gru_dim,
            card_feat_dim=d_card,
            priv_scalar_dim=PRIV_SCALAR_DIM,
            hidden_dim=c.critic_hidden,
        )
        self._last_p_win_logit: torch.Tensor | None = None

    _COMPAT_NEW_PREFIXES: tuple[str, ...] = (
        "self_cycle_enc.",
        "self_cycle_proj.",
        "tower_arch_emb.",
        "tower_ctx_enc.",
        "spatial_tower_proj.",
    )

    def load_state_dict_compat(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        zero_init_new_branches: bool = True,
    ) -> None:
        """Load state_dict allowing missing optional branch weights (with optional zero-init)."""
        res = self.load_state_dict(state_dict, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(
                f"Unexpected key(s) in state_dict: {list(res.unexpected_keys)[:8]}"
            )
        bad_missing = [
            k for k in res.missing_keys if not k.startswith(self._COMPAT_NEW_PREFIXES)
        ]
        if bad_missing:
            raise RuntimeError(f"Missing required key(s) in state_dict: {bad_missing[:8]}")
        if (
            zero_init_new_branches
            and self.self_cycle_proj is not None
            and any(k.startswith("self_cycle_") for k in res.missing_keys)
        ):
            nn.init.zeros_(self.self_cycle_proj[-1].weight)
            nn.init.zeros_(self.self_cycle_proj[-1].bias)

    def last_p_win_logit(self) -> torch.Tensor:
        """Return raw `P_win(s_obs)` logit tensor from the most recent forward call."""
        if self._last_p_win_logit is None:
            raise RuntimeError("last_p_win_logit() called before forward_step/forward_sequence")
        return self._last_p_win_logit

    def last_p_win(self) -> torch.Tensor:
        """Return calibrated `P_win(s_obs)` in `(0, 1)` from the most recent forward call."""
        return torch.sigmoid(self.last_p_win_logit())

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Total trainable (or all) scalar parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def init_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        """Return zero GRU initial hidden state `(1, B, gru_dim)`."""
        return torch.zeros(1, batch_size, self.config.gru_dim, dtype=torch.float32, device=device)

    def _mean_card_set(self, ids: torch.Tensor) -> torch.Tensor:
        present = (ids > 0).to(torch.float32).unsqueeze(-1)
        feats = self.card_encoder(ids)
        return (feats * present).sum(dim=-2) / present.sum(dim=-2).clamp(min=1.0)

    def _encode_trunk_raw(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run spatial stem, global/tower encoders, and FiLM ResNet blocks on `batch`."""
        friendly_grid = self.card_encoder(batch["grid_friendly_ids"]).permute(0, 3, 1, 2)
        enemy_grid = self.card_encoder(batch["grid_enemy_ids"]).permute(0, 3, 1, 2)
        spatial_in = torch.cat([batch["grid_base"], friendly_grid, enemy_grid], dim=1)
        spatial = self.spatial_stem(spatial_in)
        if self.spatial_tower_proj is not None and "tower_spatial" in batch:
            spatial = spatial + self.spatial_tower_proj(
                batch["tower_spatial"].to(dtype=spatial.dtype)
            )

        hand_feats = self.card_encoder(batch["hand_ids"])  # (N, 4, 40)
        hand_enc = self.hand_slot_enc(
            torch.cat([hand_feats, batch["hand_meta"].to(dtype=hand_feats.dtype)], dim=-1)
        )  # (N, 4, hand_embed_dim)
        hand_set = torch.cat([hand_enc.mean(dim=1), hand_enc.amax(dim=1)], dim=-1)
        next_feat = self.card_encoder(batch["next_id"])  # (N, 40)
        queue_mean = self._mean_card_set(batch["queue_ids"])  # (N, 40)
        ab_feats = self.card_encoder(batch["ability_champ_ids"]).flatten(1)  # (N, 80)

        seen_ids = batch["enemy_seen_ids"]  # (N, 8)
        seen_feats = self.card_encoder(seen_ids)  # (N, 8, 40)
        seen_meta = batch["enemy_seen_meta"].to(dtype=seen_feats.dtype)  # (N, 8, 10)
        seen_h = self.enemy_seen_enc(torch.cat([seen_feats, seen_meta], dim=-1))  # (N, 8, E)
        seen_present = (seen_ids > 0).to(dtype=seen_h.dtype).unsqueeze(-1)  # (N, 8, 1)
        seen_count = seen_present.sum(dim=1)  # (N, 1)
        seen_mean = (seen_h * seen_present).sum(dim=1) / seen_count.clamp(min=1.0)
        seen_max_raw = torch.where(
            seen_present > 0.5, seen_h, torch.full_like(seen_h, -1e4)
        ).amax(dim=1)
        seen_max = torch.where(seen_count > 0.5, seen_max_raw, torch.zeros_like(seen_max_raw))
        seen_set = torch.cat([seen_mean, seen_max], dim=-1)  # (N, 2*E)

        global_in = torch.cat(
            [
                batch["global_scalars"],
                hand_set,
                next_feat,
                queue_mean,
                ab_feats,
                seen_set,
            ],
            dim=-1,
        )
        g = self.global_encoder(global_in)
        if (
            self.self_cycle_enc is not None
            and self.self_cycle_proj is not None
            and "self_cycle_ids" in batch
            and "self_cycle_meta" in batch
        ):
            sc_ids = batch["self_cycle_ids"]  # (N, 8)
            sc_feats = self.card_encoder(sc_ids)  # (N, 8, 40)
            sc_meta = batch["self_cycle_meta"].to(dtype=sc_feats.dtype)  # (N, 8, 11)
            sc_h = self.self_cycle_enc(torch.cat([sc_feats, sc_meta], dim=-1))  # (N, 8, sc_dim)
            sc_present = (sc_ids > 0).to(dtype=sc_h.dtype).unsqueeze(-1)  # (N, 8, 1)
            sc_count = sc_present.sum(dim=1)  # (N, 1)
            sc_mean = (sc_h * sc_present).sum(dim=1) / sc_count.clamp(min=1.0)
            sc_max_raw = torch.where(
                sc_present > 0.5, sc_h, torch.full_like(sc_h, -1e4)
            ).amax(dim=1)
            sc_max = torch.where(sc_count > 0.5, sc_max_raw, torch.zeros_like(sc_max_raw))
            sc_set = torch.cat([sc_mean, sc_max], dim=-1)  # (N, 2*sc_dim)
            g = g + self.self_cycle_proj(sc_set).to(dtype=g.dtype)
        if (
            self.tower_arch_emb is not None
            and self.tower_ctx_enc is not None
            and "tower_archetype_ids" in batch
        ):
            t_arch = self.tower_arch_emb(
                batch["tower_archetype_ids"].long().clamp(0, NUM_TOWER_ARCHETYPES - 1)
            )
            t_spec = batch["tower_spec_stats"].to(dtype=t_arch.dtype)
            t_side = torch.cat([t_arch, t_spec], dim=-1).flatten(1)
            pdyn = batch["tower_princess_dyn"].to(dtype=t_arch.dtype)
            own_l, own_r, en_l, en_r = pdyn[:, 0], pdyn[:, 1], pdyn[:, 2], pdyn[:, 3]
            own_pool = torch.cat(
                [0.5 * (own_l + own_r), torch.maximum(own_l, own_r), (own_l - own_r).abs()],
                dim=-1,
            )
            en_pool = torch.cat(
                [0.5 * (en_l + en_r), torch.maximum(en_l, en_r), (en_l - en_r).abs()],
                dim=-1,
            )
            kdyn = batch["tower_king_dyn"].to(dtype=t_arch.dtype).flatten(1)
            tower_in = torch.cat([t_side, own_pool, en_pool, kdyn], dim=-1)
            g = g + self.tower_ctx_enc(tower_in).to(dtype=g.dtype)

        for block in self.blocks:
            spatial = block(spatial, g)
        return spatial, g, hand_feats

    def _encode_trunk(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode Actor observations `(N, ...)` into `(gru_in, spatial_map, hand_card_feats)`."""
        if self.config.z2_equivariant:
            bsz = int(batch["global_scalars"].shape[0])
            mir = mirror_dict_torch(batch)
            actor_keys = (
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
                "tower_archetype_ids",
                "tower_spec_stats",
                "tower_princess_dyn",
                "tower_king_dyn",
                "tower_spatial",
            )
            cat_batch = {
                k: torch.cat([batch[k], mir[k]], dim=0) for k in actor_keys if k in batch
            }
            sp_cat, g_cat, hf_cat = self._encode_trunk_raw(cat_batch)
            spatial = 0.5 * (sp_cat[:bsz] + sp_cat[bsz:].flip(-1))
            g = 0.5 * (g_cat[:bsz] + g_cat[bsz:])
            hand_feats = hf_cat[:bsz]
            sp_mean = spatial.mean(dim=(2, 3))
            sp_max = spatial.amax(dim=(2, 3))
            raw_macro = self.macro_pool(self.pool_proj(spatial))  # (N, pool_c, 4, 2)
            sym_macro = torch.stack(
                [
                    0.5 * (raw_macro[..., 0] + raw_macro[..., 1]),
                    (raw_macro[..., 0] - raw_macro[..., 1]).abs(),
                ],
                dim=-1,
            ).flatten(1)
            gru_in = torch.cat([sp_mean, sp_max, sym_macro, g], dim=-1)
            return gru_in, spatial, hand_feats

        spatial, g, hand_feats = self._encode_trunk_raw(batch)
        sp_mean = spatial.mean(dim=(2, 3))
        sp_max = spatial.amax(dim=(2, 3))
        sp_macro = self.macro_pool(self.pool_proj(spatial)).flatten(1)
        gru_in = torch.cat([sp_mean, sp_max, sp_macro, g], dim=-1)
        return gru_in, spatial, hand_feats

    def _encode_priv_cards(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        priv_hand_feats = self.card_encoder(batch["priv_hand_ids"])  # (N, 4, 40)
        priv_hand_present = (batch["priv_hand_ids"] > 0).to(priv_hand_feats.dtype).unsqueeze(-1)
        priv_hand_mean = (priv_hand_feats * priv_hand_present).sum(dim=1) / priv_hand_present.sum(
            dim=1
        ).clamp(min=1.0)
        priv_hand_max = (priv_hand_feats * priv_hand_present).amax(dim=1)
        priv_next = self.card_encoder(batch["priv_next_id"])  # (N, 40)
        priv_queue = self._mean_card_set(batch["priv_queue_ids"])  # (N, 40)
        priv_deck = self._mean_card_set(batch["priv_deck_ids"])  # (N, 40)
        priv_ab = self.card_encoder(batch["priv_ability_ids"]).flatten(1)  # (N, 80)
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
        if not self.config.z2_equivariant:
            return ctx
        mir_gs = mirror_dict_torch({"global_scalars": global_scalars})["global_scalars"]
        return 0.5 * (ctx + self._type_global_ctx(mir_gs))

    def forward_step(
        self,
        batch: dict[str, torch.Tensor],
        hx: torch.Tensor,
        *,
        include_critic_full: bool = False,
    ) -> tuple[ActionDist, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Single-step forward `(B, ...)` with GRU state `(1, B, gru_dim)`."""
        gru_in, spatial, hand_feats = self._encode_trunk(batch)
        gru_out_seq, next_hx = self.gru(gru_in.unsqueeze(0), hx)
        gru_out = gru_out_seq.squeeze(0)

        dist = self.action_head(
            gru_out,
            spatial,
            hand_feats,
            batch["hand_meta"],
            batch["type_mask"],
            batch["slot_mask"],
            batch["tile_mask"],
            global_ctx=self._type_global_ctx_sym(batch["global_scalars"]),
        )
        obs_in = gru_out.detach() if self.config.detach_v_obs else gru_out
        self._last_p_win_logit = self.critic_head.forward_p_win_logit(obs_in)
        if include_critic_full and "priv_scalars" in batch:
            priv_cards = self._encode_priv_cards(batch)
            v_full, v_obs = self.critic_head.forward_full(
                gru_out,
                batch["priv_scalars"],
                priv_cards,
                detach_v_obs=self.config.detach_v_obs,
            )
        else:
            v_obs = self.critic_head.forward_obs(obs_in)
            v_full = None
        return dist, v_obs, v_full, next_hx

    def forward_value_step(
        self,
        batch: dict[str, torch.Tensor],
        hx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step value-only forward `(B, ...)` returning `(v_obs, p_win, next_hx)`."""
        gru_in, _, _ = self._encode_trunk(batch)
        gru_out_seq, next_hx = self.gru(gru_in.unsqueeze(0), hx)
        gru_out = gru_out_seq.squeeze(0)
        obs_in = gru_out.detach() if self.config.detach_v_obs else gru_out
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
    ) -> tuple[ActionDist, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Sequence forward over `(T, B, ...)` tensors, resetting GRU state on `dones_seq`.

        Args:
            seq_batch: dict of tensors with leading dimensions `(T, B, ...)`.
            hx0: initial hidden state `(1, B, gru_dim)` at `t = 0`.
            dones_seq: `(T, B)` float/bool; `dones_seq[t, b] == 1` resets `hx` AFTER step `t`
                (so step `t+1` receives zero hidden state).
        """
        t_len, bsz = dones_seq.shape[:2]
        flat_batch = {k: v.reshape(t_len * bsz, *v.shape[2:]) for k, v in seq_batch.items()}
        gru_in_flat, spatial_flat, hand_feats_flat = self._encode_trunk(flat_batch)
        gru_in_seq = gru_in_flat.reshape(t_len, bsz, -1)

        # Static unroll on XLA (avoids dynamic torch.nonzero shapes); fast-path on CUDA/CPU
        force_static = (
            gru_in_seq.device.type == "xla"
            or os.environ.get("ROYALE_STATIC_GRU_UNROLL", "0") == "1"
        )
        if force_static:
            hx = hx0.to(gru_in_seq.dtype)
            gru_outs = []
            done_f = dones_seq.to(gru_in_seq.dtype)
            for t in range(t_len):
                out_t, hx = self.gru(gru_in_seq[t : t + 1], hx)
                gru_outs.append(out_t.squeeze(0))
                reset_mask = (1.0 - done_f[t]).view(1, bsz, 1)
                hx = (hx * reset_mask).to(gru_in_seq.dtype)
            gru_out_flat = torch.cat(gru_outs, dim=0)
        else:
            # Fused cuDNN GRU fast-path for clean sequences; step-wise reset only on done chunks
            has_done = dones_seq.bool().any(dim=0)  # (B,)
            if not bool(has_done.any()):
                gru_out_seq, hx = self.gru(gru_in_seq, hx0.to(gru_in_seq.dtype))
                gru_out_flat = gru_out_seq.reshape(t_len * bsz, -1)
            elif bool(has_done.all()):
                hx = hx0.to(gru_in_seq.dtype)
                gru_outs = []
                done_f = dones_seq.to(gru_in_seq.dtype)
                for t in range(t_len):
                    out_t, hx = self.gru(gru_in_seq[t : t + 1], hx)
                    gru_outs.append(out_t.squeeze(0))
                    reset_mask = (1.0 - done_f[t]).view(1, bsz, 1)
                    hx = (hx * reset_mask).to(gru_in_seq.dtype)
                gru_out_flat = torch.cat(gru_outs, dim=0)  # (T*B, gru_dim)
            else:
                clean_idx = torch.nonzero(~has_done, as_tuple=False).squeeze(-1)
                dirty_idx = torch.nonzero(has_done, as_tuple=False).squeeze(-1)
                out_clean, hx_clean = self.gru(
                    gru_in_seq[:, clean_idx], hx0[:, clean_idx].to(gru_in_seq.dtype)
                )
                gru_out_seq = torch.empty(
                    (t_len, bsz, self.config.gru_dim),
                    dtype=out_clean.dtype,
                    device=out_clean.device,
                )
                hx = torch.empty(
                    (1, bsz, self.config.gru_dim),
                    dtype=hx_clean.dtype,
                    device=hx_clean.device,
                )
                gru_out_seq[:, clean_idx] = out_clean
                hx[:, clean_idx] = hx_clean

                hx_d = hx0[:, dirty_idx].to(out_clean.dtype)
                g_d = gru_in_seq[:, dirty_idx]
                done_d = dones_seq[:, dirty_idx].to(out_clean.dtype)
                n_dirty = int(dirty_idx.numel())
                for t in range(t_len):
                    out_t, hx_d = self.gru(g_d[t : t + 1], hx_d)
                    gru_out_seq[t, dirty_idx] = out_t.squeeze(0).to(gru_out_seq.dtype)
                    reset_mask = (1.0 - done_d[t]).view(1, n_dirty, 1)
                    hx_d = (hx_d * reset_mask).to(hx.dtype)
                hx[:, dirty_idx] = hx_d.to(hx.dtype)
                gru_out_flat = gru_out_seq.reshape(t_len * bsz, -1)
        dist = self.action_head(
            gru_out_flat,
            spatial_flat,
            hand_feats_flat,
            flat_batch["hand_meta"],
            flat_batch["type_mask"],
            flat_batch["slot_mask"],
            flat_batch["tile_mask"],
            global_ctx=self._type_global_ctx_sym(flat_batch["global_scalars"]),
        )
        obs_in_flat = gru_out_flat.detach() if self.config.detach_v_obs else gru_out_flat
        self._last_p_win_logit = self.critic_head.forward_p_win_logit(obs_in_flat)
        if include_critic_full and "priv_scalars" in flat_batch:
            priv_cards = self._encode_priv_cards(flat_batch)
            v_full, v_obs = self.critic_head.forward_full(
                gru_out_flat,
                flat_batch["priv_scalars"],
                priv_cards,
                detach_v_obs=self.config.detach_v_obs,
            )
        else:
            v_obs = self.critic_head.forward_obs(obs_in_flat)
            v_full = None
        return dist, v_obs, v_full, hx

    def export_onnx_wrapper(self) -> nn.Module:
        """Return a pure-tensor wrapper suitable for `torch.onnx.export`."""
        return _OnnxExportWrapper(self)
