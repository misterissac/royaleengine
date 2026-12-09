"""Asymmetric CTDE Dual Critic heads (full-state V_full, observable V_obs, & calibrated P_win)."""

from __future__ import annotations

import torch
from torch import nn

from features.encoder import PRIV_SCALAR_DIM


class DualCriticHead(nn.Module):
    """Dual value heads for CTDE training and Fog-of-War replay calibration.

    - ``v_obs_head`` depends strictly on Actor-observable ``gru_out`` and applies ``tanh``
      to yield calibrated win-rate estimates in ``[-1, 1]``.
    - ``v_full_head`` additionally receives privileged opponent state (hand, next card, queue,
      deck, elixir, pending plays, abilities) for low-variance PPO advantage estimation.
    """

    def __init__(
        self,
        gru_dim: int,
        *,
        card_feat_dim: int = 40,
        priv_scalar_dim: int = PRIV_SCALAR_DIM,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.gru_dim = gru_dim
        self.card_feat_dim = card_feat_dim
        self.priv_scalar_dim = priv_scalar_dim
        self.hidden_dim = hidden_dim

        # Observable-only value head (bounded [-1, 1], 2-layer MLP with LayerNorm)
        v_obs_hidden = max(hidden_dim, 128)
        self.v_obs_head = nn.Sequential(
            nn.LayerNorm(gru_dim),
            nn.Linear(gru_dim, v_obs_hidden),
            nn.SiLU(),
            nn.Linear(v_obs_hidden, v_obs_hidden),
            nn.SiLU(),
            nn.Linear(v_obs_hidden, 1),
            nn.Tanh(),
        )
        nn.init.orthogonal_(self.v_obs_head[5].weight, gain=0.1)
        nn.init.zeros_(self.v_obs_head[5].bias)

        # Observable-only calibrated win-probability head (raw logits, trained via BCE)
        p_win_hidden = min(max(hidden_dim // 2, 64), 96)
        self.p_win_head = nn.Sequential(
            nn.LayerNorm(gru_dim),
            nn.Linear(gru_dim, p_win_hidden),
            nn.SiLU(),
            nn.Linear(p_win_hidden, p_win_hidden),
            nn.SiLU(),
            nn.Linear(p_win_hidden, 1),
        )
        nn.init.orthogonal_(self.p_win_head[5].weight, gain=0.1)
        nn.init.zeros_(self.p_win_head[5].bias)

        # Privileged opponent feature encoder:
        # 2 hand pooled (mean, max) + 1 next + 1 queue_mean + 1 deck_mean + 2 ability_champ = 7
        priv_in_dim = priv_scalar_dim + 7 * card_feat_dim
        self.priv_encoder = nn.Sequential(
            nn.LayerNorm(priv_in_dim),
            nn.Linear(priv_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.v_full_head = nn.Sequential(
            nn.Linear(gru_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.v_full_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.v_full_head[-1].bias)

    def forward_obs(self, gru_out: torch.Tensor) -> torch.Tensor:
        """Compute strictly observable value `v_obs` in `[-1, 1]` of shape `(B,)`."""
        return self.v_obs_head(gru_out).squeeze(-1)

    def forward_p_win_logit(self, gru_out: torch.Tensor) -> torch.Tensor:
        """Compute strictly observable win-probability logit of shape `(B,)`."""
        return self.p_win_head(gru_out).squeeze(-1)

    def forward_full(
        self,
        gru_out: torch.Tensor,
        priv_scalars: torch.Tensor,
        priv_card_feats: torch.Tensor,
        *,
        detach_v_obs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(v_full, v_obs)` of shapes `(B,), (B,)` during CTDE training."""
        v_obs = self.forward_obs(gru_out.detach() if detach_v_obs else gru_out)
        priv_emb = self.priv_encoder(torch.cat([priv_scalars, priv_card_feats], dim=-1))
        v_full = self.v_full_head(torch.cat([gru_out, priv_emb], dim=-1)).squeeze(-1)
        return v_full, v_obs
