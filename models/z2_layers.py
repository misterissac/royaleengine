"""Exact 1x-FLOP Regular-Representation Z2 equivariant layers for EntitySpatialZ2Net."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as nn_f


def swap_reg_halves(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Swap `(x+, x-)` paired Regular-Representation halves along `dim`."""
    x_pos, x_neg = x.chunk(2, dim=dim)
    return torch.cat([x_neg, x_pos], dim=dim)


def reg_invariant_pool(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Project `(x+, x-)` onto strictly Z2-invariant `[0.5*(x+ + x-), |x+ - x-|]`."""
    x_pos, x_neg = x.chunk(2, dim=dim)
    return torch.cat([0.5 * (x_pos + x_neg), (x_pos - x_neg).abs()], dim=dim)


class RegLinear(nn.Module):
    """Exact Regular-Rep Z2 linear layer (`[W_a, W_b; W_b, W_a]`, `[b; b]`)."""

    def __init__(self, in_half: int, out_half: int, *, bias: bool = True) -> None:
        super().__init__()
        self.in_half = int(in_half)
        self.out_half = int(out_half)
        self.weight_a = nn.Parameter(torch.empty(self.out_half, self.in_half))
        self.weight_b = nn.Parameter(torch.empty(self.out_half, self.in_half))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.out_half))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(max(1, 2 * self.in_half))
        nn.init.uniform_(self.weight_a, -bound, bound)
        nn.init.uniform_(self.weight_b, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top = torch.cat([self.weight_a, self.weight_b], dim=1)
        bot = torch.cat([self.weight_b, self.weight_a], dim=1)
        w_reg = torch.cat([top, bot], dim=0).to(dtype=x.dtype)
        b_reg = (
            torch.cat([self.bias, self.bias], dim=0).to(dtype=x.dtype)
            if self.bias is not None
            else None
        )
        return nn_f.linear(x, w_reg, b_reg)


class RegConv2d(nn.Module):
    """Exact 1x-FLOP Regular-Rep Z2 2D conv (`[W_a, W_b; flip(W_b), flip(W_a)]`, `[b; b]`)."""

    def __init__(
        self,
        in_half: int,
        out_half: int,
        kernel_size: int,
        *,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_half = int(in_half)
        self.out_half = int(out_half)
        self.kernel_size = int(kernel_size)
        self.padding = int(padding)
        self.dilation = int(dilation)
        self.weight_a = nn.Parameter(
            torch.empty(self.out_half, self.in_half, self.kernel_size, self.kernel_size)
        )
        self.weight_b = nn.Parameter(
            torch.empty(self.out_half, self.in_half, self.kernel_size, self.kernel_size)
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.out_half))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        fan_in = max(1, 2 * self.in_half * self.kernel_size * self.kernel_size)
        std = math.sqrt(2.0 / fan_in) * 0.5
        nn.init.normal_(self.weight_a, mean=0.0, std=std)
        nn.init.normal_(self.weight_b, mean=0.0, std=std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wa = self.weight_a
        wb = self.weight_b
        wa_f = wa.flip(-1) if self.kernel_size > 1 else wa
        wb_f = wb.flip(-1) if self.kernel_size > 1 else wb
        top = torch.cat([wa, wb], dim=1)
        bot = torch.cat([wb_f, wa_f], dim=1)
        w_reg = torch.cat([top, bot], dim=0).to(dtype=x.dtype)
        b_reg = (
            torch.cat([self.bias, self.bias], dim=0).to(dtype=x.dtype)
            if self.bias is not None
            else None
        )
        return nn_f.conv2d(
            x,
            w_reg,
            b_reg,
            padding=self.padding,
            dilation=self.dilation,
        )


class RegGroupNorm(nn.Module):
    """Exact Z2-equivariant GroupNorm sharing parameters identically across `(x+, x-)`."""

    def __init__(self, num_groups: int, half_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.half_channels = int(half_channels)
        g = int(num_groups)
        while g > 1 and self.half_channels % g != 0:
            g //= 2
        self.norm = nn.GroupNorm(max(1, g), self.half_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, height, width = x.shape
        x_pair = x.reshape(bsz * 2, self.half_channels, height, width)
        return self.norm(x_pair).reshape(bsz, 2 * self.half_channels, height, width)


class RegLayerNorm(nn.Module):
    """Exact Z2-equivariant LayerNorm sharing affine weights identically across `(x+, x-)`."""

    def __init__(self, half_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.half_dim = int(half_dim)
        self.norm = nn.LayerNorm(self.half_dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *prefix, _ = x.shape
        x_pair = x.reshape(*prefix, 2, self.half_dim)
        return self.norm(x_pair).reshape(*prefix, 2 * self.half_dim)
