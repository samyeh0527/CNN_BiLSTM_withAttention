"""Core modern building blocks: CausalConv1d, Pre-LN Attention, MonotonicQuantileHead."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """1D convolution with strictly left-only padding so time t never sees t+1."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class PreNormTransformerEncoderLayer(nn.Module):
    """Pre-LayerNorm Multi-Head Self-Attention + GELU FFN with residual connections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class PreNormCrossAttentionBlock(nn.Module):
    """Pre-LayerNorm Cross-Attention block where endogenous queries attend to exogenous tokens."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        q = self.q_norm(query)
        kv = self.kv_norm(key_value)
        out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        query = query + self.drop(out)
        query = query + self.ffn(self.ffn_norm(query))
        return query


class MonotonicQuantileHead(nn.Module):
    """Unbounded linear quantile head guaranteeing non-crossing quantiles by construction.

    Produces shape (B, H, Q) where q_0 <= q_1 <= ... <= q_{Q-1} everywhere:
    - The central (median) quantile is an unconstrained linear projection (no sigmoid saturation!).
    - Lower quantiles subtract cumulative softplus spreads; upper quantiles add cumulative softplus spreads.
    """

    def __init__(
        self,
        in_features: int,
        n_horizons: int,
        quantiles: tuple[float, ...],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if list(quantiles) != sorted(quantiles):
            raise ValueError(f"quantiles must be sorted ascending, got {quantiles}")
        self.n_horizons = n_horizons
        self.quantiles = quantiles
        self.n_quantiles = len(quantiles)
        self.mid_idx = self.n_quantiles // 2

        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_features, n_horizons * self.n_quantiles)
        self._init_financial_scale()

    def _init_financial_scale(self) -> None:
        """Initialize weights small and spread biases so initial intervals start near +/-3%."""
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        if self.proj.bias is not None:
            with torch.no_grad():
                bias = self.proj.bias.view(self.n_horizons, self.n_quantiles)
                bias.fill_(-3.5)  # softplus(-3.5) ~= 0.030 (~3% return half-width)
                bias[:, self.mid_idx] = 0.0  # median starts at zero expected return

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, in_features)
        raw = self.proj(self.drop(h)).view(-1, self.n_horizons, self.n_quantiles)
        if self.n_quantiles == 1:
            return raw

        center = raw[:, :, self.mid_idx : self.mid_idx + 1]  # (B, H, 1)
        parts: list[torch.Tensor] = []

        # Lower quantiles: strictly <= center via cumulative subtraction of softplus
        if self.mid_idx > 0:
            lower_deltas = F.softplus(raw[:, :, : self.mid_idx])
            # Reverse cumsum so index mid_idx-1 is closest to center, index 0 is lowest
            lower_cum = torch.flip(
                torch.cumsum(torch.flip(lower_deltas, dims=[-1]), dim=-1),
                dims=[-1],
            )
            parts.append(center - lower_cum)

        parts.append(center)

        # Upper quantiles: strictly >= center via cumulative addition of softplus
        if self.mid_idx + 1 < self.n_quantiles:
            upper_deltas = F.softplus(raw[:, :, self.mid_idx + 1 :])
            upper_cum = torch.cumsum(upper_deltas, dim=-1)
            parts.append(center + upper_cum)

        return torch.cat(parts, dim=-1)
