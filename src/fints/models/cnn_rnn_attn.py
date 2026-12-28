"""Modernized Dual-Attention CNN-BiGRU (fixing every defect of the 2020 thesis model).

Fixes applied compared to legacy DualAttention_with_CnnBiGRU.ipynb:
1. RevIN input normalization instead of leaky Min-Max scaling on test data.
2. Multi-scale CausalConv1d (kernel_size=3 & 5) instead of degenerate kernel_size=1.
3. True Scaled Dot-Product Multi-Head Self-Attention (Pre-LN + Residual) instead of
   Permute -> Dense(T, softmax) -> Multiply.
4. cuDNN-native BiGRU (tanh) + LayerNorm instead of non-cuDNN ReLU GRU + BatchNorm.
5. Unbounded MonotonicQuantileHead instead of saturated Dense(1, sigmoid).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fints.config import ModelConfig
from fints.layers import (
    CausalConv1d,
    MonotonicQuantileHead,
    PreNormTransformerEncoderLayer,
    RevIN,
)
from fints.models.base import ModelSpec


class ModernDualAttnCNNBiGRU(nn.Module):
    """Upgraded Dual-Attention Multi-Scale CausalCNN + BiGRU Quantile Forecaster."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        d_model = cfg.d_model
        half_d = d_model // 2

        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        # Multi-scale strictly causal 1D convolutions (receptive fields 3 & 5 days)
        self.conv_k3 = CausalConv1d(spec.num_features, half_d, kernel_size=3)
        self.conv_k5 = CausalConv1d(spec.num_features, d_model - half_d, kernel_size=5)
        self.conv_act = nn.GELU()
        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_drop = nn.Dropout(cfg.dropout)

        # Dual Attention #1: Temporal Multi-Head Self-Attention after CNN
        self.attn_1 = PreNormTransformerEncoderLayer(
            d_model=d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            dropout=cfg.dropout,
        )

        # cuDNN-accelerated BiGRU with LayerNorm (replacing BatchNorm)
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=max(1, cfg.n_layers - 1),
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.n_layers > 2 else 0.0,
        )
        self.rnn_norm = nn.LayerNorm(d_model)
        self.rnn_drop = nn.Dropout(cfg.dropout)

        # Dual Attention #2: Temporal Multi-Head Self-Attention after BiGRU
        self.attn_2 = PreNormTransformerEncoderLayer(
            d_model=d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            dropout=cfg.dropout,
        )

        # Learnable attention pooling + last-step summary
        self.pool_score = nn.Linear(d_model, 1)
        self.head = MonotonicQuantileHead(
            in_features=d_model * 2,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        xt = x.transpose(1, 2)  # (B, C, L)
        c3 = self.conv_k3(xt)
        c5 = self.conv_k5(xt)
        h = torch.cat([c3, c5], dim=1).transpose(1, 2)  # (B, L, d_model)
        h = self.conv_drop(self.conv_norm(self.conv_act(h)))

        # Attention #1
        h = self.attn_1(h)

        # BiGRU with residual + LayerNorm
        rnn_out, _ = self.bigru(h)
        h = self.rnn_norm(h + self.rnn_drop(rnn_out))

        # Attention #2
        h = self.attn_2(h)

        # Combine attention-weighted temporal summary and most recent step
        weights = torch.softmax(self.pool_score(h), dim=1)  # (B, L, 1)
        pooled = (h * weights).sum(dim=1)
        last_step = h[:, -1, :]
        feat = torch.cat([pooled, last_step], dim=-1)
        out = self.head(feat)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out
