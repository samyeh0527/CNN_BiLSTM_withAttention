"""iTransformer (Liu et al., ICLR 2024) for multivariate financial forecasting.

Inverts the standard Transformer axis: each variate's entire lookback sequence becomes
one token, so Multi-Head Self-Attention explicitly models cross-asset / cross-factor
correlations (e.g., oil returns, volatility, gold returns, rolling spread).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fints.config import ModelConfig
from fints.layers import MonotonicQuantileHead, PreNormTransformerEncoderLayer, RevIN
from fints.models.base import ModelSpec


class iTransformer(nn.Module):
    """Inverted Transformer attending across variates instead of individual timestamps."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        # Embed each variate's entire temporal window L -> d_model
        self.variate_embed = nn.Linear(spec.lookback, cfg.d_model)
        self.variate_id_embed = nn.Parameter(
            torch.randn(1, spec.num_features, cfg.d_model) * 0.02
        )
        self.embed_drop = nn.Dropout(cfg.dropout)

        self.encoder = nn.ModuleList(
            [
                PreNormTransformerEncoderLayer(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)

        # Target-focused readout: primary endogenous token + learned attention over all variates
        self.endog_indices = list(spec.endog_indices) if spec.endog_indices else [0]
        self.var_pool = nn.Linear(cfg.d_model, 1)

        self.head = MonotonicQuantileHead(
            in_features=cfg.d_model * 2,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        # Invert to (B, C, L) -> variate tokens (B, C, d_model)
        tokens = self.variate_embed(x.transpose(1, 2)) + self.variate_id_embed
        tokens = self.embed_drop(tokens)

        for layer in self.encoder:
            tokens = layer(tokens)
        tokens = self.norm(tokens)

        # Primary endogenous summary + global cross-variate attention pooling
        endog_summary = tokens[:, self.endog_indices, :].mean(dim=1)
        weights = torch.softmax(self.var_pool(tokens), dim=1)
        global_summary = (tokens * weights).sum(dim=1)

        feat = torch.cat([endog_summary, global_summary], dim=-1)
        out = self.head(feat)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out
