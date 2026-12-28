"""PatchTST (Nie et al., ICLR 2023) adapted for multivariate quantile forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from fints.config import ModelConfig
from fints.layers import MonotonicQuantileHead, PreNormTransformerEncoderLayer, RevIN
from fints.models.base import ModelSpec


class PatchTST(nn.Module):
    """Channel-independent patched Time-Series Transformer with RevIN & quantile head."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.patch_len = min(cfg.patch_len, spec.lookback)
        self.stride = max(1, min(cfg.patch_stride, self.patch_len))

        # Compute exact number of patches after unfolding (pad last step if needed)
        rem = (spec.lookback - self.patch_len) % self.stride
        self.pad_end = (self.stride - rem) % self.stride
        eff_len = spec.lookback + self.pad_end
        self.n_patches = (eff_len - self.patch_len) // self.stride + 1

        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None
        self.patch_embed = nn.Linear(self.patch_len, cfg.d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, cfg.d_model) * 0.02)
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

        # Compress per-channel patch representation, then fuse across channels
        self.channel_proj = nn.Linear(self.n_patches * cfg.d_model, cfg.d_model)
        self.channel_weights = nn.Parameter(torch.ones(spec.num_features) / spec.num_features)
        self.fuse_proj = nn.Linear(spec.num_features * cfg.d_model, cfg.d_model)

        self.head = MonotonicQuantileHead(
            in_features=cfg.d_model,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        b, _, c = x.shape
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        if self.pad_end > 0:
            x = torch.cat([x, x[:, -1:, :].repeat(1, self.pad_end, 1)], dim=1)

        # Channel-independent patching: (B, C, L_eff) -> (B, C, N_patches, patch_len)
        xc = x.transpose(1, 2)
        patches = xc.unfold(dimension=2, size=self.patch_len, step=self.stride)
        patches = patches.reshape(b * c, self.n_patches, self.patch_len)

        h = self.embed_drop(self.patch_embed(patches) + self.pos_embed)
        for layer in self.encoder:
            h = layer(h)
        h = self.norm(h)

        # Reshape back to (B, C, d_model) and fuse channels cleanly
        ch_repr = self.channel_proj(h.reshape(b * c, -1)).reshape(b, c, -1)
        w = torch.softmax(self.channel_weights, dim=0).view(1, c, 1)
        weighted_sum = (ch_repr * w).sum(dim=1)
        fused = self.fuse_proj(ch_repr.reshape(b, -1)) + weighted_sum
        out = self.head(fused)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out
