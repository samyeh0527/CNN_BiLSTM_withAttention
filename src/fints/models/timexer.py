"""TimeXer (Wang et al., NeurIPS 2024) for Endogenous + Exogenous Time-Series Forecasting.

Directly addresses the core research question of this repository (predicting a target
asset like Crude Oil or a target Stock using external variables like Gold / macro / sector):
- Endogenous series are patched into temporal tokens + a learnable [Global] token.
- Intra-series Self-Attention models temporal dynamics of the target asset.
- Exogenous series are embedded as variate-level tokens (inverted tokenization).
- Cross-Attention lets the endogenous [Global] token attend directly to exogenous variates,
  automatically learning lead-lag cross-market effects without manual Gold_lag CSV files.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fints.config import ModelConfig
from fints.layers import (
    MonotonicQuantileHead,
    PreNormCrossAttentionBlock,
    PreNormTransformerEncoderLayer,
    RevIN,
)
from fints.models.base import ModelSpec


class TimeXer(nn.Module):
    """TimeXer architecture fusing endogenous temporal patches with exogenous variates."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.endog_indices = list(spec.endog_indices) if spec.endog_indices else [0]
        self.exog_indices = list(spec.exog_indices)
        self.n_endog = len(self.endog_indices)
        self.n_exog = len(self.exog_indices)

        self.patch_len = min(cfg.patch_len, spec.lookback)
        self.stride = max(1, min(cfg.patch_stride, self.patch_len))
        rem = (spec.lookback - self.patch_len) % self.stride
        self.pad_end = (self.stride - rem) % self.stride
        eff_len = spec.lookback + self.pad_end
        self.n_patches = (eff_len - self.patch_len) // self.stride + 1

        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        # Endogenous patch embedding (combines all endogenous features inside each patch)
        self.endog_patch_embed = nn.Linear(self.patch_len * self.n_endog, cfg.d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, cfg.d_model) * 0.02)
        self.global_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.embed_drop = nn.Dropout(cfg.dropout)

        # Exogenous variate-level embedding (each exogenous feature's entire lookback -> 1 token)
        if self.n_exog > 0:
            self.exog_variate_embed = nn.Linear(spec.lookback, cfg.d_model)
            self.exog_id_embed = nn.Parameter(
                torch.randn(1, self.n_exog, cfg.d_model) * 0.02
            )
        else:
            self.exog_variate_embed = None
            self.exog_id_embed = None

        # Alternating endogenous Self-Attention & Endog<-Exog Cross-Attention layers
        self.self_attn_layers = nn.ModuleList(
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
        self.cross_attn_layers = (
            nn.ModuleList(
                [
                    PreNormCrossAttentionBlock(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_ff=cfg.d_ff,
                        dropout=cfg.dropout,
                    )
                    for _ in range(cfg.n_layers)
                ]
            )
            if self.n_exog > 0
            else None
        )

        self.norm = nn.LayerNorm(cfg.d_model)
        self.patch_pool = nn.Linear(cfg.d_model, 1)
        self.head = MonotonicQuantileHead(
            in_features=cfg.d_model * 2,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        b = x.shape[0]
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        # 1. Endogenous temporal patching -> (B, N_patches, patch_len * n_endog)
        x_endog = x[:, :, self.endog_indices]  # (B, L, n_endog)
        if self.pad_end > 0:
            x_endog = torch.cat(
                [x_endog, x_endog[:, -1:, :].repeat(1, self.pad_end, 1)], dim=1
            )
        # Unfold along time axis: (B, N_patches, n_endog, patch_len)
        patches = x_endog.unfold(dimension=1, size=self.patch_len, step=self.stride)
        patches = patches.reshape(b, self.n_patches, self.n_endog * self.patch_len)
        patch_tokens = self.endog_patch_embed(patches)

        # Prepend learnable [Global] token to endogenous sequence
        glb = self.global_token.expand(b, -1, -1)
        endog_seq = torch.cat([glb, patch_tokens], dim=1) + self.pos_embed
        endog_seq = self.embed_drop(endog_seq)

        # 2. Exogenous variate tokenization -> (B, n_exog, d_model)
        exog_tokens: torch.Tensor | None = None
        if self.n_exog > 0 and self.exog_variate_embed is not None:
            x_exog = x[:, :, self.exog_indices].transpose(1, 2)  # (B, n_exog, L)
            exog_tokens = self.embed_drop(
                self.exog_variate_embed(x_exog) + self.exog_id_embed
            )

        # 3. Interleaved Intra-Endogenous Self-Attention + Global<-Exogenous Cross-Attention
        for i, self_layer in enumerate(self.self_attn_layers):
            endog_seq = self_layer(endog_seq)
            if exog_tokens is not None and self.cross_attn_layers is not None:
                glb_tok = endog_seq[:, :1, :]
                glb_tok = self.cross_attn_layers[i](glb_tok, exog_tokens)
                endog_seq = torch.cat([glb_tok, endog_seq[:, 1:, :]], dim=1)

        endog_seq = self.norm(endog_seq)
        glb_out = endog_seq[:, 0, :]
        patch_out = endog_seq[:, 1:, :]
        w = torch.softmax(self.patch_pool(patch_out), dim=1)
        pooled_patches = (patch_out * w).sum(dim=1)

        feat = torch.cat([glb_out, pooled_patches], dim=-1)
        out = self.head(feat)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.endog_indices[0])
        return out
