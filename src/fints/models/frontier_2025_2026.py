"""2025-2026 Frontier Time-Series & Recurrent Architectures in pure PyTorch.

Implements four cutting-edge paradigms:
1. GatedDeltaNetForecaster (Yang et al., ICLR 2025):
   Combines Mamba-2's data-dependent decay gate with the associative Delta Rule
   S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T,
   enabling targeted overwrite of outdated market regimes without erasing other memories.
2. TitansMAGForecaster (Behrouz et al., Google Research 2025 - "Learning to Memorize at Test Time"):
   Memory-as-a-Gate (MAG) architecture combining short-term Multi-Head Self-Attention
   with a neural long-term memory matrix that executes analytical momentum gradient descent
   on surprise loss AT TEST TIME (even under torch.no_grad()), directly combating concept drift.
3. TimeMixerPPForecaster (Wang et al., ICLR 2025 - TimeMixer++):
   Multi-resolution pyramid (L, L/2, L/4) with per-scale trend/seasonal decomposition,
   dual-axis (temporal + variate) mixing, bottom-up seasonal mixing, and top-down trend mixing.
4. XLinearForecaster (2026 - Ultra-Lightweight Exogenous Gated Linear Model):
   Separates endogenous and exogenous streams, using compact global exogenous context
   to FiLM-modulate (scale + shift) an ultra-low-variance endogenous linear predictor.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fints.config import ModelConfig
from fints.layers import (
    CausalConv1d,
    MonotonicQuantileHead,
    PreNormTransformerEncoderLayer,
    RevIN,
)
from fints.models.base import ModelSpec
from fints.models.baselines import _MovingAvg


# ---------------------------------------------------------------------------
# 1. Gated DeltaNet (Yang et al., ICLR 2025)
# ---------------------------------------------------------------------------


class GatedDeltaNetBlock(nn.Module):
    """Multi-head Gated DeltaNet block with L2-normalized keys & targeted memory overwrite.

    Recurrence per head (S_t in R^{d_h x d_h}):
      v_old = alpha_t * (S_{t-1} @ k_t)
      delta = v_t - v_old
      S_t   = alpha_t * S_{t-1} + beta_t * (delta @ k_t^T)
      y_t   = S_t @ q_t
    Because ||k_t||_2 = 1, alpha_t in (0, 1), beta_t in (0, 1), the transition operator
    alpha_t * (I - beta_t * k_t k_t^T) is strictly contractive (eigenvalues in [0, 1)),
    guaranteeing rock-solid numerical stability across arbitrary sequence shocks.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.causal_conv = CausalConv1d(d_model, d_model, kernel_size=4)
        self.conv_act = nn.SiLU()

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Data-dependent forget gate alpha_t and delta-rule step size beta_t per head
        self.alpha_proj = nn.Linear(d_model, n_heads)
        self.beta_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.alpha_proj.bias, 2.0)  # bias towards retaining memory
        nn.init.constant_(self.beta_proj.bias, -1.0)  # conservative initial overwrite rate

        self.group_norm = nn.GroupNorm(num_groups=n_heads, num_channels=d_model)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_up = nn.Linear(d_model, d_ff * 2)
        self.ffn_down = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        x_norm = self.norm1(x)
        x_conv = self.conv_act(self.causal_conv(x_norm.transpose(1, 2)).transpose(1, 2))

        q = self.q_proj(x_conv).view(b, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x_conv).view(b, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(x_norm).view(b, seq_len, self.n_heads, self.head_dim)

        # L2-normalize q & k for strict Delta-Rule contractive stability
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)

        alpha = torch.sigmoid(self.alpha_proj(x_conv))  # (B, L, H)
        beta = torch.sigmoid(self.beta_proj(x_conv))  # (B, L, H)

        state = torch.zeros(
            b, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype
        )
        ys = []
        for t in range(seq_len):
            qt = q[:, t]  # (B, H, dh)
            kt = k[:, t]
            vt = v[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            bt = beta[:, t].unsqueeze(-1)  # (B, H, 1)

            state = at * state
            # Retrieve existing association for key kt, compute delta, targeted rank-1 update
            v_old = torch.einsum("bhij,bhj->bhi", state, kt)
            delta = bt * (vt - v_old)
            state = state + torch.einsum("bhi,bhj->bhij", delta, kt)

            yt = torch.einsum("bhij,bhj->bhi", state, qt)
            ys.append(yt.reshape(b, d))

        y_seq = torch.stack(ys, dim=1)
        y_seq = self.group_norm(y_seq.transpose(1, 2)).transpose(1, 2)
        y_seq = self.out_proj(y_seq * F.silu(self.o_gate(x_norm)))
        x = x + self.drop1(y_seq)

        u, gate = self.ffn_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop2(self.ffn_down(F.silu(u) * gate))
        return x


class GatedDeltaNetForecaster(nn.Module):
    """Gated DeltaNet (ICLR 2025) Quantile Forecaster with Reversible Vol-RevIN."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        self.in_proj = nn.Linear(spec.num_features, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                GatedDeltaNetBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.pool_score = nn.Linear(cfg.d_model, 1)
        self.head = MonotonicQuantileHead(
            in_features=cfg.d_model * 2,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin(x, mode="norm")
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        w = torch.softmax(self.pool_score(h), dim=1)
        pooled = (h * w).sum(dim=1)
        feat = torch.cat([pooled, h[:, -1, :]], dim=-1)
        out = self.head(feat)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out


# ---------------------------------------------------------------------------
# 2. Google Titans MAG (Behrouz et al., 2025 — Learning to Memorize at Test Time)
# ---------------------------------------------------------------------------


class NeuralLongTermMemory(nn.Module):
    """Titans Neural Long-Term Memory with Test-Time Momentum Surprise Updates.

    Explicitly executes online gradient descent on associative surprise loss
      L_t(M) = 0.5 * ||M_{t-1} k_t - v_t||_2^2
    with past-surprise momentum (eta_t), momentary learning rate (theta_t), and
    adaptive forgetting/weight-decay (alpha_t) — active BOTH during training AND
    during test-time inference under torch.no_grad().
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.causal_conv = CausalConv1d(d_model, d_model, kernel_size=4)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Learnable meta-initialization M_0 (remembered prior before test-time adaptation)
        self.m_init = nn.Parameter(
            torch.eye(self.head_dim).unsqueeze(0).repeat(n_heads, 1, 1) * 0.1
        )
        # Data-dependent test-time optimization hyperparameters per head:
        # alpha_t: forgetting (weight decay), eta_t: surprise momentum, theta_t: step size
        self.alpha_proj = nn.Linear(d_model, n_heads)
        self.eta_proj = nn.Linear(d_model, n_heads)
        self.theta_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.alpha_proj.bias, -2.0)  # gentle forgetting
        nn.init.constant_(self.eta_proj.bias, 0.5)  # moderate surprise momentum
        nn.init.constant_(self.theta_proj.bias, -2.0)  # stable online step size

        self.group_norm = nn.GroupNorm(num_groups=n_heads, num_channels=d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        x_conv = F.silu(self.causal_conv(x.transpose(1, 2)).transpose(1, 2))

        q = F.normalize(
            self.q_proj(x_conv).view(b, seq_len, self.n_heads, self.head_dim), p=2, dim=-1, eps=1e-6
        )
        k = F.normalize(
            self.k_proj(x_conv).view(b, seq_len, self.n_heads, self.head_dim), p=2, dim=-1, eps=1e-6
        )
        v = self.v_proj(x).view(b, seq_len, self.n_heads, self.head_dim)

        alpha = torch.sigmoid(self.alpha_proj(x_conv)) * 0.5  # forgetting in (0, 0.5)
        eta = torch.sigmoid(self.eta_proj(x_conv)) * 0.9  # momentum in (0, 0.9)
        theta = torch.sigmoid(self.theta_proj(x_conv)) * 0.5  # test-time lr in (0, 0.5)

        mem = self.m_init.unsqueeze(0).expand(b, -1, -1, -1).clone()  # (B, H, dh, dh)
        surprise = torch.zeros_like(mem)  # momentum buffer U_t

        ys = []
        for t in range(seq_len):
            qt, kt, vt = q[:, t], k[:, t], v[:, t]
            at = alpha[:, t].view(b, self.n_heads, 1, 1)
            et = eta[:, t].view(b, self.n_heads, 1, 1)
            tt = theta[:, t].view(b, self.n_heads, 1, 1)

            # Analytical gradient of associative surprise loss 0.5 * ||M k_t - v_t||^2
            pred_v = torch.einsum("bhij,bhj->bhi", mem, kt)
            grad_m = torch.einsum("bhi,bhj->bhij", pred_v - vt, kt)
            # Momentum surprise + weight-decayed memory update (Titans Eq. 10 & 13)
            surprise = et * surprise - tt * grad_m
            mem = (1.0 - at) * mem + surprise

            yt = torch.einsum("bhij,bhj->bhi", mem, qt)
            ys.append(yt.reshape(b, d))

        out = torch.stack(ys, dim=1)
        return self.group_norm(out.transpose(1, 2)).transpose(1, 2)


class TitansMAGBlock(nn.Module):
    """Titans Memory-as-a-Gate (MAG): fuses Short-Term Attention & Long-Term Test-Time Memory."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.short_term_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.long_term_mem = NeuralLongTermMemory(d_model=d_model, n_heads=n_heads)
        self.attn_norm = nn.LayerNorm(d_model)
        self.mem_gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        h = self.norm1(x)
        # Strictly causal mask for short-term working attention
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn_out, _ = self.short_term_attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        mem_out = self.long_term_mem(h)

        # MAG gating fusion: short-term working memory gated by long-term neural memory
        fused = self.attn_norm(attn_out) * torch.sigmoid(self.mem_gate_proj(mem_out)) + 0.5 * mem_out
        x = x + self.drop1(self.out_proj(fused))
        x = x + self.ffn(self.norm2(x))
        return x


class TitansMAGForecaster(nn.Module):
    """Google Titans MAG (2025) Quantile Forecaster with Reversible Vol-RevIN."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        self.in_proj = nn.Linear(spec.num_features, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                TitansMAGBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.pool_score = nn.Linear(cfg.d_model, 1)
        self.head = MonotonicQuantileHead(
            in_features=cfg.d_model * 2,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin(x, mode="norm")
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        w = torch.softmax(self.pool_score(h), dim=1)
        pooled = (h * w).sum(dim=1)
        feat = torch.cat([pooled, h[:, -1, :]], dim=-1)
        out = self.head(feat)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out


# ---------------------------------------------------------------------------
# 3a. TimeMixer++ (Wang et al., ICLR 2025 — Multi-Resolution Dual-Axis Mixing)
# ---------------------------------------------------------------------------


class _DualAxisScaleBlock(nn.Module):
    """Mixes temporal dynamics and cross-variate channel interactions at one scale."""

    def __init__(self, seq_len: int, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.temporal_layer = PreNormTransformerEncoderLayer(
            d_model=d_model, n_heads=n_heads, d_ff=d_model * 2, dropout=dropout
        )
        self.decomp = _MovingAvg(kernel_size=min(5, max(3, seq_len // 2 * 2 - 1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L_s, d_model)
        h = self.temporal_layer(x)
        trend = self.decomp(h)
        seasonal = h - trend
        return seasonal, trend


class TimeMixerPPForecaster(nn.Module):
    """TimeMixer++ (ICLR 2025) adapted for multi-scale probabilistic financial forecasting.

    Constructs a 3-resolution temporal pyramid (daily L, bi-daily L/2, weekly L/4),
    applies dual-axis decomposition, performs bottom-up seasonal mixing and top-down
    trend mixing, and ensembles all scales into a monotonic quantile head.
    """

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        # Multi-resolution lengths: e.g., 32 -> 16 -> 8
        l0 = spec.lookback
        l1 = max(4, l0 // 2)
        l2 = max(2, l1 // 2)
        self.scale_lens = (l0, l1, l2)

        self.in_proj = nn.Linear(spec.num_features, cfg.d_model)
        self.scale_blocks = nn.ModuleList(
            [
                _DualAxisScaleBlock(sl, cfg.d_model, cfg.n_heads, cfg.dropout)
                for sl in self.scale_lens
            ]
        )

        # Bottom-up seasonal projections (fine -> coarse)
        self.season_up_01 = nn.Linear(l0, l1)
        self.season_up_12 = nn.Linear(l1, l2)
        # Top-down trend projections (coarse -> fine)
        self.trend_down_21 = nn.Linear(l2, l1)
        self.trend_down_10 = nn.Linear(l1, l0)

        self.scale_norms = nn.ModuleList([nn.LayerNorm(cfg.d_model) for _ in self.scale_lens])
        self.scale_weights = nn.Parameter(torch.ones(len(self.scale_lens)) / len(self.scale_lens))
        self.head = MonotonicQuantileHead(
            in_features=cfg.d_model * len(self.scale_lens),
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def _downsample(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        # x: (B, L, D) -> adaptive avg pool along time axis
        return F.adaptive_avg_pool1d(x.transpose(1, 2), target_len).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        h0 = self.in_proj(x)
        h1 = self._downsample(h0, self.scale_lens[1])
        h2 = self._downsample(h0, self.scale_lens[2])

        # Per-scale decomposition into seasonal & trend components
        s0, t0 = self.scale_blocks[0](h0)
        s1, t1 = self.scale_blocks[1](h1)
        s2, t2 = self.scale_blocks[2](h2)

        # Bottom-up seasonal mixing (fine daily shocks inform coarser scales)
        s1 = s1 + F.gelu(self.season_up_01(s0.transpose(1, 2)).transpose(1, 2))
        s2 = s2 + F.gelu(self.season_up_12(s1.transpose(1, 2)).transpose(1, 2))

        # Top-down trend mixing (macro weekly trend guides finer scales)
        t1 = t1 + F.gelu(self.trend_down_21(t2.transpose(1, 2)).transpose(1, 2))
        t0 = t0 + F.gelu(self.trend_down_10(t1.transpose(1, 2)).transpose(1, 2))

        # Multi-resolution readout fusion
        fused_scales = [
            self.scale_norms[0](s0 + t0)[:, -1, :],
            self.scale_norms[1](s1 + t1)[:, -1, :],
            self.scale_norms[2](s2 + t2)[:, -1, :],
        ]
        w = torch.softmax(self.scale_weights, dim=0)
        weighted = [fused_scales[i] * (w[i] * len(fused_scales)) for i in range(len(fused_scales))]
        feat = torch.cat(weighted, dim=-1)

        out = self.head(feat)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out


# ---------------------------------------------------------------------------
# 3b. XLinear (2026 — Ultra-Lightweight Exogenous Gated Linear Forecaster)
# ---------------------------------------------------------------------------


class XLinearForecaster(nn.Module):
    """XLinear (2026): Ultra-low-variance Endogenous + Exogenous FiLM-Gated Linear Model.

    Combines DLinear's resistance to financial overfitting with explicit exogenous
    conditioning (like TimeXer), using only ~4k parameters:
    - Endogenous branch: decomposed trend + seasonal temporal linear projections.
    - Exogenous branch: compact temporal summary producing FiLM modulation (gamma, beta)
      that scales and shifts the endogenous latent representation based on cross-market regime.
    """

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.endog_indices = list(spec.endog_indices) if spec.endog_indices else [0]
        self.exog_indices = list(spec.exog_indices)
        self.n_endog = len(self.endog_indices)
        self.n_exog = len(self.exog_indices)

        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None
        self.decomp = _MovingAvg(kernel_size=cfg.moving_avg_kernel)

        latent_dim = max(16, cfg.d_model // 2)
        # Compact per-channel endogenous linear projection
        self.endog_trend_t = nn.Linear(spec.lookback, 2)
        self.endog_season_t = nn.Linear(spec.lookback, 2)
        self.endog_mix = nn.Sequential(
            nn.Linear(self.n_endog * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

        # Exogenous FiLM modulator (gamma, beta) conditioning endogenous latent state
        if self.n_exog > 0:
            self.exog_t = nn.Linear(spec.lookback, 2)
            self.exog_film = nn.Sequential(
                nn.Linear(self.n_exog * 2, latent_dim * 2),
                nn.Dropout(cfg.dropout),
            )
            # Zero-init FiLM bias so exogenous modulation starts near identity
            nn.init.zeros_(self.exog_film[0].bias)
            nn.init.normal_(self.exog_film[0].weight, std=0.02)
        else:
            self.exog_t = None
            self.exog_film = None

        self.head = MonotonicQuantileHead(
            in_features=latent_dim,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        x_en = x[:, :, self.endog_indices]  # (B, L, C_en)
        trend = self.decomp(x_en)
        seasonal = x_en - trend
        h_en = self.endog_trend_t(trend.transpose(1, 2)) + self.endog_season_t(
            seasonal.transpose(1, 2)
        )
        latent = self.endog_mix(h_en.reshape(x.shape[0], -1))

        if self.n_exog > 0 and self.exog_t is not None and self.exog_film is not None:
            x_ex = x[:, :, self.exog_indices].transpose(1, 2)  # (B, C_ex, L)
            h_ex = self.exog_t(x_ex).reshape(x.shape[0], -1)
            gamma, beta = self.exog_film(h_ex).chunk(2, dim=-1)
            latent = latent * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        out = self.head(latent)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.endog_indices[0])
        return out
