"""Modern LSTM evolution family: ClassicBiLSTM, minLSTM (2024), and xLSTM (NeurIPS 2024).

Directly addresses the intrinsic limitations of 1997 LSTM cells:
1. ClassicBiLSTM: Standard BiLSTM with Jozefowicz forget-gate bias=+1.0, LayerNorm,
   RevIN volatility scaling, and MonotonicQuantileHead (controlled baseline).
2. minLSTM (Feng et al., 2024 - "Were RNNs All We Needed?"):
   Removes hidden-state dependency from gates, uses normalized convex gates (f' + i' = 1),
   and computes the exact recurrence in parallel via log-space cumulative sums —
   dramatically reducing parameters and overfitting on low-SNR financial data.
3. xLSTM (Beck et al., NeurIPS 2024 - Sepp Hochreiter's official LSTM successor):
   Combines mLSTM (Matrix Memory C_t in R^{d x d} with parallel covariance update &
   exponential gating) and sLSTM (Scalar Memory with stabilized exponential gating &
   head-wise recurrent memory mixing) + causal Conv1d + RevIN volatility scaling.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fints.config import ModelConfig
from fints.layers import CausalConv1d, MonotonicQuantileHead, RevIN
from fints.models.base import ModelSpec


# ---------------------------------------------------------------------------
# 1. Classic BiLSTM (properly engineered control baseline)
# ---------------------------------------------------------------------------


class ClassicBiLSTM(nn.Module):
    """Standard BiLSTM with forget-gate bias=+1, LayerNorm, and Reversible Vol-RevIN."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        self.in_proj = nn.Linear(spec.num_features, cfg.d_model)
        self.in_norm = nn.LayerNorm(cfg.d_model)
        self.lstm = nn.LSTM(
            input_size=cfg.d_model,
            hidden_size=cfg.d_model // 2,
            num_layers=cfg.n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.n_layers > 1 else 0.0,
        )
        self._init_forget_gate_bias(bias_value=1.0)

        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.pool_score = nn.Linear(cfg.d_model, 1)
        self.head = MonotonicQuantileHead(
            in_features=cfg.d_model * 2,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def _init_forget_gate_bias(self, bias_value: float = 1.0) -> None:
        """Initialize LSTM forget gate biases to +1.0 (Jozefowicz et al., 2015)."""
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                n = param.numel()
                # PyTorch LSTM gate order: (input, forget, cell, output)
                with torch.no_grad():
                    param[n // 4 : n // 2].fill_(bias_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin(x, mode="norm")
        h = self.in_norm(self.in_proj(x))
        rnn_out, _ = self.lstm(h)
        h = self.out_norm(h + self.drop(rnn_out))

        weights = torch.softmax(self.pool_score(h), dim=1)
        pooled = (h * weights).sum(dim=1)
        feat = torch.cat([pooled, h[:, -1, :]], dim=-1)
        out = self.head(feat)
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out


# ---------------------------------------------------------------------------
# 2. minLSTM (Feng et al., 2024) — Parallelized Minimal Gated Recurrence
# ---------------------------------------------------------------------------


class MinLSTMLayer(nn.Module):
    """Exact parallelized minLSTM recurrence: h_t = f'_t * h_{t-1} + i'_t * h_tilde_t.

    Because gates depend ONLY on x_t (no h_{t-1}) and f'_t in (0, 1), log(f'_t) <= 0,
    so the causal log-prefix decay matrix M[t, s] = exp(P_t - P_s) is strictly in (0, 1]
    and never overflows — yielding bit-exact equivalence to sequential recurrence on GPU.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.proj_f = nn.Linear(d_model, d_model)
        self.proj_i = nn.Linear(d_model, d_model)
        self.proj_h = nn.Linear(d_model, d_model)
        # Positive forget bias encourages longer memory retention at initialization
        nn.init.constant_(self.proj_f.bias, 1.0)

    def forward(self, x: torch.Tensor, sequential: bool = False) -> torch.Tensor:
        # x: (B, L, D)
        b, seq_len, d = x.shape
        f = torch.sigmoid(self.proj_f(x))
        i = torch.sigmoid(self.proj_i(x))
        denom = f + i + self.eps
        f_prime = f / denom  # (B, L, D) in (0, 1)
        i_prime = i / denom  # (B, L, D) in (0, 1)
        h_tilde = self.proj_h(x)  # (B, L, D), unrestricted real values
        b_term = i_prime * h_tilde

        if sequential:
            h_prev = torch.zeros(b, d, device=x.device, dtype=x.dtype)
            outs = []
            for t in range(seq_len):
                h_prev = f_prime[:, t, :] * h_prev + b_term[:, t, :]
                outs.append(h_prev)
            return torch.stack(outs, dim=1)

        # Parallel exact causal prefix scan via log-space cumulative sum (safe: log_f <= 0)
        log_f = torch.log(f_prime.clamp(min=self.eps))  # (B, L, D) <= 0
        cum_log_f = torch.cumsum(log_f, dim=1)  # (B, L, D)
        # diff[b, t, s, d] = cum_log_f[b, t, d] - cum_log_f[b, s, d] <= 0 for t >= s
        diff = cum_log_f.unsqueeze(2) - cum_log_f.unsqueeze(1)  # (B, L, L, D)
        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
        ).view(1, seq_len, seq_len, 1)
        decay = torch.where(causal_mask, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))
        # h_t = sum_{s <= t} decay[t, s] * b_term[s]
        return torch.einsum("btsd,bsd->btd", decay, b_term)


class _MinLSTMBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.min_lstm = MinLSTMLayer(d_model)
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
        x = x + self.drop1(self.min_lstm(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x


class MinLSTMForecaster(nn.Module):
    """Minimal parallelized LSTM stack with Reversible Volatility-Scaled RevIN."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        self.in_proj = nn.Linear(spec.num_features, cfg.d_model)
        self.blocks = nn.ModuleList(
            [_MinLSTMBlock(cfg.d_model, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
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
# 3. xLSTM (Beck et al., NeurIPS 2024) — sLSTM + mLSTM Hybrid Architecture
# ---------------------------------------------------------------------------


class sLSTMBlock(nn.Module):
    """Scalar LSTM with Stabilized Exponential Gating & Multi-Head Memory Mixing.

    Implements Beck et al. (NeurIPS 2024) Section 2.2:
      m_t = max(f_tilde_t + m_{t-1}, i_tilde_t)
      i_t = exp(i_tilde_t - m_t),  f_t = exp(f_tilde_t + m_{t-1} - m_t)
      c_t = f_t * c_{t-1} + i_t * z_t
      n_t = f_t * n_{t-1} + i_t
      h_t = o_t * (c_t / max(|n_t|, 1.0))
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

        # Input projections for (z, i, f, o)
        self.w_z = nn.Linear(d_model, d_model)
        self.w_i = nn.Linear(d_model, d_model)
        self.w_f = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        nn.init.constant_(self.w_f.bias, 1.5)  # encourage memory retention

        # Block-diagonal per-head recurrent memory mixing matrices R in R^{H x d_h x d_h}
        scale = 1.0 / math.sqrt(self.head_dim)
        self.r_z = nn.Parameter(torch.randn(n_heads, self.head_dim, self.head_dim) * scale * 0.5)
        self.r_i = nn.Parameter(torch.randn(n_heads, self.head_dim, self.head_dim) * scale * 0.2)
        self.r_f = nn.Parameter(torch.randn(n_heads, self.head_dim, self.head_dim) * scale * 0.2)
        self.r_o = nn.Parameter(torch.randn(n_heads, self.head_dim, self.head_dim) * scale * 0.2)

        self.group_norm = nn.GroupNorm(num_groups=n_heads, num_channels=d_model)
        self.drop1 = nn.Dropout(dropout)

        # Gated FFN (SwiGLU-style)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_up = nn.Linear(d_model, d_ff * 2)
        self.ffn_down = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def _head_mix(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        # h: (B, H, d_h), r: (H, d_h, d_h) -> (B, H, d_h)
        return torch.einsum("bhi,hij->bhj", h, r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        x_norm = self.norm1(x)
        x_conv = self.conv_act(self.causal_conv(x_norm.transpose(1, 2)).transpose(1, 2))

        # Per-head input pre-activations: (B, L, H, d_h)
        z_in = self.w_z(x_norm).view(b, seq_len, self.n_heads, self.head_dim)
        o_in = self.w_o(x_norm).view(b, seq_len, self.n_heads, self.head_dim)
        i_in = self.w_i(x_conv).view(b, seq_len, self.n_heads, self.head_dim)
        f_in = self.w_f(x_conv).view(b, seq_len, self.n_heads, self.head_dim)

        c = torch.zeros(b, self.n_heads, self.head_dim, device=x.device, dtype=x.dtype)
        n = torch.ones(b, self.n_heads, self.head_dim, device=x.device, dtype=x.dtype)
        m = torch.zeros(b, self.n_heads, self.head_dim, device=x.device, dtype=x.dtype)
        h = torch.zeros(b, self.n_heads, self.head_dim, device=x.device, dtype=x.dtype)

        hs = []
        for t in range(seq_len):
            z_t = torch.tanh(z_in[:, t] + self._head_mix(h, self.r_z))
            i_tilde = (i_in[:, t] + self._head_mix(h, self.r_i)).clamp(-10.0, 10.0)
            f_tilde = (f_in[:, t] + self._head_mix(h, self.r_f)).clamp(-10.0, 10.0)
            o_t = torch.sigmoid(o_in[:, t] + self._head_mix(h, self.r_o))

            # Log-domain stabilizer m_t prevents exponential gate overflow
            m_new = torch.maximum(f_tilde + m, i_tilde)
            i_t = torch.exp(i_tilde - m_new)
            f_t = torch.exp(f_tilde + m - m_new)

            c = f_t * c + i_t * z_t
            n = f_t * n + i_t
            h = o_t * (c / torch.clamp(n.abs(), min=1.0))
            m = m_new
            hs.append(h.reshape(b, d))

        h_seq = torch.stack(hs, dim=1)  # (B, L, D)
        h_seq = self.group_norm(h_seq.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop1(h_seq)

        # SwiGLU FFN
        u, v = self.ffn_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop2(self.ffn_down(F.silu(u) * v))
        return x


class mLSTMBlock(nn.Module):
    """Matrix Memory LSTM with Parallel Covariance Update & Stabilized Exponential Gating.

    Implements Beck et al. (NeurIPS 2024) Section 2.3:
      Recurrent form:
        C_t = f_t * C_{t-1} + i_t * (v_t @ k_t^T)   [Matrix Memory in R^{d_h x d_h}]
        n_t = f_t * n_{t-1} + i_t * k_t
        h_t = o_t * (C_t @ q_t) / max(|n_t^T @ q_t|, 1.0)
      Parallel form (exact mathematical dual, O(L^2) over short lookback L=32):
        Computes all steps simultaneously on GPU with log-domain stabilization.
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
        self.o_proj = nn.Linear(d_model, d_model)

        # Scalar-per-head exponential input & forget log-gates
        self.i_gate = nn.Linear(d_model, n_heads)
        self.f_gate = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.f_gate.bias, 2.0)  # bias towards retaining matrix memory

        self.group_norm = nn.GroupNorm(num_groups=n_heads, num_channels=d_model)
        self.skip_scale = nn.Parameter(torch.ones(d_model) * 0.1)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_up = nn.Linear(d_model, d_ff * 2)
        self.ffn_down = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def _mlstm_core(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        i_tilde: torch.Tensor,
        f_log: torch.Tensor,
        sequential: bool = False,
    ) -> torch.Tensor:
        """Core mLSTM matrix memory retrieval supporting both parallel & sequential modes.

        Shapes:
          q, k, v: (B, H, L, d_h)
          i_tilde, f_log: (B, H, L)
        """
        b, h, seq_len, dh = q.shape
        k_scaled = k / math.sqrt(dh)

        if sequential:
            c_mat = torch.zeros(b, h, dh, dh, device=q.device, dtype=q.dtype)
            n_vec = torch.zeros(b, h, dh, device=q.device, dtype=q.dtype)
            m_val = torch.full((b, h, 1), -1e9, device=q.device, dtype=q.dtype)
            outs = []
            for t in range(seq_len):
                i_t_log = i_tilde[:, :, t : t + 1]  # (B, H, 1)
                f_t_log = f_log[:, :, t : t + 1]
                m_new = torch.maximum(f_t_log + m_val, i_t_log)
                i_t = torch.exp(i_t_log - m_new)
                f_t = torch.exp(f_t_log + m_val - m_new)

                vt = v[:, :, t, :]  # (B, H, dh)
                kt = k_scaled[:, :, t, :]
                qt = q[:, :, t, :]
                c_mat = f_t.unsqueeze(-1) * c_mat + i_t.unsqueeze(-1) * torch.einsum(
                    "bhi,bhj->bhij", vt, kt
                )
                n_vec = f_t * n_vec + i_t * kt

                num = torch.einsum("bhij,bhj->bhi", c_mat, qt)
                den_raw = torch.einsum("bhi,bhi->bh", n_vec, qt).unsqueeze(-1).abs()
                den = torch.maximum(den_raw, torch.exp(-m_new)) + 1e-6
                outs.append(num / den)
                m_val = m_new
            return torch.stack(outs, dim=2)  # (B, H, L, dh)

        # Parallel exact dual formulation (Beck et al., NeurIPS 2024 Eq. 25-30)
        cum_f = torch.cumsum(f_log, dim=-1)  # (B, H, L)
        # log_D[t, s] = (cum_f[t] - cum_f[s]) + i_tilde[s] for t >= s
        log_d = cum_f.unsqueeze(-1) - cum_f.unsqueeze(-2) + i_tilde.unsqueeze(-2)
        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool)
        ).view(1, 1, seq_len, seq_len)
        log_d = log_d.masked_fill(~causal_mask, float("-inf"))

        m_row = log_d.max(dim=-1, keepdim=True).values  # (B, H, L, 1)
        d_tilde = torch.exp((log_d - m_row).clamp(max=0.0))  # (B, H, L, L) in [0, 1]

        qk = torch.matmul(q, k_scaled.transpose(-1, -2))  # (B, H, L, L)
        c_weights = qk * d_tilde  # (B, H, L, L)
        num = torch.matmul(c_weights, v)  # (B, H, L, dh)
        den = torch.maximum(c_weights.sum(dim=-1, keepdim=True).abs(), torch.exp(-m_row)) + 1e-6
        return num / den

    def forward(self, x: torch.Tensor, sequential: bool = False) -> torch.Tensor:
        b, seq_len, d = x.shape
        x_norm = self.norm1(x)
        x_conv = self.conv_act(self.causal_conv(x_norm.transpose(1, 2)).transpose(1, 2))

        q = self.q_proj(x_conv).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_conv).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        o = torch.sigmoid(self.o_proj(x_norm))  # (B, L, D)

        i_tilde = self.i_gate(x_conv).transpose(1, 2).clamp(-10.0, 10.0)  # (B, H, L)
        f_log = F.logsigmoid(self.f_gate(x_conv).transpose(1, 2))  # (B, H, L) <= 0

        h_tilde = self._mlstm_core(q, k, v, i_tilde, f_log, sequential=sequential)
        h_tilde = h_tilde.transpose(1, 2).reshape(b, seq_len, d)
        h_tilde = self.group_norm(h_tilde.transpose(1, 2)).transpose(1, 2)
        h_out = o * (h_tilde + self.skip_scale * x_conv)
        x = x + self.drop1(h_out)

        u, gate = self.ffn_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop2(self.ffn_down(F.silu(u) * gate))
        return x


class xLSTMForecaster(nn.Module):
    """xLSTM (mLSTM + sLSTM) Quantile Forecaster with Reversible Volatility-Scaled RevIN."""

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None

        self.in_proj = nn.Linear(spec.num_features, cfg.d_model)
        # Interleave mLSTM (matrix memory, parallel) and sLSTM (exponential scalar mixing)
        blocks: list[nn.Module] = []
        for idx in range(cfg.n_layers):
            if idx % 2 == 0:
                blocks.append(mLSTMBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout))
            else:
                blocks.append(sLSTMBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout))
        self.blocks = nn.ModuleList(blocks)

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
