"""Reversible Instance Normalization (Kim et al., ICLR 2022) for non-stationary TS."""

from __future__ import annotations

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Per-instance temporal normalization to mitigate financial distribution shift.

    Input shape: (B, L, C). Normalizes each sample independently along the time axis L
    so zero future information ever leaks across samples or batches.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)
        self._last_mean: torch.Tensor | None = None
        self._last_std: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        if mode == "norm":
            mean = x.mean(dim=1, keepdim=True).detach()
            var = x.var(dim=1, keepdim=True, unbiased=False).detach()
            std = torch.sqrt(var + self.eps)
            self._last_mean = mean
            self._last_std = std
            out = (x - mean) / std
            if self.affine:
                out = out * self.affine_weight + self.affine_bias
            return out
        if mode == "denorm":
            if self._last_mean is None or self._last_std is None:
                raise RuntimeError("RevIN.forward(..., mode='norm') must be called before denorm.")
            out = x
            if self.affine:
                out = (out - self.affine_bias) / (self.affine_weight + self.eps)
            return out * self._last_std + self._last_mean
        raise ValueError(f"Unknown RevIN mode: {mode}")

    def denorm_volatility(
        self,
        preds: torch.Tensor,
        target_channel: int = 0,
        min_scale: float = 0.25,
        max_scale: float = 4.0,
    ) -> torch.Tensor:
        """Restore strictly causal local volatility scale to (B, H, Q) return quantiles.

        Crucial for financial time series: normalizing returns at the input removes
        regime scale, while multiplying output quantiles by the window's local target
        return std restores heteroscedastic (GARCH-like) risk intervals without
        breaking quantile monotonicity (since scale > 0).
        """
        if self._last_std is None:
            raise RuntimeError("RevIN.forward(..., mode='norm') must be called first.")
        vol_scale = self._last_std[:, 0, target_channel].clamp(min=min_scale, max=max_scale)
        return preds * vol_scale.view(-1, 1, 1)
