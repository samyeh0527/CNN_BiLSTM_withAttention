"""Strictly proper probabilistic loss functions for multi-horizon financial forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn


class PinballLoss(nn.Module):
    """Multi-horizon, multi-quantile Pinball (Quantile) Loss.

    Expects:
      - preds:  (B, H, Q)
      - target: (B, H)
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        non_crossing_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.quantiles = quantiles
        self.non_crossing_weight = non_crossing_weight
        self.register_buffer(
            "q_tensor",
            torch.tensor(quantiles, dtype=torch.float32).view(1, 1, -1),
        )

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # target: (B, H) -> (B, H, 1)
        errors = target.unsqueeze(-1) - preds
        loss = torch.maximum(self.q_tensor * errors, (self.q_tensor - 1.0) * errors)
        total = loss.mean()

        if self.non_crossing_weight > 0.0 and preds.shape[-1] > 1:
            diffs = preds[:, :, :-1] - preds[:, :, 1:]
            crossing_penalty = torch.relu(diffs).mean()
            total = total + self.non_crossing_weight * crossing_penalty
        return total
