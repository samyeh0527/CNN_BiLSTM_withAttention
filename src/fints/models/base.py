"""Shared model specification and non-PyTorch forecaster protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    """Structural dimensions derived from a FeatureBundle and DataConfig."""

    lookback: int
    num_features: int
    endog_indices: tuple[int, ...]
    exog_indices: tuple[int, ...]
    horizons: tuple[int, ...]
    quantiles: tuple[float, ...]

    @property
    def n_horizons(self) -> int:
        return len(self.horizons)

    @property
    def n_quantiles(self) -> int:
        return len(self.quantiles)


@runtime_checkable
class TabularForecaster(Protocol):
    """Interface for non-PyTorch models (Naive, LightGBM) matching (N, H, Q) outputs."""

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "TabularForecaster":
        ...

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return quantile predictions with shape (N, H, Q)."""
        ...
