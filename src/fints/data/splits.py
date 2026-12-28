"""Leak-free scaling, exact-alignment windowing, and Purged Walk-Forward CV."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from fints.data.features import FeatureBundle


class CausalStandardScaler:
    """StandardScaler strictly fitted ONLY on training rows with optional winsorization."""

    def __init__(self, clip_std: float | None = 8.0) -> None:
        self.clip_std = clip_std
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "CausalStandardScaler":
        arr = np.asarray(x, dtype=np.float64)
        self.mean_ = arr.mean(axis=0)
        std = arr.std(axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before transform().")
        z = (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_
        if self.clip_std is not None:
            z = np.clip(z, -self.clip_std, self.clip_std)
        return z.astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


class TimeSeriesWindowDataset(Dataset):
    """Exact-alignment sliding-window PyTorch Dataset.

    For each decision index t in `decision_indices`:
      - Input X = scaled_features[t - lookback + 1 : t + 1]  -> shape (lookback, C)
      - Target Y = targets[t] = [ln(P_{t+h} / P_t) for h in horizons] -> shape (H,)
      - Base price = prices[t]
      - Future target prices = target_prices[t] -> shape (H,)
    """

    def __init__(
        self,
        scaled_features: np.ndarray,
        targets: np.ndarray,
        prices: np.ndarray,
        target_prices: np.ndarray,
        dates: pd.DatetimeIndex,
        decision_indices: np.ndarray,
        lookback: int,
    ) -> None:
        if len(decision_indices) == 0:
            raise ValueError("decision_indices must not be empty.")
        if int(decision_indices.min()) < lookback - 1:
            raise ValueError(
                f"Minimum decision index {decision_indices.min()} < lookback - 1 ({lookback - 1})."
            )
        self.scaled_features = np.asarray(scaled_features, dtype=np.float32)
        self.targets = np.asarray(targets, dtype=np.float32)
        self.prices = np.asarray(prices, dtype=np.float64)
        self.target_prices = np.asarray(target_prices, dtype=np.float64)
        self.dates = dates[decision_indices]
        self.decision_indices = np.asarray(decision_indices, dtype=np.int64)
        self.lookback = int(lookback)

    def __len__(self) -> int:
        return len(self.decision_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = int(self.decision_indices[idx])
        x = self.scaled_features[t - self.lookback + 1 : t + 1]
        y = self.targets[t]
        return torch.from_numpy(x), torch.from_numpy(y)

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        """Materialize full (N, L, C) and (N, H) arrays (useful for GBDT / baselines)."""
        xs = np.stack(
            [self.scaled_features[t - self.lookback + 1 : t + 1] for t in self.decision_indices],
            axis=0,
        )
        ys = self.targets[self.decision_indices]
        return xs, ys

    @property
    def base_prices(self) -> np.ndarray:
        return self.prices[self.decision_indices]

    @property
    def future_prices(self) -> np.ndarray:
        return self.target_prices[self.decision_indices]

    @property
    def y_true(self) -> np.ndarray:
        return self.targets[self.decision_indices]


@dataclass(frozen=True)
class WalkForwardSplit:
    """Index boundaries for a single purged expanding-window walk-forward fold.

    Every split guarantees:
      - Train decision indices <= train_end_idx - 1
      - Train targets only read prices up to (train_end_idx - 1 + max_horizon)
      - A purge_gap >= max_horizon separates Train -> Val and Val -> Test so NO
        training label overlaps any validation/test decision timestamp!
    """

    fold_id: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    scaler_fit_end: int  # exclusive upper bound on raw feature rows used to fit scaler


def build_walk_forward_splits(
    n_rows: int,
    lookback: int,
    n_splits: int = 3,
    min_train_ratio: float = 0.45,
    val_ratio: float = 0.12,
    test_ratio: float = 0.14,
    purge_gap: int = 5,
) -> list[WalkForwardSplit]:
    """Create expanding-window Walk-Forward splits with strict label purging."""
    first_valid = lookback - 1
    usable = n_rows - first_valid
    if usable <= 100:
        raise ValueError(f"Not enough rows ({n_rows}) for lookback={lookback}.")

    val_size = max(30, int(usable * val_ratio))
    test_size = max(30, int(usable * test_ratio))
    min_train_end = first_valid + int(usable * min_train_ratio)

    # Space folds evenly so the final fold's test set reaches the end of the dataset
    max_train_end = n_rows - (val_size + test_size + 2 * purge_gap)
    if max_train_end <= min_train_end:
        raise ValueError(
            "Dataset too short for requested split ratios and purge_gap. "
            f"min_train_end={min_train_end}, max_train_end={max_train_end}"
        )

    if n_splits == 1:
        train_ends = [max_train_end]
    else:
        train_ends = np.linspace(min_train_end, max_train_end, n_splits, dtype=int).tolist()

    splits: list[WalkForwardSplit] = []
    for fold_id, train_end in enumerate(train_ends):
        train_idx = np.arange(first_valid, train_end, dtype=np.int64)
        val_start = train_end + purge_gap
        val_end = val_start + val_size
        val_idx = np.arange(val_start, val_end, dtype=np.int64)

        test_start = val_end + purge_gap
        test_end = min(n_rows, test_start + test_size)
        test_idx = np.arange(test_start, test_end, dtype=np.int64)

        # Scaler is ONLY fit on rows strictly up to the last training decision time!
        splits.append(
            WalkForwardSplit(
                fold_id=fold_id,
                train_indices=train_idx,
                val_indices=val_idx,
                test_indices=test_idx,
                scaler_fit_end=train_end,
            )
        )
    return splits


@dataclass
class FoldData:
    """Ready-to-train datasets and fitted scaler for one Walk-Forward fold."""

    fold_id: int
    scaler: CausalStandardScaler
    train_ds: TimeSeriesWindowDataset
    val_ds: TimeSeriesWindowDataset
    test_ds: TimeSeriesWindowDataset


def prepare_fold_data(
    bundle: FeatureBundle,
    split: WalkForwardSplit,
    lookback: int,
    clip_std: float | None = 8.0,
) -> FoldData:
    """Fit scaler STRICTLY on training prefix and materialize Train/Val/Test Datasets."""
    scaler = CausalStandardScaler(clip_std=clip_std)
    scaler.fit(bundle.features[: split.scaler_fit_end])
    scaled = scaler.transform(bundle.features)

    train_ds = TimeSeriesWindowDataset(
        scaled_features=scaled,
        targets=bundle.targets,
        prices=bundle.prices,
        target_prices=bundle.target_prices,
        dates=bundle.dates,
        decision_indices=split.train_indices,
        lookback=lookback,
    )
    val_ds = TimeSeriesWindowDataset(
        scaled_features=scaled,
        targets=bundle.targets,
        prices=bundle.prices,
        target_prices=bundle.target_prices,
        dates=bundle.dates,
        decision_indices=split.val_indices,
        lookback=lookback,
    )
    test_ds = TimeSeriesWindowDataset(
        scaled_features=scaled,
        targets=bundle.targets,
        prices=bundle.prices,
        target_prices=bundle.target_prices,
        dates=bundle.dates,
        decision_indices=split.test_indices,
        lookback=lookback,
    )
    return FoldData(
        fold_id=split.fold_id,
        scaler=scaler,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
    )
