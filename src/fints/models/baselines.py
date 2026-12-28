"""Strong benchmark baselines: Naive Zero-Return, DLinear (AAAI 2023), and LightGBM."""

from __future__ import annotations

import sys
import warnings

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

from fints.config import ModelConfig
from fints.layers import MonotonicQuantileHead, RevIN
from fints.models.base import ModelSpec


class NaiveZeroReturnModel:
    """Zero-return persistence baseline (P_hat_{t+h} = P_t) with empirical training quantiles.

    Any neural network that cannot beat this baseline on Pinball Loss / Skill Score
    is not extracting genuine predictive signal beyond the random-walk martingale.
    """

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.empirical_quantiles_: np.ndarray | None = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "NaiveZeroReturnModel":
        del x_train, x_val, y_val
        # Shape: (H, Q)
        emp = np.zeros((self.spec.n_horizons, self.spec.n_quantiles), dtype=np.float32)
        for h_idx in range(self.spec.n_horizons):
            for q_idx, q in enumerate(self.spec.quantiles):
                if abs(q - 0.5) < 1e-6:
                    # Pure random walk / martingale point forecast: 0 expected log return
                    emp[h_idx, q_idx] = 0.0
                else:
                    emp[h_idx, q_idx] = float(np.quantile(y_train[:, h_idx], q))
        # Ensure monotonicity even if empirical median differs slightly from 0
        emp = np.sort(emp, axis=-1)
        self.empirical_quantiles_ = emp
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.empirical_quantiles_ is None:
            raise RuntimeError("NaiveZeroReturnModel must be fitted first.")
        n = x.shape[0]
        return np.broadcast_to(
            self.empirical_quantiles_[None, :, :],
            (n, self.spec.n_horizons, self.spec.n_quantiles),
        ).copy()


class _MovingAvg(nn.Module):
    """Symmetric edge-replicated moving average decomposition block (DLinear)."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        pad = (self.kernel_size - 1) // 2
        front = x[:, :1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        out = self.avg(x_pad.transpose(1, 2)).transpose(1, 2)
        return out


class DLinearQuantile(nn.Module):
    """DLinear (Zeng et al., AAAI 2023) adapted for multi-horizon quantile forecasting.

    Faithfully uses compact per-channel temporal linear layers on the trend and
    seasonal components (avoiding high-parameter dense flattening that overfits
    noisy financial returns), followed by a monotonic quantile head.
    """

    def __init__(self, spec: ModelSpec, cfg: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.use_vol_denorm = cfg.use_revin and cfg.volatility_denorm
        self.revin = RevIN(spec.num_features) if cfg.use_revin else None
        self.decomp = _MovingAvg(kernel_size=cfg.moving_avg_kernel)

        # Shared temporal linear projection per channel: (B, C, L) -> (B, C, 2)
        self.trend_temporal = nn.Linear(spec.lookback, 2)
        self.seasonal_temporal = nn.Linear(spec.lookback, 2)
        self.head = MonotonicQuantileHead(
            in_features=spec.num_features * 2,
            n_horizons=spec.n_horizons,
            quantiles=spec.quantiles,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin(x, mode="norm")
        trend = self.decomp(x)
        seasonal = (x - trend).transpose(1, 2)  # (B, C, L)
        trend_t = trend.transpose(1, 2)
        h = self.trend_temporal(trend_t) + self.seasonal_temporal(seasonal)  # (B, C, 2)
        out = self.head(h.reshape(x.shape[0], -1))
        if self.revin is not None and self.use_vol_denorm:
            out = self.revin.denorm_volatility(out, target_channel=self.spec.endog_indices[0])
        return out


def _window_to_tabular(x: np.ndarray) -> np.ndarray:
    """Convert (N, L, C) sliding windows into compact, informative tabular features for GBDT.

    Extracts recent lags (t, t-1, t-2, t-4) plus window summary stats (mean, std, min, max, diff)
    per channel so LightGBM has full access to both short-term and window-level context.
    """
    n, seq_len, c = x.shape
    recent_lags = [1, 2, 3, min(5, seq_len), min(10, seq_len)]
    unique_lags = sorted(set(recent_lags))
    parts = [x[:, -lag, :] for lag in unique_lags]
    parts.append(x.mean(axis=1))
    parts.append(x.std(axis=1))
    parts.append(x.min(axis=1))
    parts.append(x.max(axis=1))
    parts.append(x[:, -1, :] - x[:, 0, :])
    return np.concatenate(parts, axis=1).astype(np.float32)


def _pinball_loss_1d(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


class _ChronologicalHGB:
    """Wrapper around HistGradientBoostingRegressor selecting best iteration on val set."""

    def __init__(self, q: float, seed: int) -> None:
        self.q = float(q)
        self.seed = int(seed)
        self.model_: HistGradientBoostingRegressor | None = None
        self.best_iter_: int = 150

    def fit(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_va: np.ndarray | None = None,
        y_va: np.ndarray | None = None,
    ) -> "_ChronologicalHGB":
        max_iter = 250 if x_va is not None else 120
        base = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=self.q,
            learning_rate=0.03,
            max_iter=max_iter,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=self.seed,
        )
        base.fit(x_tr, y_tr)
        if x_va is not None and y_va is not None:
            best_loss = float("inf")
            best_n = 1
            for step, pred in enumerate(base.staged_predict(x_va), start=1):
                loss = _pinball_loss_1d(y_va, pred, self.q)
                if loss < best_loss:
                    best_loss = loss
                    best_n = step
            self.best_iter_ = best_n
            # Refit with exact best_iter on training split (never refitting on val/test)
            self.model_ = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=self.q,
                learning_rate=0.03,
                max_iter=best_n,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=self.seed,
            ).fit(x_tr, y_tr)
        else:
            self.model_ = base
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict(x)


class LightGBMQuantile:
    """Histogram-GBDT multi-horizon quantile forecaster (LightGBM + Windows CUDA-safe fallback).

    Uses native `lgb.train` by default; on Windows when PyTorch CUDA has already loaded
    Intel OpenMP (`libiomp5md.dll`), automatically switches to scikit-learn's LightGBM-equivalent
    `HistGradientBoostingRegressor` with strict chronological validation early-stopping to
    prevent C-level OpenMP DLL access violations.
    """

    def __init__(self, spec: ModelSpec, seed: int = 42) -> None:
        self.spec = spec
        self.seed = seed
        self.models_: dict[tuple[int, int], lgb.Booster | _ChronologicalHGB] = {}
        self.backend_used_: str = "lightgbm"

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LightGBMQuantile":
        x_tr_tab = np.ascontiguousarray(_window_to_tabular(x_train), dtype=np.float32)
        x_va_tab = (
            np.ascontiguousarray(_window_to_tabular(x_val), dtype=np.float32)
            if x_val is not None
            else None
        )

        use_hgb = sys.platform == "win32" and torch.cuda.is_initialized()
        self.backend_used_ = "sklearn_hist_gbdt" if use_hgb else "lightgbm"

        self.models_.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for h_idx in range(self.spec.n_horizons):
                y_tr_h = np.ascontiguousarray(y_train[:, h_idx], dtype=np.float32)
                y_va_h = (
                    np.ascontiguousarray(y_val[:, h_idx], dtype=np.float32)
                    if y_val is not None
                    else None
                )
                for q_idx, q in enumerate(self.spec.quantiles):
                    seed_i = int(self.seed + h_idx * 10 + q_idx)
                    if use_hgb:
                        self.models_[(h_idx, q_idx)] = _ChronologicalHGB(q, seed_i).fit(
                            x_tr_tab, y_tr_h, x_va_tab, y_va_h
                        )
                        continue
                    params = {
                        "objective": "quantile",
                        "alpha": float(q),
                        "learning_rate": 0.03,
                        "num_leaves": 15,
                        "min_data_in_leaf": 30,
                        "feature_fraction": 0.8,
                        "bagging_fraction": 0.8,
                        "bagging_freq": 1,
                        "lambda_l1": 0.5,
                        "lambda_l2": 1.0,
                        "seed": seed_i,
                        "num_threads": 1,
                        "force_row_wise": True,
                        "verbosity": -1,
                    }
                    dtrain = lgb.Dataset(x_tr_tab, label=y_tr_h, free_raw_data=False)
                    if x_va_tab is not None and y_va_h is not None:
                        dval = lgb.Dataset(
                            x_va_tab, label=y_va_h, reference=dtrain, free_raw_data=False
                        )
                        booster = lgb.train(
                            params,
                            dtrain,
                            num_boost_round=400,
                            valid_sets=[dval],
                            callbacks=[lgb.early_stopping(30, verbose=False)],
                        )
                    else:
                        booster = lgb.train(params, dtrain, num_boost_round=150)
                    self.models_[(h_idx, q_idx)] = booster
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_tab = np.ascontiguousarray(_window_to_tabular(x), dtype=np.float32)
        n = x_tab.shape[0]
        preds = np.zeros((n, self.spec.n_horizons, self.spec.n_quantiles), dtype=np.float32)
        for h_idx in range(self.spec.n_horizons):
            for q_idx in range(self.spec.n_quantiles):
                preds[:, h_idx, q_idx] = self.models_[(h_idx, q_idx)].predict(x_tab)
        # Sort across quantile axis to guarantee non-crossing intervals
        preds = np.sort(preds, axis=-1)
        return preds
