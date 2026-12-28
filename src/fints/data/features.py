"""Strictly causal stationary feature engineering and multi-horizon target builder.

Guarantees:
- Every feature at index t uses ONLY observations <= t.
- Target y[t, k] is the cumulative log return ln(P[t + h_k] / P[t]) for each horizon h_k.
- Explicit separation of endogenous vs. exogenous feature indices for models like TimeXer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from fints.data.cleaning import MarketDatasetSpec


@dataclass
class FeatureBundle:
    """Aligned stationary feature matrix and multi-horizon return targets."""

    dates: pd.DatetimeIndex
    prices: np.ndarray  # shape (N,) raw target close prices P_t
    features: np.ndarray  # shape (N, C) strictly causal features at time t
    feature_names: tuple[str, ...]
    endog_indices: tuple[int, ...]
    exog_indices: tuple[int, ...]
    targets: np.ndarray  # shape (N, H) cumulative log returns ln(P_{t+h} / P_t)
    target_prices: np.ndarray  # shape (N, H) future target close prices P_{t+h}
    horizons: tuple[int, ...]


def _safe_log_return(series: pd.Series, periods: int = 1) -> pd.Series:
    return np.log(series / series.shift(periods))


def build_causal_features(
    df: pd.DataFrame,
    spec: MarketDatasetSpec = MarketDatasetSpec(),
    horizons: Sequence[int] = (1, 5),
) -> FeatureBundle:
    """Construct stationary, strictly causal features and multi-horizon log-return targets.

    Feature layout:
    - Endogenous features (target asset):
        1d, 5d, 10d, 20d log returns; 5d & 20d realized volatility; 20d return z-score;
        price distance to 20d EMA (log ratio).
    - Exogenous features (for each exogenous column):
        1d, 5d, 20d log returns; 20d realized volatility;
        rolling 20d target-exog return correlation; log price ratio change (spread return).
    """
    horizons_tuple = tuple(int(h) for h in horizons)
    if not horizons_tuple or any(h <= 0 for h in horizons_tuple):
        raise ValueError(f"horizons must be positive integers, got {horizons}")

    work = df.copy()
    work[spec.date_col] = pd.to_datetime(work[spec.date_col])
    work = work.sort_values(spec.date_col).reset_index(drop=True)

    target_p = work[spec.target_col].astype(np.float64)
    if (target_p <= 0).any():
        raise ValueError("Target prices must be strictly positive for log returns.")

    feat_dict: dict[str, pd.Series] = {}
    endog_names: list[str] = []
    exog_names: list[str] = []

    # --- Endogenous features (strictly <= t) ---
    ret_1 = _safe_log_return(target_p, 1)
    ret_5 = _safe_log_return(target_p, 5)
    ret_10 = _safe_log_return(target_p, 10)
    ret_20 = _safe_log_return(target_p, 20)
    vol_5 = ret_1.rolling(5, min_periods=5).std(ddof=0)
    vol_20 = ret_1.rolling(20, min_periods=20).std(ddof=0)
    ema_20 = target_p.ewm(span=20, adjust=False).mean()
    ema_dist_20 = np.log(target_p / ema_20)
    zscore_20 = (ret_1 - ret_1.rolling(20, min_periods=20).mean()) / (vol_20 + 1e-8)

    for name, s in [
        ("target_ret_1d", ret_1),
        ("target_ret_5d", ret_5),
        ("target_ret_10d", ret_10),
        ("target_ret_20d", ret_20),
        ("target_vol_5d", vol_5),
        ("target_vol_20d", vol_20),
        ("target_ema_dist_20d", ema_dist_20),
        ("target_ret_z20", zscore_20),
    ]:
        feat_dict[name] = s
        endog_names.append(name)

    # --- Exogenous features (strictly <= t) ---
    for col in spec.exog_cols:
        ex_p = work[col].astype(np.float64)
        if (ex_p <= 0).any():
            raise ValueError(f"Exogenous column '{col}' must be strictly positive.")
        ex_ret_1 = _safe_log_return(ex_p, 1)
        ex_ret_5 = _safe_log_return(ex_p, 5)
        ex_ret_20 = _safe_log_return(ex_p, 20)
        ex_vol_20 = ex_ret_1.rolling(20, min_periods=20).std(ddof=0)
        corr_20 = ret_1.rolling(20, min_periods=20).corr(ex_ret_1).fillna(0.0)
        spread_ret_5 = ret_5 - ex_ret_5

        prefix = col.replace("_Close", "").lower()
        for name, s in [
            (f"{prefix}_ret_1d", ex_ret_1),
            (f"{prefix}_ret_5d", ex_ret_5),
            (f"{prefix}_ret_20d", ex_ret_20),
            (f"{prefix}_vol_20d", ex_vol_20),
            (f"{prefix}_corr_20d", corr_20),
            (f"{prefix}_spread_ret_5d", spread_ret_5),
        ]:
            feat_dict[name] = s
            exog_names.append(name)

    feat_df = pd.DataFrame(feat_dict)

    # --- Multi-horizon forward cumulative log-return targets ---
    target_dict: dict[str, pd.Series] = {}
    target_price_dict: dict[str, pd.Series] = {}
    for h in horizons_tuple:
        future_p = target_p.shift(-h)
        target_dict[f"y_ret_h{h}"] = np.log(future_p / target_p)
        target_price_dict[f"y_price_h{h}"] = future_p

    target_df = pd.DataFrame(target_dict)
    target_price_df = pd.DataFrame(target_price_dict)

    # Drop warm-up NaNs at the start and tail NaNs where future horizons don't exist
    valid_mask = feat_df.notna().all(axis=1) & target_df.notna().all(axis=1)
    valid_mask = valid_mask & np.isfinite(feat_df.to_numpy(dtype=np.float64)).all(axis=1)
    valid_mask = valid_mask & np.isfinite(target_df.to_numpy(dtype=np.float64)).all(axis=1)

    feature_names = tuple(feat_df.columns.tolist())
    endog_indices = tuple(feature_names.index(n) for n in endog_names)
    exog_indices = tuple(feature_names.index(n) for n in exog_names)

    return FeatureBundle(
        dates=pd.DatetimeIndex(work.loc[valid_mask, spec.date_col]),
        prices=target_p.loc[valid_mask].to_numpy(dtype=np.float64),
        features=feat_df.loc[valid_mask].to_numpy(dtype=np.float32),
        feature_names=feature_names,
        endog_indices=endog_indices,
        exog_indices=exog_indices,
        targets=target_df.loc[valid_mask].to_numpy(dtype=np.float32),
        target_prices=target_price_df.loc[valid_mask].to_numpy(dtype=np.float64),
        horizons=horizons_tuple,
    )
