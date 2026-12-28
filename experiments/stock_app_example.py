"""Integration example showing how samyeh0527/deep-learning can consume `fints`.

Demonstrates:
1. Strict date-based multi-asset alignment (`align_market_tables`) preventing index shifts.
2. Strictly causal stationary features + multi-horizon log-return targets.
3. Training TimeXer (endogenous stock + exogenous macro/index series) on PyTorch.
4. Generating next-day & 5-day probabilistic price bands [q10, q50, q90] for risk-aware signals.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch  # noqa: F401  # Import torch first on Windows CUDA 12.6+
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fints.config import ModelConfig, TrainConfig
from fints.data import (
    MarketDatasetSpec,
    align_market_tables,
    build_causal_features,
    build_walk_forward_splits,
    prepare_fold_data,
)
from fints.models import ModelSpec, create_model
from fints.training import fit_and_predict


def run_stock_integration_demo(
    stock_df: pd.DataFrame,
    market_index_df: pd.DataFrame,
    vix_or_gold_df: pd.DataFrame,
    model_name: str = "timexer",
) -> pd.DataFrame:
    """Example adapter function for samyeh0527/deep-learning."""
    # Step 1: Strictly align multi-asset tables by exact Date (never row index!)
    merged = align_market_tables(
        {
            "stock_Close": stock_df,
            "index_Close": market_index_df,
            "macro_Close": vix_or_gold_df,
        },
        date_col="Date",
        value_col="Close",
        how="inner",
    )

    spec = MarketDatasetSpec(
        date_col="Date",
        target_col="stock_Close",
        exog_cols=("index_Close", "macro_Close"),
    )
    horizons = (1, 5)
    quantiles = (0.1, 0.5, 0.9)
    lookback = 32

    # Step 2: Causal stationary features & multi-horizon log-return targets
    bundle = build_causal_features(merged, spec=spec, horizons=horizons)
    splits = build_walk_forward_splits(
        n_rows=len(bundle.prices),
        lookback=lookback,
        n_splits=1,
        purge_gap=max(horizons),
    )
    fold = prepare_fold_data(bundle, splits[-1], lookback=lookback)

    # Step 3: Instantiate & train any registered model (timexer / itransformer / patchtst / ...)
    model_spec = ModelSpec(
        lookback=lookback,
        num_features=bundle.features.shape[1],
        endog_indices=bundle.endog_indices,
        exog_indices=bundle.exog_indices,
        horizons=horizons,
        quantiles=quantiles,
    )
    model = create_model(model_name, model_spec, cfg=ModelConfig())
    _, test_preds, _ = fit_and_predict(
        model=model,
        fold_data=fold,
        quantiles=quantiles,
        cfg=TrainConfig(epochs=20),
    )

    # Step 4: Convert predicted log-return quantiles into actionable price bands
    p0 = fold.test_ds.base_prices
    h1_q = test_preds[:, 0, :]  # (N_test, 3) -> [q10, q50, q90] for t+1
    return pd.DataFrame(
        {
            "Date": fold.test_ds.dates,
            "Base_Close": p0,
            "Pred_1d_q10_Price": p0 * np.exp(h1_q[:, 0]),
            "Pred_1d_q50_Price": p0 * np.exp(h1_q[:, 1]),
            "Pred_1d_q90_Price": p0 * np.exp(h1_q[:, 2]),
            "Actual_Next_Close": fold.test_ds.future_prices[:, 0],
            "Pred_1d_Ret_Median": h1_q[:, 1],
            "Pred_1d_Uncertainty_Width": h1_q[:, 2] - h1_q[:, 0],
        }
    )


if __name__ == "__main__":
    # Quick self-contained smoke demo with synthetic stock + index + macro series
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2018-01-01", periods=900)
    idx_p = 3000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, size=len(dates))))
    mac_p = 1500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.009, size=len(dates))))
    stk_p = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.018, size=len(dates))))

    out = run_stock_integration_demo(
        stock_df=pd.DataFrame({"Date": dates, "Close": stk_p}),
        market_index_df=pd.DataFrame({"Date": dates, "Close": idx_p}),
        vix_or_gold_df=pd.DataFrame({"Date": dates, "Close": mac_p}),
        model_name="timexer",
    )
    print(out.tail(5).to_string(index=False))
