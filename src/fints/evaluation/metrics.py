"""Comprehensive financial & probabilistic forecasting evaluation metrics.

Replaces the legacy raw-price-only RMSE evaluation with:
- Pinball Loss (strictly proper scoring rule for conditional quantiles)
- Return RMSE / MAE & Skill Score vs Zero-Return Naive Baseline
- Properly aligned Reconstructed Price RMSE / MAE vs Naive Persistence
- Directional Accuracy, Pearson IC, and Spearman RankIC
- Probabilistic Calibration: Prediction Interval Coverage (PICP), Width (MPIW), Crossing Rate
- Cost-adjusted Long/Short Strategy Backtest (Sharpe Ratio, Annualized Return, Max Drawdown)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import spearmanr


@dataclass
class HorizonMetrics:
    horizon: int
    pinball_loss: float
    return_rmse: float
    return_mae: float
    naive_return_rmse: float
    skill_score_mse: float
    price_rmse: float
    price_mae: float
    naive_price_rmse: float
    directional_acc: float
    pearson_ic: float
    spearman_rank_ic: float
    picp_coverage: float
    mpiw_width: float
    quantile_crossing_rate: float
    strategy_sharpe: float
    strategy_ann_return: float
    strategy_max_drawdown: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def pinball_loss_np(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: tuple[float, ...],
) -> float:
    """Compute mean Pinball Loss for y_true (N,) and y_pred_quantiles (N, Q)."""
    q = np.asarray(quantiles, dtype=np.float64)[None, :]
    err = y_true[:, None] - y_pred_quantiles
    loss = np.maximum(q * err, (q - 1.0) * err)
    return float(np.mean(loss))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not math.isfinite(val) else val


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    res = spearmanr(a, b)
    val = float(res.statistic)
    return 0.0 if not math.isfinite(val) else val


def _backtest_directional_strategy(
    y_true_ret: np.ndarray,
    y_pred_median: np.ndarray,
    horizon: int,
    transaction_cost_bps: float = 5.0,
) -> tuple[float, float, float]:
    """Simple non-overlapping rebalanced Long/Short backtest with transaction costs.

    Subsamples every `horizon` trading days so multi-day returns do not double-count.
    Returns (annualized_sharpe, annualized_return, max_drawdown).
    """
    step = max(1, int(horizon))
    r_true = y_true_ret[::step]
    r_pred = y_pred_median[::step]
    if len(r_true) < 5:
        return 0.0, 0.0, 0.0

    # Position in {-1, 0, +1}
    pos = np.sign(r_pred)
    # Turnover = |pos_t - pos_{t-1}|
    prev_pos = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev_pos)
    cost = turnover * (transaction_cost_bps * 1e-4)

    # Convert log return to simple return for PnL calculation
    simple_ret = np.expm1(r_true)
    strat_ret = pos * simple_ret - cost

    periods_per_year = 252.0 / step
    mean_r = float(np.mean(strat_ret))
    std_r = float(np.std(strat_ret, ddof=1)) if len(strat_ret) > 1 else 0.0
    sharpe = (mean_r / std_r * math.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0

    # Compound equity curve & Max Drawdown
    equity = np.cumprod(1.0 + np.clip(strat_ret, -0.95, 5.0))
    running_max = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    drawdowns = (equity - running_max) / np.maximum(running_max, 1e-12)
    max_dd = float(np.min(drawdowns))
    total_years = len(strat_ret) / periods_per_year
    ann_ret = float(equity[-1] ** (1.0 / max(total_years, 1e-6)) - 1.0) if equity[-1] > 0 else -1.0
    return sharpe, ann_ret, max_dd


def evaluate_horizon(
    y_true_ret: np.ndarray,
    y_pred_quantiles: np.ndarray,
    base_prices: np.ndarray,
    future_prices: np.ndarray,
    horizon: int,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    transaction_cost_bps: float = 5.0,
) -> HorizonMetrics:
    """Evaluate a single forecast horizon across statistical, probabilistic, and trading metrics."""
    y_true = np.asarray(y_true_ret, dtype=np.float64)
    q_preds = np.asarray(y_pred_quantiles, dtype=np.float64)
    p0 = np.asarray(base_prices, dtype=np.float64)
    p_true = np.asarray(future_prices, dtype=np.float64)

    mid_idx = len(quantiles) // 2
    y_med = q_preds[:, mid_idx]

    # Statistical return errors + Skill Score vs Zero-Return Naive
    mse_model = float(np.mean((y_true - y_med) ** 2))
    mse_naive = float(np.mean(y_true**2))
    ret_rmse = math.sqrt(mse_model)
    naive_ret_rmse = math.sqrt(mse_naive)
    ret_mae = float(np.mean(np.abs(y_true - y_med)))
    skill_score = 1.0 - (mse_model / mse_naive) if mse_naive > 1e-12 else 0.0

    # Properly aligned reconstructed price RMSE vs Naive Persistence P_hat_{t+h} = P_t
    p_pred = p0 * np.exp(np.clip(y_med, -2.0, 2.0))
    price_rmse = math.sqrt(float(np.mean((p_true - p_pred) ** 2)))
    price_mae = float(np.mean(np.abs(p_true - p_pred)))
    naive_price_rmse = math.sqrt(float(np.mean((p_true - p0) ** 2)))

    # Directional Accuracy (excluding exact zero-return days)
    nz = np.abs(y_true) > 1e-12
    if np.any(nz):
        da = float(np.mean(np.sign(y_med[nz]) == np.sign(y_true[nz])))
    else:
        da = 0.0

    ic = _safe_corr(y_med, y_true)
    rank_ic = _safe_spearman(y_med, y_true)

    # Probabilistic calibration
    pinball = pinball_loss_np(y_true, q_preds, quantiles)
    q_low = q_preds[:, 0]
    q_high = q_preds[:, -1]
    picp = float(np.mean((y_true >= q_low) & (y_true <= q_high)))
    mpiw = float(np.mean(q_high - q_low))
    if q_preds.shape[1] > 1:
        crossings = np.any(np.diff(q_preds, axis=1) < -1e-7, axis=1)
        crossing_rate = float(np.mean(crossings))
    else:
        crossing_rate = 0.0

    sharpe, ann_ret, max_dd = _backtest_directional_strategy(
        y_true_ret=y_true,
        y_pred_median=y_med,
        horizon=horizon,
        transaction_cost_bps=transaction_cost_bps,
    )

    return HorizonMetrics(
        horizon=int(horizon),
        pinball_loss=pinball,
        return_rmse=ret_rmse,
        return_mae=ret_mae,
        naive_return_rmse=naive_ret_rmse,
        skill_score_mse=skill_score,
        price_rmse=price_rmse,
        price_mae=price_mae,
        naive_price_rmse=naive_price_rmse,
        directional_acc=da,
        pearson_ic=ic,
        spearman_rank_ic=rank_ic,
        picp_coverage=picp,
        mpiw_width=mpiw,
        quantile_crossing_rate=crossing_rate,
        strategy_sharpe=sharpe,
        strategy_ann_return=ann_ret,
        strategy_max_drawdown=max_dd,
    )


def evaluate_multistep_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    base_prices: np.ndarray,
    future_prices: np.ndarray,
    horizons: tuple[int, ...],
    quantiles: tuple[float, ...],
    transaction_cost_bps: float = 5.0,
) -> list[HorizonMetrics]:
    """Evaluate all horizons in a multi-horizon forecast tensor (N, H, Q)."""
    results: list[HorizonMetrics] = []
    for h_idx, h in enumerate(horizons):
        results.append(
            evaluate_horizon(
                y_true_ret=y_true[:, h_idx],
                y_pred_quantiles=y_pred[:, h_idx, :],
                base_prices=base_prices,
                future_prices=future_prices[:, h_idx],
                horizon=h,
                quantiles=quantiles,
                transaction_cost_bps=transaction_cost_bps,
            )
        )
    return results
