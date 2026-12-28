"""End-to-end Purged Walk-Forward Benchmark Runner across all 7 architectures.

Usage:
    python experiments/run_benchmark.py
    python experiments/run_benchmark.py --csv OilwithGold.csv --lookback 32 --epochs 35
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Import torch before matplotlib/numpy on Windows to prevent CUDA c10.dll init conflicts
import torch  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running directly without pip install -e .
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fints.config import BenchmarkConfig, DataConfig, ModelConfig, TrainConfig
from fints.data import (
    MarketDatasetSpec,
    build_causal_features,
    build_walk_forward_splits,
    load_and_clean_market_csv,
    prepare_fold_data,
)
from fints.evaluation import evaluate_multistep_predictions
from fints.models import AVAILABLE_MODELS, ModelSpec, create_model, is_chronos_available
from fints.training import fit_and_predict, resolve_device


def _plot_benchmark_summary(
    summary_df: pd.DataFrame,
    last_fold_preds: dict[str, np.ndarray],
    last_fold_dates: pd.DatetimeIndex,
    last_fold_base_prices: np.ndarray,
    last_fold_true_prices_h1: np.ndarray,
    output_dir: Path,
) -> None:
    """Save clean publication-style visual benchmark & probabilistic fan chart."""
    h1 = summary_df[summary_df["horizon"] == 1].sort_values("pinball_loss")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "Modern Financial TS Benchmark (Purged Walk-Forward CV, Cleaned Oil+Gold)",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Pinball Loss (lower is better)
    ax = axes[0, 0]
    colors = ["#2b8cbe" if m != "naive" else "#d95f0e" for m in h1["model"]]
    ax.barh(h1["model"], h1["pinball_loss"], color=colors)
    ax.invert_yaxis()
    ax.set_title("H=1 Mean Pinball Loss (Lower is Better)")
    ax.set_xlabel("Pinball Loss")
    ax.grid(axis="x", alpha=0.3)

    # 2. 80% Interval Coverage (PICP, ideal = 0.80)
    ax = axes[0, 1]
    ax.barh(h1["model"], h1["picp_coverage"], color="#31a354")
    ax.axvline(0.80, color="red", linestyle="--", label="Target 80%")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_title("H=1 Prediction Interval Coverage (Target = 0.80)")
    ax.set_xlabel("PICP")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)

    # 3. H=1 vs H=5 Pinball Loss Grouped Comparison
    ax = axes[1, 0]
    models_order = h1["model"].tolist()
    x = np.arange(len(models_order))
    horizons = sorted(summary_df["horizon"].unique().tolist())
    width = 0.35
    for idx, h in enumerate(horizons):
        sub = summary_df[summary_df["horizon"] == h].set_index("model").loc[models_order]
        ax.bar(x + (idx - 0.5) * width, sub["pinball_loss"], width=width, label=f"H={h}d")
    ax.set_xticks(x)
    ax.set_xticklabels(models_order, rotation=25, ha="right", fontsize=8)
    ax.set_title("Multi-Horizon Pinball Loss Comparison")
    ax.set_ylabel("Pinball Loss")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 4. Best Neural Model Probabilistic Forecast Fan Chart (last 120 test days of final fold)
    ax = axes[1, 1]
    neural_candidates = [m for m in models_order if m not in ("naive", "lightgbm")]
    best_neural = neural_candidates[0] if neural_candidates else models_order[0]
    if best_neural in last_fold_preds:
        preds = last_fold_preds[best_neural][-120:, 0, :]  # (T, Q) for H=1
        p0 = last_fold_base_prices[-120:]
        p_true = last_fold_true_prices_h1[-120:]
        dates = last_fold_dates[-120:]

        p_low = p0 * np.exp(preds[:, 0])
        p_med = p0 * np.exp(preds[:, preds.shape[1] // 2])
        p_high = p0 * np.exp(preds[:, -1])

        ax.plot(dates, p_true, color="black", linewidth=1.3, label="Actual Next-Day Price")
        ax.plot(dates, p_med, color="#1f78b4", linestyle="--", linewidth=1.1, label=f"{best_neural} q50")
        ax.fill_between(dates, p_low, p_high, color="#a6cee3", alpha=0.45, label="80% Interval [q10, q90]")
        ax.set_title(f"Final Fold Test Fan Chart ({best_neural}, Last 120 Days)")
        ax.set_ylabel("Oil Close Price (USD)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(output_dir / "benchmark_comparison.png", dpi=150)
    plt.close(fig)


def run_benchmark(cfg: BenchmarkConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.train.device)
    print(f"=== FinTS Modern Neural Benchmark (device={device}) ===")

    # 1. Load & Clean Market Data
    spec = MarketDatasetSpec(
        date_col=cfg.data.date_col,
        target_col=cfg.data.target_col,
        exog_cols=cfg.data.exog_cols,
    )
    df, report = load_and_clean_market_csv(cfg.data.csv_path, spec=spec)
    print(f"Data loaded: {report.original_rows} -> {report.cleaned_rows} clean rows")
    for w in report.warnings:
        print(f"  [DATA HYGIENE] {w}")

    # 2. Strictly Causal Stationary Features & Multi-Horizon Log-Return Targets
    bundle = build_causal_features(df, spec=spec, horizons=cfg.data.horizons)
    print(
        f"Features built: {bundle.features.shape} "
        f"(endog={len(bundle.endog_indices)}, exog={len(bundle.exog_indices)}), "
        f"horizons={bundle.horizons}, quantiles={cfg.data.quantiles}"
    )

    # 3. Purged Expanding-Window Walk-Forward Splits
    splits = build_walk_forward_splits(
        n_rows=len(bundle.prices),
        lookback=cfg.data.lookback,
        n_splits=cfg.data.n_splits,
        min_train_ratio=cfg.data.min_train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        purge_gap=cfg.data.effective_purge_gap,
    )

    model_spec = ModelSpec(
        lookback=cfg.data.lookback,
        num_features=bundle.features.shape[1],
        endog_indices=bundle.endog_indices,
        exog_indices=bundle.exog_indices,
        horizons=bundle.horizons,
        quantiles=cfg.data.quantiles,
    )

    rows: list[dict[str, object]] = []
    last_fold_preds: dict[str, np.ndarray] = {}
    last_fold_dates = None
    last_fold_base_prices = None
    last_fold_true_prices_h1 = None

    cached_zero_shot: dict[str, object] = {}

    for split in splits:
        fold_data = prepare_fold_data(
            bundle=bundle,
            split=split,
            lookback=cfg.data.lookback,
            clip_std=cfg.data.clip_return_std,
        )
        tr_dates = fold_data.train_ds.dates
        va_dates = fold_data.val_ds.dates
        te_dates = fold_data.test_ds.dates
        print(
            f"\n--- Fold {split.fold_id} ---\n"
            f"  Train: {len(tr_dates)} ({tr_dates[0].date()} .. {tr_dates[-1].date()})\n"
            f"  Val:   {len(va_dates)} ({va_dates[0].date()} .. {va_dates[-1].date()})\n"
            f"  Test:  {len(te_dates)} ({te_dates[0].date()} .. {te_dates[-1].date()})",
            flush=True,
        )

        for model_name in cfg.models:
            if model_name == "chronos_bolt":
                if not is_chronos_available():
                    if split.fold_id == 0:
                        print(
                            "  [chronos_bolt          ] SKIPPED (install `pip install chronos-forecasting` to enable)",
                            flush=True,
                        )
                    continue
                if model_name not in cached_zero_shot:
                    cached_zero_shot[model_name] = create_model(
                        model_name, model_spec, cfg=cfg.model, seed=cfg.train.seed
                    )
                model = cached_zero_shot[model_name]
            else:
                model = create_model(model_name, model_spec, cfg=cfg.model, seed=cfg.train.seed)
            _, test_preds, hist = fit_and_predict(
                model=model,
                fold_data=fold_data,
                quantiles=cfg.data.quantiles,
                cfg=cfg.train,
            )

            h_metrics = evaluate_multistep_predictions(
                y_true=fold_data.test_ds.y_true,
                y_pred=test_preds,
                base_prices=fold_data.test_ds.base_prices,
                future_prices=fold_data.test_ds.future_prices,
                horizons=cfg.data.horizons,
                quantiles=cfg.data.quantiles,
                transaction_cost_bps=cfg.transaction_cost_bps,
            )

            if split.fold_id == splits[-1].fold_id:
                last_fold_preds[model_name] = test_preds
                last_fold_dates = fold_data.test_ds.dates
                last_fold_base_prices = fold_data.test_ds.base_prices
                last_fold_true_prices_h1 = fold_data.test_ds.future_prices[:, 0]

            for hm in h_metrics:
                rec = {
                    "fold": split.fold_id,
                    "model": model_name,
                    "n_params": hist.n_params,
                    "best_epoch": hist.best_epoch,
                    "train_sec": round(hist.elapsed_sec, 2),
                    **hm.to_dict(),
                }
                rows.append(rec)

            m1 = h_metrics[0]
            print(
                f"  [{model_name:22s}] H=1 Pinball={m1.pinball_loss:.5f} | "
                f"Skill={m1.skill_score_mse:+.4f} | DA={m1.directional_acc:.3f} | "
                f"IC={m1.pearson_ic:+.4f} | PICP={m1.picp_coverage:.3f} | "
                f"PriceRMSE={m1.price_rmse:.2f} (Naive={m1.naive_price_rmse:.2f}) | "
                f"Time={hist.elapsed_sec:.1f}s",
                flush=True,
            )

    per_fold_df = pd.DataFrame(rows)
    metric_cols = [
        "pinball_loss",
        "return_rmse",
        "return_mae",
        "skill_score_mse",
        "price_rmse",
        "naive_price_rmse",
        "directional_acc",
        "pearson_ic",
        "spearman_rank_ic",
        "picp_coverage",
        "mpiw_width",
        "quantile_crossing_rate",
        "strategy_sharpe",
        "strategy_ann_return",
        "strategy_max_drawdown",
        "n_params",
        "train_sec",
    ]
    summary_df = (
        per_fold_df.groupby(["horizon", "model"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["horizon", "pinball_loss"])
        .reset_index(drop=True)
    )

    per_fold_df.to_csv(output_dir / "per_fold_metrics.csv", index=False)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)

    if last_fold_dates is not None and last_fold_base_prices is not None and last_fold_true_prices_h1 is not None:
        _plot_benchmark_summary(
            summary_df=summary_df,
            last_fold_preds=last_fold_preds,
            last_fold_dates=last_fold_dates,
            last_fold_base_prices=last_fold_base_prices,
            last_fold_true_prices_h1=last_fold_true_prices_h1,
            output_dir=output_dir,
        )

    meta = {
        "cleaning_report": {
            "original_rows": report.original_rows,
            "cleaned_rows": report.cleaned_rows,
            "duplicate_block_start_idx": report.duplicate_block_start_idx,
            "duplicate_block_len": report.duplicate_block_len,
            "warnings": report.warnings,
        },
        "feature_names": list(bundle.feature_names),
        "horizons": list(cfg.data.horizons),
        "quantiles": list(cfg.data.quantiles),
        "lookback": cfg.data.lookback,
        "n_splits": cfg.data.n_splits,
    }
    (output_dir / "report.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Mean Across Walk-Forward Folds (H=1) ===")
    cols_show = [
        "model",
        "pinball_loss",
        "skill_score_mse",
        "price_rmse",
        "directional_acc",
        "pearson_ic",
        "picp_coverage",
        "mpiw_width",
        "strategy_sharpe",
    ]
    print(summary_df[summary_df["horizon"] == 1][cols_show].to_string(index=False))
    if 5 in cfg.data.horizons:
        print("\n=== Mean Across Walk-Forward Folds (H=5) ===")
        print(summary_df[summary_df["horizon"] == 5][cols_show].to_string(index=False))
    print(f"\nSaved artifacts to: {output_dir.resolve()}")
    return per_fold_df, summary_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Purged Walk-Forward Financial TS Benchmark")
    p.add_argument("--csv", default="OilwithGold.csv", help="Path to market CSV")
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--n-splits", type=int, default=3)
    p.add_argument("--models", nargs="+", default=list(AVAILABLE_MODELS))
    p.add_argument("--output-dir", default="outputs/benchmark")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = BenchmarkConfig(
        data=DataConfig(csv_path=args.csv, lookback=args.lookback, n_splits=args.n_splits),
        model=ModelConfig(),
        train=TrainConfig(epochs=args.epochs),
        models=tuple(args.models),
        output_dir=args.output_dir,
    )
    run_benchmark(cfg)
