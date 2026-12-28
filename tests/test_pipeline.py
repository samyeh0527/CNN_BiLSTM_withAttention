"""Unit tests guaranteeing zero data leakage, exact alignment, and model validity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fints.config import ModelConfig
from fints.data import (
    CausalStandardScaler,
    MarketDatasetSpec,
    align_market_tables,
    build_causal_features,
    build_walk_forward_splits,
    load_and_clean_market_csv,
    prepare_fold_data,
)
from fints.layers import CausalConv1d, PinballLoss
from fints.models import AVAILABLE_MODELS, ModelSpec, create_model


def _make_synthetic_market(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    oil = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n)))
    gold = 1500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    return pd.DataFrame({"Date": dates, "oil_Close": oil, "gold_Close": gold})


def test_oil_gold_csv_cleaning_catches_65_row_duplication() -> None:
    csv_path = Path("OilwithGold.csv")
    if not csv_path.exists():
        pytest.skip("OilwithGold.csv not present")
    df, report = load_and_clean_market_csv(csv_path, MarketDatasetSpec())
    assert report.original_rows == 5146
    assert report.duplicate_block_start_idx == 5016
    assert report.duplicate_block_len == 65
    assert report.cleaned_rows == 5016
    assert (df["oil_Close"] > 0).all()
    assert (df["gold_Close"] > 0).all()


def test_causal_features_zero_future_leakage() -> None:
    df1 = _make_synthetic_market(n=150, seed=1)
    df2 = df1.copy()
    # Severely perturb all rows AFTER index 100
    df2.loc[101:, "oil_Close"] *= 5.0
    df2.loc[101:, "gold_Close"] *= 0.2

    b1 = build_causal_features(df1, horizons=(1, 5))
    b2 = build_causal_features(df2, horizons=(1, 5))

    cutoff_date = df1["Date"].iloc[100]
    mask1 = b1.dates <= cutoff_date
    mask2 = b2.dates <= cutoff_date
    assert mask1.sum() == mask2.sum() > 50
    np.testing.assert_allclose(b1.features[mask1], b2.features[mask2], rtol=0, atol=1e-7)


def test_exact_target_alignment_no_off_by_lookback() -> None:
    df = _make_synthetic_market(n=250, seed=2)
    horizons = (1, 5)
    bundle = build_causal_features(df, horizons=horizons)
    splits = build_walk_forward_splits(
        n_rows=len(bundle.prices),
        lookback=16,
        n_splits=2,
        purge_gap=max(horizons),
    )
    fold = prepare_fold_data(bundle, splits[0], lookback=16)

    for ds in (fold.train_ds, fold.val_ds, fold.test_ds):
        reconstructed = ds.base_prices[:, None] * np.exp(ds.y_true)
        np.testing.assert_allclose(reconstructed, ds.future_prices, rtol=1e-5, atol=1e-5)


def test_purged_walk_forward_and_scaler_zero_leakage() -> None:
    df = _make_synthetic_market(n=300, seed=3)
    horizons = (1, 5)
    purge_gap = 5
    bundle = build_causal_features(df, horizons=horizons)
    splits = build_walk_forward_splits(
        n_rows=len(bundle.prices),
        lookback=20,
        n_splits=3,
        purge_gap=purge_gap,
    )
    for sp in splits:
        assert sp.val_indices.min() - sp.train_indices.max() > purge_gap
        assert sp.test_indices.min() - sp.val_indices.max() > purge_gap
        assert sp.scaler_fit_end == sp.train_indices.max() + 1

        fold = prepare_fold_data(bundle, sp, lookback=20)
        expected_mean = bundle.features[: sp.scaler_fit_end].mean(axis=0)
        np.testing.assert_allclose(fold.scaler.mean_, expected_mean, rtol=1e-5, atol=1e-5)


def test_causal_conv1d_no_future_leakage() -> None:
    conv = CausalConv1d(in_channels=4, out_channels=8, kernel_size=5)
    conv.eval()
    x1 = torch.randn(2, 4, 20)
    x2 = x1.clone()
    x2[:, :, 12:] += 100.0  # perturb future timestamps >= 12
    y1 = conv(x1)
    y2 = conv(x2)
    assert y1.shape == (2, 8, 20)
    torch.testing.assert_close(y1[:, :, :12], y2[:, :, :12], rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "model_name",
    [m for m in AVAILABLE_MODELS if m != "chronos_bolt"],
)
def test_all_models_shapes_monotonic_quantiles_and_loss(model_name: str) -> None:
    torch.manual_seed(0)
    spec = ModelSpec(
        lookback=16,
        num_features=14,
        endog_indices=tuple(range(8)),
        exog_indices=tuple(range(8, 14)),
        horizons=(1, 5),
        quantiles=(0.1, 0.5, 0.9),
    )
    cfg = ModelConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64, patch_len=4, patch_stride=2)
    model = create_model(model_name, spec, cfg=cfg, seed=0)

    x_np = np.random.randn(40, spec.lookback, spec.num_features).astype(np.float32)
    y_np = np.random.randn(40, spec.n_horizons).astype(np.float32) * 0.02

    if isinstance(model, torch.nn.Module):
        model.eval()
        out = model(torch.from_numpy(x_np[:8]))
        assert out.shape == (8, spec.n_horizons, spec.n_quantiles)
        assert torch.isfinite(out).all()
        # Non-crossing quantiles guaranteed by MonotonicQuantileHead
        assert (out[:, :, 1:] >= out[:, :, :-1] - 1e-6).all()
        loss = PinballLoss(spec.quantiles)(out, torch.from_numpy(y_np[:8]))
        assert torch.isfinite(loss)
    else:
        model.fit(x_np[:30], y_np[:30], x_val=x_np[30:], y_val=y_np[30:])
        preds = model.predict(x_np[:8])
        assert preds.shape == (8, spec.n_horizons, spec.n_quantiles)
        assert np.isfinite(preds).all()
        assert (preds[:, :, 1:] >= preds[:, :, :-1] - 1e-6).all()


def test_timexer_supports_univariate_without_exogenous() -> None:
    spec = ModelSpec(
        lookback=16,
        num_features=8,
        endog_indices=tuple(range(8)),
        exog_indices=(),
        horizons=(1, 5),
        quantiles=(0.1, 0.5, 0.9),
    )
    cfg = ModelConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64, patch_len=4, patch_stride=2)
    model = create_model("timexer", spec, cfg=cfg)
    out = model(torch.randn(4, 16, 8))
    assert out.shape == (4, 2, 3)


def test_align_market_tables_strict_date_join() -> None:
    a = pd.DataFrame({"Date": ["2020-01-01", "2020-01-02", "2020-01-03"], "Close": [10.0, 11.0, 12.0]})
    b = pd.DataFrame({"Date": ["2020-01-02", "2020-01-03", "2020-01-04"], "Close": [100.0, 101.0, 102.0]})
    merged = align_market_tables({"asset_a": a, "asset_b": b})
    assert len(merged) == 2
    assert list(merged["asset_a"]) == [11.0, 12.0]
    assert list(merged["asset_b"]) == [100.0, 101.0]


def test_revin_denorm_volatility_scales_intervals_proportionally() -> None:
    from fints.layers import RevIN

    revin = RevIN(num_features=4, affine=False)
    x_calm = torch.randn(2, 32, 4) * 0.5
    x_vol = x_calm * 2.0
    preds = torch.tensor([[[-0.02, 0.0, 0.02]], [[-0.02, 0.0, 0.02]]])

    revin(x_calm, mode="norm")
    out_calm = revin.denorm_volatility(preds, target_channel=0)
    revin(x_vol, mode="norm")
    out_vol = revin.denorm_volatility(preds, target_channel=0)

    # Higher volatility regime yields strictly wider non-crossing intervals
    width_calm = out_calm[:, :, -1] - out_calm[:, :, 0]
    width_vol = out_vol[:, :, -1] - out_vol[:, :, 0]
    assert (width_vol > width_calm * 1.5).all()
    assert (out_vol[:, :, 1:] >= out_vol[:, :, :-1]).all()


def test_minlstm_parallel_matches_sequential() -> None:
    from fints.models.lstm_family import MinLSTMLayer

    torch.manual_seed(7)
    layer = MinLSTMLayer(d_model=16)
    layer.eval()
    x = torch.randn(3, 24, 16)
    y_par = layer(x, sequential=False)
    y_seq = layer(x, sequential=True)
    torch.testing.assert_close(y_par, y_seq, rtol=1e-4, atol=1e-5)


def test_mlstm_parallel_matches_sequential_matrix_memory() -> None:
    from fints.models.lstm_family import mLSTMBlock

    torch.manual_seed(11)
    blk = mLSTMBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    blk.eval()
    x = torch.randn(2, 20, 16)
    y_par = blk(x, sequential=False)
    y_seq = blk(x, sequential=True)
    torch.testing.assert_close(y_par, y_seq, rtol=1e-4, atol=1e-4)


def test_slstm_exponential_gating_stable_under_large_shocks() -> None:
    from fints.models.lstm_family import sLSTMBlock

    torch.manual_seed(13)
    blk = sLSTMBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    x = (torch.randn(2, 24, 16) * 20.0).requires_grad_(True)
    y = blk(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_gated_deltanet_and_titans_stable_under_shocks_and_no_grad() -> None:
    from fints.models.frontier_2025_2026 import GatedDeltaNetBlock, TitansMAGBlock

    torch.manual_seed(17)
    x = (torch.randn(2, 24, 16) * 15.0).requires_grad_(True)
    dn = GatedDeltaNetBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    y_dn = dn(x)
    assert torch.isfinite(y_dn).all()
    y_dn.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Titans MAG must adapt memory cleanly even under torch.no_grad() (test-time memorization)
    tm = TitansMAGBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.0).eval()
    with torch.no_grad():
        y1 = tm(torch.randn(2, 24, 16))
        assert y1.shape == (2, 24, 16) and torch.isfinite(y1).all()


def test_xlinear_supports_univariate_without_exogenous() -> None:
    spec = ModelSpec(
        lookback=16,
        num_features=8,
        endog_indices=tuple(range(8)),
        exog_indices=(),
        horizons=(1, 5),
        quantiles=(0.1, 0.5, 0.9),
    )
    cfg = ModelConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64)
    model = create_model("xlinear", spec, cfg=cfg)
    out = model(torch.randn(4, 16, 8))
    assert out.shape == (4, 2, 3) and torch.isfinite(out).all()
