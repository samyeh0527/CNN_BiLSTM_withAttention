"""Leak-free data cleaning, causal feature engineering, and purged walk-forward splits."""

from fints.data.cleaning import (
    CleaningReport,
    MarketDatasetSpec,
    align_market_tables,
    detect_duplicate_blocks,
    load_and_clean_market_csv,
)
from fints.data.features import FeatureBundle, build_causal_features
from fints.data.splits import (
    CausalStandardScaler,
    FoldData,
    TimeSeriesWindowDataset,
    WalkForwardSplit,
    build_walk_forward_splits,
    prepare_fold_data,
)

__all__ = [
    "CleaningReport",
    "MarketDatasetSpec",
    "align_market_tables",
    "detect_duplicate_blocks",
    "load_and_clean_market_csv",
    "FeatureBundle",
    "build_causal_features",
    "CausalStandardScaler",
    "FoldData",
    "TimeSeriesWindowDataset",
    "WalkForwardSplit",
    "build_walk_forward_splits",
    "prepare_fold_data",
]
