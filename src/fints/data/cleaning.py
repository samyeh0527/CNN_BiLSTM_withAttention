"""Data loading, anomaly/duplication detection, and date-aligned multi-asset merging.

This module provides a clean, reusable ingestion interface for both:
- Legacy local CSV benchmarks (e.g., OilwithGold.csv with automated corruption checks)
- Downstream stock/multi-asset applications (e.g., samyeh0527/deep-learning)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketDatasetSpec:
    """Schema specification for a multivariate financial time-series table."""

    date_col: str = "Date"
    target_col: str = "oil_Close"
    exog_cols: tuple[str, ...] = ("gold_Close",)


@dataclass
class CleaningReport:
    """Audit trail of every cleaning action applied to a raw market table."""

    original_rows: int
    cleaned_rows: int
    duplicate_dates_removed: int = 0
    non_positive_rows_removed: int = 0
    duplicate_block_start_idx: int | None = None
    duplicate_block_len: int = 0
    warnings: list[str] = field(default_factory=list)


def detect_duplicate_blocks(
    values: np.ndarray,
    min_block_len: int = 10,
    tol: float = 1e-6,
) -> tuple[int, int, int] | None:
    """Detect if a contiguous block of prices was accidentally copy-pasted later.

    Returns (first_start, second_start, length) for the earliest long duplicate run,
    or None if no duplicate block of length >= min_block_len exists.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 2 * min_block_len:
        return None

    # Search for exact/near-exact matching suffixes/blocks efficiently via rounded value index
    rounded = np.round(arr, 5)
    positions: dict[float, list[int]] = {}
    for idx, val in enumerate(rounded):
        positions.setdefault(float(val), []).append(idx)

    best: tuple[int, int, int] | None = None
    checked_pairs: set[tuple[int, int]] = set()
    for idxs in positions.values():
        if len(idxs) < 2 or len(idxs) > 40:
            continue
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = idxs[a_i], idxs[b_i]
                offset = j - i
                if offset < min_block_len:
                    continue
                if (i, j) in checked_pairs:
                    continue
                # Only start measuring if previous index didn't also match
                if i > 0 and j > 0 and abs(arr[i - 1] - arr[j - 1]) <= tol:
                    continue
                length = 0
                while j + length < n and abs(arr[i + length] - arr[j + length]) <= tol:
                    checked_pairs.add((i + length, j + length))
                    length += 1
                if length >= min_block_len:
                    if best is None or i < best[0] or (i == best[0] and length > best[2]):
                        best = (i, j, length)
    return best


def align_market_tables(
    tables: Mapping[str, pd.DataFrame],
    date_col: str = "Date",
    value_col: str = "Close",
    how: str = "inner",
) -> pd.DataFrame:
    """Safely merge multiple asset DataFrames strictly by parsed trading date.

    Prevents silent row-index misalignment when different assets have different
    trading calendars (the root cause of the legacy OilwithGold.csv shift).
    """
    if not tables:
        raise ValueError("tables mapping must not be empty.")

    merged: pd.DataFrame | None = None
    for name, raw_df in tables.items():
        if date_col not in raw_df.columns or value_col not in raw_df.columns:
            raise ValueError(f"Table '{name}' must contain '{date_col}' and '{value_col}'.")
        sub = raw_df[[date_col, value_col]].copy()
        sub[date_col] = pd.to_datetime(sub[date_col])
        sub = sub.dropna(subset=[date_col, value_col])
        sub = sub.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")
        sub = sub.rename(columns={value_col: name})
        if merged is None:
            merged = sub
        else:
            merged = pd.merge(merged, sub, on=date_col, how=how)

    assert merged is not None
    merged = merged.sort_values(date_col).reset_index(drop=True)
    return merged


def load_and_clean_market_csv(
    csv_path: str | Path,
    spec: MarketDatasetSpec = MarketDatasetSpec(),
    drop_duplicate_blocks: bool = True,
    require_positive: bool = True,
    min_duplicate_block_len: int = 10,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Load a market CSV and apply strict hygiene checks.

    Actions:
    1. Parse dates, sort chronologically, drop duplicate dates and NaNs.
    2. Detect corrupted copy-pasted price blocks (e.g., OilwithGold.csv rows 5016..5145)
       and truncate before the corrupted tail if enabled.
    3. Drop non-positive price rows when log returns are required.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Market CSV not found: {path}")

    df = pd.read_csv(path)
    required_cols = [spec.date_col, spec.target_col, *spec.exog_cols]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    df = df[required_cols].copy()
    report = CleaningReport(original_rows=len(df), cleaned_rows=len(df))

    df[spec.date_col] = pd.to_datetime(df[spec.date_col])
    df = df.dropna(subset=required_cols).sort_values(spec.date_col).reset_index(drop=True)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=[spec.date_col], keep="last").reset_index(drop=True)
    report.duplicate_dates_removed = before_dedup - len(df)

    # Check for copy-pasted duplicate blocks in target column
    if drop_duplicate_blocks:
        dup_block = detect_duplicate_blocks(
            df[spec.target_col].to_numpy(dtype=np.float64),
            min_block_len=min_duplicate_block_len,
        )
        if dup_block is not None:
            first_start, second_start, block_len = dup_block
            report.duplicate_block_start_idx = first_start
            report.duplicate_block_len = block_len
            d1 = df[spec.date_col].iloc[first_start].strftime("%Y-%m-%d")
            d2 = df[spec.date_col].iloc[second_start].strftime("%Y-%m-%d")
            report.warnings.append(
                f"Detected duplicated '{spec.target_col}' block of length {block_len} "
                f"(idx {first_start} [{d1}] == idx {second_start} [{d2}]). "
                f"Truncating dataset before idx {first_start} to prevent corrupted tail leakage."
            )
            df = df.iloc[:first_start].copy().reset_index(drop=True)

    if require_positive:
        price_cols = [spec.target_col, *spec.exog_cols]
        positive_mask = (df[price_cols] > 0).all(axis=1)
        removed = int((~positive_mask).sum())
        if removed > 0:
            report.non_positive_rows_removed = removed
            report.warnings.append(
                f"Removed {removed} rows with non-positive prices (required for log returns)."
            )
            df = df.loc[positive_mask].copy().reset_index(drop=True)

    report.cleaned_rows = len(df)
    return df, report
