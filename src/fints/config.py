"""Typed configuration dataclasses for reproducible financial TS experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class DataConfig:
    """Dataset, feature engineering, and target horizon configuration."""

    csv_path: str = "OilwithGold.csv"
    date_col: str = "Date"
    target_col: str = "oil_Close"
    exog_cols: tuple[str, ...] = ("gold_Close",)
    lookback: int = 32
    horizons: tuple[int, ...] = (1, 5)
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    n_splits: int = 3
    val_ratio: float = 0.12
    test_ratio: float = 0.15
    min_train_ratio: float = 0.45
    purge_gap: int | None = None  # defaults to max(horizons)
    clip_return_std: float | None = 8.0  # mild winsorization for extreme spikes (train-fit only)

    @property
    def max_horizon(self) -> int:
        return max(self.horizons)

    @property
    def effective_purge_gap(self) -> int:
        return self.purge_gap if self.purge_gap is not None else self.max_horizon


@dataclass(frozen=True)
class ModelConfig:
    """Shared hyperparameter space across neural and baseline models."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.25
    patch_len: int = 8
    patch_stride: int = 4
    use_revin: bool = True
    volatility_denorm: bool = True
    moving_avg_kernel: int = 7


@dataclass(frozen=True)
class TrainConfig:
    """PyTorch optimization and reproducibility configuration."""

    epochs: int = 35
    batch_size: int = 64
    lr: float = 5e-4
    weight_decay: float = 3e-2
    grad_clip_norm: float = 1.0
    patience: int = 8
    min_delta: float = 1e-5
    seed: int = 42
    device: str = "auto"
    non_crossing_weight: float = 0.1
    direction_loss_weight: float = 0.0
    num_workers: int = 0


@dataclass(frozen=True)
class BenchmarkConfig:
    """Top-level configuration bundling data, models, training, and output paths."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    models: tuple[str, ...] = (
        "naive",
        "dlinear",
        "xlinear",
        "lightgbm",
        "classic_bilstm",
        "minlstm",
        "xlstm",
        "gated_deltanet",
        "titans_mag",
        "modern_cnn_bigru_attn",
        "patchtst",
        "itransformer",
        "timexer",
        "timemixer_pp",
        "chronos_bolt",
    )
    output_dir: str = "outputs/benchmark"
    transaction_cost_bps: float = 5.0
