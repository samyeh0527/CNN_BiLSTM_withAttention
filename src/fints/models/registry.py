"""Model factory registry for clean instantiation by name."""

from __future__ import annotations

import torch.nn as nn

from fints.config import ModelConfig
from fints.models.base import ModelSpec, TabularForecaster
from fints.models.baselines import DLinearQuantile, LightGBMQuantile, NaiveZeroReturnModel
from fints.models.cnn_rnn_attn import ModernDualAttnCNNBiGRU
from fints.models.frontier_2025_2026 import (
    GatedDeltaNetForecaster,
    TimeMixerPPForecaster,
    TitansMAGForecaster,
    XLinearForecaster,
)
from fints.models.itransformer import iTransformer
from fints.models.lstm_family import ClassicBiLSTM, MinLSTMForecaster, xLSTMForecaster
from fints.models.patchtst import PatchTST
from fints.models.timexer import TimeXer
from fints.models.tsfm_zeroshot import ChronosBoltZeroShot

AVAILABLE_MODELS: tuple[str, ...] = (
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


def create_model(
    name: str,
    spec: ModelSpec,
    cfg: ModelConfig = ModelConfig(),
    seed: int = 42,
) -> nn.Module | TabularForecaster:
    """Instantiate any registered benchmark model from its canonical name."""
    key = name.lower().strip()
    if key == "naive":
        return NaiveZeroReturnModel(spec)
    if key == "dlinear":
        return DLinearQuantile(spec, cfg)
    if key == "xlinear":
        return XLinearForecaster(spec, cfg)
    if key == "lightgbm":
        return LightGBMQuantile(spec, seed=seed)
    if key == "classic_bilstm":
        return ClassicBiLSTM(spec, cfg)
    if key == "minlstm":
        return MinLSTMForecaster(spec, cfg)
    if key == "xlstm":
        return xLSTMForecaster(spec, cfg)
    if key == "gated_deltanet":
        return GatedDeltaNetForecaster(spec, cfg)
    if key == "titans_mag":
        return TitansMAGForecaster(spec, cfg)
    if key == "modern_cnn_bigru_attn":
        return ModernDualAttnCNNBiGRU(spec, cfg)
    if key == "patchtst":
        return PatchTST(spec, cfg)
    if key == "itransformer":
        return iTransformer(spec, cfg)
    if key == "timexer":
        return TimeXer(spec, cfg)
    if key == "timemixer_pp":
        return TimeMixerPPForecaster(spec, cfg)
    if key == "chronos_bolt":
        return ChronosBoltZeroShot(spec)
    raise ValueError(f"Unknown model '{name}'. Available: {AVAILABLE_MODELS}")
