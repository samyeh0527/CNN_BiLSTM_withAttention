"""Unified financial time-series Model Zoo."""

from fints.models.base import ModelSpec, TabularForecaster
from fints.models.baselines import DLinearQuantile, LightGBMQuantile, NaiveZeroReturnModel
from fints.models.cnn_rnn_attn import ModernDualAttnCNNBiGRU
from fints.models.frontier_2025_2026 import (
    GatedDeltaNetBlock,
    GatedDeltaNetForecaster,
    NeuralLongTermMemory,
    TimeMixerPPForecaster,
    TitansMAGBlock,
    TitansMAGForecaster,
    XLinearForecaster,
)
from fints.models.itransformer import iTransformer
from fints.models.lstm_family import ClassicBiLSTM, MinLSTMForecaster, mLSTMBlock, sLSTMBlock, xLSTMForecaster
from fints.models.patchtst import PatchTST
from fints.models.registry import AVAILABLE_MODELS, create_model
from fints.models.timexer import TimeXer
from fints.models.tsfm_zeroshot import ChronosBoltZeroShot, is_chronos_available

__all__ = [
    "ModelSpec",
    "TabularForecaster",
    "NaiveZeroReturnModel",
    "DLinearQuantile",
    "XLinearForecaster",
    "LightGBMQuantile",
    "ClassicBiLSTM",
    "MinLSTMForecaster",
    "xLSTMForecaster",
    "sLSTMBlock",
    "mLSTMBlock",
    "GatedDeltaNetBlock",
    "GatedDeltaNetForecaster",
    "NeuralLongTermMemory",
    "TitansMAGBlock",
    "TitansMAGForecaster",
    "ModernDualAttnCNNBiGRU",
    "PatchTST",
    "iTransformer",
    "TimeXer",
    "TimeMixerPPForecaster",
    "ChronosBoltZeroShot",
    "is_chronos_available",
    "AVAILABLE_MODELS",
    "create_model",
]
