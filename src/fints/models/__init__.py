"""Unified financial time-series Model Zoo."""

from fints.models.base import ModelSpec, TabularForecaster
from fints.models.baselines import DLinearQuantile, LightGBMQuantile, NaiveZeroReturnModel
from fints.models.cnn_rnn_attn import ModernDualAttnCNNBiGRU
from fints.models.itransformer import iTransformer
from fints.models.lstm_family import ClassicBiLSTM, MinLSTMForecaster, mLSTMBlock, sLSTMBlock, xLSTMForecaster
from fints.models.patchtst import PatchTST
from fints.models.registry import AVAILABLE_MODELS, create_model
from fints.models.timexer import TimeXer

__all__ = [
    "ModelSpec",
    "TabularForecaster",
    "NaiveZeroReturnModel",
    "DLinearQuantile",
    "LightGBMQuantile",
    "ClassicBiLSTM",
    "MinLSTMForecaster",
    "xLSTMForecaster",
    "sLSTMBlock",
    "mLSTMBlock",
    "ModernDualAttnCNNBiGRU",
    "PatchTST",
    "iTransformer",
    "TimeXer",
    "AVAILABLE_MODELS",
    "create_model",
]
