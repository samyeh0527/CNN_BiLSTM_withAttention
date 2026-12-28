"""Zero-Shot Time Series Foundation Model (TSFM) adapter (Amazon Chronos-Bolt).

Provides a unified, zero-leakage wrapper around pretrained TSFMs so they can be
benchmarked directly alongside from-scratch neural models on identical Purged
Walk-Forward splits (and reused in samyeh0527/deep-learning).

Optional dependency:
    pip install chronos-forecasting
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from fints.models.base import ModelSpec


def is_chronos_available() -> bool:
    try:
        import chronos  # noqa: F401

        return True
    except ImportError:
        return False


class ChronosBoltZeroShot:
    """Zero-shot probabilistic forecaster powered by pretrained Amazon Chronos-Bolt.

    Operating mode:
    - Takes strictly causal raw historical target price windows P[t - L + 1 : t + 1]
      (NO training required on the target dataset; zero leakage).
    - Forecasts future price quantiles P_hat[t + h, q] directly via Chronos-Bolt.
    - Converts predicted price quantiles to cumulative log-return quantiles
      y_hat[t, h, q] = ln(P_hat[t + h, q] / P_t) so all Pinball / Skill / PICP / IC
      metrics are 100% apples-to-apples with the trained models.
    """

    def __init__(
        self,
        spec: ModelSpec,
        model_id: str = "amazon/chronos-bolt-tiny",
        device: str = "auto",
        batch_size: int = 128,
    ) -> None:
        self.spec = spec
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            from chronos import BaseChronosPipeline
        except ImportError as exc:
            raise ImportError(
                "ChronosBoltZeroShot requires `chronos-forecasting`. "
                "Install it with: pip install chronos-forecasting"
            ) from exc

        dev = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if self.device == "auto"
            else self.device
        )
        # Prefer workspace-local HuggingFace cache if present (enables fast offline runs)
        local_hf_hub = Path("outputs/hf_cache/hub")
        if local_hf_hub.exists():
            try:
                self._pipeline = BaseChronosPipeline.from_pretrained(
                    self.model_id,
                    device_map=dev,
                    dtype=torch.float32,
                    cache_dir=str(local_hf_hub.resolve()),
                    local_files_only=True,
                )
                return self._pipeline
            except Exception:
                pass

        self._pipeline = BaseChronosPipeline.from_pretrained(
            self.model_id,
            device_map=dev,
            dtype=torch.float32,
        )
        return self._pipeline

    def _run_quantiles(
        self, ctx: torch.Tensor, max_h: int, q_levels: list[float]
    ) -> np.ndarray:
        """Call Chronos predict_quantiles across v1/v2/v3 APIs -> (B, max_h, Q)."""
        pipeline = self._load_pipeline()
        q_preds, _ = pipeline.predict_quantiles(
            ctx,
            prediction_length=max_h,
            quantile_levels=q_levels,
        )
        if isinstance(q_preds, list):
            arr = torch.stack([t.detach().cpu() for t in q_preds], dim=0).numpy()
        else:
            arr = q_preds.detach().cpu().numpy()
        # Normalize possible (B, 1, max_h, Q) -> (B, max_h, Q)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0, :, :]
        return arr.astype(np.float64)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "ChronosBoltZeroShot":
        # Pure Zero-Shot Foundation Model: no parameter updates on training fold!
        del x_train, y_train, x_val, y_val
        self._load_pipeline()
        return self

    def predict_from_prices(
        self,
        prices: np.ndarray,
        decision_indices: np.ndarray,
        lookback: int,
    ) -> np.ndarray:
        """Run zero-shot batched forecasting directly on raw causal price windows."""
        max_h = max(self.spec.horizons)
        h_idx_arr = [h - 1 for h in self.spec.horizons]
        q_levels = list(self.spec.quantiles)

        # Build causal raw price context matrix: (N, lookback)
        price_windows = np.stack(
            [prices[int(t) - lookback + 1 : int(t) + 1] for t in decision_indices],
            axis=0,
        ).astype(np.float32)
        base_prices = price_windows[:, -1:]  # (N, 1)

        all_ret_preds: list[np.ndarray] = []
        n = len(price_windows)
        for start in range(0, n, self.batch_size):
            end = min(n, start + self.batch_size)
            ctx = torch.from_numpy(price_windows[start:end])
            q_arr = self._run_quantiles(ctx, max_h=max_h, q_levels=q_levels)
            p_hat = q_arr[:, h_idx_arr, :]
            # Guard against non-positive extrapolated quantiles before log transform
            p_base = base_prices[start:end, :, None].astype(np.float64)
            p_hat_safe = np.maximum(p_hat, p_base * 0.1)
            ret_q = np.log(p_hat_safe / p_base).astype(np.float32)
            ret_q = np.sort(ret_q, axis=-1)
            all_ret_preds.append(ret_q)

        return np.concatenate(all_ret_preds, axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Fallback predict(x) operating directly on channel-0 return sequences."""
        max_h = max(self.spec.horizons)
        h_idx_arr = [h - 1 for h in self.spec.horizons]
        q_levels = list(self.spec.quantiles)
        ch0 = x[:, :, 0].astype(np.float32)
        all_preds: list[np.ndarray] = []
        for start in range(0, len(ch0), self.batch_size):
            end = min(len(ch0), start + self.batch_size)
            ctx = torch.from_numpy(ch0[start:end])
            q_arr = self._run_quantiles(ctx, max_h=max_h, q_levels=q_levels)
            out = q_arr[:, h_idx_arr, :].astype(np.float32)
            all_preds.append(np.sort(out, axis=-1))
        return np.concatenate(all_preds, axis=0)
