"""Reproducible training engine for PyTorch models and tabular baselines."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fints.config import TrainConfig
from fints.data.splits import FoldData, TimeSeriesWindowDataset
from fints.layers import PinballLoss
from fints.models.base import TabularForecaster


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch/CUDA RNG seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class TrainHistory:
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    elapsed_sec: float = 0.0
    n_params: int = 0


def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_pytorch_model(
    model: nn.Module,
    dataset: TimeSeriesWindowDataset,
    batch_size: int = 128,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run batched inference on a TimeSeriesWindowDataset -> shape (N, H, Q)."""
    dev = device if device is not None else next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    chunks: list[np.ndarray] = []
    for xb, _ in loader:
        xb = xb.to(dev)
        out = model(xb).detach().cpu().numpy()
        chunks.append(out)
    return np.concatenate(chunks, axis=0)


def train_pytorch_model(
    model: nn.Module,
    fold_data: FoldData,
    quantiles: tuple[float, ...],
    cfg: TrainConfig = TrainConfig(),
) -> tuple[nn.Module, TrainHistory]:
    """Train a PyTorch quantile forecaster strictly using Train & Val splits only."""
    seed_everything(cfg.seed + fold_data.fold_id * 100)
    device = resolve_device(cfg.device)
    model = model.to(device)

    train_loader = DataLoader(
        fold_data.train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        fold_data.val_ds,
        batch_size=max(cfg.batch_size, 128),
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
    )

    criterion = PinballLoss(
        quantiles=quantiles,
        non_crossing_weight=cfg.non_crossing_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, cfg.epochs),
        eta_min=cfg.lr * 0.05,
    )

    history = TrainHistory(n_params=_count_parameters(model))
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            if cfg.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            bs = xb.shape[0]
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        scheduler.step()

        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                bs = xb.shape[0]
                va_loss_sum += float(loss.item()) * bs
                va_n += bs

        tr_loss = tr_loss_sum / max(1, tr_n)
        va_loss = va_loss_sum / max(1, va_n)
        history.train_losses.append(tr_loss)
        history.val_losses.append(va_loss)

        if va_loss < history.best_val_loss - cfg.min_delta:
            history.best_val_loss = va_loss
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    history.elapsed_sec = time.perf_counter() - t0
    return model, history


def fit_and_predict(
    model: nn.Module | TabularForecaster,
    fold_data: FoldData,
    quantiles: tuple[float, ...],
    cfg: TrainConfig = TrainConfig(),
) -> tuple[np.ndarray, np.ndarray, TrainHistory]:
    """Unified training & prediction entrypoint returning (val_preds, test_preds, history)."""
    if isinstance(model, nn.Module):
        trained, history = train_pytorch_model(model, fold_data, quantiles=quantiles, cfg=cfg)
        device = resolve_device(cfg.device)
        val_preds = predict_pytorch_model(trained, fold_data.val_ds, device=device)
        test_preds = predict_pytorch_model(trained, fold_data.test_ds, device=device)
        return val_preds, test_preds, history

    # Zero-Shot Foundation Models operating directly on raw causal price windows
    if hasattr(model, "predict_from_prices"):
        t0 = time.perf_counter()
        val_preds = model.predict_from_prices(
            prices=fold_data.val_ds.prices,
            decision_indices=fold_data.val_ds.decision_indices,
            lookback=fold_data.val_ds.lookback,
        )
        test_preds = model.predict_from_prices(
            prices=fold_data.test_ds.prices,
            decision_indices=fold_data.test_ds.decision_indices,
            lookback=fold_data.test_ds.lookback,
        )
        history = TrainHistory(elapsed_sec=time.perf_counter() - t0, n_params=0)
        return val_preds, test_preds, history

    # Tabular / Naive forecasters
    t0 = time.perf_counter()
    x_tr, y_tr = fold_data.train_ds.to_numpy()
    x_va, y_va = fold_data.val_ds.to_numpy()
    x_te, _ = fold_data.test_ds.to_numpy()
    model.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    val_preds = model.predict(x_va)
    test_preds = model.predict(x_te)
    history = TrainHistory(elapsed_sec=time.perf_counter() - t0, n_params=0)
    return val_preds, test_preds, history
