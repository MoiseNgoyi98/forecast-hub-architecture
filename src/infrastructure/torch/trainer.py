"""Generic training loop for networks that map a batch dict to scaled forecasts [B, H].

The network only ever receives the input tensors (:data:`INPUT_KEYS`); targets
and masks stay in the loop, so a model cannot read the values it predicts.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.domain.features import TargetScaler
from src.domain.metrics import wape
from src.infrastructure.plotting.style import model_color, style_axes
from src.infrastructure.torch.dataset import WindowDataset
from src.infrastructure.torch.device import get_device
from src.infrastructure.torch.seed import set_seed

INPUT_KEYS = ("past_x", "future_x", "static_ids")
LOG_COLUMNS = ["epoch", "train_loss", "val_wape", "lr", "seconds"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingSettings:
    """Optimisation settings, read from the ``training`` section of a model config."""

    batch_size: int
    learning_rate: float
    weight_decay: float
    max_epochs: int
    patience: int
    min_delta: float
    grad_clip_norm: float
    scheduler_enabled: bool
    scheduler_factor: float
    scheduler_patience: int
    force_cpu: bool

    @classmethod
    def from_config(cls, training: dict[str, Any]) -> TrainingSettings:
        """Settings from the ``training`` block of a model config."""
        scheduler = training["lr_scheduler"]
        return cls(
            batch_size=training["batch_size"],
            learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
            max_epochs=training["max_epochs"],
            patience=training["patience"],
            min_delta=training["min_delta"],
            grad_clip_norm=training["grad_clip_norm"],
            scheduler_enabled=scheduler["enabled"],
            scheduler_factor=scheduler["factor"],
            scheduler_patience=scheduler["patience"],
            force_cpu=training["force_cpu"],
        )

    @property
    def device(self) -> str:
        """``cpu`` when forced in the config, otherwise the best available device."""
        return "cpu" if self.force_cpu else get_device()


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of one training run."""

    best_epoch: int
    best_val_wape: float
    history: pd.DataFrame
    n_parameters: int
    device: str
    seconds: float


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_inputs(
    batch: dict[str, torch.Tensor], device: str
) -> dict[str, torch.Tensor]:
    """Only the input tensors of a batch, on the device."""
    return {key: batch[key].to(device) for key in INPUT_KEYS}


def masked_l1(y_hat: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean absolute error over open days only (mask 1)."""
    return (torch.abs(y_hat - y) * mask).sum() / mask.sum().clamp(min=1.0)


def training_step(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    grad_clip_norm: float,
    device: str,
) -> float:
    """One optimiser step on a batch; returns the batch loss."""
    optimizer.zero_grad()
    y_hat = model(model_inputs(batch, device))
    loss = masked_l1(y_hat, batch["y"].to(device), batch["mask"].to(device))
    loss.backward()
    # Clipping keeps one batch with extreme values from destabilising training.
    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def predict_scaled(
    model: nn.Module, dataset: WindowDataset, batch_size: int, device: str
) -> np.ndarray:
    """Scaled forecasts [n_items, horizon] in dataset order."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    outputs = [model(model_inputs(batch, device)).cpu().numpy() for batch in loader]
    return np.concatenate(outputs)


def make_wape_evaluator(
    dataset: WindowDataset, target_scaler: TargetScaler, batch_size: int, device: str
) -> Callable[[nn.Module], float]:
    """Validation WAPE on the original sales scale, closed days excluded."""
    series = np.array(dataset.arrays.series, dtype=object)[dataset.series_index]
    stores, families = series[:, 0].astype(int), series[:, 1].astype(str)
    horizon = dataset.horizon
    future = dataset.origin_index[:, None] + np.arange(1, horizon + 1)
    scaled_y = dataset.arrays.y[dataset.series_index[:, None], future]
    mask = dataset.arrays.mask[dataset.series_index[:, None], future]
    y_true = target_scaler.inverse_transform(scaled_y, stores, families)

    def evaluate(model: nn.Module) -> float:
        z = predict_scaled(model, dataset, batch_size, device)
        y_pred = target_scaler.inverse_transform(z, stores, families)
        return wape(y_true.ravel(), y_pred.ravel(), mask.ravel().astype(int))

    return evaluate


def train_model(
    model: nn.Module,
    train_set: WindowDataset,
    settings: TrainingSettings,
    seed: int,
    evaluate: Callable[[nn.Module], float] | None = None,
    checkpoint_path: Path | None = None,
    log_path: Path | None = None,
    figure_path: Path | None = None,
    figure_dpi: int = 150,
    label: str = "gru",
) -> TrainingResult:
    """Train with early stopping on ``evaluate`` (lower is better) and restore the best weights.

    Without ``evaluate`` (final refit), the model trains for ``max_epochs``
    and the last weights are kept.
    """
    set_seed(seed)
    device = settings.device
    model.to(device)
    n_parameters = count_parameters(model)
    logger.info("%s: %s parameters on %s.", label, f"{n_parameters:,}", device)

    loader = DataLoader(
        train_set,
        batch_size=settings.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    scheduler = None
    if settings.scheduler_enabled and evaluate is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=settings.scheduler_factor,
            patience=settings.scheduler_patience,
        )

    best_val, best_epoch, best_state = math.inf, 0, None
    history = []
    start = time.perf_counter()
    for epoch in range(1, settings.max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        losses, sizes = [], []
        for batch in loader:
            losses.append(
                training_step(model, batch, optimizer, settings.grad_clip_norm, device)
            )
            sizes.append(len(batch["y"]))
        train_loss = float(np.average(losses, weights=sizes))
        val_wape = evaluate(model) if evaluate is not None else float("nan")
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val_wape)
        seconds = time.perf_counter() - epoch_start
        history.append([epoch, train_loss, val_wape, lr, seconds])
        logger.info(
            "epoch %d: train_loss %.4f, val_wape %.4f, lr %.2e, %.1f s",
            epoch, train_loss, val_wape, lr, seconds,
        )  # fmt: skip

        if evaluate is None or val_wape < best_val - settings.min_delta:
            best_val, best_epoch = val_wape, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= settings.patience:
            logger.info("Early stop at epoch %d (best epoch %d).", epoch, best_epoch)
            break

    model.load_state_dict(best_state)
    history = pd.DataFrame(history, columns=LOG_COLUMNS)
    result = TrainingResult(
        best_epoch=best_epoch,
        best_val_wape=best_val,
        history=history,
        n_parameters=n_parameters,
        device=device,
        seconds=time.perf_counter() - start,
    )
    logger.info(
        "Best epoch %d, val_wape %.4f, %.1f s in total.",
        best_epoch,
        best_val,
        result.seconds,
    )
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        history.to_csv(log_path, index=False)
    if figure_path is not None:
        plot_training_curves(history, best_epoch, figure_path, figure_dpi, label)
    return result


def plot_training_curves(
    history: pd.DataFrame, best_epoch: int, path: Path, dpi: int, label: str
) -> None:
    """Training loss (scaled L1) and validation WAPE per epoch, best epoch marked."""
    fig, (loss_ax, wape_ax) = plt.subplots(1, 2, figsize=(10, 4))
    color = model_color(label)
    loss_ax.plot(history["epoch"], history["train_loss"], color=color, label="train")
    style_axes(loss_ax, "Training loss", "Epoch", "Masked L1 on the scaled target")
    wape_ax.plot(history["epoch"], history["val_wape"], color=color, label="validation")
    wape_ax.axvline(
        best_epoch, color="black", linestyle="--", linewidth=1, label="best epoch"
    )
    style_axes(wape_ax, "Validation WAPE", "Epoch", "WAPE (original scale)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
