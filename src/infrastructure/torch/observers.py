"""Observers of the training loop that write what a run leaves behind.

Each one reacts to the events of :func:`src.infrastructure.torch.trainer.train_model`:
the progress log, the checkpoint of the kept weights, the per-epoch history and
the loss curves. The loop itself writes nothing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from src.infrastructure.plotting.style import model_color, style_axes
from src.infrastructure.torch.trainer import (
    EpochReport,
    TrainingObserver,
    TrainingResult,
)

logger = logging.getLogger(__name__)


class ProgressLog(TrainingObserver):
    """Logs the size of the network, every epoch and the kept epoch."""

    def __init__(self, label: str) -> None:
        self.label = label

    def on_train_begin(self, n_parameters: int, device: str) -> None:
        logger.info("%s: %s parameters on %s.", self.label, f"{n_parameters:,}", device)

    def on_epoch_end(self, report: EpochReport, model: nn.Module) -> None:
        logger.info(
            "epoch %d: train_loss %.4f, val_wape %.4f, lr %.2e, %.1f s",
            report.epoch, report.train_loss, report.val_wape, report.lr, report.seconds,
        )  # fmt: skip

    def on_train_end(self, model: nn.Module, result: TrainingResult) -> None:
        logger.info(
            "Best epoch %d, val_wape %.4f, %.1f s in total.",
            result.best_epoch,
            result.best_val_wape,
            result.seconds,
        )


class CheckpointWriter(TrainingObserver):
    """Saves the kept weights (``state_dict``) to ``path``."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def on_train_end(self, model: nn.Module, result: TrainingResult) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), self.path)


class HistoryLog(TrainingObserver):
    """Writes the per-epoch history (loss, validation WAPE, learning rate, seconds) as CSV."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def on_train_end(self, model: nn.Module, result: TrainingResult) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        result.history.to_csv(self.path, index=False)


class CurveFigure(TrainingObserver):
    """Draws the training loss and validation WAPE per epoch, kept epoch marked."""

    def __init__(self, path: Path, dpi: int, label: str) -> None:
        self.path = path
        self.dpi = dpi
        self.label = label

    def on_train_end(self, model: nn.Module, result: TrainingResult) -> None:
        plot_training_curves(
            result.history, result.best_epoch, self.path, self.dpi, self.label
        )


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
