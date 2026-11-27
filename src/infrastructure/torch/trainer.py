"""Generic training loop for networks that map a batch dict to scaled forecasts [B, H].

The network only ever receives the input tensors (:data:`INPUT_KEYS`); targets
and masks stay in the loop, so a model cannot read the values it predicts.

The loop tells observers what happens (:class:`TrainingObserver`): early
stopping decides when to stop and which weights are kept; checkpoints, logs
and figures are observers too (src/infrastructure/torch/observers.py).
"""

from __future__ import annotations

import copy
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.domain.features import TargetScaler
from src.domain.metrics import wape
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


@dataclass(frozen=True)
class EpochReport:
    """What one epoch produced; ``val_wape`` is NaN without validation."""

    epoch: int
    train_loss: float
    val_wape: float
    lr: float
    seconds: float


class TrainingObserver:
    """Reacts to the events of the training loop; every hook does nothing by default."""

    def on_train_begin(self, n_parameters: int, device: str) -> None:
        """Before the first epoch."""

    def on_epoch_end(self, report: EpochReport, model: nn.Module) -> None:
        """After each epoch, once the learning-rate schedule has been updated."""

    def on_train_end(self, model: nn.Module, result: TrainingResult) -> None:
        """After the kept weights have been restored."""


class EarlyStopping(TrainingObserver):
    """Keeps the weights of the best epoch and stops after ``patience`` epochs without one.

    An epoch is better when its validation WAPE is below the best one minus
    ``min_delta``. Without validation (``monitored=False``, the final refit)
    every epoch counts as the best: training runs all epochs and keeps the
    last weights.
    """

    def __init__(self, min_delta: float, patience: int, monitored: bool) -> None:
        self.min_delta = min_delta
        self.patience = patience
        self.monitored = monitored
        self.best_value = math.inf
        self.best_epoch = 0
        self._best_state: dict[str, torch.Tensor] | None = None
        self._stop = False

    @classmethod
    def from_settings(
        cls, settings: TrainingSettings, monitored: bool
    ) -> EarlyStopping:
        return cls(settings.min_delta, settings.patience, monitored)

    def on_epoch_end(self, report: EpochReport, model: nn.Module) -> None:
        if not self.monitored or report.val_wape < self.best_value - self.min_delta:
            self.best_value, self.best_epoch = report.val_wape, report.epoch
            self._best_state = copy.deepcopy(model.state_dict())
        elif report.epoch - self.best_epoch >= self.patience:
            logger.info(
                "Early stop at epoch %d (best epoch %d).", report.epoch, self.best_epoch
            )
            self._stop = True

    def should_stop(self) -> bool:
        return self._stop

    def restore_best(self, model: nn.Module) -> None:
        model.load_state_dict(self._best_state)


def train_model(
    model: nn.Module,
    train_set: WindowDataset,
    settings: TrainingSettings,
    seed: int,
    evaluate: Callable[[nn.Module], float] | None = None,
    observers: Sequence[TrainingObserver] = (),
    stopping: EarlyStopping | None = None,
) -> TrainingResult:
    """Train epoch by epoch and restore the weights that ``stopping`` kept.

    ``evaluate`` (lower is better) gives the validation score of each epoch;
    without it (final refit) the model trains for ``max_epochs`` and the last
    weights are kept. ``stopping`` defaults to :class:`EarlyStopping` with the
    patience and ``min_delta`` of ``settings``. The observers are told every
    event in their order, before ``stopping``.
    """
    stopping = stopping or EarlyStopping.from_settings(
        settings, monitored=evaluate is not None
    )
    set_seed(seed)
    device = settings.device
    model.to(device)
    n_parameters = count_parameters(model)
    for observer in observers:
        observer.on_train_begin(n_parameters, device)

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
        report = EpochReport(
            epoch, train_loss, val_wape, lr, time.perf_counter() - epoch_start
        )
        history.append(astuple(report))
        for observer in (*observers, stopping):
            observer.on_epoch_end(report, model)
        if stopping.should_stop():
            break

    stopping.restore_best(model)
    result = TrainingResult(
        best_epoch=stopping.best_epoch,
        best_val_wape=stopping.best_value,
        history=pd.DataFrame(history, columns=LOG_COLUMNS),
        n_parameters=n_parameters,
        device=device,
        seconds=time.perf_counter() - start,
    )
    for observer in observers:
        observer.on_train_end(model, result)
    return result
