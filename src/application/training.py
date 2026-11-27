"""Train one model (neural network or LightGBM) and score it through the shared harness.

The forecaster comes from src/infrastructure/model_factory.py, which imports
each model family only when it is used (see there).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.application.backtest import run_backtest
from src.domain.configuration import apply_overrides
from src.domain.evaluation import BacktestResult
from src.domain.forecaster import Forecaster
from src.domain.ports import ResultStore, RunRegistry
from src.infrastructure.model_configs import load_model_config
from src.infrastructure.model_factory import make_forecaster


@dataclass(frozen=True)
class RunOutcome:
    """Scores of a run and a summary of its training (size, epochs, best validation WAPE)."""

    run_name: str
    backtest: BacktestResult
    summary: dict[str, Any]


def run_name_for(model: str, group: str, seed: int | None = None) -> str:
    """``{model}_{group}``, with ``_seed{seed}`` for the stability runs."""
    name = f"{model}_{group}"
    return name if seed is None else f"{name}_seed{seed}"


def training_summary(forecaster: Forecaster) -> dict[str, Any]:
    """Size, device, epochs and best validation WAPE of a fitted model."""
    if hasattr(forecaster, "summary"):  # LightGBM keeps its summary as a dict
        return forecaster.summary
    training = forecaster.training
    return {
        "n_parameters": training.n_parameters,
        "device": training.device,
        "epochs": len(training.history),
        "best_epoch": training.best_epoch,
        "best_val_wape": training.best_val_wape,
        "training_seconds": training.seconds,
    }


def train_and_evaluate(
    model: str,
    group: str,
    config: dict[str, Any],
    feature_config: dict[str, Any],
    panel: pd.DataFrame,
    results: ResultStore,
    references: ResultStore,
    registry: RunRegistry,
    seed: int | None = None,
    period: str = "val",
    overrides: dict[str, Any] | None = None,
    run_name: str | None = None,
    results_dir: Path | None = None,
) -> RunOutcome:
    """Fit on the train period (early stopping on ``panel``'s validation origins), then score.

    Args:
        model: Model name (``configs/models/{model}.yaml``).
        group: Feature group (A, B or C).
        config: Base configuration.
        feature_config: Feature configuration.
        panel: Panel from ``load_panel``.
        results: Store of this run's predictions and scores.
        references: Store of the official baseline scores used for the gains.
        registry: The run registry (always the main one).
        seed: Seed of this run; ``None`` keeps ``config["seed"]``.
        period: Evaluated period.
        overrides: Dotted-path model settings to replace (tuning grid).
        run_name: Name of the run; defaults to ``{model}_{group}`` (+ ``_seed{seed}``).
        results_dir: Where the model writes its training log, summary and
            figure (default ``paths.results``); the same directory as ``results``.
    """
    run_name = run_name or run_name_for(model, group, seed)
    run_config = config if seed is None else {**config, "seed": seed}
    model_config = apply_overrides(load_model_config(model), overrides or {})
    forecaster = make_forecaster(
        model_config, group, run_name, feature_config, panel, results_dir
    )
    backtest = run_backtest(
        forecaster,
        panel,
        period,
        run_config,
        results,
        registry,
        baseline=config["evaluation"]["baseline_model"],
        references=references,
    )
    return RunOutcome(run_name, backtest, training_summary(forecaster))
