"""Train one model (neural network or LightGBM) and score it through the shared harness.

The forecaster comes from src/infrastructure/model_factory.py, which imports
each model family only when it is used (see there).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.application.backtest import run_backtest
from src.application.experiments import ExperimentBuilder
from src.domain.evaluation import BacktestResult
from src.domain.forecaster import Forecaster
from src.domain.ports import ConfigSource, ModelFactory, ResultStore, RunRegistry


@dataclass(frozen=True)
class RunOutcome:
    """Scores of a run and a summary of its training (size, epochs, best validation WAPE)."""

    run_name: str
    backtest: BacktestResult
    summary: dict[str, Any]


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
    models: ModelFactory,
    configs: ConfigSource,
    seed: int | None = None,
    period: str = "val",
    overrides: dict[str, Any] | None = None,
    run_name: str | None = None,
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
        models: Builds the forecaster of the model configuration.
        configs: Where the model settings come from.
        seed: Seed of this run; ``None`` keeps ``config["seed"]``.
        period: Evaluated period.
        overrides: Dotted-path model settings to replace (tuning grid).
        run_name: Name of the run; defaults to ``{model}_{group}`` (+ ``_seed{seed}``).
    """
    experiment = (
        ExperimentBuilder(configs, model)
        .group(group)
        .base(config)
        .seed(seed)
        .overrides(overrides or {})
        .named(run_name)
        .build()
    )
    forecaster = models.create(
        experiment.model_config,
        experiment.group,
        experiment.run_name,
        feature_config,
        panel,
    )
    backtest = run_backtest(
        forecaster,
        panel,
        period,
        experiment.config,
        results,
        registry,
        baseline=config["evaluation"]["baseline_model"],
        references=references,
    )
    return RunOutcome(experiment.run_name, backtest, training_summary(forecaster))
