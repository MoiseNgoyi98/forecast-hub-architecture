"""Builds the forecaster of a model configuration from a registry of model builders.

PyTorch and LightGBM load two different OpenMP runtimes, which crash or deadlock
once both have run in one process. Each builder therefore imports its model
family only when it is called, and every run happens in its own process (one
call of scripts/train.py per run). Registering the builders imports neither
framework.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.forecaster import Forecaster
from src.domain.ports import ModelFactory
from src.domain.registry import Registry
from src.infrastructure.model_configs import LIGHTGBM

MODELS: Registry[Forecaster] = Registry("model")


@MODELS.register(LIGHTGBM)
def lightgbm_model(
    model_config: dict[str, Any],
    group: str,
    run_name: str,
    feature_config: dict[str, Any],
    validation_panel: pd.DataFrame | None,
    results_dir: Path | None,
) -> Forecaster:
    from src.infrastructure.lgbm import LightGBMForecaster

    return LightGBMForecaster(
        model_config["model"],
        feature_config,
        group,
        run_name,
        validation_panel,
        results_dir,
    )


@MODELS.register("gru", "transformer")
def neural_model(
    model_config: dict[str, Any],
    group: str,
    run_name: str,
    feature_config: dict[str, Any],
    validation_panel: pd.DataFrame | None,
    results_dir: Path | None,
) -> Forecaster:
    from src.infrastructure.torch.neural import NeuralForecaster

    return NeuralForecaster(
        model_config,
        feature_config,
        group,
        run_name,
        validation_panel=validation_panel,
        results_dir=results_dir,
    )


class RegistryModelFactory(ModelFactory):
    """A :class:`ModelFactory` over :data:`MODELS`, for runs that write under ``results_dir``.

    Args:
        results_dir: Where the models write their training log, summary and
            figure; ``None`` keeps each model's default (``paths.results``).
    """

    def __init__(self, results_dir: Path | None = None) -> None:
        self.results_dir = results_dir

    def create(
        self,
        model_config: dict[str, Any],
        group: str,
        run_name: str,
        feature_config: dict[str, Any],
        validation_panel: pd.DataFrame | None = None,
    ) -> Forecaster:
        return MODELS.create(
            model_config["model"]["name"],
            model_config,
            group,
            run_name,
            feature_config,
            validation_panel,
            self.results_dir,
        )
