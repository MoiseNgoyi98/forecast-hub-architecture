"""Builds the forecaster of a model configuration (neural network or LightGBM).

PyTorch and LightGBM load two different OpenMP runtimes, which crash or deadlock
once both have run in one process. Each model family is therefore imported only
when it is built, and every run happens in its own process (one call of
scripts/train.py per run).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.forecaster import Forecaster
from src.infrastructure.model_configs import LIGHTGBM


def make_forecaster(
    model_config: dict[str, Any],
    group: str,
    run_name: str,
    feature_config: dict[str, Any],
    validation_panel: pd.DataFrame | None,
    results_dir: Path | None = None,
) -> Forecaster:
    """The forecaster of ``model_config``; ``validation_panel`` None means no early stopping."""
    if model_config["model"]["name"] == LIGHTGBM:
        from src.infrastructure.lgbm import LightGBMForecaster

        return LightGBMForecaster(
            model_config["model"],
            feature_config,
            group,
            run_name,
            validation_panel,
            results_dir,
        )
    from src.infrastructure.torch.neural import NeuralForecaster

    return NeuralForecaster(
        model_config,
        feature_config,
        group,
        run_name,
        validation_panel=validation_panel,
        results_dir=results_dir,
    )
