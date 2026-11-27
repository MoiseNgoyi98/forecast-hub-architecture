"""Train one model (neural network or LightGBM) and score it through the shared harness.

PyTorch and LightGBM load two different OpenMP runtimes, which crash or deadlock
once both have run in one process. Each model family is therefore imported only
when it is used, and every run happens in its own process (one call of
scripts/train.py per run).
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
from src.infrastructure.config import load_config
from src.infrastructure.paths import PROJECT_ROOT

MODEL_CONFIG_DIR = PROJECT_ROOT / "configs" / "models"
LIGHTGBM = "lgbm"
# Read from the config files, so that listing the models imports neither family.
TRAINABLE_MODELS = sorted(path.stem for path in MODEL_CONFIG_DIR.glob("*.yaml"))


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


def load_model_config(model: str) -> dict[str, Any]:
    """Configuration of one model from configs/models."""
    return load_config(MODEL_CONFIG_DIR / f"{model}.yaml")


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
        seed: Seed of this run; ``None`` keeps ``config["seed"]``.
        period: Evaluated period.
        overrides: Dotted-path model settings to replace (tuning grid).
        run_name: Name of the run; defaults to ``{model}_{group}`` (+ ``_seed{seed}``).
        results_dir: Where predictions, metrics and figures go (default
            ``paths.results``). The run is always registered in the main registry
            and compared with the baselines stored in the main results.
    """
    run_name = run_name or run_name_for(model, group, seed)
    run_config = config if seed is None else {**config, "seed": seed}
    model_config = apply_overrides(load_model_config(model), overrides or {})
    main_results = PROJECT_ROOT / config["paths"]["results"]
    forecaster = make_forecaster(
        model_config, group, run_name, feature_config, panel, results_dir
    )
    backtest = run_backtest(
        forecaster,
        panel,
        period,
        run_config,
        baseline=config["evaluation"]["baseline_model"],
        output_dir=results_dir,
        reference_dir=main_results / "metrics",
        registry_path=main_results / "runs" / "runs.csv",
    )
    return RunOutcome(run_name, backtest, training_summary(forecaster))
