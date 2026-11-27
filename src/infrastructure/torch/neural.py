"""Adapter that lets any neural network run inside the shared evaluation harness.

``fit`` fits the feature pipeline and trains the network on the rows it
receives. ``predict`` rebuilds the features from the ``past`` and
``future_known`` frames given by the harness only, never from arrays prepared
during training, so the harness keeps full control of what the model sees.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.domain.configuration import config_hash
from src.domain.features import (
    FeaturePipeline,
    arrays_for_group,
    arrays_from_frames,
    max_lag_days,
)
from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.domain.periods import evaluation_origins, training_origins
from src.domain.windows import SeriesArrays
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.torch.dataset import WindowDataset
from src.infrastructure.torch.dims import ModelDims
from src.infrastructure.torch.gru import build_gru
from src.infrastructure.torch.observers import (
    CheckpointWriter,
    CurveFigure,
    HistoryLog,
    ProgressLog,
)
from src.infrastructure.torch.run_files import RunFiles, save_settings
from src.infrastructure.torch.seed import set_seed
from src.infrastructure.torch.trainer import (
    TrainingResult,
    TrainingSettings,
    make_wape_evaluator,
    train_model,
)
from src.infrastructure.torch.transformer import build_transformer

MODEL_BUILDERS: dict[str, Callable[[dict[str, Any], ModelDims], nn.Module]] = {
    "gru": build_gru,
    "transformer": build_transformer,
}

logger = logging.getLogger(__name__)


class NeuralForecaster(Forecaster):
    """A global network trained on every series, evaluated through the harness.

    Args:
        model_config: Model config (``model`` and ``training`` sections).
        feature_config: Feature config (configs/features.yaml).
        group: Feature group (A, B or C).
        run_name: Name of the run, used for the result files.
        validation_panel: Panel rows used for early stopping on the validation
            origins (from ``load_panel``). Without it, the network trains for
            ``max_epochs`` (final refit).
        models_dir: Root of the checkpoints; defaults to ``paths.models``.
        results_dir: Root of the results; defaults to ``paths.results``.
    """

    def __init__(
        self,
        model_config: dict[str, Any],
        feature_config: dict[str, Any],
        group: str,
        run_name: str,
        validation_panel: pd.DataFrame | None = None,
        models_dir: Path | None = None,
        results_dir: Path | None = None,
    ) -> None:
        self.name = run_name
        self.model_config = model_config
        self.feature_config = feature_config
        self.group = group
        self.validation_panel = validation_panel
        self.models_dir = models_dir
        self.results_dir = results_dir
        self.settings = TrainingSettings.from_config(model_config["training"])
        self.pipeline: FeaturePipeline | None = None
        self.network: nn.Module | None = None
        self.training: TrainingResult | None = None

    def _arrays(self, panel: pd.DataFrame, horizon: int) -> SeriesArrays:
        features = self.pipeline.transform(panel, horizon)
        return arrays_for_group(features, self.group, horizon, self.feature_config)

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        lookback, horizon = config["lookback"], config["output_length"]
        fit_end = train_panel["date"].max()
        self.pipeline = FeaturePipeline.fit(
            train_panel, config, self.feature_config, fit_end
        )
        arrays = self._arrays(train_panel, horizon)
        max_lag = max_lag_days(self.feature_config, config["panel"]["closed_days"])
        origins = training_origins(train_panel["date"].min(), config, max_lag, fit_end)
        train_set = WindowDataset(arrays, origins, lookback, horizon)

        evaluate = None
        if self.validation_panel is not None:
            val_set = WindowDataset(
                self._arrays(self.validation_panel, horizon),
                evaluation_origins("val", config),
                lookback,
                horizon,
            )
            evaluate = make_wape_evaluator(
                val_set,
                self.pipeline.target,
                self.settings.batch_size,
                self.settings.device,
            )

        dims = ModelDims(
            lookback=lookback,
            horizon=horizon,
            n_past=len(arrays.past_columns),
            n_future=len(arrays.future_columns),
            cardinalities=tuple(
                len(self.pipeline.categories.mapping[c])
                for c in self.feature_config["static"]
            ),
        )
        # Seed before building the network, so the initial weights are reproducible.
        set_seed(config["seed"])
        model_name = self.model_config["model"]["name"]
        self.network = MODEL_BUILDERS[model_name](self.model_config["model"], dims)

        models_dir = self.models_dir or PROJECT_ROOT / config["paths"]["models"]
        results_dir = self.results_dir or PROJECT_ROOT / config["paths"]["results"]
        files = RunFiles(models_dir / self.name)
        observers = [
            ProgressLog(model_name),
            CheckpointWriter(files.checkpoint),
            HistoryLog(results_dir / "metrics" / f"{self.name}_training_log.csv"),
            CurveFigure(
                results_dir / "figures" / f"loss_{self.name}.png",
                config["figures"]["dpi"],
                model_name,
            ),
        ]
        self.training = train_model(
            self.network,
            train_set,
            self.settings,
            seed=config["seed"],
            evaluate=evaluate,
            observers=observers,
        )
        self._save_run(files, config)
        self._write_summary(
            results_dir / "metrics" / f"{self.name}_training_summary.csv"
        )

    def run_info(self) -> dict[str, Any]:
        return {
            "model": self.model_config["model"]["name"],
            "group": self.group,
            "device": self.training.device,
            "batch_size": self.settings.batch_size,
            "n_params": self.training.n_parameters,
            "epochs": len(self.training.history),
            "best_epoch": self.training.best_epoch,
            "config_hash": self.config_hash,
        }

    def _write_summary(self, path: Path) -> None:
        """One row per run: what the comparison tables report about training."""
        history = self.training.history
        summary = pd.DataFrame(
            [
                {
                    "run_name": self.name,
                    "group": self.group,
                    "n_parameters": self.training.n_parameters,
                    "device": self.training.device,
                    "epochs": len(history),
                    "best_epoch": self.training.best_epoch,
                    "best_val_wape": self.training.best_val_wape,
                    "seconds_per_epoch": history["seconds"].mean(),
                    "training_seconds": self.training.seconds,
                }
            ]
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(path, index=False)

    def _save_run(self, files: RunFiles, config: dict[str, Any]) -> None:
        """Config copy and fitted scalers next to the checkpoint."""
        run_config = {
            "run_name": self.name,
            "group": self.group,
            "model": self.model_config,
            "features": self.feature_config,
            "base": config,
        }
        # The registry hash covers model and feature settings, not only the base config.
        self.config_hash = config_hash(run_config)
        save_settings(files, run_config, self.pipeline)

    @torch.no_grad()
    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        if self.network is None:
            raise RuntimeError(f"{self.name} is not fitted.")
        lookback, horizon = config["lookback"], config["output_length"]
        arrays, position = arrays_from_frames(
            self.pipeline,
            past,
            future_known,
            origin,
            lookback,
            self.group,
            horizon,
            config["panel"]["closed_days"],
        )
        past_x = arrays.past[:, position - lookback + 1 : position + 1]
        future_x = arrays.future[:, position + 1 : position + horizon + 1]
        if np.isnan(past_x).any() or np.isnan(future_x).any():
            raise ValueError(
                f"{self.name}: NaN in the inputs at origin {origin.date()}."
            )

        device = self.training.device
        self.network.eval()
        batch = {
            "past_x": torch.from_numpy(past_x).to(device),
            "future_x": torch.from_numpy(future_x).to(device),
            "static_ids": torch.from_numpy(arrays.static_ids).to(device),
        }
        z = self.network(batch).cpu().numpy()
        stores = np.array([store for store, _ in arrays.series])
        families = np.array([family for _, family in arrays.series])
        y_pred = self.pipeline.target.inverse_transform(z, stores, families)

        return pd.DataFrame(
            {
                "store_nbr": np.repeat(stores, horizon),
                "family": np.repeat(families, horizon),
                "h": np.tile(np.arange(1, horizon + 1), len(stores)),
                "y_pred": y_pred.ravel(),
            }
        )[FORECAST_COLUMNS]
