"""Saved networks of models/ restored for the golden master, on the CPU.

The current code has no loading path: ``NeuralForecaster.fit`` always trains.
A saved run is rebuilt here from the three files that ``fit`` writes
(``config.yaml``, the fitted scalers and ``best.pt``), with the attributes
``fit`` would have set, and its ``fit`` does nothing, so the harness can score
it without retraining.

The networks were trained on the MPS GPU; they are evaluated on the CPU,
where repeated runs give bit-identical forecasts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from src.domain.configuration import config_hash
from src.domain.features import block_columns
from src.infrastructure.feature_store import load_pipeline
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.torch.dims import ModelDims
from src.infrastructure.torch.neural import MODEL_BUILDERS, NeuralForecaster
from src.infrastructure.torch.trainer import TrainingResult, count_parameters

MODELS_DIR = PROJECT_ROOT / "models"
DEVICE = "cpu"


class SavedNeuralForecaster(NeuralForecaster):
    """A NeuralForecaster whose weights and scalers come from models/."""

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        """Nothing to fit: the network and the scalers are already restored."""


def read_run_config(run_dir: Path) -> dict[str, Any]:
    return yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))


def load_saved_run(run_dir: Path) -> SavedNeuralForecaster:
    """Network, scalers and settings of one saved run, ready to predict on the CPU."""
    saved = read_run_config(run_dir)
    model_config, feature_config, group = (
        saved["model"],
        saved["features"],
        saved["group"],
    )
    base = saved["base"]

    forecaster = SavedNeuralForecaster(
        model_config, feature_config, group, saved["run_name"]
    )
    forecaster.pipeline = load_pipeline(run_dir / "scalers", feature_config)
    past, future = block_columns(group, base["output_length"], feature_config)
    dims = ModelDims(
        lookback=base["lookback"],
        horizon=base["output_length"],
        n_past=len(past),
        n_future=len(future),
        cardinalities=tuple(
            len(forecaster.pipeline.categories.mapping[column])
            for column in feature_config["static"]
        ),
    )
    network = MODEL_BUILDERS[model_config["model"]["name"]](model_config["model"], dims)
    state = torch.load(run_dir / "best.pt", map_location=DEVICE, weights_only=True)
    network.load_state_dict(state)
    forecaster.network = network.to(DEVICE)
    forecaster.training = TrainingResult(
        best_epoch=0,
        best_val_wape=float("nan"),
        history=pd.DataFrame({"seconds": []}),
        n_parameters=count_parameters(network),
        device=DEVICE,
        seconds=0.0,
    )
    # Same hash as _save_run: the saved config is exactly the hashed dict.
    forecaster.config_hash = config_hash(saved)
    return forecaster
