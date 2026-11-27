"""Trained networks restored from their saved files, ready to forecast.

A stored run is rebuilt from the three files that the neural adapter writes
(``torch/run_files.py``): its settings, its fitted scalers and its weights.
The network is placed on ``device``; on the CPU, repeated forecasts are
bit-identical.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from src.domain.configuration import config_hash
from src.domain.features import block_columns
from src.domain.ports import ModelStore
from src.infrastructure.torch.dims import ModelDims
from src.infrastructure.torch.neural import MODEL_BUILDERS, NeuralForecaster
from src.infrastructure.torch.run_files import RunFiles, read_pipeline, read_settings
from src.infrastructure.torch.trainer import TrainingResult, count_parameters


class TorchModelStore(ModelStore):
    """Networks saved under ``root/{run_name}/``, restored on ``device``."""

    def __init__(self, root: Path, device: str = "cpu") -> None:
        self.root = root
        self.device = device

    def run_names(self) -> list[str]:
        return sorted(
            path.name
            for path in self.root.iterdir()
            if RunFiles(path).checkpoint.exists()
        )

    def load(self, run_name: str) -> NeuralForecaster:
        files = RunFiles(self.root / run_name)
        if not files.checkpoint.exists():
            raise FileNotFoundError(f"No stored network '{run_name}' in {self.root}.")
        saved = read_settings(files)
        model_config, feature_config, group = (
            saved["model"],
            saved["features"],
            saved["group"],
        )
        base = saved["base"]

        forecaster = NeuralForecaster(
            model_config, feature_config, group, saved["run_name"]
        )
        forecaster.pipeline = read_pipeline(files, feature_config)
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
        network = MODEL_BUILDERS[model_config["model"]["name"]](
            model_config["model"], dims
        )
        state = torch.load(
            files.checkpoint, map_location=self.device, weights_only=True
        )
        network.load_state_dict(state)
        forecaster.network = network.to(self.device)
        # What fit would have recorded; the training history is not stored.
        forecaster.training = TrainingResult(
            best_epoch=0,
            best_val_wape=float("nan"),
            history=pd.DataFrame({"seconds": []}),
            n_parameters=count_parameters(network),
            device=self.device,
            seconds=0.0,
        )
        # Same hash as at training time: the saved settings are exactly the hashed dict.
        forecaster.config_hash = config_hash(saved)
        return forecaster
