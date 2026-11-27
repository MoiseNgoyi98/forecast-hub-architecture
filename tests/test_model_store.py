"""Tests for the model store (src/infrastructure/torch/model_store.py) on a tiny synthetic run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.domain.evaluation import fit_columns
from src.domain.forecaster import PretrainedForecaster
from src.domain.periods import evaluation_origins, get_periods
from src.infrastructure.torch.model_store import TorchModelStore
from src.infrastructure.torch.neural import NeuralForecaster
from tests.feature_fixtures import FEATURE_CONFIG
from tests.golden_master import forecast_at_origins
from tests.golden_training import GROUP, MODELS, TRAINING, synthetic_panel
from tests.synthetic import SYNTHETIC_CONFIG

RUN_NAME = "gru_store_test"


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> tuple[NeuralForecaster, Path, pd.DataFrame]:
    """A tiny GRU trained on the CPU and saved under a temporary models directory."""
    root = tmp_path_factory.mktemp("store")
    panel = synthetic_panel()
    forecaster = NeuralForecaster(
        {"model": MODELS["gru"], "training": {**TRAINING, "max_epochs": 2}},
        FEATURE_CONFIG,
        GROUP,
        RUN_NAME,
        models_dir=root / "models",
        results_dir=root / "results",
    )
    train_end = get_periods(SYNTHETIC_CONFIG)["train"][1]
    fit_rows = panel.loc[panel["date"] <= train_end, fit_columns()]
    forecaster.fit(fit_rows.reset_index(drop=True), SYNTHETIC_CONFIG)
    return forecaster, root / "models", panel


def test_restored_network_forecasts_exactly_as_trained(trained) -> None:
    forecaster, models_dir, panel = trained
    origins = evaluation_origins("val", SYNTHETIC_CONFIG)
    restored = TorchModelStore(models_dir).load(RUN_NAME)
    assert_frame_equal(
        forecast_at_origins(restored, panel, origins, SYNTHETIC_CONFIG),
        forecast_at_origins(forecaster, panel, origins, SYNTHETIC_CONFIG),
        check_exact=True,
    )
    assert restored.run_info()["config_hash"] == forecaster.run_info()["config_hash"]


def test_store_lists_and_rejects_runs(trained) -> None:
    _, models_dir, _ = trained
    store = TorchModelStore(models_dir)
    assert store.run_names() == [RUN_NAME]
    with pytest.raises(FileNotFoundError, match="gru_missing"):
        store.load("gru_missing")


def test_pretrained_forecaster_is_not_refitted(trained) -> None:
    _, models_dir, panel = trained
    restored = TorchModelStore(models_dir).load(RUN_NAME)
    weights = {
        name: tensor.clone() for name, tensor in restored.network.state_dict().items()
    }
    pretrained = PretrainedForecaster(restored)
    pretrained.fit(panel, SYNTHETIC_CONFIG)
    assert pretrained.name == RUN_NAME
    for name, tensor in restored.network.state_dict().items():
        assert tensor.equal(weights[name]), name
