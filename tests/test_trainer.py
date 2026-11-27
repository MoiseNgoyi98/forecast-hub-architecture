"""Tests for the training loop, the neural adapter and the networks (GRU, Transformer)."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.application.backtest import run_backtest
from src.domain.features import arrays_for_group, max_lag_days
from src.domain.periods import evaluation_origins, get_periods, training_origins
from src.infrastructure.torch.dataset import WindowDataset
from src.infrastructure.torch.dims import ModelDims
from src.infrastructure.torch.neural import MODEL_BUILDERS, NeuralForecaster
from src.infrastructure.torch.observers import CheckpointWriter
from src.infrastructure.torch.seed import set_seed
from src.infrastructure.torch.trainer import (
    EpochReport,
    TrainingObserver,
    TrainingResult,
    TrainingSettings,
    model_inputs,
    predict_scaled,
    train_model,
    training_step,
)
from tests.feature_fixtures import (
    CLOSED_DAYS,
    FEATURE_CONFIG,
    HORIZON,
    LOOKBACK,
    fit_pipeline,
    make_feature_panel,
)
from tests.synthetic import SYNTHETIC_CONFIG, file_stores

GROUP = "B"
SEED = SYNTHETIC_CONFIG["seed"]
OVERFIT_LOSS = 0.05
CONSISTENCY_TOLERANCE = 1e-4
TRAINING = {
    "batch_size": 64,
    "learning_rate": 1.0e-3,
    "weight_decay": 0.0,
    "max_epochs": 2,
    "patience": 3,
    "min_delta": 0.0,
    "grad_clip_norm": 1.0,
    "lr_scheduler": {"enabled": False, "factor": 0.5, "patience": 2},
    "force_cpu": True,
}
GRU_MODEL = {
    "name": "gru",
    "hidden_size": 32,
    "num_layers": 1,
    "dropout": 0.0,
    "embedding_dim": 4,
    "decoder_hidden": 32,
}
TRANSFORMER_MODEL = {
    "name": "transformer",
    "d_model": 32,
    "num_heads": 2,
    "num_layers": 1,
    "feedforward_dim": 64,
    "dropout": 0.0,
    "embedding_dim": 4,
    "decoder_hidden": 32,
}
MODELS = {"gru": GRU_MODEL, "transformer": TRANSFORMER_MODEL}
# Overfitting check on one fixed batch of 64: (network, learning rate, steps),
# production widths. Through the shared step decoder the networks memorise a
# batch of noise slowly (loss about 0.3 after 300 steps at lr 1e-3), so they get
# a higher learning rate and more steps instead of a wider network. Final losses
# measured for seeds 0, 1, 2: GRU 1e-2 / 1,500: 0.022-0.036; Transformer
# 3e-3 / 3,000: 0.021-0.030. Shorter settings were not reliable (Transformer
# 3e-3 / 1,500: up to 0.061).
OVERFIT_RUNS = {
    "gru": ({**GRU_MODEL, "hidden_size": 64, "decoder_hidden": 64}, 1e-2, 1500),
    "transformer": (
        {
            **TRANSFORMER_MODEL,
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 2,
            "feedforward_dim": 128,
            "decoder_hidden": 64,
        },
        3e-3,
        3000,
    ),
}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_feature_panel()


@pytest.fixture(scope="module")
def train_set(panel: pd.DataFrame) -> WindowDataset:
    features = fit_pipeline(panel).transform(panel, HORIZON)
    arrays = arrays_for_group(features, GROUP, HORIZON, FEATURE_CONFIG)
    max_lag = max_lag_days(FEATURE_CONFIG, CLOSED_DAYS)
    origins = training_origins(panel["date"].min(), SYNTHETIC_CONFIG, max_lag)
    return WindowDataset(arrays, origins, LOOKBACK, HORIZON)


def make_model(
    dataset: WindowDataset, model_config: dict = GRU_MODEL
) -> torch.nn.Module:
    arrays = dataset.arrays
    dims = ModelDims(
        lookback=LOOKBACK,
        horizon=HORIZON,
        n_past=len(arrays.past_columns),
        n_future=len(arrays.future_columns),
        cardinalities=tuple(int(arrays.static_ids[:, i].max()) + 1 for i in range(4)),
    )
    set_seed(SEED)
    return MODEL_BUILDERS[model_config["name"]](model_config, dims)


def settings(**overrides) -> TrainingSettings:
    return TrainingSettings.from_config({**TRAINING, **overrides})


@pytest.mark.parametrize("name", sorted(MODELS))
def test_output_shape(train_set: WindowDataset, name: str) -> None:
    model = make_model(train_set, MODELS[name])
    batch = next(iter(DataLoader(train_set, batch_size=64)))
    assert model(model_inputs(batch, "cpu")).shape == (64, HORIZON)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(OVERFIT_RUNS))
def test_overfit_one_batch(train_set: WindowDataset, name: str) -> None:
    model_config, learning_rate, steps = OVERFIT_RUNS[name]
    model = make_model(train_set, model_config)
    batch = next(iter(DataLoader(train_set, batch_size=64, shuffle=False)))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    for _ in range(steps):
        loss = training_step(model, batch, optimizer, grad_clip_norm=1.0, device="cpu")
    assert loss < OVERFIT_LOSS


def test_early_stopping_restores_best_weights(train_set: WindowDataset) -> None:
    scores = iter([0.5, 0.4, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5])
    snapshots = []

    def evaluate(model: torch.nn.Module) -> float:
        snapshots.append(copy.deepcopy(model.state_dict()))
        return next(scores)

    model = make_model(train_set)
    result = train_model(
        model, train_set, settings(max_epochs=8), SEED, evaluate=evaluate
    )
    assert result.best_epoch == 2
    assert result.best_val_wape == 0.4
    assert len(result.history) == 5  # epoch 5 is the third without improvement
    for name, value in model.state_dict().items():
        assert torch.equal(value, snapshots[1][name]), name


def test_checkpoint_reload_gives_identical_predictions(
    train_set: WindowDataset, tmp_path: Path
) -> None:
    model = make_model(train_set)
    path = tmp_path / "best.pt"
    train_model(
        model,
        train_set,
        settings(max_epochs=1),
        SEED,
        observers=[CheckpointWriter(path)],
    )
    reloaded = make_model(train_set)
    reloaded.load_state_dict(torch.load(path))
    first = predict_scaled(model, train_set, 256, "cpu")
    second = predict_scaled(reloaded, train_set, 256, "cpu")
    np.testing.assert_array_equal(first, second)


class EventRecorder(TrainingObserver):
    """Records the order of the loop's events."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def on_train_begin(self, n_parameters: int, device: str) -> None:
        self.events.append(f"begin {device}")

    def on_epoch_end(self, report: EpochReport, model: torch.nn.Module) -> None:
        self.events.append(f"epoch {report.epoch}")

    def on_train_end(self, model: torch.nn.Module, result: TrainingResult) -> None:
        self.events.append(f"end best {result.best_epoch}")


def test_observers_see_every_event_in_order(train_set: WindowDataset) -> None:
    scores = iter([0.5, 0.4, 0.45, 0.46, 0.47, 0.48])
    recorder = EventRecorder()
    train_model(
        make_model(train_set),
        train_set,
        settings(max_epochs=6),
        SEED,
        evaluate=lambda model: next(scores),
        observers=[recorder],
    )
    assert recorder.events == [
        "begin cpu",
        "epoch 1",
        "epoch 2",
        "epoch 3",
        "epoch 4",
        "epoch 5",
        "end best 2",
    ]


def test_same_seed_gives_same_training_loss(train_set: WindowDataset) -> None:
    histories = [
        train_model(make_model(train_set), train_set, settings(), SEED).history
        for _ in range(2)
    ]
    assert len(histories[0]) == 2
    pd.testing.assert_series_equal(
        histories[0]["train_loss"], histories[1]["train_loss"], check_exact=True
    )


@pytest.mark.parametrize("name", sorted(MODELS))
def test_output_does_not_depend_on_targets(train_set: WindowDataset, name: str) -> None:
    model = make_model(train_set, MODELS[name])
    model.eval()
    batch = next(iter(DataLoader(train_set, batch_size=64)))
    blind = {
        **batch,
        "y": torch.zeros_like(batch["y"]),
        "mask": torch.zeros_like(batch["mask"]),
    }
    assert set(model_inputs(batch, "cpu")) == {"past_x", "future_x", "static_ids"}
    with torch.no_grad():
        assert torch.equal(
            model(model_inputs(batch, "cpu")), model(model_inputs(blind, "cpu"))
        )

    blind_arrays = dataclasses.replace(
        train_set.arrays,
        y=np.zeros_like(train_set.arrays.y),
        mask=np.zeros_like(train_set.arrays.mask),
    )
    origins = train_set.arrays.dates[np.unique(train_set.origin_index)]
    no_targets = WindowDataset(blind_arrays, origins, LOOKBACK, HORIZON)
    np.testing.assert_array_equal(
        predict_scaled(model, train_set, 256, "cpu"),
        predict_scaled(model, no_targets, 256, "cpu"),
    )


@pytest.mark.parametrize("name", sorted(MODELS))
def test_harness_predictions_match_the_fast_path(
    panel: pd.DataFrame, tmp_path: Path, name: str
) -> None:
    """predict() rebuilds features from the harness frames; it must equal the array path."""
    val_end = get_periods(SYNTHETIC_CONFIG)["val"][1]
    validation_panel = panel.loc[panel["date"] <= val_end]
    forecaster = NeuralForecaster(
        {"model": MODELS[name], "training": TRAINING},
        FEATURE_CONFIG,
        GROUP,
        run_name=f"{name}_test",
        validation_panel=validation_panel,
        models_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
    )
    result = run_backtest(
        forecaster,
        validation_panel,
        "val",
        SYNTHETIC_CONFIG,
        **file_stores(tmp_path / "results"),
    )
    run_dir = tmp_path / "models" / f"{name}_test"
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "scalers" / "target_scaler.json").exists()
    for suffix in ("training_log", "training_summary"):
        assert (tmp_path / "results" / "metrics" / f"{name}_test_{suffix}.csv").exists()
    registered = pd.read_csv(tmp_path / "results" / "runs" / "runs.csv").iloc[-1]
    assert registered["run_name"] == f"{name}_test"
    assert registered["model"] == name and registered["group"] == GROUP
    assert registered["n_params"] == forecaster.training.n_parameters > 0
    assert registered["best_epoch"] == forecaster.training.best_epoch
    assert registered["batch_size"] == TRAINING["batch_size"]

    origins = evaluation_origins("val", SYNTHETIC_CONFIG)[:3]
    features = forecaster.pipeline.transform(validation_panel, HORIZON)
    arrays = arrays_for_group(features, GROUP, HORIZON, FEATURE_CONFIG)
    dataset = WindowDataset(arrays, origins, LOOKBACK, HORIZON)
    z = predict_scaled(forecaster.network, dataset, 256, "cpu")
    series = np.array(arrays.series, dtype=object)[dataset.series_index]
    fast = forecaster.pipeline.target.inverse_transform(
        z, series[:, 0].astype(int), series[:, 1].astype(str)
    )

    harness = result.predictions.set_index(["origin_date", "store_nbr", "family", "h"])[
        "y_pred"
    ]
    for item, (store, family) in enumerate(series):
        origin = arrays.dates[dataset.origin_index[item]]
        from_harness = (
            harness.loc[origin, int(store), str(family)].sort_index().to_numpy()
        )
        assert np.abs(from_harness - fast[item]).max() < CONSISTENCY_TOLERANCE
