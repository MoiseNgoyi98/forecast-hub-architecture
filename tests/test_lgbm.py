"""Tests for the LightGBM reference model (src/infrastructure/lgbm.py).

Feature construction is plain NumPy and is tested here. Every check that calls
LightGBM runs in a separate process (tests/lgbm_worker.py): this test session
also trains PyTorch models, and the two OpenMP runtimes crash in one process.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.domain.features import arrays_for_group
from src.domain.periods import evaluation_origins
from src.domain.schema import columns_with
from src.infrastructure.lgbm import all_pairs, window_features
from src.infrastructure.paths import PROJECT_ROOT
from tests.feature_fixtures import (
    FEATURE_CONFIG,
    HORIZON,
    fit_pipeline,
    make_feature_panel,
)
from tests.lgbm_worker import MODEL_CONFIG
from tests.synthetic import SYNTHETIC_CONFIG

GROUP = "B"
CONSISTENCY_TOLERANCE = 1e-6
WORKER_TIMEOUT_S = 300


@pytest.fixture(scope="module")
def arrays():
    panel = make_feature_panel()
    features = fit_pipeline(panel).transform(panel, HORIZON)
    return arrays_for_group(features, GROUP, HORIZON, FEATURE_CONFIG)


@pytest.fixture(scope="module")
def worker(tmp_path_factory) -> dict:
    """Results of the LightGBM checks, computed in a fresh interpreter."""
    results_dir = tmp_path_factory.mktemp("lgbm_results")
    output = results_dir / "checks.json"
    subprocess.run(
        [sys.executable, "-m", "tests.lgbm_worker", str(results_dir), str(output)],
        cwd=PROJECT_ROOT,
        check=True,
        timeout=WORKER_TIMEOUT_S,
    )
    return json.loads(output.read_text(encoding="utf-8"))


def test_one_row_per_series_origin_and_horizon(arrays) -> None:
    origins = evaluation_origins("val", SYNTHETIC_CONFIG)[:2]
    series_index, origin_index = all_pairs(arrays, origins)
    features, y, mask = window_features(
        arrays, series_index, origin_index, HORIZON, MODEL_CONFIG
    )
    n_rows = len(arrays.series) * len(origins) * HORIZON
    assert len(features) == len(y) == len(mask) == n_rows
    assert list(features["h"][:HORIZON]) == list(range(1, HORIZON + 1))
    assert not features.isna().any().any()
    assert {f"target_{name}" for name in arrays.future_columns} <= set(features.columns)
    assert "target_sales_scaled" not in features.columns


def test_means_use_open_days_only(arrays) -> None:
    origin = evaluation_origins("val", SYNTHETIC_CONFIG)[0]
    position = arrays.dates.get_loc(origin)
    features, _, _ = window_features(
        arrays, np.array([0]), np.array([position]), HORIZON, MODEL_CONFIG
    )
    sales = arrays.past[0, :, arrays.past_columns.index("sales_scaled")]
    closed = arrays.past[0, :, arrays.past_columns.index("is_closed_calendar")] == 1
    window = slice(position - 27, position + 1)
    assert features["sales_mean_28d"].iloc[0] == pytest.approx(
        sales[window][~closed[window]].mean()
    )
    assert features["sales_0d_before_origin"].iloc[0] == sales[position]


def test_features_never_read_after_the_origin(arrays) -> None:
    """Changing every target and past-only value after the origin leaves the features unchanged."""
    origin = evaluation_origins("val", SYNTHETIC_CONFIG)[3]
    position = arrays.dates.get_loc(origin)
    after = slice(position + 1, None)
    past = arrays.past.copy()
    for name in ["sales_scaled", *columns_with("past_only")]:
        if name in arrays.past_columns:
            past[:, after, arrays.past_columns.index(name)] += 100.0
    changed = dataclasses.replace(arrays, past=past, y=arrays.y + 100.0)

    pairs = all_pairs(arrays, pd.DatetimeIndex([origin]))
    clean, clean_y, _ = window_features(arrays, *pairs, HORIZON, MODEL_CONFIG)
    perturbed, perturbed_y, _ = window_features(changed, *pairs, HORIZON, MODEL_CONFIG)
    pd.testing.assert_frame_equal(clean, perturbed, check_exact=True)
    assert not np.array_equal(
        clean_y, perturbed_y
    )  # the perturbation did reach the targets


def test_worker_never_loads_pytorch(worker: dict) -> None:
    assert worker["torch_loaded"] is False


def test_prediction_ignores_values_after_the_origin(worker: dict) -> None:
    assert worker["predictions_ignore_the_future"] is True


def test_harness_predictions_match_the_fast_path(worker: dict) -> None:
    assert worker["harness_vs_fast_max_abs_diff"] < CONSISTENCY_TOLERANCE


def test_run_is_registered_and_summarised(worker: dict) -> None:
    registered = worker["registered"]
    assert registered["run_name"] == "lgbm_test" and registered["model"] == "lgbm"
    assert registered["status"] == "current" and registered["device"] == "cpu"
    assert registered["n_params"] == worker["n_leaves"] > 0
    assert worker["best_epoch"] <= worker["epochs"]
    if (
        worker["epochs"] < worker["num_boost_round"]
    ):  # stopped early: later rounds still count
        assert (
            worker["epochs"] == worker["best_epoch"] + worker["early_stopping_rounds"]
        )


def test_refit_trains_the_fixed_rounds_up_to_the_val_end(worker: dict) -> None:
    refit = worker["refit"]
    assert refit["rounds"] == refit["trees"] == refit["target"]
    assert refit["fit_end"] == SYNTHETIC_CONFIG["periods"]["val"][1]


def test_training_rows_are_subsampled(worker: dict) -> None:
    assert worker["subsampled_rows"] == worker["subsample_target"]


def test_running_lightgbm_does_not_import_pytorch() -> None:
    """The LightGBM path of the run helper never loads PyTorch."""
    code = (
        "import sys; import src.application.training; import src.infrastructure.lgbm; "
        "from src.infrastructure.model_configs import TRAINABLE_MODELS; "
        "print('torch' in sys.modules, TRAINABLE_MODELS)"
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert output.startswith("False") and "lgbm" in output
