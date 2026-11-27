"""LightGBM checks run in their own process.

PyTorch and LightGBM load different OpenMP runtimes, which crash once both
have run in one process; the test session trains PyTorch models, so every
check that calls LightGBM runs here, in a fresh interpreter that never imports
PyTorch:

    python -m tests.lgbm_worker RESULTS_DIR OUTPUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.application.backtest import run_backtest
from src.domain.evaluation import cut_inputs
from src.domain.features import arrays_for_group
from src.domain.periods import evaluation_origins, get_periods
from src.domain.schema import columns_with
from src.infrastructure.lgbm import LightGBMForecaster, all_pairs, window_features
from tests.feature_fixtures import FEATURE_CONFIG, HORIZON, make_feature_panel
from tests.synthetic import SYNTHETIC_CONFIG, file_stores

GROUP = "B"
MODEL_CONFIG = {
    "name": "lgbm",
    "history_days": 7,
    "mean_windows": [7, 28],
    "static_features": ["store_nbr_id", "family_id"],
    "max_train_rows": 1_000_000,
    "num_boost_round": 20,
    "early_stopping_rounds": 5,
    "log_period": 0,
    "params": {
        "objective": "l1",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "num_threads": 2,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    },
}
SUBSAMPLE_ROWS = 500
REFIT_ROUNDS = 7


def harness_vs_fast_path(forecaster, result, validation_panel: pd.DataFrame) -> float:
    """Largest difference between harness predictions and the array path, 3 origins."""
    origins = evaluation_origins("val", SYNTHETIC_CONFIG)[:3]
    features = forecaster.pipeline.transform(validation_panel, HORIZON)
    arrays = arrays_for_group(features, GROUP, HORIZON, FEATURE_CONFIG)
    series_index, origin_index = all_pairs(arrays, origins)
    table, _, _ = window_features(
        arrays, series_index, origin_index, HORIZON, MODEL_CONFIG
    )
    z = forecaster.booster.predict(
        table, num_iteration=forecaster.booster.best_iteration or None
    )
    keys = np.array(arrays.series, dtype=object)[np.repeat(series_index, HORIZON)]
    fast = forecaster.pipeline.target.inverse_transform(
        z, keys[:, 0].astype(int), keys[:, 1].astype(str)
    )
    harness = result.predictions.set_index(["origin_date", "store_nbr", "family", "h"])[
        "y_pred"
    ]
    dates = arrays.dates[np.repeat(origin_index, HORIZON)]
    h = np.tile(np.arange(1, HORIZON + 1), len(series_index))
    index = list(zip(dates, keys[:, 0].astype(int), keys[:, 1], h, strict=True))
    return float(np.abs(harness.loc[index].to_numpy() - fast).max())


def predictions_ignore_the_future(forecaster, validation_panel: pd.DataFrame) -> bool:
    """Predictions are unchanged when every target and past-only value after the origin changes."""
    origin = evaluation_origins("val", SYNTHETIC_CONFIG)[2]
    perturbed = validation_panel.copy()
    after = perturbed["date"] > origin
    for column in columns_with("target") + columns_with("past_only"):
        perturbed.loc[after, column] = perturbed.loc[after, column] * 5 + 11
    clean = forecaster.predict(
        *cut_inputs(validation_panel, origin, HORIZON), origin, SYNTHETIC_CONFIG
    )
    changed = forecaster.predict(
        *cut_inputs(perturbed, origin, HORIZON), origin, SYNTHETIC_CONFIG
    )
    return bool(clean.equals(changed))


def subsampled_rows(validation_panel: pd.DataFrame, results_dir: Path) -> int:
    small = {**MODEL_CONFIG, "max_train_rows": SUBSAMPLE_ROWS, "num_boost_round": 2}
    forecaster = LightGBMForecaster(
        small, FEATURE_CONFIG, GROUP, "lgbm_small", None, results_dir
    )
    train_end = get_periods(SYNTHETIC_CONFIG)["train"][1]
    forecaster.fit(
        validation_panel.loc[validation_panel["date"] <= train_end], SYNTHETIC_CONFIG
    )
    return int(forecaster.summary["train_rows"])


def refit_on_train_and_val(panel: pd.DataFrame, results_dir: Path) -> dict:
    """Final-refit path: no validation panel, a fixed number of rounds, scored on test."""
    refit_config = {**MODEL_CONFIG, "num_boost_round": REFIT_ROUNDS}
    forecaster = LightGBMForecaster(
        refit_config, FEATURE_CONFIG, GROUP, "lgbm_refit", None, results_dir
    )
    run_backtest(
        forecaster,
        panel,
        "test",
        {**SYNTHETIC_CONFIG, "allow_test": True},
        **file_stores(results_dir),
    )
    return {
        "rounds": int(forecaster.summary["epochs"]),
        "trees": forecaster.booster.current_iteration(),
        "target": REFIT_ROUNDS,
        "fit_end": str(forecaster.pipeline.fit_end.date()),
    }


def main(results_dir: Path, output: Path) -> None:
    panel = make_feature_panel()
    validation_panel = panel.loc[
        panel["date"] <= get_periods(SYNTHETIC_CONFIG)["val"][1]
    ]
    forecaster = LightGBMForecaster(
        MODEL_CONFIG, FEATURE_CONFIG, GROUP, "lgbm_test", validation_panel, results_dir
    )
    result = run_backtest(
        forecaster,
        validation_panel,
        "val",
        SYNTHETIC_CONFIG,
        **file_stores(results_dir),
    )
    registered = pd.read_csv(results_dir / "runs" / "runs.csv").iloc[-1]
    summary = pd.read_csv(
        results_dir / "metrics" / "lgbm_test_training_summary.csv"
    ).iloc[0]
    checks = {
        "harness_vs_fast_max_abs_diff": harness_vs_fast_path(
            forecaster, result, validation_panel
        ),
        "predictions_ignore_the_future": predictions_ignore_the_future(
            forecaster, validation_panel
        ),
        "registered": {
            key: (value.item() if hasattr(value, "item") else value)
            for key, value in registered[
                ["run_name", "model", "status", "device", "n_params"]
            ].items()
        },
        "n_leaves": int(forecaster.summary["n_parameters"]),
        "epochs": int(summary["epochs"]),
        "best_epoch": int(summary["best_epoch"]),
        "num_boost_round": MODEL_CONFIG["num_boost_round"],
        "early_stopping_rounds": MODEL_CONFIG["early_stopping_rounds"],
        "subsampled_rows": subsampled_rows(validation_panel, results_dir),
        "subsample_target": SUBSAMPLE_ROWS,
        "refit": refit_on_train_and_val(panel, results_dir),
        "torch_loaded": "torch" in sys.modules,
    }
    output.write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
