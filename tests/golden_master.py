"""Golden master of the forecasts and scores: shared helpers and the fixture writer.

The fixtures in tests/golden/ hold the forecasts of the current code at ten
fixed validation origins; tests/golden/README.md says how they were built.
Rebuild them only when a change of forecasts is intended:

    python -m tests.golden_master write [--overwrite]

LightGBM always runs in a fresh interpreter that never imports PyTorch (the
two OpenMP runtimes crash in one process, see tests/lgbm_worker.py):

    python -m tests.golden_master lgbm OUTPUT_DIR [--fits N]

This module imports PyTorch only when a saved network is restored
(:func:`restored_network`, through the model store of
src/infrastructure/torch/model_store.py).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.application.backtest import run_backtest
from src.application.experiments import ExperimentBuilder
from src.domain.baselines import baseline_model
from src.domain.evaluation import (
    SERIES_KEYS,
    BacktestResult,
    attach_actuals,
    check_forecast,
    cut_inputs,
)
from src.domain.forecaster import Forecaster, PretrainedForecaster
from src.domain.metrics import validate_predictions
from src.domain.periods import evaluation_origins, slice_period
from src.infrastructure.config import load_config, load_feature_config
from src.infrastructure.model_configs import YamlConfigSource
from src.infrastructure.model_factory import RegistryModelFactory
from src.infrastructure.panel_store import load_panel
from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT
from src.infrastructure.result_store import FileResultStore
from tests.synthetic import file_stores

GOLDEN_DIR = Path(__file__).parent / "golden"
PERIOD = "val"
N_ORIGINS = 10
BASELINES = ("naive_lag7", "naive_lag364", "naive_mean4w")
# Selection runs with seed 42 and the final refit of the main model.
NEURAL_RUNS = ("gru_B", "transformer_B", "gru_B_refit_seed42")
LIGHTGBM_MODEL = "lgbm"
LIGHTGBM_GROUP = "B"
LIGHTGBM_SEED = 42
LIGHTGBM_RUN = "lgbm_B_seed42"
SCORE_COLUMNS = ["n_scored", "mae", "rmse", "wape", "mase"]
LIGHTGBM_REPORT = "report.json"
LIGHTGBM_FORECASTS = "golden_forecasts.parquet"
WORKER_TIMEOUT_S = 1800


def base_config() -> dict[str, Any]:
    """configs/base.yaml as it is: the test lock stays closed."""
    return load_config(BASE_CONFIG_PATH)


def golden_origins(config: dict[str, Any]) -> pd.DatetimeIndex:
    """Ten validation origins evenly spread from the first to the last one."""
    origins = evaluation_origins(PERIOD, config)
    positions = np.linspace(0, len(origins) - 1, N_ORIGINS).round().astype(int)
    return origins[positions]


def saved_network_exists(run_name: str, config: dict[str, Any]) -> bool:
    return (PROJECT_ROOT / config["paths"]["models"] / run_name / "best.pt").exists()


def restored_network(run_name: str, config: dict[str, Any]) -> Forecaster:
    """A saved network of models/, on the CPU, scored as it is (no refit)."""
    # Imported here: this module also runs LightGBM, which must not share a
    # process with PyTorch.
    from src.infrastructure.torch.model_store import TorchModelStore

    store = TorchModelStore(PROJECT_ROOT / config["paths"]["models"], device="cpu")
    return PretrainedForecaster(store.load(run_name))


def fixture_path(run_name: str) -> Path:
    return GOLDEN_DIR / f"forecasts_{run_name}.parquet"


def read_fixture(run_name: str) -> pd.DataFrame:
    return pd.read_parquet(fixture_path(run_name))


def stored_metrics_path(
    run_name: str, config: dict[str, Any], suffix: str = ""
) -> Path:
    results_dir = PROJECT_ROOT / config["paths"]["results"]
    return results_dir / "metrics" / f"{run_name}_{PERIOD}{suffix}.csv"


def forecast_at_origins(
    model: Forecaster,
    panel: pd.DataFrame,
    origins: pd.DatetimeIndex,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Forecasts of a fitted model at ``origins``, cut and scored rows as in the harness.

    Same steps as the loop of ``run_backtest`` (cut the inputs, predict, check,
    join the actuals), without fitting and without writing any file.
    """
    horizon = config["output_length"]
    series = {
        (int(store), str(family))
        for store, family in panel[SERIES_KEYS]
        .drop_duplicates()
        .itertuples(index=False)
    }
    forecasts = []
    for origin in origins:
        past, future_known = cut_inputs(panel, origin, horizon)
        forecast = model.predict(past, future_known, origin, config)
        check_forecast(forecast, series, horizon, model.name)
        forecasts.append(forecast.assign(origin_date=origin))
    predictions = attach_actuals(
        pd.concat(forecasts, ignore_index=True),
        slice_period(panel, PERIOD, config),
        model.name,
    )
    validate_predictions(predictions, horizon)
    return predictions


def score_period(
    model: Forecaster, panel: pd.DataFrame, config: dict[str, Any], output_dir: Path
) -> BacktestResult:
    """Full validation backtest through the harness; every file goes under ``output_dir``.

    The gains read the stored baseline scores, as in the original runs.
    """
    return run_backtest(
        model,
        panel,
        PERIOD,
        config,
        **file_stores(output_dir),
        baseline=config["evaluation"]["baseline_model"],
        references=FileResultStore(PROJECT_ROOT / config["paths"]["results"]),
    )


def score_differences(
    result: BacktestResult, run_name: str, config: dict[str, Any]
) -> dict[str, float]:
    """Largest relative difference per score between a backtest and the stored metrics.

    Covers h = 7, 14, 28 (``{run}_val.csv``) and h = 1 ... 28 (``_by_h.csv``).
    """
    differences = {}
    for suffix, table in (("", result.metrics), ("_by_h", result.metrics_by_h)):
        stored = pd.read_csv(stored_metrics_path(run_name, config, suffix))
        if stored["h"].tolist() != table["h"].tolist():
            raise ValueError(
                f"{run_name}{suffix}: horizons differ from the stored table."
            )
        for column in SCORE_COLUMNS:
            new = table[column].to_numpy(dtype=np.float64)
            old = stored[column].to_numpy(dtype=np.float64)
            differences[f"{column}{suffix}"] = float(
                np.max(np.abs(new - old) / np.abs(old))
            )
    return differences


def lightgbm_forecaster(
    panel: pd.DataFrame, config: dict[str, Any], results_dir: Path
) -> Forecaster:
    """LightGBM with the frozen settings of configs/final/lgbm.yaml, as in its seed runs.

    It is fitted on the train period; the validation origins of ``panel`` only
    choose the early-stopping round, exactly as in the stored validation run.
    """
    experiment = (
        ExperimentBuilder(YamlConfigSource(), LIGHTGBM_MODEL)
        .group(LIGHTGBM_GROUP)
        .base(config)
        .frozen()
        .named(LIGHTGBM_RUN)
        .build()
    )
    return RegistryModelFactory(results_dir).create(
        experiment.model_config,
        experiment.group,
        experiment.run_name,
        load_feature_config(),
        panel,
    )


def run_lightgbm(output_dir: Path, fits: int) -> None:
    """Fit LightGBM ``fits`` times; store golden-origin forecasts and a JSON report."""
    config = {**base_config(), "seed": LIGHTGBM_SEED}
    panel = load_panel(config)
    origins = golden_origins(config)
    report: dict[str, Any] = {"fits": []}
    for fit in range(1, fits + 1):
        fit_dir = output_dir / f"fit{fit}"
        forecaster = lightgbm_forecaster(panel, config, fit_dir)
        result = score_period(forecaster, panel, config, fit_dir)
        forecast_at_origins(forecaster, panel, origins, config).to_parquet(
            fit_dir / LIGHTGBM_FORECASTS, index=False
        )
        summary = forecaster.summary
        report["fits"].append(
            {
                "rounds_trained": int(summary["epochs"]),
                "best_round": int(summary["best_epoch"]),
                "n_leaves": int(summary["n_parameters"]),
                "train_rows": int(summary["train_rows"]),
                "training_seconds": round(float(summary["training_seconds"]), 1),
                "score_differences": score_differences(result, LIGHTGBM_RUN, config),
            }
        )
    report["torch_loaded"] = "torch" in sys.modules
    (output_dir / LIGHTGBM_REPORT).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def lightgbm_in_subprocess(output_dir: Path, fits: int) -> dict[str, Any]:
    """Run :func:`run_lightgbm` in a fresh interpreter and return its report."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.golden_master",
            "lgbm",
            str(output_dir),
            "--fits",
            str(fits),
        ],
        cwd=PROJECT_ROOT,
        check=True,
        timeout=WORKER_TIMEOUT_S,
    )
    return json.loads((output_dir / LIGHTGBM_REPORT).read_text(encoding="utf-8"))


def save_fixture(predictions: pd.DataFrame, run_name: str, overwrite: bool) -> None:
    path = fixture_path(run_name)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(path, index=False)
    print(f"wrote {path.relative_to(PROJECT_ROOT)} ({len(predictions):,} rows)")


def write_fixtures(overwrite: bool) -> None:
    """Record the golden forecasts of every baseline, saved network and LightGBM."""
    config = base_config()
    panel = load_panel(config)
    origins = golden_origins(config)
    for name in BASELINES:
        model = baseline_model(name, config)
        save_fixture(
            forecast_at_origins(model, panel, origins, config), name, overwrite
        )
    for run_name in NEURAL_RUNS:
        model = restored_network(run_name, config)
        save_fixture(
            forecast_at_origins(model, panel, origins, config), run_name, overwrite
        )

    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        report = lightgbm_in_subprocess(output_dir, fits=2)
        first, second = (
            pd.read_parquet(output_dir / f"fit{fit}" / LIGHTGBM_FORECASTS)
            for fit in (1, 2)
        )
        print(json.dumps(report, indent=2))
        if not first.equals(second):
            gap = np.abs(first["y_pred"] - second["y_pred"]).max()
            print(f"LightGBM fits differ (max |diff| {gap}): no fixture written.")
            return
        save_fixture(first, LIGHTGBM_RUN, overwrite)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="rebuild the fixtures in tests/golden/")
    write.add_argument("--overwrite", action="store_true")
    lgbm = commands.add_parser("lgbm", help="LightGBM fits in this process")
    lgbm.add_argument("output_dir", type=Path)
    lgbm.add_argument("--fits", type=int, default=1)
    args = parser.parse_args()
    if args.command == "write":
        write_fixtures(args.overwrite)
    else:
        run_lightgbm(args.output_dir, args.fits)


if __name__ == "__main__":
    main()
