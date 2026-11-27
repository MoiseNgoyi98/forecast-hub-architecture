"""Backtest use case: fit a model, forecast every origin of a period, score, write.

The rules it applies (input cutting, checks, actuals, score tables) are those
of src/domain/evaluation.py; this module adds the run itself, the result files
and the run registry entry.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.configuration import config_hash
from src.domain.evaluation import (
    FIT_UNTIL,
    SERIES_KEYS,
    BacktestResult,
    attach_actuals,
    check_forecast,
    cut_inputs,
    fit_columns,
    group_table,
    score_table,
    train_mase_scales,
)
from src.domain.forecaster import Forecaster
from src.domain.metrics import validate_predictions
from src.domain.periods import evaluation_origins, get_periods, slice_period
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.run_registry import append_run

logger = logging.getLogger(__name__)


def baseline_wape(
    baseline: str, period: str, metrics_dir: Path, suffix: str
) -> pd.Series:
    """WAPE per h of a baseline that was evaluated before, read from its metrics file."""
    path = metrics_dir / f"{baseline}_{period}{suffix}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Run the baseline '{baseline}' on '{period}' first: {path}."
        )
    return pd.read_csv(path).set_index("h")["wape"]


def best_naive_wape(
    naive_models: list[str], period: str, metrics_dir: Path, suffix: str
) -> pd.Series:
    """Lowest stored WAPE per h among the seasonal-naive baselines."""
    wapes = pd.concat(
        [baseline_wape(name, period, metrics_dir, suffix) for name in naive_models],
        axis=1,
    )
    return wapes.min(axis=1)


def run_backtest(
    model: Forecaster,
    panel: pd.DataFrame,
    period: str,
    config: dict[str, Any],
    baseline: str | None = None,
    output_dir: Path | None = None,
    reference_dir: Path | None = None,
    registry_path: Path | None = None,
) -> BacktestResult:
    """Fit ``model``, forecast every origin of ``period``, score and write the results.

    Args:
        model: The forecaster to evaluate.
        panel: The panel from :func:`src.infrastructure.panel_store.load_panel`.
        period: ``"val"`` or ``"test"``; test raises while ``allow_test`` is false.
        config: The base configuration.
        baseline: Model name whose WAPE gives ``gain_vs_naive``. Its metrics
            files must already exist, unless it is ``model`` itself. When it is
            given, ``gain_vs_best_naive`` is also computed from the stored
            metrics of ``evaluation.naive_models``, except for those baselines
            themselves (see :func:`fill_best_naive_gain`).
        output_dir: Results root; defaults to ``paths.results``.
        reference_dir: Metrics directory of the stored baselines used for the
            gains; defaults to ``output_dir``'s metrics (tuning runs write
            elsewhere but compare with the official baselines).
        registry_path: Run registry; defaults to ``output_dir/runs/runs.csv``.
    """
    # slice_period enforces the test lock before anything is fitted or forecast.
    targets = slice_period(panel, period, config)
    origins = evaluation_origins(period, config)
    horizon = config["output_length"]
    fit_end = get_periods(config)[FIT_UNTIL[period]][1]
    series = {
        (int(store), str(family))
        for store, family in panel[SERIES_KEYS]
        .drop_duplicates()
        .itertuples(index=False)
    }

    start = time.perf_counter()
    fit_rows = panel.loc[panel["date"] <= fit_end, fit_columns()]
    model.fit(fit_rows.reset_index(drop=True), config)
    fit_s = time.perf_counter() - start
    forecasts = []
    for origin in origins:
        past, future_known = cut_inputs(panel, origin, horizon)
        forecast = model.predict(past, future_known, origin, config)
        check_forecast(forecast, series, horizon, model.name)
        forecasts.append(forecast.assign(origin_date=origin))
    runtime_s = round(time.perf_counter() - start, 2)
    inference_s = runtime_s - fit_s
    logger.info(
        "%s on %s: %d origins in %.1f s.", model.name, period, len(origins), runtime_s
    )

    predictions = attach_actuals(
        pd.concat(forecasts, ignore_index=True), targets, model.name
    )
    validate_predictions(predictions, horizon)

    results_dir = output_dir or PROJECT_ROOT / config["paths"]["results"]
    metrics_dir = reference_dir or results_dir / "metrics"
    scales = train_mase_scales(panel, config)
    context = {
        "model": model.name,
        "split": period,
        "seed": config["seed"],
        "config_hash": config_hash(config),
        "runtime_s": runtime_s,
    }
    naive_models = config["evaluation"]["naive_models"]
    all_horizons = list(range(1, horizon + 1))
    tables = {}
    for suffix, horizons in (("", config["horizons"]), ("_by_h", all_horizons)):
        references: dict[str, pd.Series | None] = {
            "gain_vs_naive": None,
            "gain_vs_best_naive": None,
        }
        if baseline is not None and baseline != model.name:
            references["gain_vs_naive"] = baseline_wape(
                baseline, period, metrics_dir, suffix
            )
        if baseline is not None and model.name not in naive_models:
            references["gain_vs_best_naive"] = best_naive_wape(
                naive_models, period, metrics_dir, suffix
            )
        tables[suffix] = score_table(
            predictions, horizons, scales, references, context, horizon
        )
        if baseline == model.name:
            tables[suffix]["gain_vs_naive"] = 0.0

    result = BacktestResult(
        predictions=predictions,
        metrics=tables[""],
        metrics_by_h=tables["_by_h"],
        by_family=group_table(
            predictions, config["horizons"], "family", context, horizon
        ),
        by_store=group_table(
            predictions, config["horizons"], "store_nbr", context, horizon
        ),
    )
    write_results(result, model.name, period, results_dir)
    append_run(
        {
            "run_name": model.name,
            "period": period,
            "model": model.name,
            "seed": config["seed"],
            "device": "cpu",
            "n_params": 0,
            "train_s": round(fit_s, 2),
            "inference_s": round(inference_s, 2),
            "total_s": round(time.perf_counter() - start, 2),
            "config_hash": context["config_hash"],
            # Neural models add architecture, group, device, size and epochs.
            **model.run_info(),
        },
        registry_path or results_dir / "runs" / "runs.csv",
    )
    return result


def write_results(
    result: BacktestResult, model_name: str, period: str, results_dir: Path
) -> None:
    """Write predictions and score tables as CSV under ``results_dir``."""
    stem = f"{model_name}_{period}"
    files = {
        results_dir / "predictions" / f"{stem}.csv": result.predictions,
        results_dir / "metrics" / f"{stem}.csv": result.metrics,
        results_dir / "metrics" / f"{stem}_by_h.csv": result.metrics_by_h,
        results_dir / "metrics" / f"{stem}_by_family.csv": result.by_family,
        results_dir / "metrics" / f"{stem}_by_store.csv": result.by_store,
    }
    for path, table in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, date_format="%Y-%m-%d")
    logger.info("Wrote %d files for %s.", len(files), stem)


def fill_best_naive_gain(
    period: str, config: dict[str, Any], output_dir: Path | None = None
) -> None:
    """Write ``gain_vs_best_naive`` into the stored metrics of the naive baselines.

    A baseline's own gain needs the scores of every baseline, so it can only
    be filled once all of them have been evaluated on ``period``.
    """
    metrics_dir = (output_dir or PROJECT_ROOT / config["paths"]["results"]) / "metrics"
    naive_models = config["evaluation"]["naive_models"]
    for suffix in ("", "_by_h"):
        best = best_naive_wape(naive_models, period, metrics_dir, suffix)
        for name in naive_models:
            path = metrics_dir / f"{name}_{period}{suffix}.csv"
            table = pd.read_csv(path)
            table["gain_vs_best_naive"] = 1 - table["wape"] / table["h"].map(best)
            table.to_csv(path, index=False)
