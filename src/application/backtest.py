"""Backtest use case: fit a model, forecast every origin of a period, score, store.

The rules it applies (input cutting, checks, actuals, score tables) are those
of src/domain/evaluation.py; this module adds the run itself. Results and the
run registry entry go through the ports of src/domain/ports.py, so the use
case never touches a file.
"""

from __future__ import annotations

import logging
import time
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
from src.domain.leakage import LeakageGuard
from src.domain.metrics import validate_predictions
from src.domain.periods import evaluation_origins, get_periods, slice_period
from src.domain.ports import ResultStore, RunRegistry

logger = logging.getLogger(__name__)


def baseline_wape(
    baseline: str, period: str, store: ResultStore, suffix: str
) -> pd.Series:
    """WAPE per h of a baseline that was evaluated before (fails if it was not)."""
    return store.metrics(baseline, period, suffix).set_index("h")["wape"]


def best_naive_wape(
    naive_models: list[str], period: str, store: ResultStore, suffix: str
) -> pd.Series:
    """Lowest stored WAPE per h among the seasonal-naive baselines."""
    wapes = pd.concat(
        [baseline_wape(name, period, store, suffix) for name in naive_models],
        axis=1,
    )
    return wapes.min(axis=1)


def run_backtest(
    model: Forecaster,
    panel: pd.DataFrame,
    period: str,
    config: dict[str, Any],
    results: ResultStore,
    registry: RunRegistry,
    baseline: str | None = None,
    references: ResultStore | None = None,
) -> BacktestResult:
    """Fit ``model``, forecast every origin of ``period``, score and store the results.

    Args:
        model: The forecaster to evaluate.
        panel: The panel from :func:`src.infrastructure.panel_store.load_panel`.
        period: ``"val"`` or ``"test"``; test raises while ``allow_test`` is false.
        config: The base configuration.
        results: Where the predictions and score tables are stored.
        registry: The run registry that records this run.
        baseline: Model name whose WAPE gives ``gain_vs_naive``. Its scores
            must already be stored, unless it is ``model`` itself. When it is
            given, ``gain_vs_best_naive`` is also computed from the stored
            scores of ``evaluation.naive_models``, except for those baselines
            themselves (see :func:`fill_best_naive_gain`).
        references: Store of the baselines' scores used for the gains;
            defaults to ``results`` (tuning runs store elsewhere but compare
            with the official baselines).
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

    # Every model sees its inputs through the guard: a leak fails loudly.
    model = LeakageGuard(model, horizon)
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

    stored_baselines = references or results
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
                baseline, period, stored_baselines, suffix
            )
        if baseline is not None and model.name not in naive_models:
            references["gain_vs_best_naive"] = best_naive_wape(
                naive_models, period, stored_baselines, suffix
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
    results.save_backtest(result, model.name, period)
    registry.append(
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
        }
    )
    return result


def fill_best_naive_gain(
    period: str, config: dict[str, Any], results: ResultStore
) -> None:
    """Store ``gain_vs_best_naive`` in the score tables of the naive baselines.

    A baseline's own gain needs the scores of every baseline, so it can only
    be filled once all of them have been evaluated on ``period``.
    """
    naive_models = config["evaluation"]["naive_models"]
    for suffix in ("", "_by_h"):
        best = best_naive_wape(naive_models, period, results, suffix)
        for name in naive_models:
            table = results.metrics(name, period, suffix)
            table["gain_vs_best_naive"] = 1 - table["wape"] / table["h"].map(best)
            results.replace_metrics(table, name, period, suffix)
