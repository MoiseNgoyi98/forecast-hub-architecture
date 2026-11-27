"""Rolling-origin evaluation harness shared by every model.

The harness, not the model, decides what the model sees: at each origin it
cuts the past rows and the known-in-advance future rows from the schema
availability (principle P2), calls ``predict``, then joins the actuals and
the closed-day mask itself. The protocol is described in docs/protocol.md.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.configuration import config_hash
from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.domain.metrics import (
    mase_scale,
    mean_series_mase,
    metrics_by_horizon,
    validate_predictions,
)
from src.domain.periods import evaluation_origins, get_periods, slice_period
from src.domain.schema import CLOSED_FLAG, PANEL_COLUMNS, columns_with
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.run_registry import append_run

SERIES_KEYS = ["store_nbr", "family"]
PREDICTION_ORDER = [
    "origin_date",
    "store_nbr",
    "family",
    "h",
    "target_date",
    "y_true",
    "y_pred",
    "model",
    "mask",
]
METRIC_ORDER = [
    "model",
    "split",
    "h",
    "n_scored",
    "mae",
    "rmse",
    "wape",
    "mase",
    "gain_vs_naive",
    "gain_vs_best_naive",
    "seed",
    "config_hash",
    "runtime_s",
]
# The model is fitted on every period before the evaluated one (refit policy).
FIT_UNTIL = {"val": "train", "test": "val"}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BacktestResult:
    """Predictions and score tables of one model on one period."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame
    metrics_by_h: pd.DataFrame
    by_family: pd.DataFrame
    by_store: pd.DataFrame


def fit_columns() -> list[str]:
    """Every panel column except flags, plus ``is_closed`` to mask closed days in the loss."""
    return [
        name
        for name, spec in PANEL_COLUMNS.items()
        if spec.availability != "flag" or name == CLOSED_FLAG
    ]


def past_columns() -> list[str]:
    """Every panel column except flags."""
    flags = set(columns_with("flag"))
    return [name for name in PANEL_COLUMNS if name not in flags]


def future_columns() -> list[str]:
    """Known-in-advance and static columns, the only ones allowed after the origin."""
    return columns_with("known_future") + columns_with("static")


def cut_inputs(
    panel: pd.DataFrame, origin: pd.Timestamp, horizon: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``past`` (dates <= origin) and ``future_known`` (origin+1 ... origin+horizon)."""
    dates = panel["date"]
    past = panel.loc[dates <= origin, past_columns()]
    last_target = origin + pd.Timedelta(days=horizon)
    future_known = panel.loc[
        (dates > origin) & (dates <= last_target), future_columns()
    ]
    return past.reset_index(drop=True), future_known.reset_index(drop=True)


def check_forecast(
    forecast: pd.DataFrame, series: set[tuple[int, str]], horizon: int, model_name: str
) -> None:
    """Fail unless the forecast has exactly one value per (series, h = 1 ... horizon)."""
    if list(forecast.columns) != FORECAST_COLUMNS:
        raise ValueError(
            f"{model_name}: forecast columns {list(forecast.columns)}, expected {FORECAST_COLUMNS}."
        )
    keys = list(
        zip(
            forecast["store_nbr"].astype(int),
            forecast["family"].astype(str),
            forecast["h"].astype(int),
            strict=True,
        )
    )
    expected = {
        (store, family, h) for store, family in series for h in range(1, horizon + 1)
    }
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(
            f"{model_name}: forecast must have one row per series and h = 1 ... {horizon}."
        )
    if forecast["y_pred"].isna().any():
        raise ValueError(f"{model_name}: NaN in y_pred.")


def attach_actuals(
    forecasts: pd.DataFrame, targets: pd.DataFrame, model_name: str
) -> pd.DataFrame:
    """Add target_date, y_true and mask (= 1 - is_closed) from the period rows."""
    predictions = forecasts.assign(
        family=forecasts["family"].astype(str),
        target_date=forecasts["origin_date"]
        + pd.to_timedelta(forecasts["h"], unit="D"),
        model=model_name,
    )
    actuals = targets[["date", *SERIES_KEYS, "sales", CLOSED_FLAG]].rename(
        columns={"date": "target_date", "sales": "y_true"}
    )
    actuals = actuals.assign(family=actuals["family"].astype(str))
    predictions = predictions.merge(
        actuals, on=["target_date", *SERIES_KEYS], how="left", validate="many_to_one"
    )
    if predictions["y_true"].isna().any():
        raise ValueError("Some target dates have no actual in the evaluated period.")
    predictions["y_true"] = predictions["y_true"].astype("float64")
    predictions["mask"] = (1 - predictions[CLOSED_FLAG]).astype("int8")
    predictions["h"] = predictions["h"].astype("int16")
    return predictions[PREDICTION_ORDER]


def train_mase_scales(panel: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """MASE scale of every series from its train-period sales (open days only)."""
    train_end = get_periods(config)["train"][1]
    train = panel.loc[panel["date"] <= train_end].sort_values("date")
    lag = config["evaluation"]["mase_lag"]
    scales = {
        (int(store), str(family)): mase_scale(rows["sales"], 1 - rows[CLOSED_FLAG], lag)
        for (store, family), rows in train.groupby(SERIES_KEYS, observed=True)
    }
    return pd.Series(scales, name="scale").rename_axis(SERIES_KEYS)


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


def score_table(
    predictions: pd.DataFrame,
    horizons: list[int],
    scales: pd.Series,
    reference_wapes: dict[str, pd.Series | None],
    context: dict[str, Any],
    max_horizon: int,
) -> pd.DataFrame:
    """Metrics per horizon with MASE, gains vs the baselines and run metadata.

    ``reference_wapes`` maps each gain column to the reference WAPE per h;
    ``None`` leaves the column NaN.
    """
    table = metrics_by_horizon(predictions, horizons, max_horizon=max_horizon)
    table = table.merge(mean_series_mase(predictions, scales, horizons), on="h")
    for column, wapes in reference_wapes.items():
        table[column] = (
            float("nan") if wapes is None else 1 - table["wape"] / table["h"].map(wapes)
        )
    return table.assign(**context)[METRIC_ORDER]


def group_table(
    predictions: pd.DataFrame,
    horizons: list[int],
    column: str,
    context: dict[str, Any],
    max_horizon: int,
) -> pd.DataFrame:
    """Metrics per horizon and per value of ``column`` (family or store)."""
    table = metrics_by_horizon(predictions, horizons, [column], max_horizon=max_horizon)
    return table.assign(model=context["model"], split=context["split"])[
        ["model", "split", *table.columns]
    ]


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
