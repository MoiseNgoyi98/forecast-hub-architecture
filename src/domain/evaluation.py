"""Rules of the rolling-origin evaluation shared by every model.

The harness, not the model, decides what the model sees: at each origin it
cuts the past rows and the known-in-advance future rows from the schema
availability (principle P2), and it joins the actuals and the closed-day mask
itself. The protocol is described in docs/forecasting/protocol.md; the use case that runs
a backtest and writes its files is src/application/backtest.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.domain.forecaster import FORECAST_COLUMNS
from src.domain.metrics import mase_scale, mean_series_mase, metrics_by_horizon
from src.domain.periods import get_periods
from src.domain.schema import CLOSED_FLAG, PANEL_COLUMNS, columns_with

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
