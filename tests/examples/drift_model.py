"""A forecasting model added without changing any existing file.

Seasonal naive with drift: the sales of the same weekday one week earlier,
plus the series' daily trend measured on the fitting period. The model is one
class; one decorator registers its builder under the name ``drift``, which a
model configuration then selects (``model.name: drift``). The harness cuts its
inputs, guards them against leakage and scores its forecasts as for every
other model.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.baselines import forecast_rows
from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.infrastructure.model_factory import MODELS

DAYS_PER_WEEK = 7


class DriftForecaster(Forecaster):
    """``y(origin + h) = y(same weekday, last week) + trend * days between them``.

    Args:
        trend_days: Length of the two windows, at the start and at the end of
            the fitting period, whose mean sales give the daily trend.
    """

    def __init__(self, trend_days: int) -> None:
        self.name = "drift"
        self.trend_days = trend_days
        self.daily_trend: pd.Series | None = None

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        sales = train_panel.pivot(
            index="date", columns=["store_nbr", "family"], values="sales"
        )
        first = sales.iloc[: self.trend_days].mean()
        last = sales.iloc[-self.trend_days :].mean()
        self.daily_trend = (last - first) / (len(sales) - self.trend_days)

    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        if self.daily_trend is None:
            raise RuntimeError("drift: predict called before fit.")
        sales = past.pivot(
            index="date", columns=["store_nbr", "family"], values="sales"
        )
        forecasts = []
        for h in range(1, config["output_length"] + 1):
            days_back = DAYS_PER_WEEK * math.ceil(h / DAYS_PER_WEEK)
            source = sales.loc[origin + pd.Timedelta(days=h - days_back)]
            forecasts.append(forecast_rows(source + self.daily_trend * days_back, h))
        return pd.concat(forecasts, ignore_index=True)[FORECAST_COLUMNS]


@MODELS.register("drift")
def drift_model(
    model_config: dict[str, Any],
    group: str,
    run_name: str,
    feature_config: dict[str, Any],
    validation_panel: pd.DataFrame | None,
    results_dir: Path | None,
) -> Forecaster:
    return DriftForecaster(model_config["model"]["trend_days"])
