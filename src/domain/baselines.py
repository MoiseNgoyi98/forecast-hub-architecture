"""Simple baselines built from past values of the same weekday."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.domain.registry import Registry

# A closed source day is replaced by the same weekday one week earlier, so the
# weekly pattern is kept.
DAYS_PER_WEEK = 7


class SeasonalNaive(Forecaster):
    """Forecast ``y(origin + h)`` with ``y(origin + h - season * ceil(h / season))``.

    With season 7 this is the last observed value of the same weekday; with
    season 364 (52 weeks) it is the same weekday one year earlier. When the
    source day is a calendar closure (December 25, January 1), its 0 would be
    copied into the forecast, so the source steps back one week until it is
    open. Store-specific closures are flags and are not visible to the model.
    """

    def __init__(self, season: int) -> None:
        if season % DAYS_PER_WEEK != 0:
            raise ValueError(f"season must be a multiple of {DAYS_PER_WEEK} days.")
        self.season = season
        self.name = f"naive_lag{season}"

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        """Nothing to fit: the forecast only copies past values."""

    def source_date(
        self, origin: pd.Timestamp, h: int, closed_dates: set
    ) -> pd.Timestamp:
        """Date whose sales are copied for horizon ``h``; always <= origin."""
        offset = h - self.season * math.ceil(h / self.season)
        source = origin + pd.Timedelta(days=offset)
        while source in closed_dates:
            source -= pd.Timedelta(days=DAYS_PER_WEEK)
        return source

    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        sales = past.pivot(
            index="date", columns=["store_nbr", "family"], values="sales"
        )
        closed_dates = set(past.loc[past["is_closed_calendar"] == 1, "date"])

        forecasts = []
        for h in range(1, config["output_length"] + 1):
            source = self.source_date(origin, h, closed_dates)
            if source not in sales.index:
                raise ValueError(
                    f"{self.name}: source day {source.date()} for h={h} is before the panel start."
                )
            forecasts.append(forecast_rows(sales.loc[source], h))
        return pd.concat(forecasts, ignore_index=True)[FORECAST_COLUMNS]


def forecast_rows(values: pd.Series, h: int) -> pd.DataFrame:
    """Forecast rows of one horizon from values indexed by (store_nbr, family)."""
    return pd.DataFrame(
        {
            "store_nbr": values.index.get_level_values("store_nbr"),
            "family": values.index.get_level_values("family"),
            "h": h,
            "y_pred": values.to_numpy(),
        }
    )


class SeasonalMean(Forecaster):
    """Mean of the same weekday over the last ``weeks`` weeks up to the origin.

    For horizon h, the candidate days are the most recent day <= origin with
    the target's weekday and the ``weeks - 1`` same weekdays before it.
    Calendar closures among them are skipped, so the mean is over open days
    only. Averaging several weeks smooths one-off spikes that a single-week
    copy (``naive_lag7``) repeats.
    """

    def __init__(self, weeks: int) -> None:
        if weeks < 1:
            raise ValueError("weeks must be at least 1.")
        self.weeks = weeks
        self.name = f"naive_mean{weeks}w"

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        """Nothing to fit: the forecast only averages past values."""

    def source_dates(
        self, origin: pd.Timestamp, h: int, closed_dates: set
    ) -> list[pd.Timestamp]:
        """Open days averaged for horizon ``h``; all <= origin."""
        latest = origin + pd.Timedelta(
            days=h - DAYS_PER_WEEK * math.ceil(h / DAYS_PER_WEEK)
        )
        candidates = [
            latest - pd.Timedelta(days=DAYS_PER_WEEK * week)
            for week in range(self.weeks)
        ]
        return [day for day in candidates if day not in closed_dates]

    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        sales = past.pivot(
            index="date", columns=["store_nbr", "family"], values="sales"
        )
        closed_dates = set(past.loc[past["is_closed_calendar"] == 1, "date"])

        forecasts = []
        for h in range(1, config["output_length"] + 1):
            sources = self.source_dates(origin, h, closed_dates)
            if not sources:
                raise ValueError(
                    f"{self.name}: every candidate day for h={h} is closed."
                )
            missing = [day for day in sources if day not in sales.index]
            if missing:
                raise ValueError(
                    f"{self.name}: source day {missing[0].date()} is before the panel start."
                )
            forecasts.append(forecast_rows(sales.loc[sources].mean(), h))
        return pd.concat(forecasts, ignore_index=True)[FORECAST_COLUMNS]


# Each family of baselines builds its configured instances; a new family is
# one more registered builder, and the lookup below does not change.
BASELINE_FAMILIES: Registry[list[Forecaster]] = Registry("baseline family")


@BASELINE_FAMILIES.register("seasonal_naive")
def seasonal_naive_baselines(config: dict[str, Any]) -> list[Forecaster]:
    return [SeasonalNaive(season) for season in config["baselines"]["seasons"]]


@BASELINE_FAMILIES.register("seasonal_mean")
def seasonal_mean_baselines(config: dict[str, Any]) -> list[Forecaster]:
    return [SeasonalMean(config["baselines"]["mean_weeks"])]


def baseline_model(name: str, config: dict[str, Any]) -> Forecaster:
    """The configured baseline called ``name`` (e.g. ``naive_lag7``, ``naive_mean4w``).

    Raises:
        ValueError: if no configured baseline has that name.
    """
    by_name = {
        model.name: model
        for family in BASELINE_FAMILIES.names()
        for model in BASELINE_FAMILIES.create(family, config)
    }
    if name not in by_name:
        raise ValueError(f"Unknown baseline '{name}'; known: {sorted(by_name)}.")
    return by_name[name]
