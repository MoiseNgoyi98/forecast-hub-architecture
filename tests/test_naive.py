"""Tests for the seasonal-naive baselines in src/domain/baselines.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.domain.baselines import SeasonalMean, SeasonalNaive
from src.domain.evaluation import cut_inputs
from src.domain.metrics import wape
from src.domain.periods import evaluation_origins
from tests.synthetic import SYNTHETIC_CONFIG, make_synthetic_panel


def make_past(n_days: int, origin: str = "2020-03-31") -> pd.DataFrame:
    """One series whose sales are the day index (0, 1, 2 ...), all days open."""
    dates = pd.date_range(end=origin, periods=n_days)
    return pd.DataFrame(
        {
            "date": dates,
            "store_nbr": 1,
            "family": "A",
            "sales": np.arange(n_days, dtype=float),
            "is_closed_calendar": 0,
        }
    )


def forecast_by_h(model: SeasonalNaive, past: pd.DataFrame, horizon: int) -> pd.Series:
    origin = past["date"].max()
    forecast = model.predict(past, pd.DataFrame(), origin, {"output_length": horizon})
    return forecast.set_index("h")["y_pred"]


def test_weekly_series_is_forecast_exactly() -> None:
    panel = make_synthetic_panel()
    # Each series repeats the same weekly profile; no day is closed.
    panel["sales"] = (10.0 * panel["store_nbr"] + panel["date"].dt.day_of_week).astype(
        "float32"
    )
    panel["is_closed_calendar"] = 0
    horizon = SYNTHETIC_CONFIG["output_length"]
    model = SeasonalNaive(7)

    errors = []
    for origin in evaluation_origins("val", SYNTHETIC_CONFIG):
        past, future_known = cut_inputs(panel, origin, horizon)
        forecast = model.predict(past, future_known, origin, SYNTHETIC_CONFIG)
        forecast["target_date"] = origin + pd.to_timedelta(forecast["h"], unit="D")
        actual = forecast.merge(
            panel.rename(columns={"date": "target_date"}),
            on=["target_date", "store_nbr", "family"],
        )
        errors.append(wape(actual["sales"], actual["y_pred"]))
    assert errors == [0.0] * len(errors)


def test_lag7_source_days() -> None:
    past = make_past(21)
    last = past["sales"].iloc[-1]
    by_h = forecast_by_h(SeasonalNaive(7), past, horizon=14)
    # h = 1 copies origin - 6, h = 7 and h = 14 copy the origin itself.
    assert by_h[1] == last - 6
    assert by_h[7] == last
    assert by_h[8] == last - 6
    assert by_h[14] == last


def test_closed_source_day_steps_back_one_week() -> None:
    past = make_past(21)
    past.loc[past.index[-1], "is_closed_calendar"] = 1  # the origin is a closed day
    last = past["sales"].iloc[-1]
    by_h = forecast_by_h(SeasonalNaive(7), past, horizon=14)
    assert by_h[7] == last - 7
    assert by_h[14] == last - 7
    assert by_h[6] == last - 1  # source days that are open are untouched


def test_two_closed_weeks_step_back_twice() -> None:
    past = make_past(21)
    past.loc[past.index[[-1, -8]], "is_closed_calendar"] = 1
    last = past["sales"].iloc[-1]
    assert forecast_by_h(SeasonalNaive(7), past, horizon=7)[7] == last - 14


def test_lag364_copies_same_weekday_one_year_earlier() -> None:
    past = make_past(400)
    last = past["sales"].iloc[-1]
    by_h = forecast_by_h(SeasonalNaive(364), past, horizon=28)
    assert by_h[1] == last + 1 - 364
    assert by_h[28] == last + 28 - 364


def test_source_before_panel_start_raises() -> None:
    with pytest.raises(ValueError, match="before the panel start"):
        forecast_by_h(SeasonalNaive(364), make_past(100), horizon=7)


def test_season_must_be_whole_weeks() -> None:
    with pytest.raises(ValueError, match="multiple of 7"):
        SeasonalNaive(365)


def test_names() -> None:
    assert SeasonalNaive(7).name == "naive_lag7"
    assert SeasonalNaive(364).name == "naive_lag364"


def test_seasonal_mean_averages_the_last_four_same_weekdays() -> None:
    past = make_past(35)  # sales = day index; the origin has index 34
    by_h = forecast_by_h(SeasonalMean(4), past, horizon=14)
    # h = 7 and 14: origin, -7, -14, -21 -> mean of 34, 27, 20, 13.
    assert by_h[7] == pytest.approx((34 + 27 + 20 + 13) / 4)
    assert by_h[14] == by_h[7]
    # h = 1: origin - 6 and three weeks before.
    assert by_h[1] == pytest.approx((28 + 21 + 14 + 7) / 4)


def test_seasonal_mean_skips_closed_days() -> None:
    past = make_past(35)
    past.loc[past.index[-1], "is_closed_calendar"] = 1  # the origin is closed
    by_h = forecast_by_h(SeasonalMean(4), past, horizon=7)
    assert by_h[7] == pytest.approx((27 + 20 + 13) / 3)


def test_seasonal_mean_on_a_weekly_series_is_exact() -> None:
    past = make_past(35)
    past["sales"] = past["date"].dt.day_of_week.astype(float) * 10
    by_h = forecast_by_h(SeasonalMean(4), past, horizon=14)
    origin = past["date"].max()
    for h in (1, 5, 14):
        assert by_h[h] == ((origin + pd.Timedelta(days=h)).day_of_week) * 10


def test_seasonal_mean_name_and_short_history() -> None:
    assert SeasonalMean(4).name == "naive_mean4w"
    with pytest.raises(ValueError, match="before the panel start"):
        forecast_by_h(SeasonalMean(4), make_past(10), horizon=7)
