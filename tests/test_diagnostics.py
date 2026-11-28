"""Tests for the model-analysis helpers (src/application/analysis/diagnostics.py), on small hand-made data."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.application.analysis.diagnostics import (
    CLOSURE_NEIGHBOUR,
    HOLIDAY,
    OTHER,
    SPIKE,
    acf_bound,
    classify_errors,
    error_table,
    example_cases,
    holiday_episodes,
    largest_errors,
    load_analysis_panel,
    promotion_shares,
    representative_series,
    residual_acf,
    seed_mean_forecast,
    spaced_origins,
    with_reference_flag,
)
from src.domain.ports import PanelSource

RULES = {
    "closure_neighbour_days": 1,
    "holiday_neighbour_days": 1,
    "spike_ratio": 1.5,
    "level_window_days": 5,
}


def forecasts(y_pred: list[float], y_true=(10.0, 20.0), mask=(1, 1)) -> pd.DataFrame:
    """Two forecast rows of one series at h = 1 and 2 from one origin."""
    return pd.DataFrame(
        {
            "origin_date": pd.Timestamp("2017-01-01"),
            "store_nbr": 1,
            "family": "MEATS",
            "h": [1, 2],
            "target_date": pd.to_datetime(["2017-01-02", "2017-01-03"]),
            "y_true": list(y_true),
            "y_pred": y_pred,
            "model": "run",
            "mask": list(mask),
        }
    )


def daily_panel(n_days: int = 10, stores: tuple[int, ...] = (1,)) -> pd.DataFrame:
    """A panel of one family per store, constant sales of 100 and no flag set."""
    dates = pd.date_range("2017-01-01", periods=n_days)
    rows = [
        {
            "date": date,
            "store_nbr": store,
            "family": "MEATS",
            "sales": 100.0,
            "onpromotion": 0,
            "promo_recorded": 1,
            "is_closed": 0,
            "holiday_national": 0,
            "is_event": 0,
            "is_holiday_any": 0,
            "earthquake_period": 0,
        }
        for store in stores
        for date in dates
    ]
    return pd.DataFrame(rows)


class RecordingPanels(PanelSource):
    """A panel source that records the configuration it is asked to read with."""

    def __init__(self) -> None:
        self.seen: dict = {}

    def load(self, config: dict) -> pd.DataFrame:
        self.seen = dict(config)
        return pd.DataFrame()

    def save(self, panel: pd.DataFrame, config: dict) -> None:
        raise AssertionError("the analysis never writes the panel")

    def known_future(self, config: dict, after, until) -> pd.DataFrame:
        raise AssertionError("the analysis reads the panel through load")


def test_load_analysis_panel_refuses_before_the_test_summary(tmp_path) -> None:
    with pytest.raises(PermissionError, match="locked"):
        load_analysis_panel(
            {"allow_test": False}, tmp_path / "test_summary.csv", RecordingPanels()
        )


def test_load_analysis_panel_opens_the_lock_in_memory_only(tmp_path) -> None:
    summary = tmp_path / "test_summary.csv"
    summary.write_text("model\n")
    panels = RecordingPanels()
    config = {"allow_test": False}
    load_analysis_panel(config, summary, panels)
    assert panels.seen["allow_test"] is True
    assert config["allow_test"] is False  # the caller's config is untouched


def test_seed_mean_forecast_averages_predictions() -> None:
    mean = seed_mean_forecast(
        [forecasts([8.0, 22.0]), forecasts([12.0, 26.0])], "gru_B"
    )
    assert mean["y_pred"].tolist() == [10.0, 24.0]
    assert (mean["model"] == "gru_B").all()
    assert mean["y_true"].tolist() == [10.0, 20.0]


def test_seed_mean_forecast_rejects_runs_on_different_rows() -> None:
    with pytest.raises(ValueError, match="same rows"):
        seed_mean_forecast(
            [forecasts([1.0, 2.0]), forecasts([1.0, 2.0], y_true=(10.0, 21.0))], "m"
        )


def test_error_table_wape_bias_and_undefined_slice() -> None:
    table = pd.concat(
        [
            forecasts([12.0, 16.0]).assign(family="A"),  # errors +2, -4 on actuals 30
            forecasts([1.0, 2.0], y_true=(0.0, 0.0)).assign(family="B"),
            forecasts([99.0, 30.0], mask=(0, 1)).assign(family="C"),  # first row closed
        ]
    )
    result = error_table(table, ["family"]).set_index("family")
    assert result.loc["A", "wape"] == pytest.approx(6 / 30)
    assert result.loc["A", "bias"] == pytest.approx(-2 / 30)
    assert result.loc["A", "n_scored"] == 2
    assert math.isnan(result.loc["B", "wape"]) and math.isnan(result.loc["B", "bias"])
    assert result.loc["C", "n_scored"] == 1
    assert result.loc["C", "bias"] == pytest.approx(0.5)


def test_representative_series_distinct_roles() -> None:
    dates = pd.date_range("2016-01-01", periods=4)
    # (total sales, promotion days, coefficient of variation) per store:
    # 1: (400, 4, 0), 2: (20, 0, 0.8), 3: (24, 2, 0), 4: (80, 1, 0.5).
    sales = {
        1: [100, 100, 100, 100],
        2: [1, 9, 1, 9],
        3: [6, 6, 6, 6],
        4: [10, 30, 10, 30],
    }
    promo = {1: [1, 1, 1, 1], 2: [0, 0, 0, 0], 3: [1, 1, 0, 0], 4: [1, 0, 0, 0]}
    rows = [
        {
            "date": date,
            "store_nbr": store,
            "family": "A",
            "sales": float(sales[store][i]),
            "onpromotion": promo[store][i],
            "is_closed": 0,
        }
        for store in sales
        for i, date in enumerate(dates)
    ]
    chosen = representative_series(
        pd.DataFrame(rows),
        ["highest_volume", "lowest_volume", "most_promotion_days", "most_irregular"],
    ).set_index("role")
    assert chosen.loc["highest_volume", "store_nbr"] == 1
    assert chosen.loc["lowest_volume", "store_nbr"] == 2
    # The top-ranked series of the last two roles (1 and 2) are taken: next in rank.
    assert chosen.loc["most_promotion_days", "store_nbr"] == 3
    assert chosen.loc["most_irregular", "store_nbr"] == 4
    assert chosen.loc["most_irregular", "value"] == pytest.approx(0.5)


def test_spaced_origins_first_middle_last() -> None:
    origins = pd.date_range("2017-01-01", periods=11)
    picked = spaced_origins(origins, 3)
    assert picked == [origins[0], origins[5], origins[10]]


def test_holiday_episodes_group_consecutive_days() -> None:
    panel = daily_panel(10)
    panel.loc[
        panel["date"].isin(pd.to_datetime(["2017-01-03", "2017-01-04"])),
        "holiday_national",
    ] = 1
    panel.loc[panel["date"] == pd.Timestamp("2017-01-08"), "is_event"] = 1
    assert holiday_episodes(panel) == [
        (pd.Timestamp("2017-01-03"), pd.Timestamp("2017-01-04")),
        (pd.Timestamp("2017-01-08"), pd.Timestamp("2017-01-08")),
    ]


def test_classify_errors_categories_in_priority_order() -> None:
    panel = daily_panel(20)
    panel.loc[panel["date"] == pd.Timestamp("2017-01-03"), ["is_closed", "sales"]] = [
        1,
        0.0,
    ]
    panel.loc[panel["date"] == pd.Timestamp("2017-01-08"), "is_holiday_any"] = 1
    panel.loc[panel["date"] == pd.Timestamp("2017-01-12"), "sales"] = 400.0
    targets = pd.to_datetime(["2017-01-04", "2017-01-09", "2017-01-12", "2017-01-16"])
    errors = pd.DataFrame(
        {
            "target_date": targets,
            "store_nbr": 1,
            "family": "MEATS",
            "y_true": [100.0, 100.0, 400.0, 100.0],
        }
    )
    categories = classify_errors(errors, panel, RULES)["category"].tolist()
    assert categories == [CLOSURE_NEIGHBOUR, HOLIDAY, SPIKE, OTHER]


def test_largest_errors_and_example_cases() -> None:
    table = pd.concat(
        [
            forecasts([30.0, 20.0]),  # +20
            forecasts([10.0, 5.0]).assign(h=[3, 4]),  # -15 on the second row
            forecasts([11.0, 20.0], mask=(0, 1)).assign(
                h=[5, 6]
            ),  # closed row is skipped
        ]
    )
    top = largest_errors(table, 2)
    assert top["abs_error"].tolist() == [20.0, 15.0]
    assert top["direction"].tolist() == ["over", "under"]
    top["category"] = [OTHER, OTHER]
    cases = example_cases(top, 3)
    assert cases["direction"].tolist() == ["over", "under"]  # only two rows exist


def test_residual_acf_matches_the_usual_estimator_and_skips_gaps() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=200)
    centred = values - values.mean()
    expected_lag1 = (centred[1:] * centred[:-1]).sum() / (centred**2).sum()
    assert residual_acf(values, 3)[0] == pytest.approx(expected_lag1)

    weekly = np.tile([5.0, -1, -1, -1, -1, -1, 0], 20)
    acf = residual_acf(weekly, 14)
    assert acf[6] > 0.8 and acf[13] > 0.8  # lags 7 and 14
    with_gap = weekly.copy()
    with_gap[10] = np.nan
    assert residual_acf(with_gap, 7)[6] > 0.8
    with pytest.raises(ValueError, match="Constant"):
        residual_acf(np.ones(10), 2)


def test_acf_bound() -> None:
    assert acf_bound(100, 1.96) == pytest.approx(0.196)


def test_promotion_shares_per_period_and_family() -> None:
    panel = daily_panel(4)
    panel["onpromotion"] = [0, 3, 1, 1]
    panel["promo_recorded"] = [0, 1, 1, 1]
    panel.loc[3, "is_closed"] = 1  # closed day is not counted
    periods = {
        "train": (pd.Timestamp("2017-01-01"), pd.Timestamp("2017-01-02")),
        "val": (pd.Timestamp("2017-01-03"), pd.Timestamp("2017-01-04")),
    }
    shares = promotion_shares(panel, periods).set_index(["period", "family"])
    assert shares.loc[("train", "all"), "share"] == pytest.approx(0.5)
    assert shares.loc[("train", "all"), "share_recorded"] == pytest.approx(1.0)
    assert shares.loc[("val", "MEATS"), "n_open_days"] == 1


def test_with_reference_flag_uses_the_copied_day() -> None:
    panel = daily_panel(10)
    panel.loc[panel["date"] == pd.Timestamp("2017-01-02"), "earthquake_period"] = 1
    flagged = with_reference_flag(
        forecasts([1.0, 2.0]).assign(
            target_date=pd.to_datetime(["2017-01-09", "2017-01-10"])
        ),
        panel,
        7,
        "earthquake_period",
    )
    assert flagged["reference_date"].tolist() == list(
        pd.to_datetime(["2017-01-02", "2017-01-03"])
    )
    assert flagged["reference_earthquake_period"].tolist() == [1, 0]
    with pytest.raises(ValueError, match="outside"):
        with_reference_flag(forecasts([1.0, 2.0]), panel, 7, "earthquake_period")


def test_with_reference_flag_rejects_a_series_specific_flag() -> None:
    panel = daily_panel(10, stores=(1, 2))
    panel.loc[
        (panel["store_nbr"] == 1) & (panel["date"] == pd.Timestamp("2017-01-02")),
        "earthquake_period",
    ] = 1
    with pytest.raises(ValueError, match="same for every series"):
        with_reference_flag(forecasts([1.0, 2.0]), panel, 1, "earthquake_period")
