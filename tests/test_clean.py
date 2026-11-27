"""Tests for src/data/cleaning.py and src/domain/schema.py on synthetic raw frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.domain import cleaning
from src.domain.schema import AVAILABILITIES, PANEL_COLUMNS, columns_with

START, END = "2013-12-20", "2014-04-10"
STORES, FAMILIES = [1, 2], ["A", "B"]
CLOSED_DAYS = ["12-25", "01-01"]
PANEL_CONFIG = {
    "start": START,
    "end": END,
    "closed_days": CLOSED_DAYS,
    "promo_recorded_from": "2014-04-01",
    "payday_day_of_month": 15,
    "earthquake_period": ["2014-03-01", "2014-03-05"],
    "day_off_types": ["Holiday", "Transfer", "Additional", "Bridge"],
    "event_types": ["Event"],
    "work_day_types": ["Work Day"],
    "unforeseeable_event_prefixes": ["Terremoto"],
}


def make_train() -> pd.DataFrame:
    """Stores 1-3, families A-B, daily from START to END without December 25."""
    dates = pd.date_range(START, END)
    dates = dates[dates != "2013-12-25"]
    index = pd.MultiIndex.from_product(
        [dates, [1, 2, 3], FAMILIES], names=cleaning.KEYS
    )
    train = index.to_frame(index=False).assign(sales=5.5, onpromotion=1)
    train["family"] = train["family"].astype("category")
    train["store_nbr"] = train["store_nbr"].astype("int16")
    return train


def make_stores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "store_nbr": pd.Series([1, 2, 3], dtype="int16"),
            "city": pd.Categorical(["Quito", "Manta", "Quito"]),
            "state": pd.Categorical(["Pichincha", "Manabi", "Pichincha"]),
            "type": pd.Categorical(["A", "B", "C"]),
            "cluster": pd.Series([1, 2, 3], dtype="int8"),
        }
    )


def make_holidays() -> pd.DataFrame:
    rows = [
        ("2014-01-10", "Holiday", "National", "Ecuador", "Fiesta", True),
        ("2014-01-13", "Transfer", "National", "Ecuador", "Traslado Fiesta", False),
        # Three rows on one date: national holiday, national event, local holiday.
        ("2014-02-01", "Holiday", "National", "Ecuador", "Fiesta", False),
        ("2014-02-01", "Event", "National", "Ecuador", "Dia de la Madre", False),
        ("2014-02-01", "Holiday", "Local", "Quito", "Fundacion", False),
        ("2014-02-05", "Holiday", "Local", "Manta", "Fundacion", False),
        ("2014-02-06", "Holiday", "Regional", "Pichincha", "Provincia", False),
        ("2014-02-08", "Work Day", "National", "Ecuador", "Recupero", False),
        ("2014-03-02", "Event", "National", "Ecuador", "Terremoto Manabi+1", False),
        ("2014-03-03", "Event", "National", "Ecuador", "Black Friday", False),
    ]
    columns = ["date", "type", "locale", "locale_name", "description", "transferred"]
    holidays = pd.DataFrame(rows, columns=columns)
    holidays["date"] = pd.to_datetime(holidays["date"])
    return holidays.astype(
        {
            "type": "category",
            "locale": "category",
            "locale_name": "category",
            "description": "string",
        }
    )


def make_oil() -> pd.DataFrame:
    dates = pd.bdate_range("2013-12-19", END)
    prices = np.linspace(90.0, 100.0, len(dates))
    prices[3] = np.nan  # a missing business day inside the range
    return pd.DataFrame({"date": dates, "dcoilwtico": prices.astype("float32")})


def make_transactions() -> pd.DataFrame:
    train = make_train().drop_duplicates(["date", "store_nbr"])
    tx = train[["date", "store_nbr"]].assign(transactions=100)
    # Store 2 has no transaction record on 2014-02-10.
    return tx.loc[~((tx["store_nbr"] == 2) & (tx["date"] == "2014-02-10"))]


def make_raw() -> dict[str, pd.DataFrame]:
    return {
        "train": make_train(),
        "stores": make_stores(),
        "oil": make_oil(),
        "holidays_events": make_holidays(),
        "transactions": make_transactions(),
    }


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return cleaning.build_panel(
        make_raw(), STORES, FAMILIES, PANEL_CONFIG, closure_min_days=15
    )


def day(
    panel: pd.DataFrame, date: str, store_nbr: int = 1, family: str = "A"
) -> pd.Series:
    row = panel.loc[
        (panel["date"] == date)
        & (panel["store_nbr"] == store_nbr)
        & (panel["family"] == family)
    ]
    assert len(row) == 1
    return row.iloc[0]


def test_december_25_inserted_closed_and_january_1_closed(panel: pd.DataFrame) -> None:
    christmas = day(panel, "2013-12-25")
    assert christmas["sales"] == 0
    assert christmas["onpromotion"] == 0
    assert christmas["is_closed"] == 1
    assert christmas["is_closed_calendar"] == 1
    assert day(panel, "2014-01-01")["is_closed"] == 1
    assert day(panel, "2014-01-02")["is_closed"] == 0
    # Sales are kept as recorded on every other day (float, not rounded).
    assert day(panel, "2014-01-01")["sales"] == pytest.approx(5.5)


def test_grid_size_and_unique_keys(panel: pd.DataFrame) -> None:
    n_days = len(pd.date_range(START, END))
    assert len(panel) == len(STORES) * len(FAMILIES) * n_days
    assert not panel.duplicated(cleaning.KEYS).any()
    assert set(panel["store_nbr"]) == set(STORES)


def test_grid_fails_on_unexpected_missing_row() -> None:
    train = make_train()
    train = train.loc[~((train["date"] == "2014-02-03") & (train["store_nbr"] == 1))]
    with pytest.raises(ValueError, match="outside closed days"):
        cleaning.build_grid(train, STORES, FAMILIES, START, END, CLOSED_DAYS)


def test_holiday_join_keeps_row_count_with_duplicate_dates() -> None:
    grid = cleaning.build_grid(make_train(), STORES, FAMILIES, START, END, CLOSED_DAYS)
    grid = cleaning.add_static(grid, make_stores())
    aggregated = cleaning.aggregate_holidays(make_holidays(), **_holiday_types())

    joined = cleaning.add_holidays(grid, aggregated)

    assert len(joined) == len(grid)
    feb_1 = joined.loc[
        (joined["date"] == "2014-02-01") & (joined["store_nbr"] == 1)
    ].iloc[0]
    assert (feb_1["holiday_national"], feb_1["is_event"], feb_1["holiday_local"]) == (
        1,
        1,
        1,
    )


def test_transferred_day_is_normal_and_transfer_day_is_holiday(
    panel: pd.DataFrame,
) -> None:
    assert day(panel, "2014-01-10")["is_holiday_any"] == 0
    assert day(panel, "2014-01-13")["holiday_national"] == 1


def test_local_and_regional_holidays_match_store_location(panel: pd.DataFrame) -> None:
    # Local holiday in Manta (store 2 only); regional in Pichincha (store 1 only).
    assert day(panel, "2014-02-05", store_nbr=2)["holiday_local"] == 1
    assert day(panel, "2014-02-05", store_nbr=1)["holiday_local"] == 0
    assert day(panel, "2014-02-06", store_nbr=1)["holiday_regional"] == 1
    assert day(panel, "2014-02-06", store_nbr=2)["holiday_regional"] == 0


def test_work_day_is_not_a_holiday(panel: pd.DataFrame) -> None:
    work_day = day(panel, "2014-02-08")
    assert work_day["is_work_day"] == 1
    assert work_day["is_holiday_any"] == 0


def test_unforeseeable_event_is_not_an_event(panel: pd.DataFrame) -> None:
    assert day(panel, "2014-03-02")["is_event"] == 0  # "Terremoto Manabi+1"
    assert day(panel, "2014-03-03")["is_event"] == 1  # "Black Friday"


def test_earthquake_period_is_a_flag_not_a_feature() -> None:
    assert PANEL_COLUMNS["earthquake_period"].availability == "flag"
    assert "earthquake_period" not in columns_with("known_future")


def test_promo_recorded_switches_on_2014_04_01(panel: pd.DataFrame) -> None:
    assert day(panel, "2014-03-31")["promo_recorded"] == 0
    assert day(panel, "2014-04-01")["promo_recorded"] == 1


def test_calendar_features(panel: pd.DataFrame) -> None:
    assert day(panel, "2014-01-15")["is_payday"] == 1
    assert day(panel, "2014-01-31")["is_payday"] == 1
    assert day(panel, "2014-01-16")["is_payday"] == 0
    assert day(panel, "2014-03-03")["earthquake_period"] == 1
    assert day(panel, "2014-03-06")["earthquake_period"] == 0
    assert day(panel, "2014-01-06")["day_of_week"] == 0  # a Monday


def test_oil_is_causal_after_perturbation() -> None:
    """Changing every oil price after date d leaves all daily values <= d unchanged."""
    cutoff = pd.Timestamp("2014-02-15")  # a Saturday: its value comes from Friday
    oil = make_oil()
    before = cleaning.daily_oil(oil, START, END)

    perturbed = oil.copy()
    after = perturbed["date"] > cutoff
    random_prices = np.random.default_rng(0).uniform(0, 1e3, after.sum())
    perturbed.loc[after, "dcoilwtico"] = random_prices.astype("float32")
    perturbed.loc[perturbed["date"] == "2014-02-17", "dcoilwtico"] = np.nan

    after_perturbation = cleaning.daily_oil(perturbed, START, END)

    pd.testing.assert_series_equal(before.loc[:cutoff], after_perturbation.loc[:cutoff])
    assert not before.loc[cutoff:].equals(after_perturbation.loc[cutoff:])


def test_oil_fails_loudly_on_leading_nan() -> None:
    oil = make_oil()
    oil.loc[oil["date"] <= START, "dcoilwtico"] = np.nan
    with pytest.raises(ValueError, match="still missing"):
        cleaning.daily_oil(oil, START, END)


def test_transactions_missing_kept_as_nan(panel: pd.DataFrame) -> None:
    gap = day(panel, "2014-02-10", store_nbr=2)
    assert np.isnan(gap["transactions"])
    assert gap["transactions_missing"] == 1
    assert day(panel, "2014-02-10", store_nbr=1)["transactions_missing"] == 0


def test_store_closed_dates_flags_pre_opening_and_closure() -> None:
    train = make_train()
    store_3 = train["store_nbr"] == 3
    train.loc[store_3 & (train["date"] < "2014-01-05"), "sales"] = 0.0
    train.loc[store_3 & train["date"].between("2014-02-01", "2014-02-20"), "sales"] = (
        0.0
    )

    closed = cleaning.store_closed_dates(train, [3], min_length=15)

    closed_days = set(closed["date"])
    assert pd.Timestamp("2014-01-04") in closed_days  # pre-opening
    assert pd.Timestamp("2014-01-05") not in closed_days  # first sale
    assert pd.Timestamp("2014-02-10") in closed_days  # 20-day closure
    assert pd.Timestamp("2014-02-21") not in closed_days


def test_every_panel_column_has_an_availability(panel: pd.DataFrame) -> None:
    assert list(panel.columns) == list(PANEL_COLUMNS)
    assert all(spec.availability in AVAILABILITIES for spec in PANEL_COLUMNS.values())
    for name, spec in PANEL_COLUMNS.items():
        assert str(panel[name].dtype) == spec.dtype, name


def _holiday_types() -> dict[str, list[str]]:
    return {
        key: PANEL_CONFIG[key]
        for key in [
            "day_off_types",
            "event_types",
            "work_day_types",
            "unforeseeable_event_prefixes",
        ]
    }


def test_panel_steps_run_in_their_documented_order() -> None:
    assert [step.name for step in cleaning.PANEL_STEPS] == [
        "closed_flags",
        "promo_recorded",
        "calendar",
        "static",
        "holidays",
        "oil",
        "transactions",
        "schema",
    ]


def test_a_new_step_extends_the_panel_without_changing_the_others(
    panel: pd.DataFrame,
) -> None:
    """A step placed before the schema step changes only what it is meant to change."""
    no_promotions = cleaning.PanelStep(
        "no_promotions", lambda rows, inputs: rows.assign(onpromotion=0)
    )
    steps = [*cleaning.PANEL_STEPS[:-1], no_promotions, cleaning.PANEL_STEPS[-1]]
    changed = cleaning.build_panel(
        make_raw(), STORES, FAMILIES, PANEL_CONFIG, closure_min_days=15, steps=steps
    )
    assert (changed["onpromotion"] == 0).all()
    pd.testing.assert_frame_equal(
        changed.drop(columns="onpromotion"), panel.drop(columns="onpromotion")
    )
