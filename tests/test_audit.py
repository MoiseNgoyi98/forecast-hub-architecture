"""Tests for src/domain/audit.py on tiny synthetic DataFrames."""

from __future__ import annotations

import pandas as pd
import pytest

from src.domain import audit


def make_train(
    store_sales: dict[int, list[float]], start: str = "2014-01-01"
) -> pd.DataFrame:
    """One-family toy train frame: daily sales per store from ``start``."""
    frames = []
    for store_nbr, sales in store_sales.items():
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range(start, periods=len(sales), freq="D"),
                    "store_nbr": store_nbr,
                    "family": "GROCERY I",
                    "sales": sales,
                    "onpromotion": 0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_missing_calendar_dates_finds_injected_gap() -> None:
    dates = pd.Series(pd.date_range("2014-12-20", "2014-12-31"))
    dates = dates[dates != pd.Timestamp("2014-12-25")]

    missing = audit.missing_calendar_dates(dates)

    assert list(missing) == [pd.Timestamp("2014-12-25")]


def test_find_duplicate_keys_finds_injected_duplicate() -> None:
    train = make_train({1: [1.0, 2.0, 3.0], 2: [4.0, 5.0, 6.0]})
    train = pd.concat([train, train.iloc[[4]]], ignore_index=True)

    duplicates = audit.find_duplicate_keys(train, audit.TRAIN_KEYS)

    assert len(duplicates) == 2
    assert set(duplicates["store_nbr"]) == {2}


def test_first_positive_sale_date() -> None:
    train = make_train(
        {1: [0.0, 0.0, 0.0, 5.0, 0.0], 2: [3.0, 0.0, 1.0, 1.0, 1.0], 3: [0.0] * 5}
    )

    first_sale = audit.first_positive_sale_date(train)

    assert first_sale[1] == pd.Timestamp("2014-01-04")
    assert first_sale[2] == pd.Timestamp("2014-01-01")
    assert pd.isna(first_sale[3])


def test_zero_runs_keeps_15_day_run_and_ignores_10_day_run() -> None:
    values = [1.0] + [0.0] * 15 + [2.0] + [0.0] * 10 + [3.0]
    daily = pd.Series(values, index=pd.date_range("2014-01-01", periods=len(values)))

    runs = audit.zero_runs(daily, min_length=15)

    assert len(runs) == 1
    assert runs.loc[0, "start"] == pd.Timestamp("2014-01-02")
    assert runs.loc[0, "length_days"] == 15


def test_zero_runs_are_broken_by_missing_days() -> None:
    daily = pd.Series(
        [0.0] * 8 + [float("nan")] + [0.0] * 8,
        index=pd.date_range("2014-01-01", periods=17),
    )

    assert audit.zero_runs(daily, min_length=15).empty


def test_store_closure_runs_ignores_pre_opening_zeros() -> None:
    # Store 1: 20 pre-opening zeros, then a 15-day closure. Store 2: always open.
    store_1 = [0.0] * 20 + [5.0] + [0.0] * 15 + [5.0]
    train = make_train({1: store_1, 2: [1.0] * len(store_1)})

    closures = audit.store_closure_runs(train, min_length=15)

    assert closures["store_nbr"].tolist() == [1]
    assert closures.loc[0, "start"] == pd.Timestamp("2014-01-22")
    assert closures.loc[0, "length_days"] == 15


def test_late_opening_stores() -> None:
    first_sale = pd.Series(
        pd.to_datetime(["2013-01-02", "2013-01-02", "2013-01-02", "2015-06-01"]),
        index=[1, 2, 3, 4],
    )

    assert audit.late_opening_stores(first_sale).index.tolist() == [4]


def test_drop_pre_opening_rows() -> None:
    train = make_train({1: [0.0, 0.0, 4.0, 0.0], 2: [0.0] * 4})

    opened = audit.drop_pre_opening_rows(train)

    assert opened["date"].tolist() == list(pd.date_range("2014-01-03", periods=2))
    assert set(opened["store_nbr"]) == {1}


def test_zero_sales_share_and_never_selling_pairs() -> None:
    train = make_train({1: [0.0, 1.0, 0.0, 1.0], 2: [0.0] * 4})

    share = audit.zero_sales_share(train, "store_nbr")
    never = audit.never_selling_pairs(train)

    assert share[1] == pytest.approx(0.5)
    assert share[2] == pytest.approx(1.0)
    assert never["store_nbr"].tolist() == [2]


def test_non_integer_sales_share_ignores_zeros() -> None:
    train = make_train({1: [0.0, 1.5, 2.0, 3.25]})

    share = audit.non_integer_sales_share(train)

    assert share["GROCERY I"] == pytest.approx(2 / 3)


def test_train_structure_counts() -> None:
    train = make_train({1: [1.0, 2.0, -3.0], 2: [1.0, 1.0, 1.0]})
    train = train[train["date"] != pd.Timestamp("2014-01-02")]

    structure = audit.train_structure(train)

    assert structure["expected_rows"] == 2 * 1 * 2
    assert structure["actual_rows"] == 4
    assert structure["missing_calendar_dates"] == ["2014-01-02"]
    assert structure["n_negative_sales"] == 1
    assert structure["n_duplicate_key_rows"] == 0


def test_promo_share_by_year_and_first_promo_date() -> None:
    train = make_train({1: [1.0] * 4}, start="2013-12-30")
    train["onpromotion"] = [0, 0, 3, 0]

    share = audit.promo_share_by_year(train)

    assert share[2013] == 0.0
    assert share[2014] == pytest.approx(0.5)
    assert audit.first_promo_date(train) == pd.Timestamp("2014-01-01")


def test_sales_ranking_orders_and_shares() -> None:
    train = make_train({1: [1.0, 1.0], 2: [3.0, 5.0]})

    ranking = audit.sales_ranking(train, "store_nbr")

    assert ranking.index.tolist() == [2, 1]
    assert ranking["rank"].tolist() == [1, 2]
    assert ranking["share"].sum() == pytest.approx(1.0)


def test_weekday_profile_and_new_year_ratio() -> None:
    # 2014-01-01 is a Wednesday; 14 days give each weekday twice.
    sales = [0.5] + [10.0] * 13
    train = make_train({1: sales})

    profile = audit.weekday_profile(train)
    ratio = audit.new_year_sales_ratio(train)

    assert profile[2] == pytest.approx((0.5 + 10.0) / 2)
    assert ratio.iloc[0] == pytest.approx(0.05)


def test_monthly_level_ratio_flags_unrecorded_month() -> None:
    # Four months at level 10 per day, one month (2014-02) at 0.
    dates = pd.date_range("2014-01-01", "2014-05-31")
    train = pd.DataFrame(
        {
            "date": dates,
            "store_nbr": 1,
            "family": "PRODUCE",
            "sales": [0.0 if d.month == 2 else 10.0 for d in dates],
            "onpromotion": 0,
        }
    )

    ratio = audit.monthly_level_ratio(train, reference_quantile=0.75)

    assert audit.low_level_months(ratio, threshold=0.6) == {"PRODUCE": ["2014-02"]}


def test_restrict_to_period_is_inclusive() -> None:
    train = make_train({1: [1.0] * 5})

    kept = audit.restrict_to_period(train, "2014-01-02", "2014-01-04")

    assert kept["date"].min() == pd.Timestamp("2014-01-02")
    assert kept["date"].max() == pd.Timestamp("2014-01-04")


def test_oil_audit_counts_gaps() -> None:
    oil = pd.DataFrame(
        {
            # Friday, Monday (weekend absent), Wednesday (Tuesday absent).
            "date": pd.to_datetime(["2014-01-03", "2014-01-06", "2014-01-08"]),
            "dcoilwtico": [None, 90.0, None],
        }
    )

    result = audit.oil_audit(oil)

    assert result["n_missing_prices"] == 2
    assert result["n_missing_calendar_days"] == 3
    assert result["n_missing_weekdays"] == 1
    assert result["first_row_price_missing"] is True


def test_holidays_audit_name_matching() -> None:
    stores = pd.DataFrame(
        {
            "store_nbr": [1, 2],
            "city": ["Quito", "Manta"],
            "state": ["Pichincha", "Manabi"],
        }
    )
    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2014-01-01", "2014-01-01", "2014-02-01", "2014-03-01"]
            ),
            "type": ["Holiday", "Event", "Holiday", "Holiday"],
            "locale": ["National", "Local", "Local", "Regional"],
            "locale_name": ["Ecuador", "Quito", "Atlantis", "Pichincha"],
            "transferred": [False, False, True, False],
        }
    )

    result = audit.holidays_audit(holidays, stores)

    assert result["local_names_not_in_store_cities"] == ["Atlantis"]
    assert result["regional_names_not_in_store_states"] == []
    assert result["store_cities_without_local_holiday"] == ["Manta"]
    assert result["n_duplicate_dates"] == 1


def test_transactions_coverage_both_directions() -> None:
    train = make_train({1: [1.0, 1.0, 0.0], 2: [1.0, 1.0, 1.0]})
    transactions = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2014-01-01", "2014-01-02", "2014-01-03", "2014-01-01", "2014-01-03"]
            ),
            "store_nbr": [1, 1, 1, 2, 2],
            "transactions": [10, 10, 10, 10, 10],
        }
    )

    result = audit.transactions_coverage(train, transactions)

    assert result["n_sales_without_transactions"] == 1  # store 2 on 2014-01-02
    assert result["n_transactions_without_sales"] == 1  # store 1 on 2014-01-03
    assert result["dates_sales_without_transactions"] == {"2014-01-02": 1}


def test_stores_audit_and_file_overview() -> None:
    stores = pd.DataFrame(
        {
            "store_nbr": [1, 2, 3],
            "city": ["Quito"] * 3,
            "state": ["Pichincha"] * 3,
            "type": ["A", "A", "D"],
            "cluster": [1, 1, 2],
        }
    )
    train = make_train({1: [1.0, 2.0]})

    assert audit.stores_audit(stores)["count_by_type"] == {"A": 2, "D": 1}
    overview = audit.file_overview(train)
    assert overview["rows"] == 2
    assert (overview["min_date"], overview["max_date"]) == ("2014-01-01", "2014-01-02")
