"""Pure audit functions for the raw Favorita data.

Every function takes DataFrames and returns numbers, Series or DataFrames; none
of them reads files or plots, so each one can be unit-tested on toy data.

Scope rule: structural checks may use a file's full date range, but
anything about sales *behaviour* must be called on data restricted to the
TRAIN period with :func:`restrict_to_period` first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

TRAIN_KEYS = ["date", "store_nbr", "family"]
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass(frozen=True)
class AuditReport:
    """The audit numbers (``summary``, JSON-like) and tables by name."""

    summary: dict[str, Any]
    tables: dict[str, pd.DataFrame | pd.Series]


def restrict_to_period(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Keep the rows whose ``date`` lies in ``[start, end]`` (both inclusive)."""
    in_period = df["date"].between(pd.Timestamp(start), pd.Timestamp(end))
    return df.loc[in_period]


def file_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Rows, columns, dtypes, memory and date range of one loaded file."""
    overview: dict[str, Any] = {
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_mb": round(df.memory_usage(deep=True).sum() / 2**20, 2),
    }
    if "date" in df.columns:
        overview["min_date"] = df["date"].min().date().isoformat()
        overview["max_date"] = df["date"].max().date().isoformat()
    return overview


def missing_calendar_dates(dates: pd.Series) -> pd.DatetimeIndex:
    """Calendar days between the first and last date that never appear."""
    full_calendar = pd.date_range(dates.min(), dates.max(), freq="D")
    return full_calendar.difference(pd.DatetimeIndex(dates.unique()))


def find_duplicate_keys(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """All rows whose key combination appears more than once."""
    return df.loc[df.duplicated(subset=keys, keep=False)]


def non_integer_sales_share(train: pd.DataFrame) -> pd.Series:
    """Share of positive-sales rows with a fractional value, per family.

    A high share suggests the family is sold by weight (kg) rather than by unit,
    which matters for how the target is interpreted and rounded.
    """
    positive = train.loc[train["sales"] > 0]
    is_fractional = positive["sales"] != np.floor(positive["sales"])
    return is_fractional.groupby(positive["family"], observed=True).mean().sort_values()


def train_structure(train: pd.DataFrame) -> dict[str, Any]:
    """Shape and integrity checks of train.csv over its full date range."""
    n_stores = train["store_nbr"].nunique()
    n_families = train["family"].nunique()
    n_dates = train["date"].nunique()
    missing_dates = missing_calendar_dates(train["date"])
    duplicates = find_duplicate_keys(train, TRAIN_KEYS)
    non_integer = non_integer_sales_share(train)
    return {
        "n_stores": n_stores,
        "n_families": n_families,
        "n_dates": n_dates,
        "expected_rows": n_stores * n_families * n_dates,
        "actual_rows": len(train),
        "missing_calendar_dates": [d.date().isoformat() for d in missing_dates],
        "n_duplicate_key_rows": len(duplicates),
        "n_negative_sales": int((train["sales"] < 0).sum()),
        "n_missing_values": {col: int(n) for col, n in train.isna().sum().items()},
        "families_with_fractional_sales": {
            family: round(float(share), 4)
            for family, share in non_integer.items()
            if share > 0
        },
    }


def zero_sales_share(train: pd.DataFrame, by: str) -> pd.Series:
    """Share of rows with zero sales, grouped by ``by`` (descending)."""
    is_zero = train["sales"] == 0
    return is_zero.groupby(train[by], observed=True).mean().sort_values(ascending=False)


def first_positive_sale_date(train: pd.DataFrame, by: str = "store_nbr") -> pd.Series:
    """First date with sales > 0 per group; groups that never sell are NaT."""
    groups = train[by].unique()
    first_dates = train.loc[train["sales"] > 0].groupby(by, observed=True)["date"].min()
    return first_dates.reindex(groups).sort_index()


def late_opening_stores(first_sale: pd.Series) -> pd.Series:
    """Stores whose first sale comes after the median first-sale date.

    Comparing with the period start is misleading: almost every store is closed
    on January 1, so its first sale is January 2 even though it was open from
    the start. The median first-sale date is the "normal" start of trading.
    """
    return first_sale.loc[first_sale > first_sale.median()]


def zero_runs(daily_values: pd.Series, min_length: int) -> pd.DataFrame:
    """Runs of consecutive zero values of at least ``min_length`` days.

    Args:
        daily_values: Values indexed by a complete daily DatetimeIndex. Missing
            calendar days must be reindexed first (as NaN) so that a gap in the
            file is not silently counted as part of a run.
        min_length: Minimum run length in days to report.

    Returns:
        One row per run with ``start``, ``end`` and ``length_days``.
    """
    is_zero = (daily_values == 0).to_numpy()
    # A new run id starts each time the zero/non-zero state flips.
    run_id = np.cumsum(np.r_[True, is_zero[1:] != is_zero[:-1]])
    runs = (
        pd.DataFrame({"date": daily_values.index, "run_id": run_id, "is_zero": is_zero})
        .loc[lambda frame: frame["is_zero"]]
        .groupby("run_id")["date"]
        .agg(start="min", end="max", length_days="size")
        .reset_index(drop=True)
    )
    return runs.loc[runs["length_days"] >= min_length].reset_index(drop=True)


def store_closure_runs(train: pd.DataFrame, min_length: int) -> pd.DataFrame:
    """Zero-sales stretches of whole stores, after each store's first sale.

    Zeros before the first sale are store openings, not closures, so they are
    excluded. Days missing from the file (e.g. December 25) are NaN and break
    a run rather than extend it.
    """
    store_daily = (
        train.groupby(["store_nbr", "date"], observed=True)["sales"].sum().unstack(0)
    )
    store_daily = store_daily.reindex(
        pd.date_range(store_daily.index.min(), store_daily.index.max())
    )
    first_sale = first_positive_sale_date(train)

    closures = []
    for store_nbr, daily_sales in store_daily.items():
        if pd.isna(first_sale.get(store_nbr)):
            continue
        runs = zero_runs(daily_sales.loc[first_sale[store_nbr] :], min_length)
        closures.append(runs.assign(store_nbr=store_nbr))
    if not closures:
        return pd.DataFrame(columns=["store_nbr", "start", "end", "length_days"])
    return pd.concat(closures, ignore_index=True)[
        ["store_nbr", "start", "end", "length_days"]
    ]


def never_selling_pairs(train: pd.DataFrame) -> pd.DataFrame:
    """Store x family pairs whose sales are zero on every day of ``train``."""
    total = train.groupby(["store_nbr", "family"], observed=True)["sales"].sum()
    return total.loc[total == 0].reset_index()[["store_nbr", "family"]]


def promo_share_by_year(train: pd.DataFrame) -> pd.Series:
    """Share of rows with ``onpromotion > 0`` per calendar year."""
    has_promo = train["onpromotion"] > 0
    return has_promo.groupby(train["date"].dt.year).mean()


def first_promo_date(train: pd.DataFrame) -> pd.Timestamp:
    """First date on which any row has ``onpromotion > 0``."""
    return train.loc[train["onpromotion"] > 0, "date"].min()


def sales_ranking(train: pd.DataFrame, by: str) -> pd.DataFrame:
    """Total sales per group with share of the grand total and rank (1 = largest)."""
    totals = (
        train.groupby(by, observed=True)["sales"]
        .sum()
        .astype("float64")
        .sort_values(ascending=False)
    )
    return pd.DataFrame(
        {
            "total_sales": totals,
            "share": totals / totals.sum(),
            "rank": np.arange(1, len(totals) + 1),
        }
    ).rename_axis(by)


def daily_total_sales(train: pd.DataFrame) -> pd.Series:
    """Total sales of all rows per date, in float64."""
    # float32 accumulation over ~1,800 rows per day loses visible precision.
    return train["sales"].astype("float64").groupby(train["date"]).sum()


def weekday_profile(train: pd.DataFrame) -> pd.Series:
    """Mean total daily sales per day of week (0 = Monday)."""
    daily_total = daily_total_sales(train)
    return daily_total.groupby(daily_total.index.day_of_week).mean()


def new_year_sales_ratio(train: pd.DataFrame) -> pd.Series:
    """Total sales on each January 1 divided by the median daily total."""
    daily_total = daily_total_sales(train)
    is_new_year = (daily_total.index.month == 1) & (daily_total.index.day == 1)
    return daily_total.loc[is_new_year] / daily_total.median()


def monthly_level_ratio(train: pd.DataFrame, reference_quantile: float) -> pd.DataFrame:
    """Mean daily sales per month and family, relative to a high reference month.

    Using the mean per day (not the monthly sum) keeps February and months
    with a missing December 25 comparable. The reference is an upper quantile
    of the family's monthly levels, not the median: for PRODUCE and BEVERAGES
    more than half of the TRAIN months are under-recorded, so the median would
    itself be a gap level. A ratio far below 1 marks months where a family is
    (almost) not recorded or sits on a different level.
    """
    family_daily = (
        train["sales"]
        .astype("float64")
        .groupby([train["date"], train["family"]], observed=True)
        .sum()
        .unstack()
    )
    monthly_mean = family_daily.groupby(family_daily.index.to_period("M")).mean()
    return monthly_mean / monthly_mean.quantile(reference_quantile)


def low_level_months(
    level_ratio: pd.DataFrame, threshold: float
) -> dict[str, list[str]]:
    """Months (``YYYY-MM``) whose level ratio is below ``threshold``, per family."""
    flagged = {}
    for family, ratios in level_ratio.items():
        months = ratios.index[ratios < threshold]
        if len(months):
            flagged[str(family)] = [str(month) for month in months]
    return flagged


def drop_pre_opening_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Remove each store's rows dated before its first positive sale.

    Pre-opening zeros are not genuine "no demand" days; keeping them inflates
    zero shares of every family by the same amount. Stores that never sell are
    removed entirely.
    """
    first_sale = train["store_nbr"].map(first_positive_sale_date(train))
    return train.loc[train["date"] >= first_sale]


def oil_audit(oil: pd.DataFrame) -> dict[str, Any]:
    """Missing prices and missing days in oil.csv."""
    missing_days = missing_calendar_dates(oil["date"])
    return {
        "min_date": oil["date"].min().date().isoformat(),
        "max_date": oil["date"].max().date().isoformat(),
        "rows": len(oil),
        "n_missing_prices": int(oil["dcoilwtico"].isna().sum()),
        "n_missing_calendar_days": len(missing_days),
        # Oil trades on business days, so missing weekdays are the real gaps.
        "n_missing_weekdays": int((missing_days.day_of_week < 5).sum()),
        "first_row_price_missing": bool(pd.isna(oil["dcoilwtico"].iloc[0])),
    }


def holidays_audit(holidays: pd.DataFrame, stores: pd.DataFrame) -> dict[str, Any]:
    """Counts by type/locale/transferred and locale-name consistency with stores."""
    local_names = set(holidays.loc[holidays["locale"] == "Local", "locale_name"])
    regional_names = set(holidays.loc[holidays["locale"] == "Regional", "locale_name"])
    return {
        "rows": len(holidays),
        "min_date": holidays["date"].min().date().isoformat(),
        "max_date": holidays["date"].max().date().isoformat(),
        "count_by_type": _value_counts(holidays["type"]),
        "count_by_locale": _value_counts(holidays["locale"]),
        "count_by_transferred": {
            str(k): v for k, v in _value_counts(holidays["transferred"]).items()
        },
        # Several events can share a date; a naive join on `date` then
        # duplicates sales rows, which this count makes visible.
        "n_duplicate_dates": int(holidays["date"].duplicated().sum()),
        "n_duplicate_date_locale_name": int(
            holidays.duplicated(subset=["date", "locale_name"]).sum()
        ),
        "local_names_not_in_store_cities": sorted(local_names - set(stores["city"])),
        "regional_names_not_in_store_states": sorted(
            regional_names - set(stores["state"])
        ),
        "store_cities_without_local_holiday": sorted(set(stores["city"]) - local_names),
    }


def transactions_coverage(
    train: pd.DataFrame, transactions: pd.DataFrame
) -> dict[str, Any]:
    """Compare store-days with sales against store-days with transactions.

    Both inputs must already be restricted to the same period.
    """
    store_day_sales = train.groupby(["date", "store_nbr"], observed=True)["sales"].sum()
    selling_days = set(store_day_sales.loc[store_day_sales > 0].index)
    transaction_days = set(
        zip(transactions["date"], transactions["store_nbr"], strict=True)
    )

    sales_without_tx = sorted(selling_days - transaction_days)
    tx_without_sales = sorted(transaction_days - selling_days)
    return {
        "n_store_days_with_sales": len(selling_days),
        "n_store_days_with_transactions": len(transaction_days),
        "n_sales_without_transactions": len(sales_without_tx),
        "n_transactions_without_sales": len(tx_without_sales),
        "dates_sales_without_transactions": _date_counts(sales_without_tx),
        "dates_transactions_without_sales": _date_counts(tx_without_sales),
    }


def stores_audit(stores: pd.DataFrame) -> dict[str, Any]:
    """Counts of stores by type, cluster, city and state."""
    return {
        "n_stores": len(stores),
        "count_by_type": _value_counts(stores["type"]),
        "count_by_cluster": {
            str(k): v for k, v in _value_counts(stores["cluster"]).items()
        },
        "count_by_city": _value_counts(stores["city"]),
        "count_by_state": _value_counts(stores["state"]),
    }


def _value_counts(values: pd.Series) -> dict[Any, int]:
    """Plain-int value counts, sorted by count, for JSON output."""
    return {k: int(v) for k, v in values.value_counts(sort=True).items() if v > 0}


def _date_counts(store_days: list[tuple[pd.Timestamp, int]]) -> dict[str, int]:
    """Number of affected stores per date for a list of (date, store) pairs."""
    dates = pd.Series([date for date, _ in store_days], dtype="datetime64[ns]")
    return {
        d.date().isoformat(): int(n)
        for d, n in dates.value_counts().sort_index().items()
    }
