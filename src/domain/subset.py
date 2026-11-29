"""Selection of the store x family subset (decisions D1 and D2).

Every selection function first drops rows dated after ``train_end``, so the
subset can never depend on validation or test sales (principle P3 in docs/forecasting/decisions.md).
The structural-check helpers at the bottom are the only functions meant to
see later periods, and they return pass/fail lists, never sales levels.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.domain import audit


def _up_to(train: pd.DataFrame, train_end: str) -> pd.DataFrame:
    return train.loc[train["date"] <= pd.Timestamp(train_end)]


def family_eligibility(
    train: pd.DataFrame,
    train_end: str,
    max_zero_share: float,
    level_drop_ratio: float,
    reference_quantile: float,
) -> pd.DataFrame:
    """Volume, zero share and gap months per family, with an ``eligible`` flag (D1).

    Zero shares and monthly levels are computed after store opening, so
    pre-opening zeros do not count against a family.
    """
    train = _up_to(train, train_end)
    opened = audit.drop_pre_opening_rows(train)
    level_ratio = audit.monthly_level_ratio(opened, reference_quantile)
    gap_months = audit.low_level_months(level_ratio, level_drop_ratio)

    table = audit.sales_ranking(train, "family")[["total_sales", "rank"]]
    table["zero_share_after_opening"] = audit.zero_sales_share(opened, "family")
    table["n_gap_months"] = [len(gap_months.get(str(f), [])) for f in table.index]
    table["eligible"] = (table["n_gap_months"] == 0) & (
        table["zero_share_after_opening"] < max_zero_share
    )
    return table


def select_families(
    train: pd.DataFrame,
    train_end: str,
    n_families: int,
    max_zero_share: float,
    level_drop_ratio: float,
    reference_quantile: float,
) -> list[str]:
    """The ``n_families`` largest eligible families by TRAIN volume (D1)."""
    table = family_eligibility(
        train, train_end, max_zero_share, level_drop_ratio, reference_quantile
    )
    eligible = table.loc[table["eligible"]].index.astype(str).tolist()
    if len(eligible) < n_families:
        raise ValueError(
            f"Only {len(eligible)} eligible families, {n_families} needed."
        )
    return eligible[:n_families]


def store_eligibility(
    train: pd.DataFrame, stores: pd.DataFrame, train_end: str, closure_min_days: int
) -> pd.DataFrame:
    """Volume, opening and closure status per store, with an ``eligible`` flag (D2)."""
    train = _up_to(train, train_end)
    first_sale = audit.first_positive_sale_date(train)
    late = audit.late_opening_stores(first_sale).index
    closed = audit.store_closure_runs(train, closure_min_days)["store_nbr"].unique()

    table = audit.sales_ranking(train, "store_nbr")[["total_sales", "rank"]]
    table = table.join(stores.set_index("store_nbr")[["city", "type", "cluster"]])
    table["first_sale"] = first_sale
    table["no_train_sales"] = table["first_sale"].isna()
    table["late_opener"] = table.index.isin(late)
    table["has_closure"] = table.index.isin(closed)
    table["eligible"] = ~(
        table["no_train_sales"] | table["late_opener"] | table["has_closure"]
    )
    return table


def select_stores(
    train: pd.DataFrame,
    stores: pd.DataFrame,
    train_end: str,
    n_stores: int,
    max_per_city: int,
    closure_min_days: int,
) -> list[int]:
    """The ``n_stores`` largest eligible stores, at most ``max_per_city`` per city (D2).

    Greedy in volume order: a store is skipped when its city is already full,
    and the next eligible store takes its place.
    """
    table = store_eligibility(train, stores, train_end, closure_min_days)
    selected: list[int] = []
    per_city: dict[str, int] = {}
    for store_nbr, row in table.loc[table["eligible"]].iterrows():
        if per_city.get(row["city"], 0) >= max_per_city:
            continue
        selected.append(int(store_nbr))
        per_city[row["city"]] = per_city.get(row["city"], 0) + 1
        if len(selected) == n_stores:
            return selected
    raise ValueError(
        f"Only {len(selected)} stores satisfy the rule, {n_stores} needed."
    )


def check_grid_has_sales(
    train: pd.DataFrame, train_end: str, stores: list[int], families: list[str]
) -> None:
    """Raise if any selected store x family pair never sells in TRAIN after opening."""
    train = _up_to(train, train_end)
    opened = audit.drop_pre_opening_rows(train)
    grid = opened.loc[
        opened["store_nbr"].isin(stores) & opened["family"].isin(families)
    ]
    never = audit.never_selling_pairs(grid)
    pairs_with_rows = set(
        zip(grid["store_nbr"], grid["family"].astype(str), strict=True)
    )
    missing = {(s, f) for s in stores for f in families} - pairs_with_rows
    if len(never) or missing:
        raise ValueError(
            "Selected grid has pairs without TRAIN sales: "
            f"{never.to_dict('records')} {sorted(missing)}"
        )


def _select_series(
    df: pd.DataFrame, stores: list[int], families: list[str]
) -> pd.DataFrame:
    return df.loc[df["store_nbr"].isin(stores) & df["family"].isin(families)]


def all_zero_family_months(
    period: pd.DataFrame, stores: list[int], families: list[str]
) -> list[dict[str, str]]:
    """(family, month) pairs where the family sells nothing in all selected stores.

    Structural check only: returns the failing pairs, never sales values.
    """
    series = _select_series(period, stores, families)
    month_total = (
        series["sales"]
        .groupby([series["family"].astype(str), series["date"].dt.to_period("M")])
        .sum()
    )
    return [
        {"family": family, "month": str(month)}
        for (family, month), total in month_total.items()
        if total == 0
    ]


def store_zero_stretches(
    period: pd.DataFrame, stores: list[int], families: list[str], min_length: int
) -> list[dict[str, Any]]:
    """Zero stretches of at least ``min_length`` days in each selected store.

    Unlike :func:`audit.store_closure_runs`, leading zeros are kept: in a
    later period every selected store is already open, so a zero start is a
    closure, not an opening. Structural check only: returns dates, not values.
    """
    series = _select_series(period, stores, families)
    store_daily = series.groupby(["date", "store_nbr"])["sales"].sum().unstack()
    calendar = pd.date_range(period["date"].min(), period["date"].max())
    store_daily = store_daily.reindex(calendar)
    stretches = []
    for store_nbr, daily in store_daily.items():
        for run in audit.zero_runs(daily, min_length).itertuples():
            stretches.append(
                {
                    "store_nbr": int(store_nbr),
                    "start": run.start.date().isoformat(),
                    "end": run.end.date().isoformat(),
                    "length_days": int(run.length_days),
                }
            )
    return stretches
