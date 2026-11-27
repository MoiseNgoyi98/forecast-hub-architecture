"""Cleaning steps that turn the raw files into one daily panel.

Each function does one transformation and can be tested on toy frames.
:func:`build_panel` chains them in the order used by scripts/build_panel.py.
Decisions D3-D7 are documented in docs/decisions.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.domain import audit
from src.domain.schema import PANEL_COLUMNS

KEYS = ["date", "store_nbr", "family"]
# Join keys of each holiday scope; the scope name matches holidays_events.locale.
SCOPE_KEYS = {
    "national": ["date"],
    "regional": ["date", "state"],
    "local": ["date", "city"],
}


def is_calendar_closed(dates: pd.Series, closed_days: list[str]) -> pd.Series:
    """True on the ``MM-DD`` days on which every store is closed (D3)."""
    return dates.dt.strftime("%m-%d").isin(closed_days)


def build_grid(
    train: pd.DataFrame,
    stores: list[int],
    families: list[str],
    start: str,
    end: str,
    closed_days: list[str],
) -> pd.DataFrame:
    """Every (date, store, family) of the subset on a full daily calendar.

    Rows absent from train.csv are inserted with sales = 0 and no promotion,
    which is the true value for a closed store. Any absent row that is not a
    calendar closure day is a data problem, so it raises instead of being
    filled silently.
    """
    grid = pd.MultiIndex.from_product(
        [pd.date_range(start, end, freq="D"), stores, families], names=KEYS
    ).to_frame(index=False)
    grid["store_nbr"] = grid["store_nbr"].astype("int16")

    rows = train.loc[train["store_nbr"].isin(stores) & train["family"].isin(families)]
    rows = rows.astype({"family": "str"})[[*KEYS, "sales", "onpromotion"]]
    panel = grid.merge(rows, on=KEYS, how="left", validate="one_to_one")

    absent = panel["sales"].isna()
    unexpected = absent & ~is_calendar_closed(panel["date"], closed_days)
    if unexpected.any():
        raise ValueError(
            f"{unexpected.sum()} grid rows missing from train.csv outside closed days."
        )
    panel.loc[absent, ["sales", "onpromotion"]] = 0
    return panel


def store_closed_dates(
    train: pd.DataFrame, stores: list[int], min_length: int
) -> pd.DataFrame:
    """(store_nbr, date) pairs before each store's first sale or in a closure stretch.

    Uses the whole store (all families), as in the audit: a store is closed
    when it sells nothing at all, not when one family is out of stock.
    """
    store_rows = train.loc[train["store_nbr"].isin(stores)]
    calendar_start = store_rows["date"].min()
    first_sale = audit.first_positive_sale_date(store_rows)

    closed = []
    for store_nbr, first in first_sale.items():
        # A store that never sells is closed on every day of the file.
        last_pre_opening = (
            store_rows["date"].max() if pd.isna(first) else first - pd.Timedelta(days=1)
        )
        dates = pd.date_range(calendar_start, last_pre_opening)
        closed.append(pd.DataFrame({"store_nbr": store_nbr, "date": dates}))
    for run in audit.store_closure_runs(store_rows, min_length).itertuples():
        dates = pd.date_range(run.start, run.end)
        closed.append(pd.DataFrame({"store_nbr": run.store_nbr, "date": dates}))
    return pd.concat(closed, ignore_index=True).drop_duplicates()


def add_closed_flags(
    panel: pd.DataFrame, closed_dates: pd.DataFrame, closed_days: list[str]
) -> pd.DataFrame:
    """Add ``is_closed_calendar`` (D3 days) and ``is_closed`` (any closure). Sales are kept."""
    panel = panel.copy()
    panel["is_closed_calendar"] = is_calendar_closed(panel["date"], closed_days)
    store_closed = pd.MultiIndex.from_frame(closed_dates[["store_nbr", "date"]])
    in_closure = pd.MultiIndex.from_frame(panel[["store_nbr", "date"]]).isin(
        store_closed
    )
    panel["is_closed"] = panel["is_closed_calendar"] | in_closure
    return panel


def add_promo_recorded(panel: pd.DataFrame, recorded_from: str) -> pd.DataFrame:
    """D5: 1 from the date on which onpromotion starts being recorded."""
    return panel.assign(promo_recorded=panel["date"] >= pd.Timestamp(recorded_from))


def add_calendar(
    panel: pd.DataFrame, payday_day_of_month: int, earthquake_period: list[str]
) -> pd.DataFrame:
    """Calendar features.

    All are known in advance except ``earthquake_period``, which is an
    analysis flag (see src/domain/schema.py).
    """
    dates = panel["date"]
    quake_start, quake_end = (pd.Timestamp(d) for d in earthquake_period)
    return panel.assign(
        day_of_week=dates.dt.day_of_week,
        day_of_month=dates.dt.day,
        month=dates.dt.month,
        week_of_year=dates.dt.isocalendar().week.astype("int8").to_numpy(),
        is_payday=(dates.dt.day == payday_day_of_month) | dates.dt.is_month_end,
        earthquake_period=dates.between(quake_start, quake_end),
    )


def aggregate_holidays(
    holidays: pd.DataFrame,
    day_off_types: list[str],
    event_types: list[str],
    work_day_types: list[str],
    unforeseeable_event_prefixes: list[str],
) -> dict[str, pd.DataFrame]:
    """One row per (date, scope) with ``day_off``, ``event`` and ``work_day`` flags (D7).

    Rows with ``transferred=True`` are dropped: the holiday is not celebrated
    on that date but on its 'Transfer' row, which counts as a day off.
    Events whose description starts with an ``unforeseeable_event_prefixes``
    entry (the earthquake) are not events: a feature in the forecast window
    must be known at the origin, and an earthquake is not.

    Returns:
        ``{"national": keyed by date, "regional": by (date, state),
        "local": by (date, city)}``, each with unique keys so that joining
        cannot duplicate panel rows.
    """
    celebrated = holidays.loc[~holidays["transferred"]].astype(
        {"type": "str", "locale_name": "str", "description": "str"}
    )
    unforeseeable = celebrated["description"].str.startswith(
        tuple(unforeseeable_event_prefixes)
    )
    flags = celebrated.assign(
        day_off=celebrated["type"].isin(day_off_types),
        event=celebrated["type"].isin(event_types) & ~unforeseeable,
        work_day=celebrated["type"].isin(work_day_types),
    )
    aggregated = {}
    for scope, keys in SCOPE_KEYS.items():
        rows = flags.loc[flags["locale"] == scope.capitalize()]
        if scope != "national":
            # locale_name holds the state (Regional) or the city (Local).
            rows = rows.rename(columns={"locale_name": keys[1]})
        aggregated[scope] = rows.groupby(keys, as_index=False)[
            ["day_off", "event", "work_day"]
        ].max()
    return aggregated


def add_holidays(
    panel: pd.DataFrame, aggregated: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Join the aggregated holidays by scope; the row count must not change.

    Needs the static ``city`` and ``state`` columns on the panel. A regional
    holiday applies to stores of that state, a local one to stores of that city.
    """
    keys_frame = panel[["date"]].assign(
        state=panel["state"].astype("str").to_numpy(),
        city=panel["city"].astype("str").to_numpy(),
    )
    flags: dict[tuple[str, str], np.ndarray] = {}
    for scope, keys in SCOPE_KEYS.items():
        # A left join keeps the left row order, so flags align with the panel.
        matched = keys_frame[keys].merge(
            aggregated[scope], on=keys, how="left", validate="many_to_one"
        )
        if len(matched) != len(panel):
            raise AssertionError(f"{scope} holiday join changed the panel row count.")
        for flag in ["day_off", "event", "work_day"]:
            flags[scope, flag] = matched[flag].eq(True).to_numpy()

    def any_scope(flag: str) -> np.ndarray:
        return flags["national", flag] | flags["regional", flag] | flags["local", flag]

    return panel.assign(
        holiday_national=flags["national", "day_off"],
        holiday_regional=flags["regional", "day_off"],
        holiday_local=flags["local", "day_off"],
        is_event=any_scope("event"),
        is_work_day=any_scope("work_day"),
        is_holiday_any=any_scope("day_off"),
    )


def daily_oil(oil: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Daily oil price from ``start`` to ``end``, forward-filled only.

    Forward fill never uses a later value, so the price on day d depends only
    on prices dated <= d. Rows before ``start`` are kept for the fill, then cut.
    """
    prices = oil.set_index("date")["dcoilwtico"].sort_index()
    calendar = pd.date_range(
        min(prices.index.min(), pd.Timestamp(start)), end, freq="D"
    )
    filled = prices.reindex(calendar).ffill().loc[start:end]
    if filled.isna().any():
        first_nan = filled.index[filled.isna()][0].date()
        raise ValueError(
            f"Oil price still missing after forward fill (first: {first_nan})."
        )
    return filled.rename("oil_price")


def add_oil(panel: pd.DataFrame, oil_price: pd.Series) -> pd.DataFrame:
    """Attach the daily, forward-filled oil price to every row by date."""
    return panel.assign(oil_price=panel["date"].map(oil_price))


def add_transactions(panel: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """D6: join transactions by (date, store); absent values stay NaN, flagged."""
    joined = panel.merge(
        transactions[["date", "store_nbr", "transactions"]],
        on=["date", "store_nbr"],
        how="left",
        validate="many_to_one",
    )
    return joined.assign(transactions_missing=joined["transactions"].isna())


def add_static(panel: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Attach the store metadata; each panel row matches exactly one store."""
    static = stores[["store_nbr", "city", "state", "type", "cluster"]]
    return panel.merge(static, on="store_nbr", how="left", validate="many_to_one")


def enforce_schema(panel: pd.DataFrame) -> pd.DataFrame:
    """Order columns and cast dtypes as declared in src/domain/schema.py."""
    missing = set(PANEL_COLUMNS) - set(panel.columns)
    extra = set(panel.columns) - set(PANEL_COLUMNS)
    if missing or extra:
        raise ValueError(
            f"Panel columns differ from schema: missing {missing}, extra {extra}."
        )
    dtypes = {name: spec.dtype for name, spec in PANEL_COLUMNS.items()}
    return panel[list(PANEL_COLUMNS)].astype(dtypes)


def build_panel(
    raw: dict[str, pd.DataFrame],
    stores: list[int],
    families: list[str],
    panel_config: dict[str, Any],
    closure_min_days: int,
) -> pd.DataFrame:
    """Run every cleaning step and return the schema-conformant panel."""
    start, end = str(panel_config["start"]), str(panel_config["end"])
    closed_days = panel_config["closed_days"]

    panel = build_grid(raw["train"], stores, families, start, end, closed_days)
    closed_dates = store_closed_dates(raw["train"], stores, closure_min_days)
    panel = add_closed_flags(panel, closed_dates, closed_days)
    panel = add_promo_recorded(panel, str(panel_config["promo_recorded_from"]))
    panel = add_calendar(
        panel,
        panel_config["payday_day_of_month"],
        [str(d) for d in panel_config["earthquake_period"]],
    )
    panel = add_static(panel, raw["stores"])
    holidays = aggregate_holidays(
        raw["holidays_events"],
        day_off_types=panel_config["day_off_types"],
        event_types=panel_config["event_types"],
        work_day_types=panel_config["work_day_types"],
        unforeseeable_event_prefixes=panel_config["unforeseeable_event_prefixes"],
    )
    panel = add_holidays(panel, holidays)
    panel = add_oil(panel, daily_oil(raw["oil"], start, end))
    panel = add_transactions(panel, raw["transactions"])
    return enforce_schema(panel).sort_values(KEYS).reset_index(drop=True)
