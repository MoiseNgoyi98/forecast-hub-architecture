"""Single source of truth for the columns of data/processed/panel.parquet.

Feature code must read ``availability`` from here instead of guessing which
column may enter the forecast window (principle P2 in docs/forecasting/decisions.md):

- ``target``: the value to forecast; only lagged values may be inputs.
- ``known_future``: known in advance for every date of the horizon.
- ``past_only``: usable only with values dated <= the forecast origin.
- ``static``: constant per series.
- ``flag``: bookkeeping for masking targets, metrics or analysis; never a model
  input, because it is derived from the same day's sales (closure detection) or
  describes an event nobody could foresee (the earthquake).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

AVAILABILITIES = frozenset({"target", "known_future", "past_only", "static", "flag"})


@dataclass(frozen=True)
class ColumnSpec:
    """Type, availability at the origin, description and source of a panel column."""

    dtype: str
    availability: str
    description: str
    source: str


PANEL_COLUMNS: dict[str, ColumnSpec] = {
    "date": ColumnSpec("datetime64[ns]", "known_future", "Calendar day.", "calendar"),
    "store_nbr": ColumnSpec("int16", "static", "Store identifier.", "train.csv"),
    "family": ColumnSpec("category", "static", "Product family.", "train.csv"),
    "sales": ColumnSpec(
        "float32",
        "target",
        "Daily sales (units, or kg for weighed families); never rounded or imputed. "
        "0 on inserted December 25 rows.",
        "train.csv",
    ),
    "onpromotion": ColumnSpec(
        "int32",
        "known_future",
        "Number of items of the family on promotion (planned in advance). 0 on December 25.",
        "train.csv",
    ),
    "promo_recorded": ColumnSpec(
        "int8",
        "known_future",
        "1 from 2014-04-01, when onpromotion starts being recorded (D5).",
        "rule D5",
    ),
    "is_closed_calendar": ColumnSpec(
        "int8",
        "known_future",
        "1 on December 25 and January 1, when every store is closed (D3).",
        "rule D3",
    ),
    "is_closed": ColumnSpec(
        "int8",
        "flag",
        "1 if the store is closed: calendar closure (D3), whole-store zero stretch or "
        "before the store's first sale. Excluded from targets and metrics.",
        "rule D3 + train.csv",
    ),
    "day_of_week": ColumnSpec(
        "int8", "known_future", "0 = Monday ... 6 = Sunday.", "calendar"
    ),
    "day_of_month": ColumnSpec("int8", "known_future", "1 ... 31.", "calendar"),
    "month": ColumnSpec("int8", "known_future", "1 ... 12.", "calendar"),
    "week_of_year": ColumnSpec("int8", "known_future", "ISO week number.", "calendar"),
    "is_payday": ColumnSpec(
        "int8",
        "known_future",
        "1 on the 15th and the last day of the month.",
        "calendar",
    ),
    "earthquake_period": ColumnSpec(
        "int8",
        "flag",
        "1 during the Manabi earthquake period (`panel.earthquake_period` in the config). "
        "Not known in advance: "
        "analysis only, never a model input.",
        "calendar",
    ),
    "holiday_national": ColumnSpec(
        "int8", "known_future", "National day off (D7).", "holidays_events.csv"
    ),
    "holiday_regional": ColumnSpec(
        "int8",
        "known_future",
        "Regional day off in the store's state (D7).",
        "holidays_events.csv",
    ),
    "holiday_local": ColumnSpec(
        "int8",
        "known_future",
        "Local day off in the store's city (D7).",
        "holidays_events.csv",
    ),
    "is_event": ColumnSpec(
        "int8",
        "known_future",
        "Planned event (not a day off) applying to the store; unforeseeable events "
        "(earthquake) excluded.",
        "holidays_events.csv",
    ),
    "is_work_day": ColumnSpec(
        "int8",
        "known_future",
        "Weekend day turned into a working day (not a holiday).",
        "holidays_events.csv",
    ),
    "is_holiday_any": ColumnSpec(
        "int8",
        "known_future",
        "National, regional or local day off.",
        "holidays_events.csv",
    ),
    "oil_price": ColumnSpec(
        "float32",
        "past_only",
        "WTI oil price, daily, forward-filled only (no backfill, no interpolation).",
        "oil.csv",
    ),
    "transactions": ColumnSpec(
        "float32",
        "past_only",
        "Store transactions; NaN where absent, never filled (D6).",
        "transactions.csv",
    ),
    "transactions_missing": ColumnSpec(
        "int8", "past_only", "1 where transactions is absent (D6).", "transactions.csv"
    ),
    "city": ColumnSpec("category", "static", "Store city.", "stores.csv"),
    "state": ColumnSpec("category", "static", "Store state.", "stores.csv"),
    "type": ColumnSpec("category", "static", "Store type (A-E).", "stores.csv"),
    "cluster": ColumnSpec("int8", "static", "Store cluster.", "stores.csv"),
}


# Flag that masks closed days out of targets and metrics.
CLOSED_FLAG = "is_closed"


def columns_with(
    availability: str, schema: Mapping[str, ColumnSpec] = PANEL_COLUMNS
) -> list[str]:
    """Columns of ``schema`` with the given availability, in schema order."""
    if availability not in AVAILABILITIES:
        raise ValueError(f"Unknown availability '{availability}'.")
    return [name for name, spec in schema.items() if spec.availability == availability]
