"""The clean daily panel of the selected series, with the counts of its data card.

No lag, scaling or model fitting happens here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.domain.cleaning import build_panel

RAW_FILES = ("train", "stores", "oil", "holidays_events", "transactions")


@dataclass(frozen=True)
class PanelBuild:
    """The panel and the structural counts reported in the data card."""

    panel: pd.DataFrame
    summary: dict[str, Any]


def summarise(panel: pd.DataFrame, oil: pd.DataFrame) -> dict[str, Any]:
    """Counts reported in the data card (structure only, no sales levels)."""
    dates = panel["date"]
    oil_in_range = oil.loc[oil["date"].between(dates.min(), dates.max())]
    n_days = dates.nunique()
    store_days = panel.drop_duplicates(["date", "store_nbr"])
    closed = panel["is_closed"] == 1
    return {
        "rows": len(panel),
        "first_date": dates.min().date().isoformat(),
        "last_date": dates.max().date().isoformat(),
        "n_days": n_days,
        "n_series": panel.groupby(["store_nbr", "family"], observed=True).ngroups,
        "n_duplicate_keys": int(
            panel.duplicated(["date", "store_nbr", "family"]).sum()
        ),
        "closed_rows": int(closed.sum()),
        "closed_rows_calendar": int((panel["is_closed_calendar"] == 1).sum()),
        "closed_rows_store_specific": int(
            (closed & (panel["is_closed_calendar"] == 0)).sum()
        ),
        "closed_dates": sorted(dates[closed].dt.date.astype(str).unique()),
        "holiday_dates_national": int(dates[panel["holiday_national"] == 1].nunique()),
        "holiday_store_days_regional": int(store_days["holiday_regional"].sum()),
        "holiday_store_days_local": int(store_days["holiday_local"].sum()),
        "event_dates": int(dates[panel["is_event"] == 1].nunique()),
        "work_day_dates": int(dates[panel["is_work_day"] == 1].nunique()),
        # Days without a usable price in oil.csv, before the forward fill.
        "oil_days_without_price_before_fill": n_days
        - int(oil_in_range["dcoilwtico"].notna().sum()),
        "oil_missing_after_fill": int(panel["oil_price"].isna().sum()),
        "transactions_missing_store_days": int(
            store_days["transactions_missing"].sum()
        ),
        "transactions_missing_store_days_on_closed_days": int(
            store_days.loc[store_days["is_closed"] == 1, "transactions_missing"].sum()
        ),
    }


def build_clean_panel(
    raw: dict[str, pd.DataFrame], subset_config: dict[str, Any], config: dict[str, Any]
) -> PanelBuild:
    """Build the panel of the subset's series from the raw files and summarise it.

    Args:
        raw: The raw files by name (:data:`RAW_FILES`), every date included.
        subset_config: The frozen subset (``stores``, ``families``).
        config: The base configuration (``panel``, ``audit``).
    """
    panel = build_panel(
        raw,
        subset_config["stores"],
        subset_config["families"],
        config["panel"],
        config["audit"]["closure_min_days"],
    )
    return PanelBuild(panel, summarise(panel, raw["oil"]))
