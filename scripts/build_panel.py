"""Build the clean daily panel of the 50 selected series.

Usage (from the project root):
    python scripts/build_panel.py

Writes data/processed/panel.parquet, docs/data_card.md and one TRAIN-period
figure. No lag, scaling or model fitting happens here.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

# Running `python scripts/build_panel.py` puts scripts/ on sys.path, not the root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.domain.cleaning import build_panel
from src.domain.schema import PANEL_COLUMNS
from src.infrastructure.config import load_config
from src.infrastructure.panel_store import panel_path
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.raw_data import load_raw

SUBSET_CONFIG_PATH = PROJECT_ROOT / "configs" / "subset.yaml"
RAW_FILES = ["train", "stores", "oil", "holidays_events", "transactions"]

# Provenance of every variable that does not come from train.csv itself. It is
# fixed text (not computed from the panel), kept here so that rebuilding the
# panel never drops it from the data card.
KAGGLE_URL = "https://www.kaggle.com/competitions/store-sales-time-series-forecasting"
TERMS = (
    "Kaggle competition rules: used for this project only, not redistributed, "
    "not in the repository"
)
TIME_ZONE = "Calendar dates, Ecuador local time, no time of day; daily granularity"
EXTERNAL_VARIABLES_SECTION = [
    "## External and auxiliary variables",
    "",
    "| variable | source | access date | terms of use | geographic mapping | units | time zone | aggregation | missing-data treatment | availability at the origin |",
    "|---|---|---|---|---|---|---|---|---|---|",
    (
        f"| oil (`oil_price`) | {KAGGLE_URL}, `oil.csv` | 2026-11-11 | {TERMS} "
        "| One national series, same value for every store | `dcoilwtico`: WTI crude oil "
        f"price in USD per barrel | {TIME_ZONE} | Daily values as provided, no resampling; "
        "reindexed to calendar days and forward-filled | Forward fill only, no backfill "
        "or interpolation: weekends, holidays and missing prices take the last earlier "
        "price; the panel starts on 2013-01-02, so no leading gap remains (D4) "
        "| `past_only`: values dated <= origin |"
    ),
    (
        f"| transactions (`transactions`) | {KAGGLE_URL}, `transactions.csv` | 2026-11-11 "
        f"| {TERMS} | By `store_nbr`: one value per store and day, shared by the five "
        "families of the store | Number of transactions per store and day "
        f"| {TIME_ZONE} | Daily values as provided, no resampling | Never filled: NaN "
        "with `transactions_missing = 1` (D6); in the features the standardised value "
        "is set to 0 where missing, next to the indicator | `past_only`: values dated "
        "<= origin, ablation group C only |"
    ),
    (
        f"| holidays and events (`holiday_*`, `is_event`, `is_work_day`, "
        f"`is_holiday_any`) | {KAGGLE_URL}, `holidays_events.csv` | 2026-11-11 | {TERMS} "
        "| National rows to every store, regional rows by store `state`, local rows by "
        "store `city` (`stores.csv`) | 0/1 flags | "
        f"{TIME_ZONE} | Daily values as provided, no resampling; duplicate rows of a "
        "date and scope combined into one row (maximum of each flag) before the join "
        "(D7) | A date absent from the file is a normal day (flags 0); `transferred` "
        "rows are normal days, Transfer rows are days off (D7); unforeseeable events "
        "(earthquake) are excluded from `is_event` | `known_future`: published in "
        "advance |"
    ),
    "",
    (
        "No weather data are added (external data are optional), and the dataset has no "
        "price column, so price features are not available."
    ),
    "",
]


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


def write_data_card(
    summary: dict[str, Any], subset_config: dict[str, Any], path: Path
) -> None:
    """Write docs/data_card.md from the panel schema and summary counts."""
    rows = [
        f"| `{name}` | {spec.dtype} | {spec.availability} | {spec.description} | {spec.source} |"
        for name, spec in PANEL_COLUMNS.items()
    ]
    s = summary
    lines = [
        "# Data card - `data/processed/panel.parquet`",
        "",
        (
            "Produced by `python scripts/build_panel.py`. Column definitions come from "
            "`src/data/schema.py`; feature code must read `availability` from there."
        ),
        "",
        "## Columns",
        "",
        "| column | dtype | availability | description | source |",
        "|---|---|---|---|---|",
        *rows,
        "",
        (
            "Availability: `target` = value to forecast (lagged values only as inputs); "
            "`known_future` = known for every horizon date; `past_only` = values dated <= origin only; "
            "`static` = constant per series; `flag` = masking or analysis only, never a model input."
        ),
        "",
        "## Summary",
        "",
        (
            f"- Rows: {s['rows']:,} = {s['n_series']} series x {s['n_days']:,} days "
            f"({s['first_date']} to {s['last_date']}); duplicate keys: {s['n_duplicate_keys']}."
        ),
        (
            f"- Stores: {subset_config['stores']}; families: {subset_config['families']} "
            "(`configs/subset.yaml`)."
        ),
        (
            f"- Closed rows (`is_closed = 1`): {s['closed_rows']} ({s['closed_rows_calendar']} calendar "
            f"closures D3, {s['closed_rows_store_specific']} store-specific closures or pre-opening). "
            f"Dates: {', '.join(s['closed_dates'])}."
        ),
        (
            f"- Holidays in the panel: {s['holiday_dates_national']} national day-off dates; "
            f"{s['holiday_store_days_regional']} regional and {s['holiday_store_days_local']} local "
            f"day-off store-days; {s['event_dates']} event dates; {s['work_day_dates']} work-day dates."
        ),
        (
            f"- Oil: {s['oil_days_without_price_before_fill']} panel days without a price in oil.csv "
            f"(weekends and NaN), {s['oil_missing_after_fill']} missing after forward fill."
        ),
        (
            f"- Transactions: {s['transactions_missing_store_days']} store-days missing "
            f"({s['transactions_missing_store_days_on_closed_days']} of them on closed days); kept as "
            "NaN with `transactions_missing = 1`."
        ),
        "",
        *EXTERNAL_VARIABLES_SECTION,
        "## Known limitations",
        "",
        (
            "- `is_event`: Black Friday and Cyber Monday are recorded in holidays_events.csv only "
            "from 2014; their 2013 dates are not flagged (no hand-made rows are added to the source data)."
        ),
        (
            "- `is_event` keeps the 2014 World Cup rows as date-only events, knockout rounds included "
            "(dates fixed in advance; they occur in TRAIN only and never recur in VAL/TEST)."
        ),
        (
            f"- `holiday_regional` is 0 on every day ({s['holiday_store_days_regional']} store-days): "
            "no selected store lies in a state with a regional holiday, so the column is kept in "
            "the panel but not used as a model feature."
        ),
        "",
        "## Figure",
        "",
        (
            "`results/figures/clean_example_series_train.png` (TRAIN only): the example series is "
            "zero exactly on the flagged closed days (December 25 and January 1), while days off "
            "(holidays) sit within the normal sales range, so a holiday is not a closure."
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_example_series(
    panel: pd.DataFrame,
    store_nbr: int,
    family: str,
    train_end: str,
    path: Path,
    dpi: int,
) -> None:
    """One TRAIN-period series with closed days and days off marked."""
    series = panel.loc[
        (panel["store_nbr"] == store_nbr)
        & (panel["family"] == family)
        & (panel["date"] <= pd.Timestamp(train_end))
    ]
    closed = series.loc[series["is_closed"] == 1]
    holidays = series.loc[(series["is_holiday_any"] == 1) & (series["is_closed"] == 0)]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(
        series["date"], series["sales"], lw=0.6, color="tab:blue", label="daily sales"
    )
    ax.scatter(
        holidays["date"],
        holidays["sales"],
        s=12,
        color="tab:orange",
        zorder=3,
        label="day off (holiday)",
    )
    ax.scatter(
        closed["date"],
        closed["sales"],
        s=24,
        marker="x",
        color="tab:red",
        zorder=4,
        label="closed (is_closed = 1)",
    )
    ax.set(
        title=f"Store {store_nbr}, {family}: cleaned daily sales (TRAIN period)",
        xlabel="date",
        ylabel="sales (units)",
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    start_time = time.perf_counter()
    config = load_config(BASE_CONFIG_PATH)
    subset_config = load_config(SUBSET_CONFIG_PATH)
    panel_config = config["panel"]

    raw = {name: load_raw(name) for name in RAW_FILES}
    panel = build_panel(
        raw,
        subset_config["stores"],
        subset_config["families"],
        panel_config,
        config["audit"]["closure_min_days"],
    )

    output_path = panel_path(config)
    panel.to_parquet(output_path, index=False)

    summary = summarise(panel, raw["oil"])
    write_data_card(summary, subset_config, PROJECT_ROOT / "docs" / "data_card.md")

    example = panel_config["example_series"]
    figure_path = (
        PROJECT_ROOT
        / config["paths"]["results"]
        / "figures"
        / "clean_example_series_train.png"
    )
    plot_example_series(
        panel,
        example["store_nbr"],
        example["family"],
        str(config["periods"]["train"][1]),
        figure_path,
        config["figures"]["dpi"],
    )

    print("Panel summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(
        f"Wrote {output_path.relative_to(PROJECT_ROOT)}, docs/data_card.md, "
        f"{figure_path.relative_to(PROJECT_ROOT)}"
    )
    print(f"Runtime: {time.perf_counter() - start_time:.1f} s")


if __name__ == "__main__":
    main()
