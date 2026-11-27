"""Audit the raw Favorita data and write numbers, tables, figures and a report.

Usage (from the project root):
    python scripts/run_audit.py

Structural checks use each file's full date range; everything about sales
behaviour uses the TRAIN period only (``periods.train`` in configs/base.yaml).
No cleaning is applied here: the report only proposes a plan.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Running `python scripts/run_audit.py` puts scripts/ on sys.path, not the root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.domain import audit
from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.raw_data import load_raw

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SALES_UNIT = "sales (units, or kg for weighed families)"


def to_json_safe(value: Any) -> Any:
    """Convert numpy / pandas / date scalars so json.dump can serialise them."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, date):  # YAML parses the config periods as dates
        return value.isoformat()
    raise TypeError(f"Cannot serialise {type(value)}")


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    """Save and close a figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_total_daily_sales(
    daily_total: pd.Series, rolling_days: int, path: Path, dpi: int
) -> None:
    """Total daily sales of all stores with a rolling mean."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(
        daily_total.index,
        daily_total.to_numpy(),
        lw=0.6,
        color="tab:blue",
        label="daily total",
    )
    rolling = daily_total.rolling(rolling_days, center=True).mean()
    ax.plot(
        rolling.index,
        rolling.to_numpy(),
        lw=1.6,
        color="tab:orange",
        label=f"{rolling_days}-day centred mean",
    )
    ax.set(
        title="Total daily sales, all stores and families (TRAIN period)",
        xlabel="date",
        ylabel=SALES_UNIT,
    )
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, path, dpi)


def plot_weekday_profile(profile: pd.Series, path: Path, dpi: int) -> None:
    """Mean daily total per weekday."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        [WEEKDAY_NAMES[d] for d in profile.index],
        profile.to_numpy(),
        color="tab:blue",
        label="mean daily total",
    )
    ax.set(
        title="Mean total daily sales by day of week (TRAIN period)",
        xlabel="day of week",
        ylabel=SALES_UNIT,
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save_figure(fig, path, dpi)


def plot_zero_share_by_family(
    all_rows: pd.Series, after_opening: pd.Series, path: Path, dpi: int
) -> None:
    """Share of zero-sales days per family, all rows and after store opening."""
    order = after_opening.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(
        y - 0.2,
        all_rows.reindex(order).to_numpy(),
        height=0.4,
        color="tab:gray",
        label="all rows",
    )
    ax.barh(
        y + 0.2,
        after_opening.reindex(order).to_numpy(),
        height=0.4,
        color="tab:blue",
        label="after store opening",
    )
    ax.set_yticks(y, order, fontsize=8)
    ax.set(
        title="Share of zero-sales days per family (TRAIN period)",
        xlabel="share of store-days with zero sales",
    )
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    save_figure(fig, path, dpi)


def plot_store_first_sale_dates(
    first_sale: pd.Series, train_start: str, path: Path, dpi: int
) -> None:
    """First date with sales per store, against the TRAIN start."""
    opened = first_sale.dropna().sort_values()
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(
        opened.to_numpy(),
        np.arange(len(opened)),
        s=14,
        color="tab:blue",
        label="first date with sales > 0",
    )
    ax.axvline(
        pd.Timestamp(train_start), color="tab:gray", ls="--", lw=1, label="TRAIN start"
    )
    ax.set_yticks(
        np.arange(len(opened)), [f"store {s}" for s in opened.index], fontsize=6
    )
    never = ", ".join(str(s) for s in first_sale.index[first_sale.isna()])
    title = "First sale date per store (TRAIN period)"
    if never:
        title += f"\nno sales in TRAIN: store {never}"
    ax.set(title=title, xlabel="date", ylabel="store")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    save_figure(fig, path, dpi)


def plot_promo_share_by_year(share: pd.Series, path: Path, dpi: int) -> None:
    """Share of rows with a promotion per year."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        share.index.astype(str),
        share.to_numpy(),
        color="tab:blue",
        label="rows with onpromotion > 0",
    )
    ax.set(
        title="Share of rows on promotion per year (TRAIN period)",
        xlabel="year (2016: Jan-Mar only)",
        ylabel="share of rows",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save_figure(fig, path, dpi)


def run_audit(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, pd.DataFrame | pd.Series]]:
    """Compute every audit number and table."""
    train_start, train_end = (str(d) for d in config["periods"]["train"])
    thresholds = config["audit"]

    raw = {
        name: load_raw(name)
        for name in ["train", "stores", "oil", "holidays_events", "transactions"]
    }
    train_full, stores = raw["train"], raw["stores"]
    train = audit.restrict_to_period(train_full, train_start, train_end)
    train_opened = audit.drop_pre_opening_rows(train)
    transactions_train = audit.restrict_to_period(
        raw["transactions"], train_start, train_end
    )

    first_sale = audit.first_positive_sale_date(train)
    closures = audit.store_closure_runs(train, thresholds["closure_min_days"])
    zero_family = audit.zero_sales_share(train, "family")
    zero_family_opened = audit.zero_sales_share(train_opened, "family")
    promo_share = audit.promo_share_by_year(train)
    new_year_ratio = audit.new_year_sales_ratio(train)
    never_selling = audit.never_selling_pairs(train_opened)
    level_ratio = audit.monthly_level_ratio(
        train_opened, thresholds["level_reference_quantile"]
    )

    summary = {
        "periods": config["periods"],
        "files": {name: audit.file_overview(df) for name, df in raw.items()},
        "train_structure_full_range": audit.train_structure(train_full),
        "train_behaviour": {
            "rows": len(train),
            "rows_after_store_opening": len(train_opened),
            "sales_skewness": round(float(train["sales"].astype("float64").skew()), 2),
            "sales_quantiles": {
                str(q): round(float(v), 2)
                for q, v in train["sales"].quantile([0.25, 0.5, 0.75, 0.99]).items()
            },
            "zero_share_overall": round(float((train["sales"] == 0).mean()), 4),
            "zero_share_overall_after_opening": round(
                float((train_opened["sales"] == 0).mean()), 4
            ),
            "median_store_first_sale_date": first_sale.median().date().isoformat(),
            "stores_opened_late": {
                str(s): d.date().isoformat()
                for s, d in audit.late_opening_stores(first_sale).items()
            },
            "stores_without_sales_in_train": [
                int(s) for s in first_sale.index[first_sale.isna()]
            ],
            "store_closures": [
                {
                    "store_nbr": int(r.store_nbr),
                    "start": r.start.date().isoformat(),
                    "end": r.end.date().isoformat(),
                    "length_days": int(r.length_days),
                }
                for r in closures.itertuples()
            ],
            "mostly_zero_families_after_opening": {
                f: round(float(s), 4)
                for f, s in zero_family_opened.items()
                if s > thresholds["mostly_zero_threshold"]
            },
            "n_never_selling_store_family_pairs_after_opening": len(never_selling),
            "family_low_level_months": audit.low_level_months(
                level_ratio, thresholds["level_drop_ratio"]
            ),
            "promo_share_by_year": {
                int(y): round(float(s), 4) for y, s in promo_share.items()
            },
            "first_promo_date": audit.first_promo_date(train).date().isoformat(),
            "new_year_sales_ratio_to_median_day": {
                d.date().isoformat(): round(float(r), 4)
                for d, r in new_year_ratio.items()
            },
            "weekday_mean_total_sales": {
                WEEKDAY_NAMES[d]: round(float(v), 1)
                for d, v in audit.weekday_profile(train).items()
            },
        },
        "oil": audit.oil_audit(raw["oil"]),
        "holidays_events": audit.holidays_audit(raw["holidays_events"], stores),
        "transactions_train": audit.transactions_coverage(train, transactions_train),
        "stores": audit.stores_audit(stores),
    }
    tables = {
        "zero_share_by_family_train": pd.DataFrame(
            {
                "zero_share_all_rows": zero_family,
                "zero_share_after_opening": zero_family_opened,
            }
        ).rename_axis("family"),
        "zero_share_by_store_train": pd.DataFrame(
            {
                "zero_share_all_rows": audit.zero_sales_share(train, "store_nbr"),
                "zero_share_after_opening": audit.zero_sales_share(
                    train_opened, "store_nbr"
                ),
            }
        ).rename_axis("store_nbr"),
        "store_first_sale_dates_train": first_sale.rename("first_sale_date").to_frame(),
        "store_closures_train": closures,
        "never_selling_pairs_train": never_selling,
        "family_ranking_train": audit.sales_ranking(train, "family"),
        "store_ranking_train": audit.sales_ranking(train, "store_nbr").join(
            stores.set_index("store_nbr")
        ),
        "family_monthly_level_ratio_train": level_ratio.rename_axis("month"),
        "daily_total_sales_train": audit.daily_total_sales(train),
    }
    return summary, tables


def write_figures(
    summary: dict[str, Any],
    tables: dict[str, Any],
    figures_dir: Path,
    figure_config: dict[str, int],
) -> list[Path]:
    """Draw every audit figure and return their paths."""
    dpi = figure_config["dpi"]
    paths = {
        "total": figures_dir / "audit_total_daily_sales_train.png",
        "weekday": figures_dir / "audit_weekday_profile_train.png",
        "zero": figures_dir / "audit_zero_share_by_family_train.png",
        "first_sale": figures_dir / "audit_store_first_sale_dates.png",
        "promo": figures_dir / "audit_promo_share_by_year_train.png",
    }
    behaviour = summary["train_behaviour"]
    zero = tables["zero_share_by_family_train"]
    plot_total_daily_sales(
        tables["daily_total_sales_train"],
        figure_config["rolling_mean_days"],
        paths["total"],
        dpi,
    )
    weekday = pd.Series(
        list(behaviour["weekday_mean_total_sales"].values()), index=range(7)
    )
    plot_weekday_profile(weekday, paths["weekday"], dpi)
    plot_zero_share_by_family(
        zero["zero_share_all_rows"],
        zero["zero_share_after_opening"],
        paths["zero"],
        dpi,
    )
    first_sale = tables["store_first_sale_dates_train"]["first_sale_date"]
    plot_store_first_sale_dates(
        first_sale, str(summary["periods"]["train"][0]), paths["first_sale"], dpi
    )
    plot_promo_share_by_year(
        pd.Series(behaviour["promo_share_by_year"]), paths["promo"], dpi
    )
    return list(paths.values())


def month_ranges(months: list[str]) -> str:
    """Compress sorted ``YYYY-MM`` strings into ranges, e.g. ``2014-04..2014-06``."""
    periods = [pd.Period(m, freq="M") for m in months]
    ranges, start = [], periods[0]
    for previous, current in zip(periods, periods[1:] + [None], strict=True):
        if current is None or current != previous + 1:
            ranges.append(str(start) if start == previous else f"{start}..{previous}")
            start = current
    return ", ".join(ranges)


def markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Small Markdown table writer (avoids the optional `tabulate` dependency)."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = []
    for row in df.itertuples(index=False):
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *rows])


def write_report(
    summary: dict[str, Any], tables: dict[str, Any], config: dict[str, Any], path: Path
) -> None:
    """Write docs/audit_report.md from the computed numbers."""
    files = summary["files"]
    structure = summary["train_structure_full_range"]
    behaviour = summary["train_behaviour"]
    oil = summary["oil"]
    holidays = summary["holidays_events"]
    tx = summary["transactions_train"]
    stores = summary["stores"]
    near_zero = config["audit"]["near_zero_day_ratio"]
    train_start, train_end = (str(d) for d in config["periods"]["train"])

    overview = pd.DataFrame(
        [
            {
                "file": name,
                "rows": f"{o['rows']:,}",
                "columns": len(o["columns"]),
                "memory (MB)": o["memory_mb"],
                "min date": o.get("min_date", "-"),
                "max date": o.get("max_date", "-"),
            }
            for name, o in files.items()
        ]
    )
    family_rank = (
        tables["family_ranking_train"]
        .join(tables["zero_share_by_family_train"])
        .head(10)
        .reset_index()
    )
    store_rank = (
        tables["store_ranking_train"]
        .join(tables["zero_share_by_store_train"])
        .head(15)
        .reset_index()[
            [
                "store_nbr",
                "total_sales",
                "share",
                "rank",
                "city",
                "type",
                "zero_share_after_opening",
            ]
        ]
    )
    family_rank["total_sales"] = family_rank["total_sales"].map("{:,.0f}".format)
    store_rank["total_sales"] = store_rank["total_sales"].map("{:,.0f}".format)

    missing_dates = structure["missing_calendar_dates"]
    all_dec25 = all(d.endswith("-12-25") for d in missing_dates)
    new_year = behaviour["new_year_sales_ratio_to_median_day"]
    opened_late = behaviour["stores_opened_late"]
    closures = behaviour["store_closures"]
    mostly_zero = behaviour["mostly_zero_families_after_opening"]
    fractional = structure["families_with_fractional_sales"]
    weighed = [f for f, s in fractional.items() if s > 0.5]
    low_level = behaviour["family_low_level_months"]
    tx_gap = {d: n for d, n in tx["dates_sales_without_transactions"].items() if n > 1}
    n_transfer = holidays["count_by_type"].get("Transfer", 0)
    n_transferred = holidays["count_by_transferred"].get("True", 0)

    closure_text = ", ".join(
        f"store {c['store_nbr']} {c['start']} to {c['end']} ({c['length_days']} d)"
        for c in closures
    )
    lines = [
        "# Data audit",
        "",
        "Produced by `python scripts/run_audit.py`; all numbers come from `results/audit/audit_summary.json`.",
        f"Structural checks use each file's full range; behaviour checks use TRAIN only ({train_start} to {train_end}).",
        "No cleaning has been applied. The plan in section 4 is a proposal, reviewed before any cleaning is applied.",
        "",
        "## 1. Files",
        "",
        markdown_table(overview, ".2f"),
        "",
        "## 2. Key numbers",
        "",
        "### train.csv structure (full range)",
        "",
        (
            f"- {structure['n_stores']} stores x {structure['n_families']} families x {structure['n_dates']:,} dates "
            f"= {structure['expected_rows']:,} expected rows; actual rows: {structure['actual_rows']:,}."
        ),
        f"- Missing calendar dates: {', '.join(missing_dates)}.",
        (
            f"- Duplicate (date, store_nbr, family) rows: {structure['n_duplicate_key_rows']}; "
            f"negative sales: {structure['n_negative_sales']}; missing values: {sum(structure['n_missing_values'].values())}."
        ),
        "- Families with fractional sales (share of positive rows): "
        + ", ".join(f"{f} {s:.1%}" for f, s in fractional.items())
        + ".",
        "",
        "### train.csv behaviour (TRAIN period)",
        "",
        f"- Rows: {behaviour['rows']:,} ({behaviour['rows_after_store_opening']:,} after each store's first sale).",
        (
            f"- Zero-sales share: {behaviour['zero_share_overall']:.1%} of all rows, "
            f"{behaviour['zero_share_overall_after_opening']:.1%} after store opening."
        ),
        f"- Sales skewness: {behaviour['sales_skewness']}; quantiles (25/50/75/99%): "
        + " / ".join(f"{v:,.2f}" for v in behaviour["sales_quantiles"].values())
        + ".",
        f"- Median store first-sale date: {behaviour['median_store_first_sale_date']} (January 1 is a closure day). "
        "Stores opening later: "
        + ", ".join(f"{s} ({d})" for s, d in opened_late.items())
        + f". Stores with no sales in TRAIN: {behaviour['stores_without_sales_in_train']}.",
        f"- Whole-store zero stretches > {config['audit']['closure_min_days'] - 1} days after opening: {closure_text}.",
        f"- Never-selling store x family pairs (after opening): {behaviour['n_never_selling_store_family_pairs_after_opening']}.",
        "- Share of rows on promotion by year: "
        + ", ".join(
            f"{y}: {s:.1%}" for y, s in behaviour["promo_share_by_year"].items()
        )
        + f"; first promotion recorded on {behaviour['first_promo_date']}.",
        "- January 1 total / median daily total: "
        + ", ".join(f"{d}: {r:.3f}" for d, r in new_year.items())
        + ".",
        "",
        "Top 10 families by TRAIN volume:",
        "",
        markdown_table(family_rank),
        "",
        "Top 15 stores by TRAIN volume:",
        "",
        markdown_table(store_rank),
        "",
        "### Other files",
        "",
        (
            f"- oil.csv: {oil['rows']:,} rows, {oil['min_date']} to {oil['max_date']}; {oil['n_missing_prices']} missing prices "
            f"(first row missing: {oil['first_row_price_missing']}); {oil['n_missing_calendar_days']} calendar days absent, "
            f"of which {oil['n_missing_weekdays']} weekdays (only weekends are absent)."
        ),
        (
            f"- holidays_events.csv: {holidays['rows']} rows, {holidays['min_date']} to {holidays['max_date']}. "
            f"By type: {holidays['count_by_type']}. By locale: {holidays['count_by_locale']}. "
            f"Transferred: {holidays['count_by_transferred']}. Dates appearing more than once: {holidays['n_duplicate_dates']} extra rows "
            f"({holidays['n_duplicate_date_locale_name']} with the same date and locale_name)."
        ),
        (
            f"- Local locale_names not matching a store city: {holidays['local_names_not_in_store_cities'] or 'none'}; "
            f"Regional locale_names not matching a store state: {holidays['regional_names_not_in_store_states'] or 'none'}. "
            f"Store cities with no local holiday: {holidays['store_cities_without_local_holiday']}."
        ),
        (
            f"- transactions.csv (TRAIN): {tx['n_store_days_with_transactions']:,} store-days vs {tx['n_store_days_with_sales']:,} "
            f"store-days with sales > 0; {tx['n_sales_without_transactions']} store-days with sales but no transactions, "
            f"{tx['n_transactions_without_sales']} the reverse. Dates: {tx['dates_sales_without_transactions']}."
        ),
        (
            f"- stores.csv: {stores['n_stores']} stores; by type {stores['count_by_type']}; "
            f"{len(stores['count_by_cluster'])} clusters, {len(stores['count_by_city'])} cities, {len(stores['count_by_state'])} states."
        ),
        "",
        "## 3. Findings",
        "",
        "### Known dataset pitfalls",
        "",
        f"- **December 25 missing**: {'CONFIRMED' if all_dec25 else 'NOT CONFIRMED'}; the only missing dates are {', '.join(missing_dates)}.",
        (
            f"- **January 1 near zero**: {'CONFIRMED' if max(new_year.values()) < near_zero else 'NOT CONFIRMED'}; "
            f"the January 1 total is at most {max(new_year.values()):.1%} of a median day."
        ),
        (
            f"- **Stores opening during the period**: CONFIRMED; {len(opened_late)} stores open after "
            f"{behaviour['median_store_first_sale_date']} and "
            f"{len(behaviour['stores_without_sales_in_train'])} has no sales at all in TRAIN."
        ),
        f"- **Almost-always-zero families**: CONFIRMED; zero share > {config['audit']['mostly_zero_threshold']:.0%} after opening: "
        + ", ".join(f"{f} ({s:.1%})" for f, s in mostly_zero.items())
        + ".",
        (
            "- **Earthquake 2016-04-16**: NOT CHECKED; it falls in the validation period, so its effect is not audited here "
            "(scope rule). The flag can still be built from the calendar alone."
        ),
        "- **Payday (15th and month end)**: NOT CHECKED in this step (feature analysis belongs to a later EDA step).",
        (
            f"- **Transferred holidays**: CONFIRMED consistent; {n_transferred} rows with transferred=True and {n_transfer} "
            "'Transfer' rows; every Local / Regional locale_name matches a store city / state."
        ),
        (
            f"- **Oil gaps**: CONFIRMED; {oil['n_missing_prices']} missing prices plus all weekends absent. "
            "New detail: the very first row (2013-01-01) is missing, so forward-fill alone leaves one NaN."
        ),
        (
            f"- **Skewed sales**: CONFIRMED; skewness {behaviour['sales_skewness']}, median {behaviour['sales_quantiles']['0.5']} "
            f"vs 99th percentile {behaviour['sales_quantiles']['0.99']:,}."
        ),
        "",
        "### New pitfalls",
        "",
        (
            f"- **Family-wide recording gaps and level shifts (most important)**: months whose mean daily sales fall below "
            f"{config['audit']['level_drop_ratio']:.0%} of the family's reference month "
            f"(quantile {config['audit']['level_reference_quantile']} of its monthly levels), computed after store opening "
            "(ratios in `results/audit/family_monthly_level_ratio_train.csv`):"
        ),
        "",
        *[
            f"  - {family}: {month_ranges(months)}"
            for family, months in low_level.items()
        ],
        "",
        (
            "  The same blocks (2013, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05) recur across many families: "
            "non-food families are exactly zero there, PRODUCE is near zero and BEVERAGES drops by roughly half. "
            "This pattern is consistent with families not being recorded in those months rather than with demand; "
            "the step changes in the total daily sales figure coincide with these blocks. DAIRY and POULTRY instead show a "
            "single level shift (about x2) from November 2013. Isolated flagged months of small families (e.g. HARDWARE, "
            "LINGERIE, HOME APPLIANCES) look like ordinary volatility."
        ),
        "",
        "  Families with no flagged month: "
        + ", ".join(
            sorted(
                set(tables["family_ranking_train"].index.astype(str))
                - set(low_level)
                - {"BOOKS"}
            )
        )
        + " (BOOKS is all zero).",
        (
            "- **Pre-opening zeros inflate zero shares**: every family has at least "
            f"{tables['zero_share_by_family_train']['zero_share_all_rows'].min():.1%} zero days on all rows, but this falls to "
            f"{tables['zero_share_by_family_train']['zero_share_after_opening'].min():.1%} after removing pre-opening rows. "
            "The subset rule '< 5% zero days' must be computed after opening."
        ),
        f"- **Temporary store closures**: {len(closures)} whole-store zero stretches after opening ({closure_text}).",
        (
            f"- **Families sold by weight**: more than half of positive rows are fractional for {', '.join(weighed)}; "
            "sales are not always unit counts."
        ),
        (
            f"- **Promotions are not recorded before {behaviour['first_promo_date']}**: onpromotion is 0 on every 2013 row, "
            "so a zero there means 'not recorded', not 'no promotion'."
        ),
        (
            f"- **Holiday dates are not unique**: {holidays['n_duplicate_dates']} extra rows share a date "
            f"({holidays['n_duplicate_date_locale_name']} even share date and locale_name); a direct join on date duplicates sales rows."
        ),
        f"- **Transactions missing in early January 2016**: store-days with sales but no transactions are concentrated on {tx_gap}.",
        (
            f"- **Never-selling pairs**: {behaviour['n_never_selling_store_family_pairs_after_opening']} store x family pairs "
            "sell nothing in TRAIN after the store opened (the family is not stocked there)."
        ),
        "",
        "## 4. Proposed cleaning plan (NOT implemented)",
        "",
        "| Issue | Proposed treatment | Rationale |",
        "|---|---|---|",
        "| December 25 absent | Reindex a full daily calendar; insert Dec 25 with sales = 0 and `is_closed = 1`; exclude from metrics. | Models need a regular daily grid; the store is closed, so 0 is the true value but should not be scored. |",
        "| January 1 near zero | Keep values; add `is_new_year` flag; report metrics with and without it. | Real closures/short openings; a flag lets models learn it. |",
        "| Pre-opening zeros | Mark rows before each store's first sale with `is_open = 0`; exclude them from training targets, scaling statistics and metrics. | They are not demand; they bias zero shares, means and scalers. |",
        f"| Stores {behaviour['stores_without_sales_in_train']} (no TRAIN sales) | Exclude from the subset candidates. | No training history. |",
        "| Temporary closures (> 14 zero days) | Flag `is_closed = 1` on those stretches; exclude from targets and metrics, do not impute. | They are not demand; imputing would invent data. |",
        "| Almost-always-zero families | Exclude from the subset (already implied by the '< 5% zero days' rule). | Intermittent demand needs different models and metrics. |",
        "| Never-selling store x family pairs | Drop from the series universe. | No signal; they would only add zero targets. |",
        f"| Promotions not recorded before {behaviour['first_promo_date']} | Add `promo_recorded = 0` before that date, or start the promotion feature there. | Prevents the model from reading 'no record' as 'no promotion'. |",
        "| Family-wide recording gaps / level shifts | Flag the affected (family, month) blocks with `is_unrecorded = 1`; exclude them from targets, scalers and metrics; prefer subset families with no flagged month after a common start date, or start the training window after the last flagged block. To be decided before subset selection. | Training on unrecorded zeros would teach the model false collapses in demand. |",
        "| Fractional sales (by weight) | Keep as float; no rounding; use `log1p` on the target. | Sales are kg for some families; rounding would distort them. |",
        "| Skewed sales | `log1p` target transform, scaler fitted on TRAIN only. | Stabilises the loss across stores and families. |",
        "| Oil gaps and NaN first row | Reindex to daily, forward-fill only; fill the leading NaN with the first observed TRAIN value (2013-01-02) and record it; use lagged values only. | ffill keeps causality; one leading value is the minimum non-causal compromise (alternative: drop 2013-01-01 from features). |",
        "| Holiday dates not unique | Aggregate holidays to one row per (date, scope) with boolean flags before joining. | Avoids duplicated sales rows on join. |",
        "| Transferred holidays | Use the 'Transfer' row as the celebrated day; treat transferred=True rows as normal days. | Matches the dataset documentation. |",
        "| Transactions gap (Jan 2016) | Do not use transactions as a model input, or use only lagged values with a missing-indicator. | The gap and the lag-only rule make it a weak feature. |",
        "",
        "## 5. Figures",
        "",
        (
            "- `results/figures/audit_total_daily_sales_train.png`: total sales trend upward over TRAIN with a December peak and a "
            "near-zero January 1 each year; the block-wise jumps in 2014 and the low level in early 2015 coincide with the "
            "family recording gaps listed above."
        ),
        (
            "- `results/figures/audit_weekday_profile_train.png`: mean daily totals are highest on Saturday and Sunday "
            f"({behaviour['weekday_mean_total_sales']['Sat']:,.0f} and {behaviour['weekday_mean_total_sales']['Sun']:,.0f}) and lowest on Thursday "
            f"({behaviour['weekday_mean_total_sales']['Thu']:,.0f})."
        ),
        "- `results/figures/audit_zero_share_by_family_train.png`: zero shares differ widely by family, and removing pre-opening rows lowers every bar.",
        (
            "- `results/figures/audit_store_first_sale_dates.png`: most stores first sell on "
            f"{behaviour['median_store_first_sale_date']}, the first day after the January 1 closure; "
            f"{len(opened_late)} stores start later in TRAIN."
        ),
        "- `results/figures/audit_promo_share_by_year_train.png`: the share of rows on promotion is zero in 2013 and rises in later years.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    start_time = time.perf_counter()
    config = load_config(BASE_CONFIG_PATH)
    results_dir = PROJECT_ROOT / config["paths"]["results"]
    audit_dir = results_dir / "audit"
    figures_dir = results_dir / "figures"
    audit_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary, tables = run_audit(config)

    with open(audit_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=to_json_safe)
    for name, table in tables.items():
        if name != "daily_total_sales_train":
            table.to_csv(audit_dir / f"{name}.csv", index=table.index.name is not None)
    figure_paths = write_figures(summary, tables, figures_dir, config["figures"])
    write_report(summary, tables, config, PROJECT_ROOT / "docs" / "audit_report.md")

    structure = summary["train_structure_full_range"]
    behaviour = summary["train_behaviour"]
    print("Audit summary")
    print(
        f"  train rows: {structure['actual_rows']:,} (expected {structure['expected_rows']:,})"
    )
    print(f"  missing dates: {structure['missing_calendar_dates']}")
    print(
        f"  duplicates: {structure['n_duplicate_key_rows']}, negative sales: {structure['n_negative_sales']}"
    )
    print(f"  stores opened late: {behaviour['stores_opened_late']}")
    print(f"  stores without TRAIN sales: {behaviour['stores_without_sales_in_train']}")
    print(f"  store closures: {len(behaviour['store_closures'])}")
    print(f"  first promotion: {behaviour['first_promo_date']}")
    print(
        f"  families with low-level months: {len(behaviour['family_low_level_months'])}"
    )
    print(f"  oil missing prices: {summary['oil']['n_missing_prices']}")
    print(
        f"  sales without transactions (TRAIN): {summary['transactions_train']['n_sales_without_transactions']}"
    )
    print(f"  figures: {len(figure_paths)} in {figures_dir.relative_to(PROJECT_ROOT)}")
    print(f"Runtime: {time.perf_counter() - start_time:.1f} s")


if __name__ == "__main__":
    main()
