"""Figures of the data audit (TRAIN period). Every function saves one PNG and closes it."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.domain.audit import WEEKDAY_NAMES, AuditReport

SALES_UNIT = "sales (units, or kg for weighed families)"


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


def write_audit_figures(
    report: AuditReport, figures_dir: Path, figure_config: dict[str, int]
) -> list[Path]:
    """Draw every audit figure into ``figures_dir`` and return their paths."""
    summary, tables = report.summary, report.tables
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
