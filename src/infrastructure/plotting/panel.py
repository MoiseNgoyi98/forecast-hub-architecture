"""Figure of the clean panel: one TRAIN-period series with closed days and days off."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd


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
