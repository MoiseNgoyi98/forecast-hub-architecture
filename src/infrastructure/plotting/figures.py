"""Figures of the model analysis. Every function saves one PNG and closes it.

Colours follow ``src/infrastructure/plotting/style.py``: each model keeps its
colour (and a feature group its line style) in every figure; observed sales
use ``ACTUAL_COLOR``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.infrastructure.plotting.style import (
    ACTUAL_COLOR,
    GRID_ALPHA,
    run_style,
    style_axes,
)

SHADE_ALPHA = 0.15
CLOSED_COLOR = "#7F7F7F"
HOLIDAY_COLOR = "#E69F00"
BAR_GROUP_WIDTH = 0.8
DATE_FORMAT = mdates.DateFormatter("%m-%d")


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _shade_days(
    ax: plt.Axes, days: Sequence[pd.Timestamp], color: str, label: str
) -> None:
    """Shade whole days; only the first span carries the legend label."""
    for i, day in enumerate(sorted(days)):
        ax.axvspan(
            day - pd.Timedelta(hours=12),
            day + pd.Timedelta(hours=12),
            color=color,
            alpha=SHADE_ALPHA,
            label=label if i == 0 else None,
        )


def plot_series_by_horizon(
    actuals: pd.DataFrame,
    forecasts: pd.DataFrame,
    models: Sequence[str],
    horizons: Sequence[int],
    title: str,
    path: Path,
    dpi: int,
) -> None:
    """One panel per horizon: actual sales and each model's forecast for the same target days.

    ``actuals``: date, sales, is_closed of the series. ``forecasts``: model, h,
    target_date, y_pred; at horizon h the value on day d was forecast at origin d - h.
    """
    fig, axes = plt.subplots(
        len(horizons), 1, figsize=(13, 3.6 * len(horizons)), sharex=True
    )
    closed = actuals.loc[actuals["is_closed"] == 1, "date"]
    for ax, h in zip(np.atleast_1d(axes), horizons, strict=True):
        ax.plot(
            actuals["date"],
            actuals["sales"],
            color=ACTUAL_COLOR,
            linewidth=1.8,
            label="actual",
        )
        for model in models:
            rows = forecasts.loc[(forecasts["model"] == model) & (forecasts["h"] == h)]
            rows = rows.sort_values("target_date")
            ax.plot(
                rows["target_date"],
                rows["y_pred"],
                linewidth=1.0,
                label=model,
                **run_style(model),
            )
        _shade_days(ax, closed, CLOSED_COLOR, "closed day")
        style_axes(
            ax,
            title=f"h = {h} days (forecast for day d made at origin d - {h})",
            xlabel="Target date (2017)",
            ylabel="Sales (units per day)",
        )
        ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.suptitle(title)
    _save(fig, path, dpi)


def plot_fan(
    actuals: pd.DataFrame,
    paths: dict[pd.Timestamp, pd.DataFrame],
    models: Sequence[str],
    history_days: int,
    title: str,
    path: Path,
    dpi: int,
) -> None:
    """One panel per origin: recent history, the 28-day forecast path of each model and the actuals.

    ``paths`` maps an origin to its forecast rows (model, target_date, y_pred).
    """
    fig, axes = plt.subplots(1, len(paths), figsize=(6 * len(paths), 4.6), sharey=True)
    for ax, (origin, rows) in zip(np.atleast_1d(axes), paths.items(), strict=True):
        last_target = rows["target_date"].max()
        shown = actuals.loc[
            actuals["date"].between(
                origin - pd.Timedelta(days=history_days), last_target
            )
        ]
        ax.plot(
            shown["date"],
            shown["sales"],
            color=ACTUAL_COLOR,
            linewidth=1.8,
            label="actual",
        )
        for model in models:
            model_rows = rows.loc[rows["model"] == model].sort_values("target_date")
            ax.plot(
                model_rows["target_date"],
                model_rows["y_pred"],
                linewidth=1.2,
                marker=".",
                label=model,
                **run_style(model),
            )
        ax.axvline(origin, color="black", linewidth=1.0, linestyle=":", label="origin")
        _shade_days(
            ax, shown.loc[shown["is_closed"] == 1, "date"], CLOSED_COLOR, "closed day"
        )
        ax.xaxis.set_major_formatter(DATE_FORMAT)
        style_axes(
            ax,
            title=f"Origin {origin.date()} (h = 1 ... 28 days)",
            xlabel="Date (month-day)",
            ylabel="Sales (units per day)",
        )
        ax.legend(fontsize=8)
    fig.suptitle(title)
    _save(fig, path, dpi)


def plot_heatmaps(
    panels: dict[str, pd.DataFrame],
    title: str,
    colorbar_label: str,
    path: Path,
    dpi: int,
    cmap: str = "viridis",
    centre_zero: bool = False,
) -> None:
    """One annotated heatmap per panel (rows x columns of a pivot table); shared colour scale."""
    values = np.concatenate(
        [table.to_numpy(dtype=float).ravel() for table in panels.values()]
    )
    if centre_zero:
        limit = np.nanmax(np.abs(values))
        vmin, vmax = -limit, limit
    else:
        vmin, vmax = np.nanmin(values), np.nanmax(values)
    first = next(iter(panels.values()))
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(1.1 * first.shape[1] * len(panels) + 3, 0.45 * first.shape[0] + 2.2),
        sharey=True,
    )
    for ax, (panel_title, table) in zip(
        np.atleast_1d(axes), panels.items(), strict=True
    ):
        image = ax.imshow(
            table.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto"
        )
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right")
        ax.set_yticks(range(table.shape[0]), table.index)
        for (i, j), value in np.ndenumerate(table.to_numpy(dtype=float)):
            text = "undefined" if np.isnan(value) else f"{value:.3f}"
            # Light text on the dark end of the scale, dark text elsewhere.
            dark = (
                (value - vmin) / (vmax - vmin) < 0.5
                if not centre_zero
                else abs(value) > 0.6 * vmax
            )
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if dark else "black",
            )
        ax.set_title(panel_title)
        ax.set_xlabel("Model")
    np.atleast_1d(axes)[0].set_ylabel(first.index.name or "")
    fig.colorbar(image, ax=axes, label=colorbar_label, shrink=0.9)
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_bars(
    panels: dict[str, pd.DataFrame],
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    dpi: int,
    highlight: dict[str, Sequence] | None = None,
) -> None:
    """Grouped bars per panel: categories on the x axis (index), one bar per column (model).

    ``highlight`` maps a panel title to categories whose tick labels are drawn in bold.
    """
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(12, 3.8 * len(panels)), squeeze=False
    )
    for ax, (panel_title, table) in zip(axes[:, 0], panels.items(), strict=True):
        n_columns = table.shape[1]
        width = BAR_GROUP_WIDTH / n_columns
        positions = np.arange(len(table))
        for k, column in enumerate(table.columns):
            offset = (k - (n_columns - 1) / 2) * width
            style = run_style(column) if _has_style(column) else {}
            # Bars have no line style: a feature group other than B is hatched.
            hatch = "//" if style.get("linestyle", "-") != "-" else None
            ax.bar(
                positions + offset,
                table[column],
                width=width,
                label=column,
                color=style.get("color"),
                hatch=hatch,
                edgecolor="white" if hatch else None,
            )
        ax.set_xticks(positions, [str(label) for label in table.index])
        for tick, label in zip(ax.get_xticklabels(), table.index, strict=True):
            if highlight and label in highlight.get(panel_title, ()):
                tick.set_fontweight("bold")
        ax.axhline(0, color="black", linewidth=0.8)
        style_axes(ax, title=panel_title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(fontsize=8, ncol=min(n_columns, 6))
    fig.suptitle(title)
    _save(fig, path, dpi)


def _has_style(name: str) -> bool:
    try:
        run_style(name)
    except KeyError:
        return False
    return True


def plot_holiday_windows(
    totals: pd.DataFrame,
    episodes: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
    models: Sequence[str],
    horizons: Sequence[int],
    window_days: int,
    title: str,
    path: Path,
    dpi: int,
) -> None:
    """Total sales of the subset around each holiday episode, actual vs forecasts, one row per horizon.

    ``totals``: h, target_date, model, y_true, y_pred summed over the series.
    An episode outside the target days of a horizon is left as an empty panel with a note.
    """
    fig, axes = plt.subplots(
        len(horizons),
        len(episodes),
        figsize=(3.4 * len(episodes), 3.4 * len(horizons)),
        squeeze=False,
    )
    for row, h in enumerate(horizons):
        for col, (start, end) in enumerate(episodes):
            ax = axes[row, col]
            window = totals.loc[
                (totals["h"] == h)
                & totals["target_date"].between(
                    start - pd.Timedelta(days=window_days),
                    end + pd.Timedelta(days=window_days),
                )
            ]
            label = (
                start.date().isoformat()
                if start == end
                else f"{start.date()} ... {end.day:02d}"
            )
            ax.set_title(f"{label}, h = {h} days", fontsize=9)
            ax.grid(alpha=GRID_ALPHA)
            if not window["target_date"].between(start, end).any():
                ax.text(
                    0.5,
                    0.5,
                    "not a target day\nat this horizon",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            actual = window.drop_duplicates("target_date").sort_values("target_date")
            ax.plot(
                actual["target_date"],
                actual["y_true"] / 1e3,
                color=ACTUAL_COLOR,
                linewidth=1.8,
                label="actual",
            )
            for model in models:
                rows = window.loc[window["model"] == model].sort_values("target_date")
                ax.plot(
                    rows["target_date"],
                    rows["y_pred"] / 1e3,
                    linewidth=1.2,
                    label=model,
                    **run_style(model),
                )
            _shade_days(ax, pd.date_range(start, end), HOLIDAY_COLOR, "holiday / event")
            ax.xaxis.set_major_formatter(DATE_FORMAT)
            ax.tick_params(axis="x", labelrotation=45, labelsize=7)
            ax.set_xlabel("Target date (month-day)", fontsize=8)
            if col == 0:
                ax.set_ylabel("Total sales, 50 series (thousand units)", fontsize=8)
    handles, labels = next(
        (
            ax.get_legend_handles_labels()
            for ax in axes.ravel()
            if ax.get_legend_handles_labels()[0]
        ),
        ([], []),
    )
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_failure_cases(
    cases: pd.DataFrame,
    actuals: pd.DataFrame,
    forecasts: pd.DataFrame,
    model: str,
    horizon: int,
    window_days: int,
    path: Path,
    dpi: int,
) -> None:
    """One panel per failure case: the series around the failing day, actual vs the model at ``horizon``.

    ``cases``: rows of the largest errors (target_date, series, y_true, y_pred,
    category, direction); the failing forecast is circled.
    """
    fig, axes = plt.subplots(
        1, len(cases), figsize=(5.5 * len(cases), 4.4), squeeze=False
    )
    for ax, (_, case) in zip(axes[0], cases.iterrows(), strict=True):
        start = case["target_date"] - pd.Timedelta(days=window_days)
        end = case["target_date"] + pd.Timedelta(days=window_days)
        is_series = (actuals["store_nbr"] == case["store_nbr"]) & (
            actuals["family"] == case["family"]
        )
        shown = actuals.loc[
            is_series & actuals["date"].between(start, end)
        ].sort_values("date")
        rows = forecasts.loc[
            (forecasts["store_nbr"] == case["store_nbr"])
            & (forecasts["family"] == case["family"])
            & (forecasts["h"] == horizon)
            & forecasts["target_date"].between(start, end)
        ].sort_values("target_date")
        ax.plot(
            shown["date"],
            shown["sales"],
            color=ACTUAL_COLOR,
            linewidth=1.8,
            label="actual",
        )
        ax.plot(
            rows["target_date"],
            rows["y_pred"],
            linewidth=1.2,
            label=f"{model}, h = {horizon}",
            **run_style(model),
        )
        ax.scatter(
            [case["target_date"]],
            [case["y_pred"]],
            s=120,
            facecolors="none",
            edgecolors="black",
            label=f"{case['direction']}-forecast",
            zorder=3,
        )
        ax.xaxis.set_major_formatter(DATE_FORMAT)
        ax.tick_params(axis="x", labelrotation=45)
        style_axes(
            ax,
            title=f"Store {case['store_nbr']} {case['family']}, {case['target_date'].date()} ({case['category']})",
            xlabel="Target date (month-day)",
            ylabel="Sales (units per day)",
        )
        ax.title.set_fontsize(9)
        ax.legend(fontsize=8)
    fig.suptitle(f"Typical large errors of {model} at h = {horizon} days (test period)")
    _save(fig, path, dpi)


def plot_acf(
    acf_by_group: dict[str, np.ndarray],
    bound: float,
    title: str,
    path: Path,
    dpi: int,
) -> None:
    """Autocorrelation by lag for each group, with the +- white-noise band; weekly lags marked."""
    fig, ax = plt.subplots(figsize=(11, 5))
    max_lag = len(next(iter(acf_by_group.values())))
    lags = np.arange(1, max_lag + 1)
    for name, acf in acf_by_group.items():
        ax.plot(lags, acf, marker="o", markersize=3, linewidth=1.2, label=name)
    ax.axhspan(
        -bound,
        bound,
        color=CLOSED_COLOR,
        alpha=SHADE_ALPHA,
        label=f"95% white-noise band (+-{bound:.3f})",
    )
    for lag in range(7, max_lag + 1, 7):
        ax.axvline(lag, color="black", linewidth=0.6, linestyle=":")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(lags[::7] if max_lag > 14 else lags)
    style_axes(
        ax, title=title, xlabel="Lag (days)", ylabel="Autocorrelation of residuals"
    )
    ax.legend(fontsize=8, ncol=2)
    _save(fig, path, dpi)


def plot_lines(
    panels: dict[str, pd.DataFrame],
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    dpi: int,
) -> None:
    """One panel per table: x = index, one line per column (styled by model name when known)."""
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.5 * len(panels), 4.8), squeeze=False, sharey=True
    )
    for ax, (panel_title, table) in zip(axes[0], panels.items(), strict=True):
        for column in table.columns:
            style = run_style(column) if _has_style(column) else {}
            ax.plot(
                table.index,
                table[column],
                marker=".",
                linewidth=1.4,
                label=column,
                **style,
            )
        style_axes(ax, title=panel_title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    _save(fig, path, dpi)
