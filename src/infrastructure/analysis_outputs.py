"""Tables (CSV) and figures (PNG) of the model analysis, written to their directories."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import numpy as np
import pandas as pd

from src.domain.ports import AnalysisOutputs
from src.infrastructure.plotting import figures


class FileAnalysisOutputs(AnalysisOutputs):
    """Tables to ``table_dir/{name}.csv``, figures to ``figure_dir/{prefix}{name}.png``.

    Args:
        table_dir: Directory of the tables (created here).
        figure_dir: Directory of the figures.
        prefix: File-name prefix of every figure.
        dpi: Resolution of the figures.
        shown_dir: How the table directory is named in the progress lines.
    """

    def __init__(
        self, table_dir: Path, figure_dir: Path, prefix: str, dpi: int, shown_dir: str
    ) -> None:
        self.table_dir = table_dir
        self.figure_dir = figure_dir
        self.prefix = prefix
        self.dpi = dpi
        self.shown_dir = shown_dir
        table_dir.mkdir(parents=True, exist_ok=True)

    def _figure(self, name: str) -> Path:
        return self.figure_dir / f"{self.prefix}{name}.png"

    def save_table(self, table: pd.DataFrame, name: str) -> None:
        table.to_csv(self.table_dir / f"{name}.csv", index=False)
        print(f"Saved {self.shown_dir}/{name}.csv")

    def series_by_horizon(
        self,
        actuals: pd.DataFrame,
        forecasts: pd.DataFrame,
        models: Sequence[str],
        horizons: Sequence[int],
        title: str,
        name: str,
    ) -> None:
        figures.plot_series_by_horizon(
            actuals, forecasts, models, horizons, title, self._figure(name), self.dpi
        )

    def fan(
        self,
        actuals: pd.DataFrame,
        paths: dict[pd.Timestamp, pd.DataFrame],
        models: Sequence[str],
        history_days: int,
        title: str,
        name: str,
    ) -> None:
        figures.plot_fan(
            actuals, paths, models, history_days, title, self._figure(name), self.dpi
        )

    def heatmaps(
        self,
        panels: dict[str, pd.DataFrame],
        title: str,
        colorbar_label: str,
        name: str,
    ) -> None:
        figures.plot_heatmaps(
            panels, title, colorbar_label, self._figure(name), self.dpi
        )

    def grouped_bars(
        self,
        panels: dict[str, pd.DataFrame],
        title: str,
        xlabel: str,
        ylabel: str,
        name: str,
        highlight: dict[str, Sequence] | None = None,
    ) -> None:
        figures.plot_grouped_bars(
            panels,
            title,
            xlabel,
            ylabel,
            self._figure(name),
            self.dpi,
            highlight=highlight,
        )

    def holiday_windows(
        self,
        totals: pd.DataFrame,
        episodes: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
        models: Sequence[str],
        horizons: Sequence[int],
        window_days: int,
        title: str,
        name: str,
    ) -> None:
        figures.plot_holiday_windows(
            totals,
            episodes,
            models,
            horizons,
            window_days,
            title,
            self._figure(name),
            self.dpi,
        )

    def failure_cases(
        self,
        cases: pd.DataFrame,
        actuals: pd.DataFrame,
        forecasts: pd.DataFrame,
        model: str,
        horizon: int,
        window_days: int,
        name: str,
    ) -> None:
        figures.plot_failure_cases(
            cases,
            actuals,
            forecasts,
            model,
            horizon,
            window_days,
            self._figure(name),
            self.dpi,
        )

    def acf(
        self, acf_by_group: dict[str, np.ndarray], bound: float, title: str, name: str
    ) -> None:
        figures.plot_acf(acf_by_group, bound, title, self._figure(name), self.dpi)

    def lines(
        self,
        panels: dict[str, pd.DataFrame],
        title: str,
        xlabel: str,
        ylabel: str,
        name: str,
    ) -> None:
        figures.plot_lines(panels, title, xlabel, ylabel, self._figure(name), self.dpi)
