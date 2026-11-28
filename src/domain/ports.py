"""Ports: what the use cases need from storage, the run log and the model factory.

Each port is an abstract class named after what a use case asks for (store a
backtest, read a stored score table, register a run), never after a file
layout. Adapters in src/infrastructure implement them; the use cases receive
them as arguments, so the application layer names no file and no library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.domain.evaluation import BacktestResult
from src.domain.experiment import TrainingRun
from src.domain.forecaster import Forecaster


class ResultStore(ABC):
    """Stored outputs of backtests: predictions and score tables."""

    @abstractmethod
    def save_backtest(
        self, result: BacktestResult, model_name: str, period: str
    ) -> None:
        """Store the predictions and every score table of one backtest."""

    @abstractmethod
    def metrics(self, model_name: str, period: str, suffix: str = "") -> pd.DataFrame:
        """A stored score table: ``suffix`` "" for h = 7, 14, 28, "_by_h" for every h.

        Raises:
            FileNotFoundError: if the model was not scored on ``period``.
        """

    @abstractmethod
    def predictions(self, model_name: str, period: str) -> pd.DataFrame:
        """Stored forecasts with their actuals; origin and target dates parsed.

        Raises:
            FileNotFoundError: if the model's forecasts on ``period`` are not stored.
        """

    @abstractmethod
    def summary_table(self, name: str) -> pd.DataFrame:
        """A summary table stored at the root of the results (e.g. ``test_summary``).

        Raises:
            FileNotFoundError: if no table of that name is stored.
        """

    @abstractmethod
    def has_metrics(self, model_name: str, period: str, suffix: str = "") -> bool:
        """True if the score table is stored (a resumed batch skips the run)."""

    @abstractmethod
    def replace_metrics(
        self, table: pd.DataFrame, model_name: str, period: str, suffix: str = ""
    ) -> None:
        """Overwrite a stored score table (used to complete the baselines' gains)."""

    @abstractmethod
    def save_training_summary(self, run_name: str, summary: dict[str, Any]) -> None:
        """Store the one-row training summary of a learned model."""

    @abstractmethod
    def training_summary(self, run_name: str) -> dict[str, Any]:
        """The stored training summary (size, epochs or rounds, best epoch, seconds).

        Raises:
            FileNotFoundError: if the run stored no summary.
        """


class RunRegistry(ABC):
    """The append-only log of evaluated runs and the code version behind them."""

    @abstractmethod
    def append(self, row: dict[str, Any]) -> None:
        """Register one run as current; earlier runs of the same name and period are superseded."""

    @abstractmethod
    def require_committed_sources(self) -> None:
        """Stop unless the source code is exactly a commit (official runs, test evaluation).

        Raises:
            SystemExit: if the code version cannot be read or a source file has a change.
        """

    @abstractmethod
    def tags_at_head(self) -> list[str] | None:
        """Tags of the commit that runs; None when the code version cannot be read."""

    @abstractmethod
    def rows(self) -> pd.DataFrame:
        """Every registered run, current or not, in registration order.

        Raises:
            FileNotFoundError: if no run was registered yet.
        """

    @abstractmethod
    def total_seconds(self, run_name: str, period: str) -> float:
        """Seconds of the current run of that name (training + forecasting + scoring).

        Raises:
            ValueError: unless exactly one current run has that name and period.
        """


class PanelSource(ABC):
    """The cleaned panel of daily store-family sales."""

    @abstractmethod
    def load(self, config: dict[str, Any]) -> pd.DataFrame:
        """The panel; every row after the validation end is dropped while ``allow_test`` is false."""

    @abstractmethod
    def save(self, panel: pd.DataFrame, config: dict[str, Any]) -> None:
        """Store a newly built panel in place of the current one."""

    @abstractmethod
    def known_future(
        self, config: dict[str, Any], after: pd.Timestamp, until: pd.Timestamp
    ) -> pd.DataFrame:
        """Known-in-advance and static columns of the days in (``after``, ``until``].

        Only the columns a forecast may see after its origin
        (``future_columns()``): never sales or any other column known only
        afterwards, whatever the test lock says.
        """


class ConfigSource(ABC):
    """Model settings: searched on validation, then frozen for the final refit."""

    @abstractmethod
    def model_config(self, model: str) -> dict[str, Any]:
        """Settings of ``model`` before any override (``model`` and ``training`` sections)."""

    @abstractmethod
    def frozen_overrides(self, model: str) -> dict[str, Any]:
        """The overrides selected on validation, which rebuild the frozen settings.

        Raises:
            ValueError: if they no longer rebuild the frozen settings exactly.
        """

    @abstractmethod
    def final_config(self, model: str) -> dict[str, Any]:
        """Frozen settings of ``model`` with how they were chosen (``selection``, ``refit``)."""

    @abstractmethod
    def save_final(self, model: str, config: dict[str, Any]) -> None:
        """Freeze the settings of ``model`` chosen on validation, for the final refit."""


class ModelFactory(ABC):
    """Builds the forecaster that a model configuration names."""

    @abstractmethod
    def create(
        self,
        model_config: dict[str, Any],
        group: str,
        run_name: str,
        feature_config: dict[str, Any],
        validation_panel: pd.DataFrame | None = None,
    ) -> Forecaster:
        """The forecaster of ``model_config``; no ``validation_panel`` means no early stopping.

        Raises:
            ValueError: if no model of that name is registered.
        """


class ModelStore(ABC):
    """Trained models kept between runs, restored ready to forecast."""

    @abstractmethod
    def run_names(self) -> list[str]:
        """Names of the stored runs."""

    @abstractmethod
    def load(self, run_name: str) -> Forecaster:
        """The trained forecaster of ``run_name``, ready to predict.

        Raises:
            FileNotFoundError: if no run of that name is stored.
        """


class RunLauncher(ABC):
    """Starts training runs, each in a process of its own.

    PyTorch and LightGBM load two OpenMP runtimes that crash together, and a
    fresh process keeps runs independent of each other.
    """

    @abstractmethod
    def launch(self, run: TrainingRun) -> None:
        """Train and score ``run``; returns once its results and registry row are stored.

        Raises:
            Exception: if the run fails (the adapter's own error).
        """

    @abstractmethod
    def launch_test(self, run_name: str) -> None:
        """Evaluate one planned run of the test plan in its own process.

        Raises:
            Exception: if the run fails (the adapter's own error).
        """


class AnalysisOutputs(ABC):
    """Tables and figures of the model analysis, named by what they show.

    The analysis builds the frames each figure plots; an adapter draws and
    stores them. A ``name`` identifies one output (``fan``, ``overall_test``).
    """

    @abstractmethod
    def save_table(self, table: pd.DataFrame, name: str) -> None:
        """Store one table."""

    @abstractmethod
    def series_by_horizon(
        self,
        actuals: pd.DataFrame,
        forecasts: pd.DataFrame,
        models: Sequence[str],
        horizons: Sequence[int],
        title: str,
        name: str,
    ) -> None:
        """Actual vs forecast of one series, one panel per horizon."""

    @abstractmethod
    def fan(
        self,
        actuals: pd.DataFrame,
        paths: dict[pd.Timestamp, pd.DataFrame],
        models: Sequence[str],
        history_days: int,
        title: str,
        name: str,
    ) -> None:
        """Full forecast paths of one series from a few origins, after its history."""

    @abstractmethod
    def heatmaps(
        self,
        panels: dict[str, pd.DataFrame],
        title: str,
        colorbar_label: str,
        name: str,
    ) -> None:
        """One heatmap per panel (rows x models)."""

    @abstractmethod
    def grouped_bars(
        self,
        panels: dict[str, pd.DataFrame],
        title: str,
        xlabel: str,
        ylabel: str,
        name: str,
        highlight: dict[str, Sequence] | None = None,
    ) -> None:
        """One grouped bar chart per panel; ``highlight`` marks categories of a panel."""

    @abstractmethod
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
        """Actual vs forecast totals around each holiday episode."""

    @abstractmethod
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
        """Typical large errors, each with the days around it."""

    @abstractmethod
    def acf(
        self, acf_by_group: dict[str, np.ndarray], bound: float, title: str, name: str
    ) -> None:
        """Residual autocorrelation per group with the white-noise band."""

    @abstractmethod
    def lines(
        self,
        panels: dict[str, pd.DataFrame],
        title: str,
        xlabel: str,
        ylabel: str,
        name: str,
    ) -> None:
        """One line chart per panel (index on x, one line per column)."""
