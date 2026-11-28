"""Ports: what the use cases need from storage, the run log and the model factory.

Each port is an abstract class named after what a use case asks for (store a
backtest, read a stored score table, register a run), never after a file
layout. Adapters in src/infrastructure implement them; the use cases receive
them as arguments, so the application layer names no file and no library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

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
