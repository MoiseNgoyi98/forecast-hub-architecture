"""Ports kept in memory: use cases tested without files, git or processes."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.domain.experiment import TrainingRun
from src.domain.ports import ResultStore, RunLauncher, RunRegistry


class MemoryResultStore(ResultStore):
    """Results kept in a dict: a backtest needs no file system."""

    def __init__(self) -> None:
        self.tables: dict[tuple[str, str, str], pd.DataFrame] = {}
        self.summaries: dict[str, dict[str, Any]] = {}

    def save_backtest(self, result, model_name: str, period: str) -> None:
        self.tables[(model_name, period, "")] = result.metrics
        self.tables[(model_name, period, "_by_h")] = result.metrics_by_h

    def metrics(self, model_name: str, period: str, suffix: str = "") -> pd.DataFrame:
        if (model_name, period, suffix) not in self.tables:
            raise FileNotFoundError(model_name)
        return self.tables[(model_name, period, suffix)].copy()

    def predictions(self, model_name: str, period: str) -> pd.DataFrame:
        raise FileNotFoundError(f"{model_name}_{period}: no forecasts kept in memory")

    def summary_table(self, name: str) -> pd.DataFrame:
        raise FileNotFoundError(name)

    def has_metrics(self, model_name: str, period: str, suffix: str = "") -> bool:
        return (model_name, period, suffix) in self.tables

    def replace_metrics(self, table, model_name: str, period: str, suffix: str = ""):
        self.tables[(model_name, period, suffix)] = table

    def save_training_summary(self, run_name: str, summary: dict[str, Any]) -> None:
        self.summaries[run_name] = dict(summary)

    def training_summary(self, run_name: str) -> dict[str, Any]:
        if run_name not in self.summaries:
            raise FileNotFoundError(run_name)
        return dict(self.summaries[run_name])


class MemoryRunRegistry(RunRegistry):
    """Registered rows in a list; every row is current."""

    def __init__(self) -> None:
        self.registered: list[dict[str, Any]] = []

    def append(self, row: dict[str, Any]) -> None:
        self.registered.append(row)

    def require_committed_sources(self) -> None:
        """Nothing to check in memory."""

    def tags_at_head(self) -> list[str] | None:
        return None

    def rows(self) -> pd.DataFrame:
        if not self.registered:
            raise FileNotFoundError("no run registered")
        return pd.DataFrame(self.registered)

    def total_seconds(self, run_name: str, period: str) -> float:
        rows = [
            row
            for row in self.registered
            if row["run_name"] == run_name and row["period"] == period
        ]
        if len(rows) != 1:
            raise ValueError(f"Expected one current registry row for {run_name}.")
        return float(rows[0]["total_s"])


class RecordingLauncher(RunLauncher):
    """Records the runs it is asked to start; ``train`` may store their results."""

    def __init__(self, train=None, evaluate=None) -> None:
        self.runs: list[TrainingRun] = []
        self.test_runs: list[str] = []
        self.train = train
        self.evaluate = evaluate

    def launch(self, run: TrainingRun) -> None:
        self.runs.append(run)
        if self.train is not None:
            self.train(run)

    def launch_test(self, run_name: str) -> None:
        self.test_runs.append(run_name)
        if self.evaluate is not None:
            self.evaluate(run_name)
