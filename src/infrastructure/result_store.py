"""Backtest outputs stored as CSV files under a results directory.

Layout under the root: ``predictions/{model}_{period}.csv``,
``metrics/{model}_{period}{suffix}.csv`` with suffix "", "_by_h",
"_by_family" or "_by_store", and ``metrics/{run}_training_summary.csv``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.evaluation import BacktestResult
from src.domain.ports import ResultStore

logger = logging.getLogger(__name__)


class FileResultStore(ResultStore):
    """A :class:`ResultStore` over one results directory (main, tuning, ablation or test)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _metrics_path(self, model_name: str, period: str, suffix: str) -> Path:
        return self.root / "metrics" / f"{model_name}_{period}{suffix}.csv"

    def save_backtest(
        self, result: BacktestResult, model_name: str, period: str
    ) -> None:
        stem = f"{model_name}_{period}"
        files = {
            self.root / "predictions" / f"{stem}.csv": result.predictions,
            self.root / "metrics" / f"{stem}.csv": result.metrics,
            self.root / "metrics" / f"{stem}_by_h.csv": result.metrics_by_h,
            self.root / "metrics" / f"{stem}_by_family.csv": result.by_family,
            self.root / "metrics" / f"{stem}_by_store.csv": result.by_store,
        }
        for path, table in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False, date_format="%Y-%m-%d")
        logger.info("Wrote %d files for %s.", len(files), stem)

    def metrics(self, model_name: str, period: str, suffix: str = "") -> pd.DataFrame:
        path = self._metrics_path(model_name, period, suffix)
        if not path.exists():
            raise FileNotFoundError(
                f"No stored scores of '{model_name}' on '{period}': {path}."
            )
        return pd.read_csv(path)

    def predictions(self, model_name: str, period: str) -> pd.DataFrame:
        return pd.read_csv(
            self.root / "predictions" / f"{model_name}_{period}.csv",
            parse_dates=["origin_date", "target_date"],
        )

    def summary_table(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.root / f"{name}.csv")

    def has_metrics(self, model_name: str, period: str, suffix: str = "") -> bool:
        return self._metrics_path(model_name, period, suffix).exists()

    def replace_metrics(
        self, table: pd.DataFrame, model_name: str, period: str, suffix: str = ""
    ) -> None:
        table.to_csv(self._metrics_path(model_name, period, suffix), index=False)

    def save_training_summary(self, run_name: str, summary: dict[str, Any]) -> None:
        path = self.root / "metrics" / f"{run_name}_training_summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(path, index=False)

    def training_summary(self, run_name: str) -> dict[str, Any]:
        path = self.root / "metrics" / f"{run_name}_training_summary.csv"
        return pd.read_csv(path).iloc[0].to_dict()
