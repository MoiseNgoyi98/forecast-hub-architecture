"""Stored results of the runs a batch launched (tuning grid, seeds, ablation).

The runs themselves are started through the ``RunLauncher`` port
(``src/infrastructure/process_launcher.py``, one process per run); these
readers collect their scores, training summaries and registered times.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PERIOD = "val"


def has_results(results_dir: Path, run_name: str) -> bool:
    """True if the validation metrics of ``run_name`` exist, so a resumed batch skips it."""
    return (results_dir / "metrics" / f"{run_name}_{PERIOD}.csv").exists()


def read_metrics(results_dir: Path, run_name: str) -> pd.DataFrame:
    """Validation metrics of one run."""
    return pd.read_csv(results_dir / "metrics" / f"{run_name}_{PERIOD}.csv")


def read_summary(results_dir: Path, run_name: str) -> dict[str, Any]:
    """Training summary of a run (size, epochs or rounds, best epoch, seconds)."""
    path = results_dir / "metrics" / f"{run_name}_training_summary.csv"
    return pd.read_csv(path).iloc[0].to_dict()


def registered_seconds(
    registry_path: Path, run_name: str, period: str = PERIOD
) -> float:
    """Total seconds of the current registry row of a run (training + forecasting + scoring)."""
    runs = pd.read_csv(registry_path)
    current = runs.loc[
        (runs["run_name"] == run_name)
        & (runs["period"] == period)
        & (runs["status"] == "current")
    ]
    if len(current) != 1:
        raise ValueError(
            f"Expected one current registry row for {run_name}, found {len(current)}."
        )
    return float(current["total_s"].iloc[0])
