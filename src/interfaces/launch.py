"""Stored results of the ablation runs, read by the ablation scripts.

The same reads are methods of the ``ResultStore`` and ``RunRegistry`` ports
(``has_metrics``, ``metrics``, ``total_seconds``), which the tuning use cases
use; these functions remain until the ablation moves to its use case.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PERIOD = "val"


def has_results(results_dir: Path, run_name: str) -> bool:
    """True if the validation metrics of ``run_name`` exist, so a resumed batch skips it."""
    return (results_dir / "metrics" / f"{run_name}_{PERIOD}.csv").exists()


def read_metrics(results_dir: Path, run_name: str) -> pd.DataFrame:
    """Validation metrics of one run."""
    return pd.read_csv(results_dir / "metrics" / f"{run_name}_{PERIOD}.csv")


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
