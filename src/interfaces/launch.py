"""Launch training runs in separate processes and collect their stored results.

Each run is one call of scripts/train.py in a fresh interpreter: PyTorch and
LightGBM load two OpenMP runtimes that crash together, and a fresh process also
keeps runs independent of each other.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.infrastructure.paths import PROJECT_ROOT

TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
PERIOD = "val"


def launch_run(
    model: str,
    group: str,
    seed: int,
    run_name: str,
    overrides: dict[str, Any],
    results_dir: Path | None = None,
    official: bool = True,
) -> None:
    """Train and score one run in its own process; fails if the run fails."""
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--model",
        model,
        "--group",
        group,
        "--seed",
        str(seed),
        "--run-name",
        run_name,
    ]
    for path, value in overrides.items():
        command += ["--set", f"{path}={value}"]
    if results_dir is not None:
        command += ["--results-dir", str(results_dir.relative_to(PROJECT_ROOT))]
    if official:
        command.append("--official")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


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
