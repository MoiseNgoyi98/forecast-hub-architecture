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

from src.domain.configuration import apply_overrides
from src.infrastructure.config import load_config
from src.infrastructure.paths import PROJECT_ROOT

TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
MODEL_CONFIG_DIR = PROJECT_ROOT / "configs" / "models"
FINAL_CONFIG_DIR = PROJECT_ROOT / "configs" / "final"
# Sections of a frozen config that record how it was chosen, not model settings.
FROZEN_ONLY_KEYS = ("refit", "selection")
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


def frozen_overrides(model: str, final_dir: Path = FINAL_CONFIG_DIR) -> dict[str, Any]:
    """Settings of configs/final/{model}.yaml as overrides of configs/models/{model}.yaml.

    scripts/train.py builds its configuration from configs/models/ plus
    overrides, so the frozen file is replayed through its selected overrides.
    The result is checked against the frozen file: a hand edit of either file
    then fails here instead of training a configuration that was never selected.

    Raises:
        ValueError: if the overrides do not rebuild the frozen settings.
    """
    frozen = load_config(final_dir / f"{model}.yaml")
    overrides = dict(frozen["selection"]["overrides"])
    rebuilt = apply_overrides(
        load_config(MODEL_CONFIG_DIR / f"{model}.yaml"), overrides
    )
    settings = {
        key: value for key, value in frozen.items() if key not in FROZEN_ONLY_KEYS
    }
    if rebuilt != settings:
        raise ValueError(
            f"configs/final/{model}.yaml does not match configs/models/{model}.yaml "
            f"with its selected overrides {overrides}."
        )
    return overrides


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
