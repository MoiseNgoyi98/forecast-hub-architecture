"""Files of the tuning: grid table, selected configurations, seed table, main model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def write_grid_table(table: pd.DataFrame, path: Path) -> None:
    """results/tuning/grid_val.csv (the overrides are in selected.yaml, not here)."""
    table.drop(columns="overrides").to_csv(path, index=False)


def write_selected(selected: dict[str, dict[str, Any]], path: Path) -> None:
    """results/tuning/selected.yaml: the configuration selected for each model."""
    path.write_text(yaml.safe_dump(selected, sort_keys=False))


def read_selected(path: Path) -> dict[str, dict[str, Any]]:
    """The configurations selected on the grid."""
    return yaml.safe_load(path.read_text())


def write_seed_table(table: pd.DataFrame, path: Path) -> None:
    """results/metrics/seeds_val.csv."""
    table.to_csv(path, index=False)


def write_main_model(
    winner: str, rule: str, scores: dict[str, list[float]], path: Path
) -> None:
    """results/metrics/main_model.yaml: the main deep learning model and its rule."""
    path.write_text(
        yaml.safe_dump({"main_model": winner, "rule": rule, "seed_scores": scores})
    )
