"""Small synthetic panel and config shared by several test modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.domain.schema import PANEL_COLUMNS
from src.infrastructure.result_store import FileResultStore
from src.infrastructure.run_registry import CsvRunRegistry

SYNTHETIC_CONFIG: dict[str, Any] = {
    "paths": {"results": "results", "models": "models"},
    "panel": {"closed_days": ["12-25", "01-01"]},
    "figures": {"dpi": 50},
    "periods": {
        "train": ["2020-01-01", "2020-03-31"],
        "val": ["2020-04-01", "2020-05-31"],
        "test": ["2020-06-01", "2020-07-15"],
    },
    "horizons": [7, 14],
    "origin_step_days": 7,
    "output_length": 14,
    "lookback": 21,
    "allow_test": False,
    "seed": 0,
    "evaluation": {
        "baseline_model": "naive_lag7",
        "naive_models": ["naive_lag7", "naive_lag364"],
        "mase_lag": 7,
    },
}
SYNTHETIC_SERIES = [(1, "A"), (2, "B")]
FIRST_DATE = "2019-12-01"


def make_synthetic_panel(seed: int = 0, first_date: str = FIRST_DATE) -> pd.DataFrame:
    """Full daily grid with every schema column, random values, schema dtypes.

    Static columns are constant per series, as in the real panel.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(first_date, SYNTHETIC_CONFIG["periods"]["test"][1])
    frames = []
    for store_nbr, family in SYNTHETIC_SERIES:
        frame = pd.DataFrame({"date": dates, "store_nbr": store_nbr, "family": family})
        for name, spec in PANEL_COLUMNS.items():
            if name in frame:
                continue
            if spec.availability == "static":
                frame[name] = (
                    f"{name}_{store_nbr}" if spec.dtype == "category" else store_nbr
                )
            elif spec.dtype.startswith("float"):
                frame[name] = rng.uniform(0, 100, len(dates))
            else:
                frame[name] = rng.integers(0, 2, len(dates))
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    return panel.astype({name: spec.dtype for name, spec in PANEL_COLUMNS.items()})


def file_stores(root: Path) -> dict[str, Any]:
    """Result store and run registry under ``root`` (registry in ``root/runs/runs.csv``)."""
    return {
        "results": FileResultStore(root),
        "registry": CsvRunRegistry(root / "runs" / "runs.csv"),
    }
