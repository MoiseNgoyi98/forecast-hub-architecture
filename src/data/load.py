"""Loading of the raw Favorita CSV files with explicit dtypes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

# Principle P5 (docs/decisions.md): these Kaggle files hold the competition test period and
# must never be read, not even by accident through a generic loader.
FORBIDDEN_FILES = frozenset({"test", "sample_submission"})

# Explicit dtypes keep memory low (train.csv has ~3M rows) and make the schema
# a checked contract instead of whatever pandas infers from the first rows.
# The `id` column of train.csv is only a row counter, so it is not loaded.
RAW_SCHEMAS: dict[str, dict[str, Any]] = {
    "train": {
        "usecols": ["date", "store_nbr", "family", "sales", "onpromotion"],
        "dtype": {
            "store_nbr": "int16",
            "family": "category",
            "sales": "float32",
            "onpromotion": "int32",
        },
    },
    "stores": {
        "dtype": {
            "store_nbr": "int16",
            "city": "category",
            "state": "category",
            "type": "category",
            "cluster": "int8",
        },
    },
    "oil": {"dtype": {"dcoilwtico": "float32"}},
    "holidays_events": {
        "dtype": {
            "type": "category",
            "locale": "category",
            "locale_name": "category",
            "description": "string",
            "transferred": "bool",
        },
    },
    "transactions": {"dtype": {"store_nbr": "int16", "transactions": "int32"}},
}


def raw_dir_from_config(config_path: Path = BASE_CONFIG_PATH) -> Path:
    """Return the absolute raw-data directory declared in the config."""
    return PROJECT_ROOT / load_config(config_path)["paths"]["raw"]


def load_raw(name: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load one raw CSV file by its stem name (e.g. ``"train"``).

    Args:
        name: One of ``train``, ``stores``, ``oil``, ``holidays_events``,
            ``transactions``.
        raw_dir: Directory holding the CSV files; defaults to ``paths.raw``
            from ``configs/base.yaml``.

    Raises:
        ValueError: If ``name`` is a forbidden file or an unknown name.
    """
    if name in FORBIDDEN_FILES:
        raise ValueError(
            f"Reading '{name}' is forbidden (principle P5 in docs/decisions.md): it contains the "
            "Kaggle competition test period and must never be loaded."
        )
    if name not in RAW_SCHEMAS:
        raise ValueError(
            f"Unknown raw file '{name}'. Expected one of {sorted(RAW_SCHEMAS)}."
        )

    schema = RAW_SCHEMAS[name]
    # stores.csv is the only file without a date column.
    parse_dates = [] if name == "stores" else ["date"]
    path = (raw_dir or raw_dir_from_config()) / f"{name}.csv"
    return pd.read_csv(path, parse_dates=parse_dates, **schema)
