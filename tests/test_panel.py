"""Tests for src/infrastructure/panel_store.py on a synthetic parquet file."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.infrastructure.panel_store import ParquetPanelSource, load_panel

CONFIG: dict[str, Any] = {
    "paths": {"processed": "unused"},
    "periods": {
        "train": ["2020-01-01", "2020-01-31"],
        "val": ["2020-02-01", "2020-02-29"],
        "test": ["2020-03-01", "2020-03-31"],
    },
    "allow_test": False,
}
N_SERIES = 2


@pytest.fixture
def parquet_path(tmp_path: Path) -> Path:
    dates = pd.date_range("2020-01-01", "2020-03-31")
    panel = pd.DataFrame(
        {
            "date": dates.repeat(N_SERIES),
            "store_nbr": list(range(N_SERIES)) * len(dates),
            "sales": 1.0,
        }
    )
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path, index=False)
    return path


def test_locked_panel_stops_at_val_end(
    parquet_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="src.infrastructure.panel_store"):
        panel = load_panel(CONFIG, parquet_path)
    assert panel["date"].max() == pd.Timestamp("2020-02-29")
    assert panel["date"].min() == pd.Timestamp("2020-01-01")
    assert len(panel) == 60 * N_SERIES  # 31 January + 29 February days
    assert f"dropped {31 * N_SERIES} of {91 * N_SERIES} rows" in caplog.text


def test_unlocked_panel_has_full_range(parquet_path: Path) -> None:
    panel = load_panel({**CONFIG, "allow_test": True}, parquet_path)
    assert panel["date"].max() == pd.Timestamp("2020-03-31")
    assert len(panel) == 91 * N_SERIES


def test_panel_source_reads_through_the_test_lock(parquet_path: Path) -> None:
    source = ParquetPanelSource(parquet_path)
    pd.testing.assert_frame_equal(source.load(CONFIG), load_panel(CONFIG, parquet_path))
    assert source.load(CONFIG)["date"].max() == pd.Timestamp("2020-02-29")
