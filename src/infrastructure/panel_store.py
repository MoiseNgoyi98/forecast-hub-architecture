"""Single entry point for reading the clean panel.

Every script reads data/processed/panel.parquet through :func:`load_panel`, so
the test lock (principle P4) holds everywhere: while ``allow_test`` is false
the test-period rows are dropped right after reading and nothing downstream
can see them, not even in an input window.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.evaluation import future_columns
from src.domain.periods import get_periods
from src.domain.ports import PanelSource
from src.infrastructure.paths import PROJECT_ROOT

PANEL_FILE = "panel.parquet"

logger = logging.getLogger(__name__)


def panel_path(config: dict[str, Any]) -> Path:
    """Absolute path of the panel file declared by ``paths.processed``."""
    return PROJECT_ROOT / config["paths"]["processed"] / PANEL_FILE


def load_panel(config: dict[str, Any], path: Path | None = None) -> pd.DataFrame:
    """Read the panel; while ``allow_test`` is false, drop every row after the val end.

    Args:
        config: The base configuration (``periods``, ``allow_test``, ``paths``).
        path: Panel file to read instead of :func:`panel_path` (used by tests).
    """
    panel = pd.read_parquet(path or panel_path(config))
    if config["allow_test"]:
        logger.warning("Test lock is open: the panel includes the test period.")
        return panel

    val_end = get_periods(config)["val"][1]
    after_val = panel["date"] > val_end
    logger.info(
        "Test lock: dropped %d of %d rows dated after %s.",
        after_val.sum(),
        len(panel),
        val_end.date(),
    )
    return panel.loc[~after_val].reset_index(drop=True)


class ParquetPanelSource(PanelSource):
    """The panel read from its Parquet file, through :func:`load_panel` (test lock included)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path

    def load(self, config: dict[str, Any]) -> pd.DataFrame:
        return load_panel(config, self.path)

    def save(self, panel: pd.DataFrame, config: dict[str, Any]) -> None:
        panel.to_parquet(self.path or panel_path(config), index=False)

    def known_future(
        self, config: dict[str, Any], after: pd.Timestamp, until: pd.Timestamp
    ) -> pd.DataFrame:
        # Column projection and row filter happen in the Parquet reader: the
        # other columns of these days (sales included) are not read from disk.
        rows = pd.read_parquet(
            self.path or panel_path(config),
            columns=future_columns(),
            filters=[("date", ">", after), ("date", "<=", until)],
        )
        return rows.reset_index(drop=True)
