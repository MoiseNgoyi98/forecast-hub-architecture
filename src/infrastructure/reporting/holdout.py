"""Tables of the test summary under the test results directory."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_test_table(table: pd.DataFrame, path: Path) -> None:
    """One summary table (undefined ratios already marked)."""
    table.to_csv(path, index=False)
