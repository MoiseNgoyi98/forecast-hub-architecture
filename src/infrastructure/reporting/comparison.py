"""Files of the model comparison: the comparison table and WAPE by family."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# A WAPE whose denominator (total actual sales) is 0 cannot be computed.
UNDEFINED = "undefined"


def write_comparison(table: pd.DataFrame, path: Path) -> None:
    """results/metrics/compare_val.csv (no spread for a single run: empty cell)."""
    table.to_csv(path, index=False, na_rep="")


def write_family_table(table: pd.DataFrame, path: Path) -> None:
    """results/metrics/compare_val_family_h{h}.csv, one column per run."""
    table.to_csv(path, na_rep=UNDEFINED)
