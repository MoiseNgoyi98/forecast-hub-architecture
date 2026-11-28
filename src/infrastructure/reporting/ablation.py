"""Files of the feature ablation: summary table, decision, slices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# A WAPE whose denominator (total actual sales) is 0 cannot be computed.
UNDEFINED = "undefined"


def write_ablation_table(table: pd.DataFrame, path: Path) -> None:
    """results/ablation/ablation_val.csv."""
    table.to_csv(path, index=False)


def write_decision(decision: dict[str, Any], path: Path) -> None:
    """results/ablation/ablation_decision.yaml."""
    path.write_text(yaml.safe_dump(decision, sort_keys=False))


def write_slices(slices: pd.DataFrame, path: Path) -> None:
    """results/ablation/ablation_slices_val.csv (undefined WAPE written as such)."""
    slices.to_csv(path, index=False, na_rep=UNDEFINED)
