"""Files of the subset selection: configs/subset.yaml and the structural check (JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

SUBSET_HEADER = "# Written by the select-subset command. Do not edit by hand.\n"


def write_subset_config(
    stores: list[int],
    families: list[str],
    selection_rule: str,
    train_end: str,
    generated: str,
    path: Path,
) -> None:
    """Freeze the selection; ``generated`` is the date it was written (ISO format)."""
    frozen = {
        "stores": stores,
        "families": families,
        "selection_rule": selection_rule,
        "train_end": train_end,
        "generated": generated,
    }
    with open(path, "w", encoding="utf-8") as f:
        f.write(SUBSET_HEADER)
        yaml.safe_dump(frozen, f, sort_keys=False, allow_unicode=True, width=100)


def write_structural_check(check: dict[str, dict[str, object]], path: Path) -> None:
    """The pass/fail lists of the later periods, as JSON."""
    path.write_text(json.dumps(check, indent=2), encoding="utf-8")
