"""Selection of the 10 stores x 5 families subset, from TRAIN rows only.

The VAL/TEST check afterwards is structural only: pass/fail lists of zero
months and zero stretches, never sales levels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.domain import subset

SELECTION_RULE = (
    "Families (D1): the {n_families} largest TRAIN families by volume with no recording-gap "
    "month (mean daily sales < {level_drop_ratio} x the family's {reference_quantile}-quantile "
    "month) and < {max_zero_share:.0%} zero days after store opening. "
    "Stores (D2): exclude stores without TRAIN sales, late openers (first sale after the median "
    "first-sale date) and stores with whole-store zero stretches >= {closure_min_days} days; "
    "rank by TRAIN volume; take the top {n_stores} with at most {max_per_city} stores per city."
)


def structural_check(
    period: pd.DataFrame, stores: list[int], families: list[str], min_length: int
) -> dict[str, object]:
    """All-zero family months and long zero stretches of the subset in a period."""
    zero_months = subset.all_zero_family_months(period, stores, families)
    stretches = subset.store_zero_stretches(period, stores, families, min_length)
    return {
        "family_months_all_zero": zero_months,
        "store_zero_stretches": stretches,
        "pass": not zero_months and not stretches,
    }


@dataclass(frozen=True)
class SubsetChoice:
    """The selected stores and families, how they were chosen, and the later-period check.

    ``store_table`` and ``family_table`` describe the TRAIN period only (the
    eligibility of every candidate); ``check`` holds pass/fail lists per period.
    """

    stores: list[int]
    families: list[str]
    selection_rule: str
    train_end: str
    store_table: pd.DataFrame
    family_table: pd.DataFrame
    check: dict[str, dict[str, object]]


def select_subset(
    train: pd.DataFrame, stores_info: pd.DataFrame, config: dict[str, Any]
) -> SubsetChoice:
    """Select the subset on TRAIN rows, then check it structurally on VAL and TEST.

    Args:
        train: The raw train.csv, every date (later periods feed the check only).
        stores_info: The raw stores.csv.
        config: The base configuration (``periods``, ``subset``, ``audit``).
    """
    train_end = str(config["periods"]["train"][1])
    rules = config["subset"]
    audit_rules = config["audit"]

    families = subset.select_families(
        train,
        train_end,
        n_families=rules["n_families"],
        max_zero_share=rules["max_family_zero_share"],
        level_drop_ratio=audit_rules["level_drop_ratio"],
        reference_quantile=audit_rules["level_reference_quantile"],
    )
    stores = subset.select_stores(
        train,
        stores_info,
        train_end,
        n_stores=rules["n_stores"],
        max_per_city=rules["max_stores_per_city"],
        closure_min_days=audit_rules["closure_min_days"],
    )
    subset.check_grid_has_sales(train, train_end, stores, families)

    rule_text = SELECTION_RULE.format(
        n_families=rules["n_families"],
        n_stores=rules["n_stores"],
        level_drop_ratio=audit_rules["level_drop_ratio"],
        reference_quantile=audit_rules["level_reference_quantile"],
        max_zero_share=rules["max_family_zero_share"],
        closure_min_days=audit_rules["closure_min_days"],
        max_per_city=rules["max_stores_per_city"],
    )
    # TRAIN-only tables (they describe the selection period).
    store_table = subset.store_eligibility(
        train, stores_info, train_end, audit_rules["closure_min_days"]
    )
    family_table = subset.family_eligibility(
        train,
        train_end,
        rules["max_family_zero_share"],
        audit_rules["level_drop_ratio"],
        audit_rules["level_reference_quantile"],
    )
    # Structural check on later periods: pass/fail lists only, no levels.
    check = {
        name: structural_check(
            train.loc[
                train["date"].between(*map(pd.Timestamp, config["periods"][name]))
            ],
            stores,
            families,
            audit_rules["closure_min_days"],
        )
        for name in ["val", "test"]
    }
    return SubsetChoice(
        stores, families, rule_text, train_end, store_table, family_table, check
    )
