"""Select the 10 stores x 5 families subset and freeze it in configs/subset.yaml.

Usage (from the project root):
    python scripts/select_subset.py

Selection uses TRAIN rows only. The VAL/TEST check afterwards is structural
only: it writes pass/fail lists of zero months and zero stretches, and never
prints or stores sales levels.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

# Running `python scripts/select_subset.py` puts scripts/ on sys.path, not the root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.domain import subset
from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.raw_data import load_raw

SUBSET_CONFIG_PATH = PROJECT_ROOT / "configs" / "subset.yaml"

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


def main() -> None:
    config = load_config(BASE_CONFIG_PATH)
    train_end = str(config["periods"]["train"][1])
    rules = config["subset"]
    audit_rules = config["audit"]

    train = load_raw("train")
    stores_info = load_raw("stores")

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
    frozen = {
        "stores": stores,
        "families": families,
        "selection_rule": rule_text,
        "train_end": train_end,
        "generated": date.today().isoformat(),
    }
    with open(SUBSET_CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write("# Written by scripts/select_subset.py. Do not edit by hand.\n")
        yaml.safe_dump(frozen, f, sort_keys=False, allow_unicode=True, width=100)

    # TRAIN-only tables for the console (allowed: they describe the selection period).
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
    print(f"Selected stores (TRAIN up to {train_end}):")
    print(
        store_table.loc[stores, ["city", "type", "cluster", "total_sales", "rank"]]
        .rename(columns={"total_sales": "train_volume", "rank": "volume_rank"})
        .to_string(float_format="{:,.0f}".format)
    )
    print("\nSelected families:")
    print(
        family_table.loc[families, ["total_sales", "rank", "zero_share_after_opening"]]
        .rename(columns={"total_sales": "train_volume", "rank": "volume_rank"})
        .to_string(formatters={"train_volume": "{:,.0f}".format})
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
    out_path = (
        PROJECT_ROOT
        / config["paths"]["results"]
        / "audit"
        / "subset_structural_check.json"
    )
    out_path.write_text(json.dumps(check, indent=2), encoding="utf-8")
    print("\nStructural check (pass/fail only):")
    for name, result in check.items():
        print(
            f"  {name}: pass={result['pass']}, "
            f"all-zero family months={len(result['family_months_all_zero'])}, "
            f"store zero stretches={len(result['store_zero_stretches'])}"
        )
    print(
        f"\nWrote {SUBSET_CONFIG_PATH.relative_to(PROJECT_ROOT)} and {out_path.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
