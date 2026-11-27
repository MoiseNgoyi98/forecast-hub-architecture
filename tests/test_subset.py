"""Tests for src/domain/subset.py on a small synthetic store x family panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.domain import subset

TRAIN_END = "2014-04-30"
FAMILY_LEVELS = {"GAP": 200.0, "SPARSE": 150.0, "BIG": 100.0, "SMALL": 10.0}
STORE_CITIES = {1: "A", 2: "A", 3: "A", 4: "A", 5: "A", 6: "B", 7: "C"}
RULES = {"max_zero_share": 0.05, "level_drop_ratio": 0.6, "reference_quantile": 0.75}


def make_panel() -> pd.DataFrame:
    """Daily panel 2014-01-01..2014-06-30; TRAIN ends 2014-04-30.

    - GAP is the largest family but halved in February (recording gap).
    - SPARSE has zero sales every 10th day (10% zeros).
    - Store 1 (largest) opens on 2014-03-01; store 2 is closed for 20 days.
    - Store volume decreases with store number.
    """
    dates = pd.date_range("2014-01-01", "2014-06-30")
    rows = []
    for store_nbr in STORE_CITIES:
        store_scale = 10.0 - store_nbr
        for family, level in FAMILY_LEVELS.items():
            sales = np.full(len(dates), level * store_scale)
            if family == "GAP":
                sales[dates.month == 2] /= 2
            if family == "SPARSE":
                sales[::10] = 0.0
            if store_nbr == 1:
                sales[dates < "2014-03-01"] = 0.0
            if store_nbr == 2:
                sales[(dates >= "2014-03-05") & (dates < "2014-03-25")] = 0.0
            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "store_nbr": store_nbr,
                        "family": family,
                        "sales": sales,
                        "onpromotion": 0,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def make_stores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "store_nbr": list(STORE_CITIES),
            "city": list(STORE_CITIES.values()),
            "type": "A",
            "cluster": 1,
        }
    )


def pick_families(panel: pd.DataFrame, n_families: int = 2) -> list[str]:
    return subset.select_families(panel, TRAIN_END, n_families=n_families, **RULES)


def pick_stores(
    panel: pd.DataFrame, n_stores: int = 3, max_per_city: int = 2
) -> list[int]:
    return subset.select_stores(
        panel,
        make_stores(),
        TRAIN_END,
        n_stores=n_stores,
        max_per_city=max_per_city,
        closure_min_days=15,
    )


def test_family_with_gap_month_is_rejected() -> None:
    table = subset.family_eligibility(make_panel(), TRAIN_END, **RULES)

    assert table.loc["GAP", "n_gap_months"] == 1
    assert not table.loc["GAP", "eligible"]
    assert "GAP" not in pick_families(make_panel())


def test_family_with_too_many_zeros_is_rejected() -> None:
    table = subset.family_eligibility(make_panel(), TRAIN_END, **RULES)

    assert table.loc["SPARSE", "zero_share_after_opening"] > 0.05
    assert table.loc["SPARSE", "n_gap_months"] == 0
    assert pick_families(make_panel()) == ["BIG", "SMALL"]


def test_late_opener_and_closed_store_are_excluded() -> None:
    table = subset.store_eligibility(make_panel(), make_stores(), TRAIN_END, 15)

    assert table.loc[1, "late_opener"]
    assert table.loc[2, "has_closure"]
    assert not table.loc[[1, 2], "eligible"].any()


def test_max_per_city_is_respected() -> None:
    # Eligible stores in volume order: 3, 4, 5 (city A), 6 (B), 7 (C).
    stores = pick_stores(make_panel(), n_stores=3, max_per_city=2)

    assert stores == [3, 4, 6]


def test_not_enough_stores_raises() -> None:
    with pytest.raises(ValueError, match="stores satisfy"):
        pick_stores(make_panel(), n_stores=5, max_per_city=1)


def test_selection_ignores_sales_after_train_end() -> None:
    """Perturbation test: no sales value after TRAIN end may change the subset."""
    panel = make_panel()
    families_before = pick_families(panel)
    stores_before = pick_stores(panel)

    perturbed = panel.copy()
    after_end = perturbed["date"] > pd.Timestamp(TRAIN_END)
    rng = np.random.default_rng(0)
    perturbed.loc[after_end, "sales"] = rng.uniform(0, 1e6, after_end.sum())
    # Make the rejected candidates look perfect, and wipe out a selected one.
    perturbed.loc[after_end & (perturbed["family"] == "BIG"), "sales"] = 0.0
    perturbed.loc[after_end & (perturbed["store_nbr"] == 3), "sales"] = 0.0

    assert pick_families(perturbed) == families_before
    assert pick_stores(perturbed) == stores_before


def test_check_grid_has_sales_fails_loudly() -> None:
    panel = make_panel()
    subset.check_grid_has_sales(panel, TRAIN_END, [3, 4], ["BIG"])

    panel.loc[(panel["store_nbr"] == 4) & (panel["family"] == "BIG"), "sales"] = 0.0
    with pytest.raises(ValueError, match="without TRAIN sales"):
        subset.check_grid_has_sales(panel, TRAIN_END, [3, 4], ["BIG"])


def test_all_zero_family_months() -> None:
    panel = make_panel()
    in_may = panel["date"].dt.month == 5
    panel.loc[
        in_may & (panel["family"] == "BIG") & panel["store_nbr"].isin([3, 4]), "sales"
    ] = 0.0

    assert subset.all_zero_family_months(panel, [3, 4], ["BIG"]) == [
        {"family": "BIG", "month": "2014-05"}
    ]
    # Store 5 still sells BIG in May, so the month is not all-zero there.
    assert subset.all_zero_family_months(panel, [3, 5], ["BIG"]) == []


def test_store_zero_stretches_keeps_leading_zeros() -> None:
    period = make_panel().loc[lambda df: df["date"] >= "2014-02-01"].copy()
    period.loc[
        (period["store_nbr"] == 3) & (period["date"] < "2014-02-20"), "sales"
    ] = 0.0

    stretches = subset.store_zero_stretches(
        period, [3, 4], ["BIG", "SMALL"], min_length=15
    )

    assert stretches == [
        {"store_nbr": 3, "start": "2014-02-01", "end": "2014-02-19", "length_days": 19}
    ]
