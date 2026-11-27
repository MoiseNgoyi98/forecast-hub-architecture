"""Tests for the test-evaluation summaries (src/application/analysis/holdout.py), on small hand-made tables."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.application.analysis.holdout import (
    METRICS,
    UNDEFINED,
    group_wape,
    mark_undefined,
    seed_summary,
    val_vs_test,
)

HORIZONS = [7, 14]


def metrics_table(wape_by_h: dict[int, float]) -> pd.DataFrame:
    """A metrics file with every metric equal to the WAPE (enough to check the aggregation)."""
    rows = [{"h": h, **dict.fromkeys(METRICS, wape)} for h, wape in wape_by_h.items()]
    return pd.DataFrame(rows)


def test_seed_summary_mean_std_min_max() -> None:
    tables = {
        "gru_B": [
            metrics_table({7: 0.10, 14: 0.20, 28: 0.9}),
            metrics_table({7: 0.12, 14: 0.22, 28: 0.9}),
            metrics_table({7: 0.14, 14: 0.24, 28: 0.9}),
        ]
    }
    summary = seed_summary(tables, HORIZONS).set_index("h")
    assert list(summary.index) == HORIZONS  # other horizons are dropped
    assert summary.loc[7, "n_seeds"] == 3
    assert summary.loc[7, "wape_mean"] == pytest.approx(0.12)
    assert summary.loc[7, "wape_std"] == pytest.approx(0.02)  # sample std (ddof 1)
    assert summary.loc[14, "wape_min"] == pytest.approx(0.20)
    assert summary.loc[14, "wape_max"] == pytest.approx(0.24)
    assert summary.loc[14, "gain_vs_naive_mean"] == pytest.approx(0.22)


def test_single_run_has_no_seed_spread() -> None:
    summary = seed_summary({"naive_lag7": [metrics_table({7: 0.2, 14: 0.3})]}, HORIZONS)
    assert (summary["n_seeds"] == 1).all()
    assert summary["wape_std"].isna().all()
    assert summary["wape_mean"].tolist() == [0.2, 0.3]


def test_val_vs_test_difference_and_relative_change() -> None:
    val = {"gru_B": [metrics_table({7: 0.10, 14: 0.20})]}
    test = {"gru_B": [metrics_table({7: 0.12, 14: 0.15})]}
    table = val_vs_test(val, test, HORIZONS).set_index("h")
    assert table.loc[7, "test_minus_val"] == pytest.approx(0.02)
    assert table.loc[7, "relative_change"] == pytest.approx(0.2)
    assert table.loc[14, "test_minus_val"] == pytest.approx(-0.05)
    assert table.loc[14, "relative_change"] == pytest.approx(-0.25)


def test_group_wape_averages_seeds_per_slice() -> None:
    def family_table(grocery: float, deli: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "family": ["GROCERY I", "DELI", "GROCERY I"],
                "h": [7, 7, 28],
                "wape": [grocery, deli, 0.5],
            }
        )

    tables = {
        "gru_B": [family_table(0.1, float("nan")), family_table(0.3, float("nan"))]
    }
    table = group_wape(tables, "family", [7]).set_index("family")
    assert list(table["h"]) == [7, 7]
    assert table.loc["GROCERY I", "wape_mean"] == pytest.approx(0.2)
    # A slice with zero sales is undefined in every seed and stays undefined.
    assert math.isnan(table.loc["DELI", "wape_mean"])


def test_mark_undefined_only_touches_the_given_columns() -> None:
    table = pd.DataFrame(
        {"wape_mean": [0.1, float("nan")], "wape_std": [float("nan")] * 2}
    )
    marked = mark_undefined(table, ["wape_mean"])
    assert marked["wape_mean"].tolist() == [0.1, UNDEFINED]
    assert marked["wape_std"].isna().all()
    assert table["wape_mean"].isna().sum() == 1  # the input is not modified
