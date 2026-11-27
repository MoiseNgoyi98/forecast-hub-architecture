"""Summaries of the single test evaluation: spread over seeds and the validation-to-test change.

Every learned model has one run per stability seed; a baseline has one run.
The reported score of a model is the mean over its runs, with the sample
standard deviation (undefined for a single run). A WAPE whose denominator is
zero stays NaN in the computation and is written as "undefined" in tables.
"""

from __future__ import annotations

import pandas as pd

from src.application.analysis.selection import aggregate_over_seeds

METRICS = ["mae", "rmse", "wape", "mase", "gain_vs_naive", "gain_vs_best_naive"]
UNDEFINED = "undefined"


def seed_summary(
    tables_by_model: dict[str, list[pd.DataFrame]], horizons: list[int]
) -> pd.DataFrame:
    """Mean and std over runs of every metric, per model and horizon (WAPE also min and max)."""
    rows = []
    for model, tables in tables_by_model.items():
        stats = aggregate_over_seeds(tables, METRICS)
        stats = stats.loc[stats["h"].isin(horizons)]
        columns = ["h"]
        for metric in METRICS:
            columns += [f"{metric}_mean", f"{metric}_std"]
        columns += ["wape_min", "wape_max"]
        rows.append(stats[columns].assign(model=model, n_seeds=len(tables)))
    summary = pd.concat(rows, ignore_index=True)
    return summary[["model", "n_seeds", *summary.columns.drop(["model", "n_seeds"])]]


def val_vs_test(
    val_tables: dict[str, list[pd.DataFrame]],
    test_tables: dict[str, list[pd.DataFrame]],
    horizons: list[int],
) -> pd.DataFrame:
    """Validation and test WAPE (mean and std over seeds) per model and horizon, with the change.

    ``test_minus_val`` > 0 means a higher error on the test origins;
    ``relative_change`` is the same difference as a share of the validation WAPE.
    """
    rows = []
    for model, tables in test_tables.items():
        test = aggregate_over_seeds(tables, ["wape"]).set_index("h")
        val = aggregate_over_seeds(val_tables[model], ["wape"]).set_index("h")
        for h in horizons:
            rows.append(
                {
                    "model": model,
                    "h": h,
                    "val_wape_mean": val.loc[h, "wape_mean"],
                    "val_wape_std": val.loc[h, "wape_std"],
                    "test_wape_mean": test.loc[h, "wape_mean"],
                    "test_wape_std": test.loc[h, "wape_std"],
                }
            )
    table = pd.DataFrame(rows)
    table["test_minus_val"] = table["test_wape_mean"] - table["val_wape_mean"]
    table["relative_change"] = table["test_minus_val"] / table["val_wape_mean"]
    return table


def group_wape(
    tables_by_model: dict[str, list[pd.DataFrame]], column: str, horizons: list[int]
) -> pd.DataFrame:
    """WAPE per value of ``column`` (family or store) and horizon: mean and std over runs.

    The actual sales do not depend on the seed, so a slice with zero sales is
    undefined (NaN) in every run and its mean stays NaN.
    """
    rows = []
    for model, tables in tables_by_model.items():
        stacked = pd.concat(tables, ignore_index=True)
        stacked = stacked.loc[stacked["h"].isin(horizons)]
        stats = (
            stacked.groupby([column, "h"])["wape"]
            .agg(wape_mean="mean", wape_std=lambda x: x.std(ddof=1))
            .reset_index()
        )
        rows.append(stats.assign(model=model))
    table = pd.concat(rows, ignore_index=True)
    return table[["model", column, "h", "wape_mean", "wape_std"]]


def mark_undefined(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Copy of ``table`` with NaN in ``columns`` written as "undefined" (zero WAPE denominator).

    Other NaN values (the std of a single run) are left as they are.
    """
    marked = table.copy()
    for column in columns:
        marked[column] = (
            marked[column].astype(object).where(marked[column].notna(), UNDEFINED)
        )
    return marked
