"""Comparison of the baselines and the final models on the validation origins.

A model trained with the stability seeds (``{run}_seed{n}`` scores) is shown as
the mean over its seeds, with the standard deviation in the table and the
min-max range in the curves.
"""

from __future__ import annotations

import pandas as pd

from src.application.analysis.selection import aggregate_over_seeds
from src.domain.ports import ResultStore

PERIOD = "val"
DEFAULT_RUNS = [
    "naive_lag7",
    "naive_lag364",
    "naive_mean4w",
    "gru_B",
    "transformer_B",
    "lgbm_B",
]
FAMILY_RUNS = ["naive_lag364", "gru_B", "transformer_B", "lgbm_B"]
FAMILY_HORIZON = 14


def run_names(results: ResultStore, run: str, seeds: list[int]) -> list[str]:
    """The seed runs of ``run`` if they all exist, otherwise the single run.

    Raises:
        FileNotFoundError: if neither is stored.
    """
    seeded = [f"{run}_seed{seed}" for seed in seeds]
    if all(results.has_metrics(name, PERIOD) for name in seeded):
        return seeded
    if not results.has_metrics(run, PERIOD):
        raise FileNotFoundError(f"No {PERIOD} metrics for {run}: run it first.")
    return [run]


def read_tables(
    results: ResultStore, names: list[str], suffix: str = ""
) -> list[pd.DataFrame]:
    """Validation metric tables of the given runs."""
    return [results.metrics(name, PERIOD, suffix) for name in names]


def comparison_table(
    results: ResultStore, runs: list[str], seeds: list[int]
) -> pd.DataFrame:
    """One row per model: mean (and std over seeds) of WAPE and gain at each horizon."""
    rows = []
    for run in runs:
        names = run_names(results, run, seeds)
        stats = aggregate_over_seeds(
            read_tables(results, names), ["wape", "gain_vs_best_naive"]
        ).set_index("h")
        row = {"model": run, "n_seeds": len(names)}
        for h in stats.index:
            row[f"wape_h{h}"] = stats.loc[h, "wape_mean"]
            # A single run has no spread over seeds.
            row[f"wape_h{h}_std"] = (
                stats.loc[h, "wape_std"] if len(names) > 1 else float("nan")
            )
        for h in stats.index:
            row[f"gain_vs_best_naive_h{h}"] = stats.loc[h, "gain_vs_best_naive_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def family_table(
    results: ResultStore, runs: list[str], seeds: list[int], horizon: int
) -> pd.DataFrame:
    """WAPE by family at one horizon, averaged over seeds."""
    columns = {}
    for run in runs:
        tables = read_tables(results, run_names(results, run, seeds), "_by_family")
        stacked = pd.concat(tables)
        columns[run] = (
            stacked.loc[stacked["h"] == horizon].groupby("family")["wape"].mean()
        )
    return pd.DataFrame(columns)


def horizon_curves(
    results: ResultStore, runs: list[str], seeds: list[int]
) -> dict[str, tuple[pd.DataFrame, int]]:
    """WAPE for h = 1 ... 28 per run (mean, min, max over seeds) and its number of seeds."""
    curves = {}
    for run in runs:
        names = run_names(results, run, seeds)
        curves[run] = (
            aggregate_over_seeds(read_tables(results, names, "_by_h"), ["wape"]),
            len(names),
        )
    return curves
