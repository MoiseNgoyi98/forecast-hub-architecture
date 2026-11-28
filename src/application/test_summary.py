"""Summary of the single test evaluation, from stored results only (never the panel).

Every model of configs/test.yaml is shown as the mean over its runs (three
seeds for a learned model, one run for a baseline), next to its validation
scores from the same kind of runs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import pandas as pd

from src.application.analysis.ablation import ablation_run_name
from src.application.analysis.selection import aggregate_over_seeds
from src.application.refit import TEST_PERIOD, PlannedRun
from src.domain.ports import ResultStore

VAL_PERIOD = "val"
# Slices are compared at the shortest and the longest official horizon.
SLICE_HORIZONS = [7, 28]
RUNTIME_COLUMNS = [
    "run_name",
    "model",
    "group",
    "seed",
    "device",
    "epochs",
    "train_s",
    "inference_s",
    "total_s",
]


def runs_by_label(plan: Iterable[PlannedRun]) -> dict[str, list[str]]:
    """Run names per reported model: a baseline name or ``{model}_{group}``."""
    labels: dict[str, list[str]] = defaultdict(list)
    for run in plan:
        label = run.name if run.is_baseline else f"{run.model}_{run.group}"
        labels[label].append(run.name)
    return dict(labels)


def test_tables(
    labels: dict[str, list[str]], results: ResultStore, suffix: str = ""
) -> dict[str, list[pd.DataFrame]]:
    """Test metric tables of every run, per reported model."""
    return {
        label: [results.metrics(name, TEST_PERIOD, suffix) for name in names]
        for label, names in labels.items()
    }


def validation_tables(
    label: str, results: ResultStore, ablation_results: ResultStore, seeds: list[int]
) -> list[pd.DataFrame]:
    """Validation metrics of a reported model, from the same kind of runs as on test.

    Group B models: the stability seed runs; ``gru_A``: its ablation seed runs;
    baselines: their single run. Seed runs are looked up first, because an
    earlier single run of the same model (``gru_B_val.csv``) also exists.
    """
    stability = [f"{label}_seed{seed}" for seed in seeds]
    if all(results.has_metrics(name, VAL_PERIOD) for name in stability):
        return [results.metrics(name, VAL_PERIOD) for name in stability]
    model, _, group = label.rpartition("_")
    ablation = [ablation_run_name(model, group, seed) for seed in seeds]
    if all(ablation_results.has_metrics(name, VAL_PERIOD) for name in ablation):
        return [ablation_results.metrics(name, VAL_PERIOD) for name in ablation]
    return [results.metrics(label, VAL_PERIOD)]


def runtime_table(registry_rows: pd.DataFrame, run_names: list[str]) -> pd.DataFrame:
    """Current registry rows of the test runs, in plan order.

    Raises:
        ValueError: if a test run has no current registry row.
    """
    runs = registry_rows
    current = runs.loc[(runs["period"] == TEST_PERIOD) & (runs["status"] == "current")]
    table = current.set_index("run_name").reindex(run_names).reset_index()
    if table["total_s"].isna().any():
        raise ValueError("Some test runs have no current registry row.")
    return table[RUNTIME_COLUMNS]


def horizon_curves(
    tables_by_label: dict[str, list[pd.DataFrame]],
) -> dict[str, tuple[pd.DataFrame, int]]:
    """Test WAPE for h = 1 ... 28 per model (mean, min, max over seeds) and its number of runs."""
    return {
        label: (aggregate_over_seeds(tables, ["wape"]), len(tables))
        for label, tables in tables_by_label.items()
    }
