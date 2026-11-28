"""Tuning on the validation origins: the grid search, then the stability seeds.

Every run is started through the :class:`RunLauncher` port (one process per
run) and read back through the result and registry ports. The grid selects one
configuration per model; the seeds measure its stability, choose the main deep
learning model and freeze each model's settings for the final refit.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.application.analysis.selection import (
    aggregate_over_seeds,
    config_label,
    grid_configurations,
    main_model,
    select_configuration,
    selection_score,
)
from src.application.experiments import ExperimentBuilder
from src.domain.experiment import TrainingRun, run_name_for
from src.domain.ports import ConfigSource, ResultStore, RunLauncher, RunRegistry

PERIOD = "val"
METRIC_COLUMNS = ["wape", "mae", "rmse"]
# Receives one line per run started or skipped.
Progress = Callable[[str], None]


def _silent(message: str) -> None:
    """Default progress: nothing is shown."""


# Grid


def grid_run_name(model: str, group: str, index: int) -> str:
    """Run name of one grid point."""
    return f"{model}_{group}_grid{index}"


def grid_table(
    tuning: dict[str, Any],
    models: list[str],
    results: ResultStore,
    registry: RunRegistry,
) -> pd.DataFrame:
    """One row per grid run: configuration, scores, size, epochs and time."""
    rows = []
    for model in models:
        for index, overrides in enumerate(
            grid_configurations(tuning["grids"][model]), start=1
        ):
            run_name = grid_run_name(model, tuning["group"], index)
            metrics = results.metrics(run_name, PERIOD).set_index("h")["wape"]
            summary = results.training_summary(run_name)
            rows.append(
                {
                    "model": model,
                    "run_name": run_name,
                    "config": config_label(overrides),
                    "overrides": overrides,
                    "n_parameters": int(summary["n_parameters"]),
                    **{f"wape_h{h}": metrics[h] for h in tuning["selection_horizons"]},
                    "selection_score": selection_score(
                        results.metrics(run_name, PERIOD),
                        tuning["selection_horizons"],
                    ),
                    "best_epoch": int(summary["best_epoch"]),
                    "epochs": int(summary["epochs"]),
                    "seconds": registry.total_seconds(run_name, PERIOD),
                }
            )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class GridResult:
    """Every grid run of the complete models, and the configuration selected for each."""

    table: pd.DataFrame
    selected: dict[str, dict[str, Any]]


def run_grid(
    tuning: dict[str, Any],
    models: list[str],
    launcher: RunLauncher,
    results: ResultStore,
    registry: RunRegistry,
    results_dir: str,
    resume: bool = False,
    progress: Progress = _silent,
) -> GridResult:
    """Run the grid of ``models``, then select a configuration for every complete model.

    Args:
        tuning: configs/tuning.yaml (grids, group, seed, horizons, tie tolerance).
        models: Models whose grid runs now.
        launcher: Starts each run in its own process.
        results: Where the grid runs store their results.
        registry: The registry of every run.
        results_dir: ``results`` as the launched runs name it (``--results-dir``).
        resume: Skip runs whose results exist.
        progress: Receives one line per run started or skipped.
    """
    for model in models:
        for index, overrides in enumerate(
            grid_configurations(tuning["grids"][model]), start=1
        ):
            run_name = grid_run_name(model, tuning["group"], index)
            if resume and results.has_metrics(run_name, PERIOD):
                progress(f"skip {run_name} (results exist)")
                continue
            progress(f"run {run_name}: {config_label(overrides)}")
            launcher.launch(
                TrainingRun(
                    model,
                    tuning["group"],
                    tuning["seed"],
                    run_name,
                    overrides,
                    results_dir,
                )
            )

    # Every model whose six runs exist is selected, not only those run now.
    complete = [
        model
        for model in tuning["grids"]
        if all(
            results.has_metrics(grid_run_name(model, tuning["group"], index), PERIOD)
            for index in range(1, len(grid_configurations(tuning["grids"][model])) + 1)
        )
    ]
    table = grid_table(tuning, complete, results, registry)
    selected = {}
    for model, runs in table.groupby("model", sort=False):
        best = select_configuration(runs, tuning["tie_tolerance"])
        selected[model] = {
            "run_name": best["run_name"],
            "overrides": best["overrides"],
            "selection_score": round(float(best["selection_score"]), 6),
            "n_parameters": int(best["n_parameters"]),
        }
    return GridResult(table, selected)


# Seeds


def seed_row(
    model: str,
    choice: dict[str, Any],
    seeds: list[int],
    tuning: dict[str, Any],
    results: ResultStore,
    registry: RunRegistry,
) -> tuple[dict[str, Any], list[float], list[int]]:
    """Summary row of one model over its seed runs, its seed scores and best epochs."""
    run_names = [run_name_for(model, tuning["group"], seed) for seed in seeds]
    tables = [results.metrics(name, PERIOD) for name in run_names]
    summaries = [results.training_summary(name) for name in run_names]
    stats = aggregate_over_seeds(tables, METRIC_COLUMNS).set_index("h")
    scores = [selection_score(table, tuning["selection_horizons"]) for table in tables]
    best_epochs = [int(summary["best_epoch"]) for summary in summaries]

    row = {
        "model": model,
        "config": config_label(choice["overrides"]),
        "n_seeds": len(seeds),
    }
    for h in tuning["selection_horizons"]:
        for metric in METRIC_COLUMNS:
            row[f"{metric}_h{h}_mean"] = stats.loc[h, f"{metric}_mean"]
            row[f"{metric}_h{h}_std"] = stats.loc[h, f"{metric}_std"]
    row |= {
        "selection_score_mean": statistics.mean(scores),
        "selection_score_std": statistics.stdev(scores),
        "best_epoch_mean": statistics.mean(best_epochs),
        "best_epoch_median": statistics.median(best_epochs),
        "n_parameters": int(summaries[0]["n_parameters"]),
        "seconds_mean": statistics.mean(
            registry.total_seconds(name, PERIOD) for name in run_names
        ),
    }
    return row, scores, best_epochs


def frozen_config(
    configs: ConfigSource,
    model: str,
    choice: dict[str, Any],
    best_epochs: list[int],
    row: dict[str, Any],
) -> dict[str, Any]:
    """Selected settings of ``model`` with the fixed epochs of the refit and how they were chosen."""
    config = (
        ExperimentBuilder(configs, model)
        .overrides(choice["overrides"])
        .model_settings()
    )
    refit_epochs = round(statistics.median(best_epochs))
    config["refit"] = {
        # No validation data is left for early stopping in the final refit.
        "epochs": refit_epochs,
        "rule": "median best epoch (boosting round for LightGBM) over the stability seeds",
        "best_epochs_by_seed": best_epochs,
    }
    config["selection"] = {
        "grid_run": choice["run_name"],
        "overrides": choice["overrides"],
        "validation_score_mean": round(float(row["selection_score_mean"]), 6),
        "validation_score_std": round(float(row["selection_score_std"]), 6),
    }
    return config


@dataclass(frozen=True)
class SeedResult:
    """The stability table, each model's seed scores, and the main deep learning model."""

    table: pd.DataFrame
    scores: dict[str, list[float]]
    main_model: str
    rule: str


def run_seeds(
    selected: dict[str, dict[str, Any]],
    seeds: list[int],
    tuning: dict[str, Any],
    launcher: RunLauncher,
    results: ResultStore,
    registry: RunRegistry,
    configs: ConfigSource,
    resume: bool = False,
    progress: Progress = _silent,
) -> SeedResult:
    """Run every selected configuration with every seed and freeze the final settings.

    Args:
        selected: The configuration selected on the grid for each model.
        seeds: ``stability_seeds`` of the base configuration.
        tuning: configs/tuning.yaml (group, horizons, main model candidates).
        launcher: Starts each run in its own process.
        results: The main results, where the seed runs store theirs.
        registry: The registry of every run.
        configs: Model settings; receives the frozen settings of each model.
        resume: Skip runs whose results exist.
        progress: Receives one line per run started or skipped.
    """
    for model, choice in selected.items():
        for seed in seeds:
            run_name = run_name_for(model, tuning["group"], seed)
            if resume and results.has_metrics(run_name, PERIOD):
                progress(f"skip {run_name} (results exist)")
                continue
            progress(f"run {run_name}: {config_label(choice['overrides'])}")
            launcher.launch(
                TrainingRun(model, tuning["group"], seed, run_name, choice["overrides"])
            )

    rows, scores = [], {}
    for model, choice in selected.items():
        row, scores[model], best_epochs = seed_row(
            model, choice, seeds, tuning, results, registry
        )
        rows.append(row)
        configs.save_final(
            model, frozen_config(configs, model, choice, best_epochs, row)
        )
    winner, reason = main_model(scores, tuning["main_model_candidates"])
    return SeedResult(pd.DataFrame(rows), scores, winner, reason)
