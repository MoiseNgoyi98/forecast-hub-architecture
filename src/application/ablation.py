"""The pre-registered feature ablation: its runs and its summary on the validation origins.

Every (model, variant, seed) of configs/ablation.yaml is trained in its own
process with the model's frozen settings and scored on the validation origins
(:func:`ablation_plan`, :func:`run_ablation`). The summary
(:func:`summary_table`, :func:`ablation_choice`, :func:`slices_table`,
:func:`horizon_curves`) reads the stored runs back through the ports. The
rules themselves are in ``src/application/analysis/ablation.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from src.application.analysis.ablation import (
    DAY_TYPE_SLICE,
    PROMOTION_SLICE,
    ablation_decision,
    ablation_run_name,
    attach_target_slices,
    feature_changes,
    identical_variants,
    mean_over_seeds,
    slice_wape,
)
from src.application.analysis.selection import (
    aggregate_over_seeds,
    config_label,
    selection_score,
)
from src.domain.experiment import TrainingRun
from src.domain.ports import ConfigSource, ResultStore, RunLauncher, RunRegistry

PERIOD = "val"
METRIC_COLUMNS = ["wape", "mae", "rmse"]
# Receives one line per run started or skipped.
Progress = Callable[[str], None]


def _silent(message: str) -> None:
    """Default progress: nothing is shown."""


def seed_runs(model: str, variant: str, seeds: list[int]) -> list[str]:
    """Run names of one ablation variant, one per seed."""
    return [ablation_run_name(model, variant, seed) for seed in seeds]


# Runs


def ablation_plan(
    ablation: dict[str, Any],
    models: list[str],
    seeds: list[int],
    groups: dict[str, Any],
    configs: ConfigSource,
    results_dir: str,
) -> list[TrainingRun]:
    """Every run of ``models``, checked before the first (long) run starts.

    Raises:
        ValueError: if a variant is not a feature group, or if the frozen
            settings of a model are no longer rebuilt by its overrides.
    """
    plan = []
    for model in models:
        overrides = configs.frozen_overrides(model)
        for variant in ablation["runs"][model]:
            if variant not in groups:
                raise ValueError(f"Unknown feature variant '{variant}' for {model}.")
            plan += [
                TrainingRun(
                    model,
                    variant,
                    seed,
                    ablation_run_name(model, variant, seed),
                    overrides,
                    results_dir,
                )
                for seed in seeds
            ]
    return plan


def run_ablation(
    plan: list[TrainingRun],
    launcher: RunLauncher,
    results: ResultStore,
    resume: bool = False,
    progress: Progress = _silent,
) -> None:
    """Start every planned run in its own process; with ``resume``, skip stored runs."""
    for run in plan:
        if resume and results.has_metrics(run.run_name, PERIOD):
            progress(f"skip {run.run_name} (results exist)")
            continue
        progress(f"run {run.run_name}: {config_label(run.overrides)}")
        launcher.launch(run)


# Summary


def summary_table(
    ablation: dict[str, Any],
    feature_config: dict[str, Any],
    seeds: list[int],
    results: ResultStore,
    registry: RunRegistry,
) -> tuple[pd.DataFrame, dict[str, dict[str, list[float]]]]:
    """One row per (model, variant) and the per-seed selection scores."""
    horizons = ablation["score_horizons"]
    rows, scores = [], {}
    for model, variants in ablation["runs"].items():
        scores[model] = {}
        for variant in variants:
            names = seed_runs(model, variant, seeds)
            tables = [results.metrics(name, PERIOD) for name in names]
            stats = aggregate_over_seeds(tables, METRIC_COLUMNS).set_index("h")
            scores[model][variant] = [selection_score(t, horizons) for t in tables]
            row = {
                "model": model,
                "variant": variant,
                "features": feature_changes(variant, feature_config),
                "n_seeds": len(names),
            }
            for h in horizons:
                for metric in METRIC_COLUMNS:
                    row[f"{metric}_h{h}_mean"] = stats.loc[h, f"{metric}_mean"]
                    row[f"{metric}_h{h}_std"] = stats.loc[h, f"{metric}_std"]
            row["score_mean"] = float(np.mean(scores[model][variant]))
            row["score_std"] = float(np.std(scores[model][variant], ddof=1))
            row["score_min"] = float(np.min(scores[model][variant]))
            row["score_max"] = float(np.max(scores[model][variant]))
            row["seconds_mean"] = float(
                np.mean([registry.total_seconds(name, PERIOD) for name in names])
            )
            rows.append(row)
    table = pd.DataFrame(rows)
    same = {
        (model, variant): earlier
        for model in scores
        for variant, earlier in identical_variants(scores[model]).items()
    }
    # Empty unless the variant's scores repeat another variant's on every seed.
    table["identical_to"] = [
        same.get((model, variant), "")
        for model, variant in zip(table["model"], table["variant"], strict=True)
    ]
    for reference in ablation["reference_groups"]:
        reference_score = table.loc[table["variant"] == reference].set_index("model")[
            "score_mean"
        ]
        # Positive: the variant has a higher (worse) score than the reference.
        table[f"delta_vs_{reference}"] = table["score_mean"] - table["model"].map(
            reference_score
        )
    return table, scores


def ablation_choice(
    ablation: dict[str, Any], scores: dict[str, dict[str, list[float]]]
) -> dict[str, Any]:
    """The pre-registered rule applied to the decision model's seed scores."""
    decision_model = ablation["decision_model"]
    group, reason = ablation_decision(
        scores[decision_model], ablation["final_group"], ablation["margin_factor"]
    )
    return {
        "model": decision_model,
        "final_group": group,
        "rule": reason,
        "seed_scores": scores,
    }


def slices_table(
    ablation: dict[str, Any],
    panel: pd.DataFrame,
    seeds: list[int],
    results: ResultStore,
) -> pd.DataFrame:
    """GRU A / B / C: WAPE by slice at the slice horizons, mean over seeds.

    ``panel`` gives the promotion and day type of each target date; it is the
    panel read with the test lock closed.
    """
    model = ablation["slices"]["model"]
    horizons = ablation["slices"]["horizons"]
    slices = [PROMOTION_SLICE, DAY_TYPE_SLICE, "family"]
    parts = []
    for variant in ablation["slices"]["variants"]:
        per_slice = {name: [] for name in slices}
        for run_name in seed_runs(model, variant, seeds):
            predictions = results.predictions(run_name, PERIOD)
            predictions = attach_target_slices(predictions, panel)
            for name in slices:
                per_slice[name].append(slice_wape(predictions, name, horizons))
        for name in slices:
            stats = mean_over_seeds(per_slice[name], ["h", name])
            stats = stats.rename(columns={name: "value"})
            stats.insert(0, "slice", name)
            stats.insert(0, "variant", variant)
            stats.insert(0, "model", model)
            parts.append(stats)
    return pd.concat(parts, ignore_index=True)


def horizon_curves(
    ablation: dict[str, Any], seeds: list[int], results: ResultStore
) -> dict[str, dict[str, pd.DataFrame]]:
    """WAPE for h = 1 ... 28 of the curve groups, per model: mean, min and max over seeds."""
    curves: dict[str, dict[str, pd.DataFrame]] = {}
    for model in ablation["runs"]:
        curves[model] = {}
        for group in ablation["horizon_curves"]:
            tables = [
                results.metrics(name, PERIOD, "_by_h")
                for name in seed_runs(model, group, seeds)
            ]
            curves[model][group] = aggregate_over_seeds(tables, ["wape"])
    return curves
