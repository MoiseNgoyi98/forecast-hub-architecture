"""Pre-registered model selection rules (docs/forecasting/protocol.md, "Model selection")."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def grid_configurations(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Every combination of the grid values, in a fixed order (first key varies slowest)."""
    keys = list(grid)
    return [
        dict(zip(keys, values, strict=True))
        for values in itertools.product(*grid.values())
    ]


def config_label(overrides: dict[str, Any]) -> str:
    """Readable label: ``hidden_size=32, learning_rate=0.001`` (last part of each path)."""
    return ", ".join(
        f"{path.rsplit('.', 1)[-1]}={value}" for path, value in overrides.items()
    )


def selection_score(metrics: pd.DataFrame, horizons: Sequence[int]) -> float:
    """Mean validation WAPE over the selection horizons.

    Raises:
        ValueError: if a horizon is missing from ``metrics``.
    """
    rows = metrics.set_index("h").reindex(list(horizons))
    if rows["wape"].isna().any():
        raise ValueError(f"WAPE missing for some of the horizons {list(horizons)}.")
    return float(rows["wape"].mean())


def select_configuration(grid: pd.DataFrame, tie_tolerance: float) -> pd.Series:
    """Row with the best selection score; within ``tie_tolerance`` of it, the smallest model.

    ``grid`` needs the columns ``selection_score`` and ``n_parameters``.
    """
    best = grid["selection_score"].min()
    tied = grid.loc[grid["selection_score"] < best + tie_tolerance]
    return tied.sort_values(["n_parameters", "selection_score"]).iloc[0]


def aggregate_over_seeds(
    tables: list[pd.DataFrame], columns: list[str]
) -> pd.DataFrame:
    """Mean, sample std (ddof 1), min and max of ``columns`` per h across seed runs."""
    stacked = pd.concat(tables, ignore_index=True)
    grouped = stacked.groupby("h")[columns]
    stats = pd.concat(
        {
            "mean": grouped.mean(),
            "std": grouped.std(ddof=1),
            "min": grouped.min(),
            "max": grouped.max(),
        },
        axis=1,
    )
    stats.columns = [f"{column}_{stat}" for stat, column in stats.columns]
    return stats.reset_index()


def main_model(
    seed_scores: dict[str, list[float]], candidates: Sequence[str]
) -> tuple[str, str]:
    """Main deep learning model under the pre-registered rule, with the reason.

    The candidate with the lower mean-over-seeds score wins, unless the gap is
    smaller than the larger of the two seed standard deviations: then the first
    candidate (the simpler model) is kept.
    """
    first, second = candidates
    means = {name: float(np.mean(seed_scores[name])) for name in candidates}
    stds = {name: float(np.std(seed_scores[name], ddof=1)) for name in candidates}
    gap = abs(means[first] - means[second])
    threshold = max(stds.values())
    summary = (
        f"mean score {first} {means[first]:.4f} (std {stds[first]:.4f}), "
        f"{second} {means[second]:.4f} (std {stds[second]:.4f}); "
        f"gap {gap:.4f}, larger std {threshold:.4f}"
    )
    if gap < threshold:
        return (
            first,
            f"{summary}: gap smaller than the seed spread, so {first} (simpler) is kept.",
        )
    winner = min(candidates, key=means.get)
    return (
        winner,
        f"{summary}: gap larger than the seed spread, so the lower score wins.",
    )
