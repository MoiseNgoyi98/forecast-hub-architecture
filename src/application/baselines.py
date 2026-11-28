"""Scores of the simple baselines on the validation origins.

The seasonal-naive baselines run first, the reference baseline before the
others (their gain is read from its stored scores); once every naive baseline
is scored, each one's gain against the best of them is filled in; the
seasonal mean then runs like any other model, against the stored references.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.application.backtest import fill_best_naive_gain, run_backtest
from src.domain.baselines import SeasonalMean, SeasonalNaive
from src.domain.ports import ResultStore, RunRegistry

PERIOD = "val"


@dataclass(frozen=True)
class BaselineScores:
    """Scores by horizon and run time of each baseline, and the number of origins."""

    by_h: dict[str, pd.DataFrame]
    runtimes: dict[str, float]
    n_origins: int


def evaluate_baselines(
    panel: pd.DataFrame,
    config: dict[str, Any],
    results: ResultStore,
    registry: RunRegistry,
    period: str = PERIOD,
) -> BaselineScores:
    """Score every baseline on ``period``; predictions, scores and runs go to the ports."""
    baseline = config["evaluation"]["baseline_model"]

    # The reference baseline runs first: the gain of the others is read from its files.
    models = sorted(
        (SeasonalNaive(season) for season in config["baselines"]["seasons"]),
        key=lambda model: model.name != baseline,
    )
    by_h, runtimes = {}, {}
    for model in models:
        start = time.perf_counter()
        result = run_backtest(
            model, panel, period, config, results, registry, baseline=baseline
        )
        runtimes[model.name] = time.perf_counter() - start
        by_h[model.name] = result.metrics_by_h
        n_origins = result.predictions["origin_date"].nunique()

    # A baseline's gain vs the best baseline needs every baseline's scores first.
    fill_best_naive_gain(period, config, results)

    # The seasonal mean is a stronger simple comparison, scored against the stored
    # naive references like any other model.
    mean_model = SeasonalMean(config["baselines"]["mean_weeks"])
    start = time.perf_counter()
    result = run_backtest(
        mean_model, panel, period, config, results, registry, baseline=baseline
    )
    runtimes[mean_model.name] = time.perf_counter() - start
    by_h[mean_model.name] = result.metrics_by_h
    return BaselineScores(by_h, runtimes, n_origins)
