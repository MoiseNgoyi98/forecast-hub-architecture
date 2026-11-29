"""Final refit on train + validation and the single evaluation on the test period.

The plan is pre-registered in configs/test.yaml (docs/forecasting/protocol.md, "Test
evaluation (pre-registered)"). Every learned model is refitted once per seed on
all dates up to the validation end, with its frozen settings and a fixed number
of epochs (boosting rounds), then frozen for every test origin. Only the
``evaluate-test`` command opens the test lock, in memory, after
:func:`authorize_test_access` has passed; configs/base.yaml keeps
``allow_test: false``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.application.backtest import fill_best_naive_gain, run_backtest
from src.application.experiments import ExperimentBuilder
from src.application.training import RunOutcome, training_summary
from src.domain.baselines import baseline_model
from src.domain.evaluation import BacktestResult
from src.domain.ports import (
    ConfigSource,
    ModelFactory,
    ResultStore,
    RunLauncher,
    RunRegistry,
)

TEST_PERIOD = "test"


@dataclass(frozen=True)
class PlannedRun:
    """One run of the test plan; ``group`` and ``refit_epochs`` are None for baselines."""

    name: str
    model: str
    seed: int
    group: str | None = None
    refit_epochs: int | None = None

    @property
    def is_baseline(self) -> bool:
        """Baselines have no feature group."""
        return self.group is None


def refit_run_name(model: str, group: str, seed: int) -> str:
    """``{model}_{group}_refit_seed{seed}``.

    The ``refit`` tag keeps test runs apart from the validation runs of the
    same model and seed (checkpoints in models/ and registry rows).
    """
    return f"{model}_{group}_refit_seed{seed}"


def frozen_refit_epochs(model: str, configs: ConfigSource) -> int:
    """Epochs (or boosting rounds) of the refit, frozen with the model's settings."""
    return int(configs.final_config(model)["refit"]["epochs"])


def evaluation_plan(
    test_config: dict[str, Any], config: dict[str, Any], configs: ConfigSource
) -> list[PlannedRun]:
    """Baselines in their configured order, then every learned run x stability seed.

    Raises:
        ValueError: if the reference baseline does not come first or a run name repeats.
    """
    baselines = test_config["baselines"]
    if baselines[0] != config["evaluation"]["baseline_model"]:
        raise ValueError(
            f"The reference baseline {config['evaluation']['baseline_model']} must run first."
        )
    plan = [PlannedRun(name, name, config["seed"]) for name in baselines]
    for entry in test_config["learned"]:
        model, group = entry["model"], entry["group"]
        epochs = entry.get("refit_epochs", frozen_refit_epochs(model, configs))
        plan += [
            PlannedRun(refit_run_name(model, group, seed), model, seed, group, epochs)
            for seed in config["stability_seeds"]
        ]
    names = [run.name for run in plan]
    if len(set(names)) != len(names):
        raise ValueError("Every run of the test plan needs a distinct name.")
    return plan


def refit_model_config(
    model: str, epochs: int, configs: ConfigSource
) -> dict[str, Any]:
    """Frozen settings of configs/final/{model}.yaml with a fixed training length.

    Without validation data there is no early stopping: the network trains
    exactly ``epochs`` epochs, LightGBM exactly ``epochs`` boosting rounds.
    """
    return (
        ExperimentBuilder(configs, model)
        .frozen()
        .training_length(epochs)
        .model_settings()
    )


def authorize_test_access(unlock: bool, freeze_tag: str, registry: RunRegistry) -> None:
    """Refuse unless the test is explicitly unlocked on a clean, tagged commit.

    The tag marks the commit on which every setting was frozen; a clean source
    tree makes sure the code that runs is exactly that commit.

    Raises:
        SystemExit: without ``unlock``, with uncommitted source changes, or if
            ``freeze_tag`` does not point at HEAD.
    """
    if not unlock:
        raise SystemExit("Test evaluation refused: pass --unlock-test.")
    registry.require_committed_sources()
    tags = registry.tags_at_head()
    if tags is None or freeze_tag not in tags:
        raise SystemExit(
            f"Test evaluation refused: the tag '{freeze_tag}' does not point at HEAD."
        )


def unlocked(config: dict[str, Any]) -> dict[str, Any]:
    """Copy of the base config with the test lock open (in memory only)."""
    return {**config, "allow_test": True}


def evaluate_baseline(
    run: PlannedRun,
    config: dict[str, Any],
    panel: pd.DataFrame,
    results: ResultStore,
    registry: RunRegistry,
) -> BacktestResult:
    """Score one baseline on the test origins; gains read the test baselines in ``results``."""
    return run_backtest(
        baseline_model(run.name, config),
        panel,
        TEST_PERIOD,
        config,
        results,
        registry,
        baseline=config["evaluation"]["baseline_model"],
    )


def refit_and_evaluate(
    run: PlannedRun,
    config: dict[str, Any],
    feature_config: dict[str, Any],
    panel: pd.DataFrame,
    results: ResultStore,
    registry: RunRegistry,
    models: ModelFactory,
    configs: ConfigSource,
) -> RunOutcome:
    """Refit on every date up to the validation end, then forecast all test origins.

    The harness fits on the rows dated up to the validation end (its refit
    policy for the test period); the forecaster gets no validation panel, so
    nothing is early-stopped and the scalers are fitted on the same dates.
    """
    experiment = (
        ExperimentBuilder(configs, run.model)
        .group(run.group)
        .base(config)
        .seed(run.seed)
        .frozen()
        .training_length(run.refit_epochs)
        .named(run.name)
        .build()
    )
    forecaster = models.create(
        experiment.model_config, experiment.group, experiment.run_name, feature_config
    )
    backtest = run_backtest(
        forecaster,
        panel,
        TEST_PERIOD,
        experiment.config,
        results,
        registry,
        baseline=config["evaluation"]["baseline_model"],
    )
    return RunOutcome(run.name, backtest, training_summary(forecaster))


def evaluate_planned_run(
    run: PlannedRun,
    config: dict[str, Any],
    feature_config: dict[str, Any],
    panel: pd.DataFrame,
    results: ResultStore,
    registry: RunRegistry,
    models: ModelFactory,
    configs: ConfigSource,
) -> tuple[BacktestResult, dict[str, Any] | None]:
    """Score one planned run; a learned run is refitted first (its summary is returned).

    ``config`` and ``panel`` carry the test period: the caller opened the lock
    after :func:`authorize_test_access`.
    """
    if run.is_baseline:
        return evaluate_baseline(run, config, panel, results, registry), None
    outcome = refit_and_evaluate(
        run, config, feature_config, panel, results, registry, models, configs
    )
    return outcome.backtest, outcome.summary


def _silent(message: str) -> None:
    """Default progress: nothing is shown."""


def run_test_evaluation(
    plan: list[PlannedRun],
    config: dict[str, Any],
    launcher: RunLauncher,
    results: ResultStore,
    configs: ConfigSource,
    location: str,
    resume: bool = False,
    progress: Callable[[str], None] = _silent,
) -> None:
    """Evaluate every planned run once, each in its own process: baselines first.

    Every refit configuration is rebuilt before the first run, so that a frozen
    file that no longer matches its selection fails before any test score
    exists. Call only after :func:`authorize_test_access`.

    Args:
        plan: The pre-registered runs (:func:`evaluation_plan`).
        config: The base configuration (the lock stays closed here).
        launcher: Evaluates one planned run in its own process.
        results: The test results.
        configs: Frozen model settings.
        location: How the test results are named in the refusal message.
        resume: Continue an interrupted evaluation, skipping the stored runs.
        progress: Receives one line per run started or skipped.

    Raises:
        SystemExit: if test results exist and ``resume`` is not set.
    """
    for run in plan:
        if not run.is_baseline:
            refit_model_config(run.model, run.refit_epochs, configs)
    done = [run for run in plan if results.has_metrics(run.name, TEST_PERIOD)]
    if done and not resume:
        raise SystemExit(
            f"{len(done)} test run(s) already have results in {location}. The test "
            "period is evaluated once: use --resume after an interruption only."
        )

    progress(f"{len(plan)} test runs")
    baselines = [run for run in plan if run.is_baseline]
    learned = [run for run in plan if not run.is_baseline]
    for run in baselines + learned:
        if results.has_metrics(run.name, TEST_PERIOD):
            progress(f"skip {run.name} (results exist)")
        else:
            progress(f"run {run.name}")
            launcher.launch_test(run.name)
        # The baselines' own best-naive gain needs every seasonal-naive score first.
        if run == baselines[-1]:
            fill_best_naive_gain(TEST_PERIOD, config, results)
