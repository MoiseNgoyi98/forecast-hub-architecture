"""Final refit on train + validation and the single evaluation on the test period.

The plan is pre-registered in configs/test.yaml (docs/protocol.md, "Test
evaluation (pre-registered)"). Every learned model is refitted once per seed on
all dates up to the validation end, with its frozen settings and a fixed number
of epochs (boosting rounds), then frozen for every test origin. Only
scripts/evaluate_test.py opens the test lock, in memory, after
:func:`authorize_test_access` has passed; configs/base.yaml keeps
``allow_test: false``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.application.backtest import run_backtest
from src.application.training import RunOutcome, training_summary
from src.domain.baselines import SeasonalMean, SeasonalNaive
from src.domain.configuration import apply_overrides
from src.domain.evaluation import BacktestResult
from src.domain.forecaster import Forecaster
from src.infrastructure.config import load_config
from src.infrastructure.model_configs import (
    FINAL_CONFIG_DIR,
    LIGHTGBM,
    frozen_overrides,
    load_model_config,
)
from src.infrastructure.model_factory import make_forecaster
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.run_registry import require_clean_worktree, tags_at_head

TEST_PERIOD = "test"
# Setting that fixes the length of training once early stopping is gone.
EPOCH_SETTINGS = {LIGHTGBM: "model.num_boost_round"}
NEURAL_EPOCH_SETTING = "training.max_epochs"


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


def frozen_refit_epochs(model: str, final_dir: Path = FINAL_CONFIG_DIR) -> int:
    """Epochs (or boosting rounds) of the refit, frozen in configs/final."""
    return int(load_config(final_dir / f"{model}.yaml")["refit"]["epochs"])


def evaluation_plan(
    test_config: dict[str, Any], config: dict[str, Any]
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
        epochs = entry.get("refit_epochs", frozen_refit_epochs(model))
        plan += [
            PlannedRun(refit_run_name(model, group, seed), model, seed, group, epochs)
            for seed in config["stability_seeds"]
        ]
    names = [run.name for run in plan]
    if len(set(names)) != len(names):
        raise ValueError("Every run of the test plan needs a distinct name.")
    return plan


def refit_model_config(model: str, epochs: int) -> dict[str, Any]:
    """Frozen settings of configs/final/{model}.yaml with a fixed training length.

    Without validation data there is no early stopping: the network trains
    exactly ``epochs`` epochs, LightGBM exactly ``epochs`` boosting rounds.
    """
    setting = EPOCH_SETTINGS.get(model, NEURAL_EPOCH_SETTING)
    overrides = {**frozen_overrides(model), setting: epochs}
    return apply_overrides(load_model_config(model), overrides)


def authorize_test_access(
    unlock: bool, freeze_tag: str, repo_root: Path = PROJECT_ROOT
) -> None:
    """Refuse unless the test is explicitly unlocked on a clean, tagged commit.

    The tag marks the commit on which every setting was frozen; a clean source
    tree makes sure the code that runs is exactly that commit.

    Raises:
        SystemExit: without ``unlock``, with uncommitted source changes, or if
            ``freeze_tag`` does not point at HEAD.
    """
    if not unlock:
        raise SystemExit("Test evaluation refused: pass --unlock-test.")
    require_clean_worktree(repo_root)
    tags = tags_at_head(repo_root)
    if tags is None or freeze_tag not in tags:
        raise SystemExit(
            f"Test evaluation refused: the tag '{freeze_tag}' does not point at HEAD."
        )


def unlocked(config: dict[str, Any]) -> dict[str, Any]:
    """Copy of the base config with the test lock open (in memory only)."""
    return {**config, "allow_test": True}


def baseline_model(name: str, config: dict[str, Any]) -> Forecaster:
    """The baseline called ``name`` among the configured seasonal-naive and mean baselines."""
    candidates = [SeasonalNaive(season) for season in config["baselines"]["seasons"]]
    candidates.append(SeasonalMean(config["baselines"]["mean_weeks"]))
    by_name = {model.name: model for model in candidates}
    if name not in by_name:
        raise ValueError(f"Unknown baseline '{name}'; known: {sorted(by_name)}.")
    return by_name[name]


def evaluate_baseline(
    run: PlannedRun,
    config: dict[str, Any],
    panel: pd.DataFrame,
    results_dir: Path,
    registry_path: Path,
) -> BacktestResult:
    """Score one baseline on the test origins; gains read the test baselines in ``results_dir``."""
    return run_backtest(
        baseline_model(run.name, config),
        panel,
        TEST_PERIOD,
        config,
        baseline=config["evaluation"]["baseline_model"],
        output_dir=results_dir,
        registry_path=registry_path,
    )


def refit_and_evaluate(
    run: PlannedRun,
    config: dict[str, Any],
    feature_config: dict[str, Any],
    panel: pd.DataFrame,
    results_dir: Path,
    registry_path: Path,
) -> RunOutcome:
    """Refit on every date up to the validation end, then forecast all test origins.

    The harness fits on the rows dated up to the validation end (its refit
    policy for the test period); the forecaster gets no validation panel, so
    nothing is early-stopped and the scalers are fitted on the same dates.
    """
    model_config = refit_model_config(run.model, run.refit_epochs)
    forecaster = make_forecaster(
        model_config,
        run.group,
        run.name,
        feature_config,
        validation_panel=None,
        results_dir=results_dir,
    )
    backtest = run_backtest(
        forecaster,
        panel,
        TEST_PERIOD,
        {**config, "seed": run.seed},
        baseline=config["evaluation"]["baseline_model"],
        output_dir=results_dir,
        registry_path=registry_path,
    )
    return RunOutcome(run.name, backtest, training_summary(forecaster))
