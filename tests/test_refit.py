"""Tests for the final refit and the guarded test evaluation (src/application/refit.py).

Synthetic data only: no test checks the real test period. No test runs the
evaluate-test command (or scripts/evaluate_test.py) with --unlock-test against
this repository, because on the tagged commit that would start the real test
evaluation.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from statistics import median

import pandas as pd
import pytest

from src.application.refit import (
    PlannedRun,
    authorize_test_access,
    evaluate_baseline,
    evaluation_plan,
    frozen_refit_epochs,
    refit_and_evaluate,
    refit_model_config,
    unlocked,
)
from src.domain.configuration import apply_overrides
from src.domain.periods import get_periods
from src.domain.schema import columns_with
from src.infrastructure.config import load_config
from src.infrastructure.feature_store import load_pipeline
from src.infrastructure.model_configs import YamlConfigSource
from src.infrastructure.model_factory import RegistryModelFactory
from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT, TEST_CONFIG_PATH
from src.infrastructure.result_store import FileResultStore
from src.infrastructure.run_registry import CsvRunRegistry, append_run, read_registry
from tests.feature_fixtures import FEATURE_CONFIG, make_feature_panel
from tests.synthetic import SYNTHETIC_CONFIG
from tests.test_runinfo import make_repo

FREEZE_TAG = "pre-test-freeze"
REFIT_EPOCHS = 2
ABLATION_METRICS = PROJECT_ROOT / "results" / "ablation" / "metrics"


@pytest.fixture(scope="module")
def base_config() -> dict:
    return load_config(BASE_CONFIG_PATH)


@pytest.fixture(scope="module")
def plan(base_config: dict) -> list[PlannedRun]:
    return evaluation_plan(
        load_config(TEST_CONFIG_PATH), base_config, YamlConfigSource()
    )


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def test_script_refuses_without_unlock_flag() -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate_test.py")],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "pass --unlock-test" in result.stderr


def repo_registry(repo_root: Path) -> CsvRunRegistry:
    """A run registry whose code-version checks read the git repository at ``repo_root``."""
    return CsvRunRegistry(repo_root / "runs.csv", repo_root=repo_root)


def test_access_refused_without_unlock(tmp_path: Path) -> None:
    make_repo(tmp_path)
    git(tmp_path, "tag", FREEZE_TAG)
    with pytest.raises(SystemExit, match="--unlock-test"):
        authorize_test_access(False, FREEZE_TAG, repo_registry(tmp_path))


def test_access_refused_with_dirty_source_tree(tmp_path: Path) -> None:
    make_repo(tmp_path)
    git(tmp_path, "tag", FREEZE_TAG)
    (tmp_path / "src" / "model.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="uncommitted source change"):
        authorize_test_access(True, FREEZE_TAG, repo_registry(tmp_path))


def test_access_refused_without_tag(tmp_path: Path) -> None:
    make_repo(tmp_path)
    with pytest.raises(SystemExit, match="does not point at HEAD"):
        authorize_test_access(True, FREEZE_TAG, repo_registry(tmp_path))


def test_access_refused_when_tag_is_on_an_older_commit(tmp_path: Path) -> None:
    make_repo(tmp_path)
    git(tmp_path, "tag", FREEZE_TAG)
    (tmp_path / "src" / "model.py").write_text("x = 2\n")
    git(tmp_path, "commit", "-q", "-am", "change after the freeze")
    with pytest.raises(SystemExit, match="does not point at HEAD"):
        authorize_test_access(True, FREEZE_TAG, repo_registry(tmp_path))


def test_access_granted_on_clean_tagged_commit(tmp_path: Path) -> None:
    make_repo(tmp_path)
    git(tmp_path, "tag", FREEZE_TAG)
    authorize_test_access(True, FREEZE_TAG, repo_registry(tmp_path))


def test_base_config_keeps_the_test_locked(base_config: dict) -> None:
    assert base_config["allow_test"] is False
    assert unlocked(base_config)["allow_test"] is True
    assert base_config["allow_test"] is False  # unlocked() returns a copy


def test_plan_matches_the_pre_registration(
    plan: list[PlannedRun], base_config: dict
) -> None:
    baselines = [run.name for run in plan if run.is_baseline]
    assert baselines == ["naive_lag7", "naive_lag364", "naive_mean4w"]
    assert plan[0].name == base_config["evaluation"]["baseline_model"]
    learned = [(run.model, run.group, run.seed) for run in plan if not run.is_baseline]
    seeds = base_config["stability_seeds"]
    expected = [
        (model, group, seed)
        for model, group in (
            ("gru", "B"),
            ("transformer", "B"),
            ("lgbm", "B"),
            ("gru", "A"),
        )
        for seed in seeds
    ]
    assert learned == expected
    assert len(plan) == 15


def test_refit_runs_never_reuse_validation_run_names(plan: list[PlannedRun]) -> None:
    for run in plan:
        if not run.is_baseline:
            assert run.name == f"{run.model}_{run.group}_refit_seed{run.seed}"


def test_refit_epochs_come_from_the_frozen_configs(plan: list[PlannedRun]) -> None:
    for run in plan:
        if not run.is_baseline and run.group == "B":
            assert run.refit_epochs == frozen_refit_epochs(
                run.model, YamlConfigSource()
            )


def test_gru_a_refit_epochs_follow_the_median_rule(plan: list[PlannedRun]) -> None:
    """Same rule as configs/final: median best epoch of the group's own seed runs."""
    best_epochs = [
        int(
            pd.read_csv(
                ABLATION_METRICS / f"gru_A_ablation_seed{seed}_training_summary.csv"
            )["best_epoch"].iloc[0]
        )
        for seed in (42, 123, 2026)
    ]
    gru_a = {run.refit_epochs for run in plan if (run.model, run.group) == ("gru", "A")}
    assert gru_a == {int(median(best_epochs))}


def test_reference_baseline_must_run_first(base_config: dict) -> None:
    test_config = load_config(TEST_CONFIG_PATH)
    reordered = {**test_config, "baselines": test_config["baselines"][::-1]}
    with pytest.raises(ValueError, match="must run first"):
        evaluation_plan(reordered, base_config, YamlConfigSource())


@pytest.mark.parametrize(
    ("model", "setting"),
    [
        ("gru", ("training", "max_epochs")),
        ("transformer", ("training", "max_epochs")),
        ("lgbm", ("model", "num_boost_round")),
    ],
)
def test_refit_config_is_frozen_with_fixed_length(
    model: str, setting: tuple[str, str]
) -> None:
    epochs = frozen_refit_epochs(model, YamlConfigSource())
    refit_config = refit_model_config(model, epochs, YamlConfigSource())
    section, key = setting
    assert refit_config[section][key] == epochs

    frozen = load_config(PROJECT_ROOT / "configs" / "final" / f"{model}.yaml")
    frozen_settings = {
        k: v for k, v in frozen.items() if k not in ("refit", "selection")
    }
    frozen_settings[section] = {**frozen_settings[section], key: epochs}
    assert refit_config == frozen_settings


def synthetic_test_config(tmp_path: Path) -> dict:
    """The synthetic config with the lock open, baselines and paths inside ``tmp_path``."""
    return unlocked(
        {
            **SYNTHETIC_CONFIG,
            "paths": {"results": "results", "models": str(tmp_path / "models")},
            "baselines": {"seasons": [7, 364], "mean_weeks": 4},
        }
    )


class CpuConfigSource(YamlConfigSource):
    """The project's model settings, forced onto the CPU: the synthetic run stays deterministic."""

    def model_config(self, model: str) -> dict:
        return apply_overrides(
            super().model_config(model), {"training.force_cpu": True}
        )


def evaluate_synthetic_plan(panel: pd.DataFrame, root: Path) -> dict:
    """Baselines, then a GRU refit on the synthetic panel; returns the training summary.

    Results go to ``root/results``, the registry to ``root/runs.csv``.
    """
    config = synthetic_test_config(root)
    results_dir = root / "results"
    results, registry = FileResultStore(results_dir), CsvRunRegistry(root / "runs.csv")
    for name in ("naive_lag7", "naive_lag364"):
        evaluate_baseline(PlannedRun(name, name, 0), config, panel, results, registry)
    run = PlannedRun("gru_B_refit_seed0", "gru", 0, "B", REFIT_EPOCHS)
    outcome = refit_and_evaluate(
        run,
        config,
        FEATURE_CONFIG,
        panel,
        results,
        registry,
        RegistryModelFactory(results_dir),
        CpuConfigSource(),
    )
    return outcome.summary


@pytest.fixture(scope="module")
def refit_runs(tmp_path_factory) -> dict:
    """The synthetic refit on the original panel and on one with a changed test period."""
    panel = make_feature_panel()
    val_end = get_periods(SYNTHETIC_CONFIG)["val"][1]
    perturbed = panel.copy()
    after = perturbed["date"] > val_end
    for column in columns_with("target") + columns_with("past_only") + ["onpromotion"]:
        perturbed.loc[after, column] = perturbed.loc[after, column] * 3 + 7

    runs = {}
    for label, frame in (("original", panel), ("perturbed", perturbed)):
        root = tmp_path_factory.mktemp(label)
        # A validation row of the reference baseline, which the test row must not supersede.
        append_run({"run_name": "naive_lag7", "period": "val"}, root / "runs.csv")
        summary = evaluate_synthetic_plan(frame, root)
        runs[label] = {"summary": summary, "results": root / "results", "root": root}
    runs["registry"] = read_registry(runs["original"]["root"] / "runs.csv")
    return runs


def test_refit_trains_exactly_the_fixed_epochs(refit_runs: dict) -> None:
    summary = refit_runs["original"]["summary"]
    assert summary["epochs"] == summary["best_epoch"] == REFIT_EPOCHS


def test_refit_scalers_are_fitted_up_to_the_val_end(refit_runs: dict) -> None:
    scalers = (
        refit_runs["original"]["root"] / "models" / "gru_B_refit_seed0" / "scalers"
    )
    pipeline = load_pipeline(scalers, FEATURE_CONFIG)
    assert pipeline.fit_end == get_periods(SYNTHETIC_CONFIG)["val"][1]


def test_refit_scalers_ignore_dates_after_fit_end(refit_runs: dict) -> None:
    directories = [
        refit_runs[label]["root"] / "models" / "gru_B_refit_seed0" / "scalers"
        for label in ("original", "perturbed")
    ]
    files = sorted(path.name for path in directories[0].iterdir())
    assert files
    for name in files:
        assert (directories[0] / name).read_bytes() == (
            directories[1] / name
        ).read_bytes()


def test_test_runs_are_scored_and_registered(refit_runs: dict) -> None:
    metrics_dir = refit_runs["original"]["results"] / "metrics"
    scores = pd.read_csv(metrics_dir / "gru_B_refit_seed0_test.csv")
    assert set(scores["split"]) == {"test"}
    assert scores["gain_vs_naive"].notna().all()
    assert scores["gain_vs_best_naive"].notna().all()
    for suffix in ("_by_h", "_by_family", "_by_store"):
        assert (metrics_dir / f"gru_B_refit_seed0_test{suffix}.csv").exists()

    rows = {(row["run_name"], row["period"]): row for row in refit_runs["registry"]}
    assert rows[("gru_B_refit_seed0", "test")]["status"] == "current"
    # The test row of a baseline leaves its validation row current.
    assert rows[("naive_lag7", "val")]["status"] == "current"
    assert rows[("naive_lag7", "test")]["status"] == "current"


def test_lightgbm_test_run_never_loads_pytorch() -> None:
    """The command and the LightGBM refit path must not load PyTorch's OpenMP runtime.

    With both runtimes in one process, LightGBM training ends in a segmentation fault.
    """
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location("
        "'evaluate_test', 'scripts/evaluate_test.py')\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "import src.interfaces.commands.holdout\n"
        "from src.application.refit import refit_model_config\n"
        "from src.infrastructure.model_configs import YamlConfigSource\n"
        "from src.infrastructure.model_factory import RegistryModelFactory\n"
        "RegistryModelFactory().create(refit_model_config('lgbm', 1, YamlConfigSource()), 'B', 'x', {})\n"
        "print('torch' in sys.modules)\n"
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert output == "False"
