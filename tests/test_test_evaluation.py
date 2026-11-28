"""The test evaluation loop and the test summary on in-memory ports (no test data is read)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.application import refit
from src.application.environment import compute_budget
from src.application.refit import PlannedRun, run_test_evaluation
from src.application.test_summary import runtime_table
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.process_launcher import SubprocessLauncher
from src.interfaces import cli
from tests.memory_ports import MemoryResultStore, RecordingLauncher

PLAN = [
    PlannedRun("naive_lag7", "naive_lag7", 42),
    PlannedRun("naive_mean4w", "naive_mean4w", 42),
    PlannedRun("gru_B_refit_seed1", "gru", 1, "B", 5),
    PlannedRun("lgbm_B_refit_seed1", "lgbm", 1, "B", 80),
]


@pytest.fixture
def calls(monkeypatch) -> list[str]:
    """Order of the rebuild checks, launches and best-naive fill."""
    events: list[str] = []
    monkeypatch.setattr(
        refit,
        "refit_model_config",
        lambda model, epochs, configs: events.append(f"rebuild {model}"),
    )
    monkeypatch.setattr(
        refit, "fill_best_naive_gain", lambda *args: events.append("fill")
    )
    return events


def stored(*names: str) -> MemoryResultStore:
    results = MemoryResultStore()
    for name in names:
        results.replace_metrics(pd.DataFrame({"h": [7]}), name, "test")
    return results


def launcher_recording(calls: list[str]) -> RecordingLauncher:
    return RecordingLauncher(evaluate=lambda name: calls.append(f"run {name}"))


def test_every_refit_is_rebuilt_then_baselines_run_first(calls) -> None:
    launcher = launcher_recording(calls)
    run_test_evaluation(PLAN, {}, launcher, stored(), None, "results/test")
    assert calls == [
        "rebuild gru",
        "rebuild lgbm",
        "run naive_lag7",
        "run naive_mean4w",
        "fill",
        "run gru_B_refit_seed1",
        "run lgbm_B_refit_seed1",
    ]


def test_existing_test_results_stop_the_evaluation_before_any_run(calls) -> None:
    launcher = launcher_recording(calls)
    with pytest.raises(SystemExit, match="evaluated once: use --resume"):
        run_test_evaluation(
            PLAN, {}, launcher, stored("naive_lag7"), None, "results/test"
        )
    assert launcher.test_runs == []


def test_resume_skips_the_stored_runs(calls) -> None:
    launcher = launcher_recording(calls)
    progress: list[str] = []
    run_test_evaluation(
        PLAN,
        {},
        launcher,
        stored("naive_lag7", "naive_mean4w"),
        None,
        "results/test",
        resume=True,
        progress=progress.append,
    )
    assert launcher.test_runs == ["gru_B_refit_seed1", "lgbm_B_refit_seed1"]
    assert progress[:3] == [
        "4 test runs",
        "skip naive_lag7 (results exist)",
        "skip naive_mean4w (results exist)",
    ]
    assert "fill" in calls


def test_a_launched_test_run_is_the_guarded_command_for_one_run() -> None:
    command = SubprocessLauncher(PROJECT_ROOT).test_command("gru_B_refit_seed1")
    args = cli.build_parser().parse_args(command[3:])
    assert args.command == "evaluate-test"
    assert (args.unlock_test, args.only, args.resume) == (
        True,
        "gru_B_refit_seed1",
        False,
    )


def test_evaluate_test_refuses_without_the_unlock_flag() -> None:
    with pytest.raises(SystemExit, match="pass --unlock-test"):
        cli.main(["evaluate-test"])


def _registry() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_name": ["gru_B_refit_seed1", "gru_B_refit_seed1", "naive_lag7"],
            "model": ["gru", "gru", "naive_lag7"],
            "group": ["B", "B", None],
            "seed": [1, 1, 42],
            "device": ["cpu", "cpu", "cpu"],
            "epochs": [5, 5, None],
            "period": ["test", "test", "val"],
            "status": ["superseded", "current", "current"],
            "train_s": [60.0, 120.0, 0.0],
            "inference_s": [6.0, 12.0, 3.0],
            "total_s": [70.0, 140.0, 4.0],
        }
    )


def test_runtime_table_uses_the_current_test_row() -> None:
    table = runtime_table(_registry(), ["gru_B_refit_seed1"])
    assert table["total_s"].tolist() == [140.0]
    with pytest.raises(ValueError, match="no current registry row"):
        runtime_table(_registry(), ["naive_lag7"])


def test_compute_budget_sections() -> None:
    sections = compute_budget(_registry())
    assert sections["dropped"] is None
    assert sections["final"].n_runs == 1
    assert (sections["test"].n_runs, sections["test"].total_s) == (2, 210.0)
    assert sections["test"].minutes["total (min)"].tolist() == [3.5]
    assert sections["all"].n_runs == 3
