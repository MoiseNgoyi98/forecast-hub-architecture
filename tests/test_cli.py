"""The command-line interface, its commands and the process launcher of training runs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from src.domain.experiment import TrainingRun
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.process_launcher import CLI_MODULE, SubprocessLauncher
from src.interfaces import cli
from src.interfaces.commands import COMMANDS, Command, register

# The serve command imports the web framework only when it runs.
FRAMEWORKS = ("torch", "lightgbm", "fastapi", "uvicorn")


def test_listing_and_help_load_no_framework() -> None:
    # A fresh interpreter: the test session itself has PyTorch loaded (conftest.py).
    code = (
        "import sys\n"
        "from src.interfaces.cli import main\n"
        "from src.interfaces.commands import COMMANDS\n"
        "main(['--list'])\n"
        "for name in COMMANDS.names():\n"
        "    try:\n"
        "        main([name, '--help'])\n"
        "    except SystemExit:\n"
        "        pass\n"
        f"print('LOADED', [m for m in {FRAMEWORKS!r} if m in sys.modules])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "train" in result.stdout
    assert "LOADED []" in result.stdout


def test_list_names_every_registered_command(capsys) -> None:
    assert cli.main(["--list"]) == 0
    listed = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert listed == COMMANDS.names()
    assert "train" in listed


def test_no_command_prints_usage_and_fails(capsys) -> None:
    assert cli.main([]) == 2
    assert "usage" in capsys.readouterr().err


def test_unknown_command_is_refused() -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(["no-such-command"])
    assert stop.value.code == 2


def test_a_command_name_is_registered_once() -> None:
    class Duplicate(Command):
        name = "train"
        help = "another train"

        def run(self, args: argparse.Namespace) -> int:
            return 0

    with pytest.raises(ValueError, match="already registered"):
        register(Duplicate)


def test_the_exit_code_is_the_command_s(monkeypatch) -> None:
    command = COMMANDS.create("train")
    monkeypatch.setattr(type(command), "run", lambda self, args: 3)
    assert cli.main(["train", "--model", "gru"]) == 3


def test_train_options_and_defaults() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["train", "--model", "lgbm"])
    assert (args.model, args.group, args.overrides) == ("lgbm", None, [])
    assert (args.run_name, args.results_dir, args.official, args.seed) == (
        None,
        None,
        False,
        None,
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--model", "unknown"])


# Process launcher


def _run() -> TrainingRun:
    return TrainingRun(
        "gru",
        "B_oil",
        123,
        "gru_B_oil_ablation_seed123",
        {"model.hidden_size": 32, "training.lr": 0.001},
        "results/ablation",
    )


def test_launcher_uses_one_official_process_per_run(monkeypatch) -> None:
    calls = []

    def fake_run(command, cwd, check):
        calls.append((command, cwd, check))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    SubprocessLauncher(PROJECT_ROOT).launch(_run())
    ((command, cwd, check),) = calls
    assert command[:4] == [sys.executable, "-m", CLI_MODULE, "train"]
    assert (cwd, check) == (PROJECT_ROOT, True)
    assert "--official" in command
    assert command[command.index("--group") + 1] == "B_oil"
    assert command[command.index("--seed") + 1] == "123"
    assert command[command.index("--results-dir") + 1] == "results/ablation"
    assert command[command.index("--set") + 1] == "model.hidden_size=32"


def test_the_launched_command_line_is_the_run() -> None:
    run = _run()
    command = SubprocessLauncher(PROJECT_ROOT).command(run)
    args = cli.build_parser().parse_args(command[3:])
    assert args.command == "train"
    assert (args.model, args.group, args.seed, args.run_name) == (
        run.model,
        run.group,
        run.seed,
        run.run_name,
    )
    assert args.overrides == ["model.hidden_size=32", "training.lr=0.001"]
    assert (args.results_dir, args.official) == (run.results_dir, True)

    main_results = TrainingRun("lgbm", "B", 42, "lgbm_B_seed42", official=False)
    args = cli.build_parser().parse_args(
        SubprocessLauncher(PROJECT_ROOT).command(main_results)[3:]
    )
    assert (args.results_dir, args.official, args.overrides) == (None, False, [])


# The train command


def test_train_command_wires_the_use_case(monkeypatch, capsys) -> None:
    from src.application import training
    from src.infrastructure import panel_store

    calls = {}
    metrics = pd.DataFrame(
        {column: [0.0] for column in ("h", "mae", "rmse", "wape", "mase")}
        | {"gain_vs_naive": [0.0], "gain_vs_best_naive": [0.0]}
    )

    def fake_train(model, group, config, feature_config, panel, **kwargs):
        calls.update(model=model, group=group, **kwargs)
        return SimpleNamespace(
            run_name=kwargs["run_name"],
            backtest=SimpleNamespace(metrics=metrics),
            summary={
                "n_parameters": 10,
                "device": "cpu",
                "epochs": 1,
                "best_epoch": 1,
                "best_val_wape": 0.5,
                "training_seconds": 0.1,
            },
        )

    monkeypatch.setattr(training, "train_and_evaluate", fake_train)
    monkeypatch.setattr(panel_store, "load_panel", lambda config: pd.DataFrame())
    code = cli.main(
        [
            "train",
            "--model",
            "gru",
            "--group",
            "B",
            "--set",
            "model.hidden_size=32",
            "--results-dir",
            "results/tuning",
            "--run-name",
            "gru_B_grid1",
            "--seed",
            "7",
        ]
    )
    assert code == 0
    assert (calls["model"], calls["group"], calls["seed"]) == ("gru", "B", 7)
    assert calls["period"] == "val"
    assert calls["overrides"] == {"model.hidden_size": 32}
    assert calls["run_name"] == "gru_B_grid1"
    assert calls["results"].root == PROJECT_ROOT / "results" / "tuning"
    assert calls["references"].root == PROJECT_ROOT / "results"
    assert "gru_B_grid1 on val" in capsys.readouterr().out


def test_train_command_refuses_an_unknown_group() -> None:
    with pytest.raises(SystemExit, match="Unknown feature group 'Z'"):
        cli.main(["train", "--model", "gru", "--group", "Z"])


def test_ablation_runs_and_summary_can_be_split_but_not_both_skipped() -> None:
    parser = cli.build_parser()
    both = parser.parse_args(["ablation", "--resume"])
    assert (both.summary_only, both.runs_only) == (False, False)
    assert parser.parse_args(["ablation", "--summary-only"]).summary_only
    assert parser.parse_args(["ablation", "--runs-only"]).runs_only
    with pytest.raises(SystemExit):
        parser.parse_args(["ablation", "--summary-only", "--runs-only"])
