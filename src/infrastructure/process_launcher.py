"""Training and test runs launched as separate processes of the command-line interface.

Each run is one call of ``python -m src.interfaces.cli train`` (or
``evaluate-test --only``) in a fresh interpreter: PyTorch and LightGBM load two OpenMP runtimes that crash together,
and a fresh process also keeps runs independent of each other.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.domain.experiment import TrainingRun
from src.domain.ports import RunLauncher
from src.infrastructure.paths import PROJECT_ROOT

# The process is named by its command line, not imported: this adapter does
# not depend on the interfaces layer.
CLI_MODULE = "src.interfaces.cli"
TRAIN_COMMAND = "train"
TEST_COMMAND = "evaluate-test"


class SubprocessLauncher(RunLauncher):
    """Runs the ``train`` command in a new interpreter, from the project root.

    Args:
        root: Working directory of the process (the project root).
        python: Interpreter to start; the current one by default.
    """

    def __init__(self, root: Path = PROJECT_ROOT, python: str = sys.executable) -> None:
        self.root = root
        self.python = python

    def command(self, run: TrainingRun) -> list[str]:
        """The command line of ``run``, with the options of the ``train`` command."""
        command = [
            self.python,
            "-m",
            CLI_MODULE,
            TRAIN_COMMAND,
            "--model",
            run.model,
            "--group",
            run.group,
            "--seed",
            str(run.seed),
            "--run-name",
            run.run_name,
        ]
        for path, value in run.overrides.items():
            command += ["--set", f"{path}={value}"]
        if run.results_dir is not None:
            command += ["--results-dir", run.results_dir]
        if run.official:
            command.append("--official")
        return command

    def launch(self, run: TrainingRun) -> None:
        """Train and score ``run`` in its own process.

        Raises:
            subprocess.CalledProcessError: if the run fails.
        """
        subprocess.run(self.command(run), cwd=self.root, check=True)

    def test_command(self, run_name: str) -> list[str]:
        """The command line evaluating one run of the test plan (lock opened by the flag)."""
        return [
            self.python,
            "-m",
            CLI_MODULE,
            TEST_COMMAND,
            "--unlock-test",
            "--only",
            run_name,
        ]

    def launch_test(self, run_name: str) -> None:
        """Evaluate one planned test run in its own process.

        Raises:
            subprocess.CalledProcessError: if the run fails.
        """
        subprocess.run(self.test_command(run_name), cwd=self.root, check=True)
