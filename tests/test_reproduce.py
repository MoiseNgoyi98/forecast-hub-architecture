"""scripts/reproduce.sh drives the command-line interface and writes the same files.

The pipeline runs in a sandbox copy of the project (tests/golden_outputs.py)
for every step that needs no git checkout: the baselines, grid, seeds and
ablation refuse to start outside a committed checkout (official runs), the
test evaluation is locked, and the analysis reads forecasts that are not in
the project; those commands are checked through their scripts by
tests/test_golden_outputs.py. ``env`` runs first, as in the golden outputs,
because the subset step rewrites the file whose fingerprint it records.

Needs data/raw/ and data/processed/; about 25 s, marked ``slow``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.golden_outputs import (
    EXPECTED_OUTPUTS,
    PROJECT_ROOT,
    compare,
    make_sandbox,
    written_files,
)

RAW_FILES = ("train", "stores", "oil", "holidays_events", "transactions")
STEP_RUNS = ("env", "data,audit,subset,panel,features,compare")
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not all(
            (PROJECT_ROOT / "data" / "raw" / f"{name}.csv").exists()
            for name in RAW_FILES
        )
        or not (PROJECT_ROOT / "data" / "processed" / "panel.parquet").exists(),
        reason="data/raw/ or data/processed/panel.parquet is missing",
    ),
]


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory) -> tuple[Path, list[str], set[str]]:
    sandbox = make_sandbox(tmp_path_factory.mktemp("reproduce") / "sandbox")
    # `python` in the script is the interpreter of this test session.
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }
    env.pop("PYTHONPATH", None)
    since = time.time()
    time.sleep(0.01)
    logs = []
    for steps in STEP_RUNS:
        result = subprocess.run(
            ["bash", "scripts/reproduce.sh", "--only", steps],
            cwd=sandbox,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        logs.append(result.stdout + result.stderr)
    return sandbox, logs, written_files(sandbox, since)


def test_every_step_calls_the_command_line_interface(pipeline_run) -> None:
    _, logs, _ = pipeline_run
    text = "\n".join(logs)
    for command in (
        "report-env",
        "audit",
        "select-subset",
        "build-panel",
        "build-features",
        "compare",
    ):
        assert f"INFO src.interfaces.cli: {command} started" in text, command
    for step in ("baselines", "grid", "seeds", "ablation", "test", "analysis"):
        assert f"--- skip  {step}" in text


def test_the_steps_write_only_known_files(pipeline_run) -> None:
    _, _, written = pipeline_run
    assert written
    assert written <= set(EXPECTED_OUTPUTS)


def test_the_steps_reproduce_the_repository_files(pipeline_run) -> None:
    sandbox, _, written = pipeline_run
    for path in sorted(written):
        rule = EXPECTED_OUTPUTS[path]
        assert compare(rule, sandbox / path, PROJECT_ROOT / path, sandbox) == [], path
