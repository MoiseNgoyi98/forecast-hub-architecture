"""Dependency rules of src/: the import-linter contracts of .importlinter must hold.

import-linter is a development tool (requirements-dev.txt); without it the
check is skipped. It runs in its own interpreter because it reconfigures
logging (``dictConfig`` disables the loggers that already exist), which
would silence the log checks of later tests in this session.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_FILE = PROJECT_ROOT / ".importlinter"
LINT_CODE = (
    "import sys\n"
    "from importlinter.cli import lint_imports\n"
    "sys.exit(lint_imports(config_filename=sys.argv[1], no_cache=True))\n"
)
TIMEOUT_S = 120


def test_import_contracts_hold() -> None:
    pytest.importorskip("importlinter")
    # import-linter builds the graph of the package found from the working directory.
    run = subprocess.run(
        [sys.executable, "-c", LINT_CODE, str(CONTRACTS_FILE)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,  # the exit code is asserted below, with the report
    )
    assert run.returncode == 0, run.stdout + run.stderr
