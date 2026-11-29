"""Golden outputs: every file the commands write must stay what the current code writes.

The commands run in a sandbox copy of the project (tests/golden_outputs.py);
their outputs are compared with the files of the repository, exactly, except
the fields that record when or where a run happened (tests/golden/README.md).
The model analysis runs on substitute inputs built from validation data only
and is compared with the fixtures of tests/golden/analysis/.

Needs data/raw/ and data/processed/ (not under version control); about 25 s,
marked ``slow``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.infrastructure.config import load_config
from src.infrastructure.panel_store import load_panel
from src.infrastructure.paths import BASE_CONFIG_PATH
from tests.golden_outputs import (
    ANALYSIS_FIGURES,
    ANALYSIS_TABLES,
    EXPECTED_OUTPUTS,
    FOLLOWUP_DIR,
    MISSING_PREDICTIONS_EXIT,
    PROJECT_ROOT,
    STOP_AT_MISSING_PREDICTIONS,
    UNTRACKED_OUTPUTS,
    analysis_outputs,
    compare,
    followup_outputs,
    make_sandbox,
    run_all_commands,
    run_analysis_sandbox,
)

RAW_FILES = ("train", "stores", "oil", "holidays_events", "transactions")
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
def commands_run(tmp_path_factory) -> tuple[Path, dict[str, int], set[str]]:
    sandbox = make_sandbox(tmp_path_factory.mktemp("commands") / "sandbox")
    exit_codes, written = run_all_commands(sandbox)
    return sandbox, exit_codes, written


def test_commands_finish_or_stop_at_missing_predictions(commands_run) -> None:
    _, exit_codes, _ = commands_run
    for name, code in exit_codes.items():
        expected = (
            MISSING_PREDICTIONS_EXIT if name in STOP_AT_MISSING_PREDICTIONS else 0
        )
        assert code == expected, name


def test_commands_write_exactly_the_expected_files(commands_run) -> None:
    _, _, written = commands_run
    assert written == set(EXPECTED_OUTPUTS) | UNTRACKED_OUTPUTS


@pytest.mark.parametrize("path", sorted(EXPECTED_OUTPUTS))
def test_command_output_matches_the_repository(commands_run, path: str) -> None:
    sandbox, _, _ = commands_run
    rule = EXPECTED_OUTPUTS[path]
    assert compare(rule, sandbox / path, PROJECT_ROOT / path, sandbox) == []


@pytest.fixture(scope="module")
def analysis_sandbox(tmp_path_factory) -> tuple[Path, set[str]]:
    return run_analysis_sandbox(tmp_path_factory.mktemp("analysis"))


@pytest.fixture(scope="module")
def analysis_run(analysis_sandbox) -> tuple[Path, dict[str, str], dict[str, str]]:
    sandbox, written = analysis_sandbox
    tables, figures = analysis_outputs(sandbox, written)
    return sandbox, tables, figures


def test_analysis_sees_no_test_period(analysis_run) -> None:
    sandbox, _, _ = analysis_run
    # Read through the single panel reader, with the lock open: nothing is hidden.
    panel = load_panel(
        {**load_config(BASE_CONFIG_PATH), "allow_test": True},
        sandbox / "data" / "processed" / "panel.parquet",
    )
    assert panel["date"].max() == pd.Timestamp("2016-12-31")  # the validation end


def test_analysis_tables_match_the_golden_master(analysis_run) -> None:
    _, tables, _ = analysis_run
    recorded = {
        path.name: path.read_text(encoding="utf-8")
        for path in ANALYSIS_TABLES.glob("*.csv")
    }
    assert sorted(tables) == sorted(recorded)
    for name, text in recorded.items():
        assert tables[name] == text, name


def test_analysis_figures_match_the_golden_master(analysis_run) -> None:
    _, _, figures = analysis_run
    assert figures == json.loads(ANALYSIS_FIGURES.read_text(encoding="utf-8"))


def test_ablation_slices_match_the_golden_master(analysis_sandbox) -> None:
    tables, _ = followup_outputs(*analysis_sandbox)
    for name, text in tables.items():
        assert text == (FOLLOWUP_DIR / name).read_text(encoding="utf-8"), name


def test_ablation_and_test_figures_match_the_golden_master(analysis_sandbox) -> None:
    _, figures = followup_outputs(*analysis_sandbox)
    recorded = json.loads((FOLLOWUP_DIR / "figures.json").read_text(encoding="utf-8"))
    assert figures == recorded
