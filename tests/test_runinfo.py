"""Tests for src/utils/runinfo.py (environment and run registry)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.run_registry import (
    ENVIRONMENT_COLUMNS,
    REGISTRY_COLUMNS,
    SOURCE_PATHS,
    append_run,
    environment,
    file_hash,
    git_state,
    mark_dropped,
    read_registry,
    require_clean_worktree,
    uncommitted_source_changes,
)


def test_environment_has_every_field() -> None:
    env = environment()
    assert list(env) == ENVIRONMENT_COLUMNS
    assert env["python"].count(".") == 2
    assert env["torch"] != "not installed"


def inside_git_checkout() -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        check=False,  # a non-zero exit only means "not a checkout"
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


@pytest.mark.skipif(
    not inside_git_checkout(),
    reason="the project is not a git checkout (e.g. an archive)",
)
def test_git_state_reads_the_repository() -> None:
    commit, dirty = git_state()
    assert commit != "unknown" and len(commit) >= 7
    assert dirty in (True, False)


def test_append_run_writes_header_once(tmp_path: Path) -> None:
    registry = tmp_path / "runs.csv"
    append_run({"run_name": "a", "seed": 1}, registry)
    append_run({"run_name": "b", "seed": 2}, registry)
    runs = pd.read_csv(registry)
    assert list(runs.columns) == REGISTRY_COLUMNS
    assert list(runs["run_name"]) == ["a", "b"]
    assert runs["timestamp"].notna().all()


def test_append_run_rejects_unknown_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown registry columns"):
        append_run({"run_name": "a", "colour": "red"}, tmp_path / "runs.csv")


def test_file_hash_changes_with_content(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_text("one")
    first = file_hash(path)
    path.write_text("two")
    assert len(first) == 12 and file_hash(path) != first


def test_rerun_supersedes_the_earlier_current_row(tmp_path: Path) -> None:
    registry = tmp_path / "runs.csv"
    append_run({"run_name": "gru_B", "model": "gru"}, registry)
    append_run({"run_name": "naive_lag7", "model": "naive_lag7"}, registry)
    append_run({"run_name": "gru_B", "model": "gru"}, registry)
    statuses = [(row["run_name"], row["status"]) for row in read_registry(registry)]
    assert statuses == [
        ("gru_B", "superseded"),
        ("naive_lag7", "current"),
        ("gru_B", "current"),
    ]


def test_mark_dropped_keeps_rows(tmp_path: Path) -> None:
    registry = tmp_path / "runs.csv"
    append_run({"run_name": "mlp_B", "model": "mlp"}, registry)
    append_run({"run_name": "gru_B", "model": "gru"}, registry)
    assert mark_dropped({"mlp"}, registry) == 1
    rows = read_registry(registry)
    assert [(row["run_name"], row["status"]) for row in rows] == [
        ("mlp_B", "dropped"),
        ("gru_B", "current"),
    ]


def make_repo(root: Path) -> None:
    """A git repository with one committed file in a source path and one in results/."""

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    (root / "src").mkdir()
    (root / "results").mkdir()
    (root / "src" / "model.py").write_text("x = 1\n")
    (root / "results" / "scores.csv").write_text("h,wape\n")
    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-q",
        "-m",
        "init",
    )


def test_official_guard_ignores_run_outputs(tmp_path: Path) -> None:
    make_repo(tmp_path)
    (tmp_path / "results" / "scores.csv").write_text("h,wape\n7,0.1\n")
    (tmp_path / "results" / "new_scores.csv").write_text("h,wape\n")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "best.pt").write_text("weights")
    assert uncommitted_source_changes(tmp_path) == []
    require_clean_worktree(tmp_path)


@pytest.mark.parametrize("change", ["modified", "untracked"])
def test_official_guard_refuses_source_changes(tmp_path: Path, change: str) -> None:
    make_repo(tmp_path)
    if change == "modified":
        (tmp_path / "src" / "model.py").write_text("x = 2\n")
    else:
        (tmp_path / "src" / "new_model.py").write_text("y = 1\n")
    assert len(uncommitted_source_changes(tmp_path)) == 1
    with pytest.raises(SystemExit, match="uncommitted source change"):
        require_clean_worktree(tmp_path)


def test_official_guard_covers_every_source_path() -> None:
    assert set(SOURCE_PATHS) == {
        "src",
        "scripts",
        "configs",
        "tests",
        "requirements.txt",
        "pytest.ini",
    }
