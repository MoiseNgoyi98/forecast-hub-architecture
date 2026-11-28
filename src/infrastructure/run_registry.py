"""Hardware, software and code version of a run, and the registry of all runs.

Every evaluated run appends one row to ``results/runs/runs.csv`` so that the
hardware, runtime, seed, data subset and configuration behind each score can
be traced and the total compute can be reported.
"""

from __future__ import annotations

import csv
import hashlib
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.ports import RunRegistry
from src.infrastructure.paths import PROJECT_ROOT

SUBSET_CONFIG_PATH = PROJECT_ROOT / "configs" / "subset.yaml"
# Paths whose content defines a run; an official run requires them committed.
SOURCE_PATHS = ("src", "scripts", "configs", "tests", "requirements.txt", "pytest.ini")
PACKAGES = ("torch", "numpy", "pandas", "lightgbm")
BYTES_PER_GB = 1024**3
HASH_LENGTH = 12

# Values of the status column. current: the latest run of a model that is still
# reported; superseded: an earlier run of the same name; dropped: a model removed
# from the final set. The registry is append-only: rows are never deleted, only
# their status changes.
RUN_COLUMNS = [
    "run_name",
    "period",
    "status",
    "model",
    "group",
    "seed",
    "device",
    "batch_size",
    "n_params",
    "epochs",
    "best_epoch",
    "train_s",
    "inference_s",
    "total_s",
    "config_hash",
    "subset_hash",
    "git_commit",
    "git_dirty",
    "timestamp",
]
ENVIRONMENT_COLUMNS = ["chip", "ram_gb", "os", "python", *PACKAGES]
REGISTRY_COLUMNS = RUN_COLUMNS + ENVIRONMENT_COLUMNS


def _command_output(command: list[str], cwd: Path = PROJECT_ROOT) -> str | None:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=True, cwd=cwd
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def chip_name() -> str:
    """Processor name, for the hardware report."""
    if platform.system() == "Darwin":
        return (
            _command_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or "unknown"
        )
    return platform.processor() or "unknown"


def ram_gb() -> float | None:
    """Installed memory in GB (macOS only; None elsewhere)."""
    if platform.system() == "Darwin":
        memory = _command_output(["sysctl", "-n", "hw.memsize"])
        return round(int(memory) / BYTES_PER_GB, 1) if memory else None
    return None


def os_version() -> str:
    """Operating system name and version."""
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return f"{platform.system()} {platform.release()}"


def package_version(name: str) -> str:
    """Installed version of a package, or ``not installed``."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def git_state() -> tuple[str, bool | None]:
    """Short commit hash and whether tracked files differ from it."""
    commit = _command_output(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    status = _command_output(["git", "status", "--porcelain", "--untracked-files=no"])
    return commit, (None if status is None else bool(status))


def environment() -> dict[str, Any]:
    """Hardware and software of the current machine."""
    return {
        "chip": chip_name(),
        "ram_gb": ram_gb(),
        "os": os_version(),
        "python": platform.python_version(),
        **{name: package_version(name) for name in PACKAGES},
    }


def file_hash(path: Path) -> str:
    """Short SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:HASH_LENGTH]


def subset_hash() -> str:
    """Fingerprint of the store x family subset (configs/subset.yaml)."""
    return file_hash(SUBSET_CONFIG_PATH)


def read_registry(registry_path: Path) -> list[dict[str, str]]:
    """Rows of the run registry; empty before the first run."""
    if not registry_path.exists():
        return []
    with registry_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_registry(rows: list[dict[str, Any]], registry_path: Path) -> None:
    """Rewrite the whole registry with its columns in a fixed order."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {column: row.get(column, "") for column in REGISTRY_COLUMNS} for row in rows
        )


def append_run(row: dict[str, Any], registry_path: Path) -> None:
    """Append one run as ``current``; earlier current runs of the same name become superseded.

    A run supersedes only earlier runs of the same name **and** period: a
    baseline scored on the test period must not retire its validation row.

    Git state, time, subset hash and environment are added to the row.

    Raises:
        ValueError: if ``row`` has keys outside the registry columns.
    """
    unknown = set(row) - set(REGISTRY_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown registry columns: {sorted(unknown)}.")
    commit, dirty = git_state()
    full_row = {
        "status": "current",
        "git_commit": commit,
        "git_dirty": dirty,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "subset_hash": subset_hash(),
        **environment(),
        **row,
    }
    rows = read_registry(registry_path)
    for earlier in rows:
        if (
            earlier["run_name"] == full_row["run_name"]
            and earlier.get("period", "") == str(full_row.get("period", ""))
            and earlier["status"] == "current"
        ):
            earlier["status"] = "superseded"
    write_registry([*rows, full_row], registry_path)


def mark_dropped(models: set[str], registry_path: Path) -> int:
    """Set the status of every run of ``models`` to dropped; returns the number of rows."""
    rows = read_registry(registry_path)
    changed = 0
    for row in rows:
        if row["model"] in models and row["status"] != "dropped":
            row["status"] = "dropped"
            changed += 1
    write_registry(rows, registry_path)
    return changed


def uncommitted_source_changes(repo_root: Path = PROJECT_ROOT) -> list[str] | None:
    """Uncommitted changes (untracked files included) under the source paths.

    Returns None if git is unavailable.
    """
    status = _command_output(
        ["git", "status", "--porcelain", "--", *SOURCE_PATHS], repo_root
    )
    return None if status is None else [line for line in status.splitlines() if line]


def tags_at_head(repo_root: Path = PROJECT_ROOT) -> list[str] | None:
    """Git tags pointing at HEAD; None if git is unavailable."""
    output = _command_output(["git", "tag", "--points-at", "HEAD"], repo_root)
    return None if output is None else output.split()


def require_clean_worktree(repo_root: Path = PROJECT_ROOT) -> None:
    """Refuse an official run unless the source code matches a commit exactly.

    Only the source paths count (code, configs, tests, pinned requirements):
    runs write to results/, models/ and docs/, and data/ is never versioned,
    so changes there do not make the recorded commit insufficient. Untracked
    files under the source paths do count: a new, uncommitted source file
    would.

    Raises:
        SystemExit: if git is unavailable or a source path has a change.
    """
    changes = uncommitted_source_changes(repo_root)
    if changes is None:
        raise SystemExit("Official run refused: git status is unavailable.")
    if changes:
        raise SystemExit(
            f"Official run refused: {len(changes)} uncommitted source change(s) "
            f"({', '.join(SOURCE_PATHS)}). Commit first, then rerun."
        )


class CsvRunRegistry(RunRegistry):
    """The run registry as one CSV file, with the git checks of the repository."""

    def __init__(self, path: Path, repo_root: Path = PROJECT_ROOT) -> None:
        self.path = path
        self.repo_root = repo_root

    def append(self, row: dict[str, Any]) -> None:
        append_run(row, self.path)

    def require_committed_sources(self) -> None:
        require_clean_worktree(self.repo_root)

    def tags_at_head(self) -> list[str] | None:
        return tags_at_head(self.repo_root)

    def rows(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"No run registry at {self.path}: run the baselines or a model first."
            )
        return pd.read_csv(self.path)

    def total_seconds(self, run_name: str, period: str) -> float:
        runs = pd.read_csv(self.path)
        current = runs.loc[
            (runs["run_name"] == run_name)
            & (runs["period"] == period)
            & (runs["status"] == "current")
        ]
        if len(current) != 1:
            raise ValueError(
                f"Expected one current registry row for {run_name}, found {len(current)}."
            )
        return float(current["total_s"].iloc[0])
