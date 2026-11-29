"""Coverage settings: the processes the tests start are measured too.

Most commands are checked where their outputs are compared, in sandbox copies
of the project run as separate processes; a coverage figure without them
misses most of the interfaces and use cases.
"""

from __future__ import annotations

import configparser

from src.infrastructure.paths import PROJECT_ROOT


def coverage_settings() -> configparser.ConfigParser:
    settings = configparser.ConfigParser()
    settings.read(PROJECT_ROOT / ".coveragerc", encoding="utf-8")
    return settings


def test_subprocesses_are_measured() -> None:
    run = coverage_settings()["run"]
    assert run["patch"].strip() == "subprocess"
    assert run.getboolean("parallel")


def test_sandbox_copies_count_as_src() -> None:
    settings = coverage_settings()
    # A directory source would be made absolute for the subprocesses and
    # leave out the copy of src/ that a sandbox imports.
    assert "source" not in settings["run"]
    assert settings["run"]["source_pkgs"].strip() == "src"
    mapped = settings["paths"]["source"].split()
    assert mapped[0] == "src/"
    assert "*/src/" in mapped
