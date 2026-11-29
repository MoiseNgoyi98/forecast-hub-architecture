"""Documentation and code point at what exists.

Every step of the pipeline is a command of the command line (`python -m
src.interfaces.cli --list`); the one-file programs that ran them are gone. The
documents of the forecasting study are in docs/forecasting/. No living
document, configuration, test or module may name a former program or a former
location of a document. The records of earlier steps keep the names of their
date: the architecture documents (docs/architecture/, which maps each former
name to its command), the log of the forecasting decisions and the frozen
subset file, whose bytes are fingerprinted in every registered run.

Every relative link of the README and of docs/ must resolve. Only the files of
the repository are scanned: those git tracks or would track (ignored files are
left out).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from src.infrastructure.paths import PROJECT_ROOT

FORMER_PROGRAMS = (
    "analyze_ablation",
    "build_features",
    "build_panel",
    "compare_models",
    "evaluate_test",
    "report_env",
    "run_ablation",
    "run_analysis",
    "run_audit",
    "run_baseline",
    "run_grid",
    "run_seeds",
    "select_subset",
    "summarize_test",
    "train",
)
FORMER_NAME = re.compile(
    rf"\b({'|'.join(FORMER_PROGRAMS)})\.py\b"
    rf"|scripts/({'|'.join(FORMER_PROGRAMS)})\b"
)
MOVED_DOCUMENTS = (
    "ablation_notes",
    "analysis_notes",
    "audit_report",
    "compute_budget",
    "data_card",
    "decisions",
    "environment",
    "protocol",
    "test_results",
)
FORMER_LOCATION = re.compile(rf"\bdocs/(({'|'.join(MOVED_DOCUMENTS)})\.md|figures/)")
SCANNED = ("README.md", "src", "tests", "configs", "docs", "scripts")
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".mmd", ".sh", ".txt", ".ini"}
RECORDS = (
    "docs/architecture/",
    "docs/forecasting/decisions.md",
    "configs/subset.yaml",
    "tests/test_references.py",
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def repository_files() -> list[Path]:
    """Files tracked by git, or new and not ignored, that exist on disk."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return sorted(
        PROJECT_ROOT / name for name in set(listed) if (PROJECT_ROOT / name).is_file()
    )


def text_files() -> list[Path]:
    return [
        path
        for path in repository_files()
        if relative(path).startswith(SCANNED) and path.suffix in TEXT_SUFFIXES
    ]


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def test_no_living_file_names_a_former_program_or_location() -> None:
    hits = []
    for path in text_files():
        name = relative(path)
        if name.startswith(RECORDS):
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if FORMER_NAME.search(line) or FORMER_LOCATION.search(line):
                hits.append(f"{name}:{number + 1}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_scripts_holds_the_pipeline_only() -> None:
    programs = [
        path.name
        for path in (PROJECT_ROOT / "scripts").iterdir()
        if path.is_file() and not path.name.startswith(".")
    ]
    assert programs == ["reproduce.sh"]


def test_relative_links_resolve() -> None:
    documents = [
        path
        for path in repository_files()
        if path.suffix == ".md" and relative(path).startswith(("README.md", "docs/"))
    ]
    broken = []
    for document in documents:
        for match in MARKDOWN_LINK.finditer(document.read_text(encoding="utf-8")):
            target = match.group(1)
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue
            if not (document.parent / target.split("#")[0]).exists():
                broken.append(f"{relative(document)}: {target}")
    assert not broken, "\n".join(broken)


def test_every_diagram_source_has_its_image() -> None:
    sources = [
        *(PROJECT_ROOT / "docs" / "architecture" / "diagrams").glob("*.mmd"),
        *(PROJECT_ROOT / "docs" / "forecasting" / "figures").glob("*.mmd"),
    ]
    assert sources
    missing = [relative(s) for s in sources if not s.with_suffix(".png").exists()]
    assert not missing, missing


def test_the_scan_sees_a_former_name() -> None:
    assert FORMER_NAME.search("run `scripts/run_audit.py` first")
    assert FORMER_NAME.search("then train.py")
    assert not FORMER_NAME.search("python -m src.interfaces.cli train")
    assert not FORMER_NAME.search("src/application/training.py")
    assert FORMER_LOCATION.search("see docs/protocol.md")
    assert FORMER_LOCATION.search("docs/figures/pipeline.mmd")
    assert not FORMER_LOCATION.search("see docs/forecasting/protocol.md")
    assert not FORMER_LOCATION.search("docs/forecasting/figures/pipeline.mmd")
