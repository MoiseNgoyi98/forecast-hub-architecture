"""The provenance section of docs/data_card.md matches its generator."""

from __future__ import annotations

import importlib.util

from src.infrastructure.paths import PROJECT_ROOT

SCRIPT_PATH = PROJECT_ROOT / "scripts" / "build_panel.py"
spec = importlib.util.spec_from_file_location("build_panel", SCRIPT_PATH)
build_panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_panel)

SECTION = build_panel.EXTERNAL_VARIABLES_SECTION
# The fields every external or auxiliary variable must document.
REQUIRED_FIELDS = (
    "source",
    "access date",
    "terms of use",
    "geographic mapping",
    "units",
    "time zone",
    "aggregation",
    "missing-data treatment",
)


def table_rows() -> list[list[str]]:
    rows = [line for line in SECTION if line.startswith("| ")]
    return [[cell.strip() for cell in row.strip("|").split(" | ")] for row in rows]


def test_section_documents_every_field_for_each_variable() -> None:
    header, *variables = table_rows()
    assert all(field in header for field in REQUIRED_FIELDS)
    names = [row[0].split(" ")[0] for row in variables]
    assert names == ["oil", "transactions", "holidays"]
    for row in variables:
        assert len(row) == len(header) and all(row), row


def test_data_card_contains_the_generated_section() -> None:
    # The card is rebuilt only with the panel; this keeps the committed card
    # identical to what scripts/build_panel.py would write.
    card = (PROJECT_ROOT / "docs" / "data_card.md").read_text(encoding="utf-8")
    assert "\n".join(SECTION) in card
