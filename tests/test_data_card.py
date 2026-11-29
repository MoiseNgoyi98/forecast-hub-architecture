"""The provenance section of docs/forecasting/data_card.md matches its generator."""

from __future__ import annotations

from src.infrastructure.paths import FORECASTING_DOCS
from src.infrastructure.reporting.data_card import EXTERNAL_VARIABLES_SECTION

SECTION = EXTERNAL_VARIABLES_SECTION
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
    # identical to what the build-panel command would write.
    card = (FORECASTING_DOCS / "data_card.md").read_text(encoding="utf-8")
    assert "\n".join(SECTION) in card
