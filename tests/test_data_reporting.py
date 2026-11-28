"""Writers of the data commands: Markdown, JSON and YAML helpers, panel storage."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml

from src.infrastructure.panel_store import ParquetPanelSource
from src.infrastructure.reporting.audit_report import month_ranges, to_json_safe
from src.infrastructure.reporting.markdown import markdown_table
from src.infrastructure.reporting.subset import (
    SUBSET_HEADER,
    write_structural_check,
    write_subset_config,
)


def test_month_ranges_compress_consecutive_months() -> None:
    months = ["2013-01", "2014-04", "2014-05", "2014-06", "2014-08"]
    assert month_ranges(months) == "2013-01, 2014-04..2014-06, 2014-08"


def test_json_safe_values() -> None:
    values = [
        np.int64(3),
        np.float32(0.5),
        pd.Timestamp("2015-06-30"),
        date(2016, 1, 1),
    ]
    assert json.dumps(values, default=to_json_safe) == (
        '[3, 0.5, "2015-06-30", "2016-01-01"]'
    )
    with pytest.raises(TypeError):
        to_json_safe(object())


def test_markdown_table_formats_floats_only() -> None:
    table = pd.DataFrame({"family": ["DAIRY"], "share": [0.12345], "rank": [1]})
    assert markdown_table(table, ".2f") == (
        "| family | share | rank |\n|---|---|---|\n| DAIRY | 0.12 | 1 |"
    )


def test_subset_config_keeps_its_header_and_key_order(tmp_path) -> None:
    path = tmp_path / "subset.yaml"
    write_subset_config([44, 45], ["DAIRY"], "rule", "2015-06-30", "2026-11-28", path)
    text = path.read_text(encoding="utf-8")
    assert text.startswith(SUBSET_HEADER)
    frozen = yaml.safe_load(text)
    assert list(frozen) == [
        "stores",
        "families",
        "selection_rule",
        "train_end",
        "generated",
    ]
    assert frozen["stores"] == [44, 45]


def test_structural_check_is_written_as_indented_json(tmp_path) -> None:
    check = {"val": {"pass": True, "family_months_all_zero": []}}
    path = tmp_path / "check.json"
    write_structural_check(check, path)
    assert json.loads(path.read_text(encoding="utf-8")) == check
    assert path.read_text(encoding="utf-8") == json.dumps(check, indent=2)


def test_panel_source_saves_what_it_loads(tmp_path) -> None:
    config = {
        "allow_test": True,
        "periods": {"val": ["2015-07-01", "2016-03-31"]},
    }
    panel = pd.DataFrame(
        {"date": pd.to_datetime(["2015-01-01", "2016-05-01"]), "sales": [1.0, 2.0]}
    )
    source = ParquetPanelSource(tmp_path / "panel.parquet")
    source.save(panel, config)
    pd.testing.assert_frame_equal(source.load(config), panel)
