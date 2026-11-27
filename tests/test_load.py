"""Tests for src/data/load.py (no real data files are read)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.infrastructure.raw_data import load_raw


@pytest.mark.parametrize("name", ["test", "sample_submission"])
def test_forbidden_files_raise(name: str, tmp_path: Path) -> None:
    # tmp_path is empty: the guard must fire before any file access.
    with pytest.raises(ValueError, match="forbidden"):
        load_raw(name, raw_dir=tmp_path)


def test_unknown_name_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown raw file"):
        load_raw("items", raw_dir=tmp_path)


def test_train_dtypes_and_dates(tmp_path: Path) -> None:
    (tmp_path / "train.csv").write_text(
        "id,date,store_nbr,family,sales,onpromotion\n"
        "0,2013-01-01,1,GROCERY I,2.5,0\n"
        "1,2013-01-02,1,GROCERY I,3.0,4\n"
    )
    train = load_raw("train", raw_dir=tmp_path)

    assert list(train.columns) == [
        "date",
        "store_nbr",
        "family",
        "sales",
        "onpromotion",
    ]
    assert train["store_nbr"].dtype == "int16"
    assert isinstance(train["family"].dtype, pd.CategoricalDtype)
    assert train["sales"].dtype == "float32"
    assert train["onpromotion"].dtype == "int32"
    assert pd.api.types.is_datetime64_any_dtype(train["date"])
