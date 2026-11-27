"""Inputs and targets of one series at one forecast origin.

Which column may enter which block is read from the availability in
src/domain/schema.py, never decided here (principle P2):

- ``past`` (origin-lookback+1 ... origin): target, past_only and known_future;
- ``future`` (origin+1 ... origin+horizon): known_future only;
- ``static``: static columns;
- ``flag`` columns never enter an input block; ``is_closed`` only builds the
  target mask.

:func:`build_example` works on raw columns and is the reference used by the
leakage tests. :func:`build_series_arrays` is the fast path for training: it
turns the model features (src/domain/features.py) into one array per block, so
a window is a slice instead of a pandas selection.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.domain.schema import CLOSED_FLAG, PANEL_COLUMNS, ColumnSpec, columns_with


@dataclass(frozen=True)
class Example:
    """One training or evaluation example.

    ``mask`` is 0 on closed days, so they count neither in the loss nor in the
    metrics.
    """

    origin: pd.Timestamp
    past: pd.DataFrame
    future: pd.DataFrame
    static: pd.Series
    y: np.ndarray
    mask: np.ndarray


def input_columns(schema: Mapping[str, ColumnSpec]) -> dict[str, list[str]]:
    """Columns of the past, future and static blocks."""
    known_future = columns_with("known_future", schema)
    return {
        "past": columns_with("target", schema)
        + columns_with("past_only", schema)
        + known_future,
        "future": known_future,
        "static": columns_with("static", schema),
    }


def _target_column(schema: Mapping[str, ColumnSpec]) -> str:
    targets = columns_with("target", schema)
    if len(targets) != 1:
        raise ValueError(f"Expected exactly one target column, found {targets}.")
    return targets[0]


def _rows_between(
    series: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp
) -> pd.DataFrame:
    """Rows dated first ... last; raises if a day is missing (the panel is a full grid)."""
    rows = series.loc[series["date"].between(first, last)]
    expected_days = (last - first).days + 1
    if len(rows) != expected_days:
        raise ValueError(
            f"Window {first.date()} -> {last.date()} has {len(rows)} rows, "
            f"expected {expected_days}."
        )
    return rows.reset_index(drop=True)


def build_example(
    panel: pd.DataFrame,
    store_nbr: int,
    family: str,
    origin: pd.Timestamp | str,
    lookback: int,
    horizon: int,
    schema: Mapping[str, ColumnSpec] = PANEL_COLUMNS,
) -> Example:
    """Build the input blocks, targets and mask of one series at ``origin``.

    Raises:
        ValueError: if the series is absent or a window does not fit in the panel.
    """
    origin = pd.Timestamp(origin)
    series = panel.loc[(panel["store_nbr"] == store_nbr) & (panel["family"] == family)]
    if series.empty:
        raise ValueError(f"No rows for store {store_nbr}, family {family}.")
    series = series.sort_values("date")

    one_day = pd.Timedelta(days=1)
    past_rows = _rows_between(series, origin - (lookback - 1) * one_day, origin)
    future_rows = _rows_between(series, origin + one_day, origin + horizon * one_day)

    columns = input_columns(schema)
    target = _target_column(schema)
    return Example(
        origin=origin,
        past=past_rows[columns["past"]],
        future=future_rows[columns["future"]],
        # Static values are constant per series; the origin row is used so that
        # nothing is read from after the origin, even in principle.
        static=past_rows[columns["static"]].iloc[-1],
        y=future_rows[target].to_numpy(dtype=np.float32),
        mask=1 - future_rows[CLOSED_FLAG].to_numpy(dtype=np.int8),
    )


@dataclass(frozen=True)
class SeriesArrays:
    """Model features of every series on the full daily grid.

    Shapes: ``past`` [series, days, F_past], ``future`` [series, days,
    F_future], ``y`` and ``mask`` [series, days], ``static_ids`` [series,
    n_static]. Day ``i`` of every array is ``dates[i]``.
    """

    dates: pd.DatetimeIndex
    series: list[tuple[int, str]]
    past_columns: list[str]
    future_columns: list[str]
    static_columns: list[str]
    past: np.ndarray
    future: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    static_ids: np.ndarray

    @property
    def nbytes(self) -> int:
        """Memory held by the arrays, in bytes."""
        return sum(
            array.nbytes
            for array in (self.past, self.future, self.y, self.mask, self.static_ids)
        )


def build_series_arrays(
    features: pd.DataFrame,
    past_columns: list[str],
    future_columns: list[str],
    static_columns: list[str],
    target_column: str,
) -> SeriesArrays:
    """Reshape the feature table (one row per series and day) into per-block arrays.

    Raises:
        ValueError: if the table is not a full daily grid or a static id varies
            within a series.
    """
    table = features.sort_values(["store_nbr", "family", "date"])
    dates = pd.DatetimeIndex(np.sort(table["date"].unique()))
    series_keys = table[["store_nbr", "family"]].drop_duplicates()
    series = [
        (int(store), str(family))
        for store, family in series_keys.itertuples(index=False)
    ]
    n_series, n_days = len(series), len(dates)
    if len(table) != n_series * n_days:
        raise ValueError("The feature table is not a full (series x day) grid.")
    if (dates[1:] - dates[:-1] != pd.Timedelta(days=1)).any():
        raise ValueError("The feature table has missing days.")

    def to_array(columns: list[str]) -> np.ndarray:
        # pandas hands out read-only memory; torch tensors need writable arrays.
        values = np.array(table[columns].to_numpy(dtype=np.float32), copy=True)
        return values.reshape(n_series, n_days, len(columns))

    static_ids = (
        table[static_columns].to_numpy(dtype=np.int64).reshape(n_series, n_days, -1)
    )
    if (static_ids != static_ids[:, :1]).any():
        raise ValueError("A static id changes within a series.")

    return SeriesArrays(
        dates=dates,
        series=series,
        past_columns=list(past_columns),
        future_columns=list(future_columns),
        static_columns=list(static_columns),
        past=to_array(past_columns),
        future=to_array(future_columns),
        y=to_array([target_column])[..., 0],
        mask=to_array(["mask"])[..., 0],
        static_ids=static_ids[:, 0].copy(),
    )
