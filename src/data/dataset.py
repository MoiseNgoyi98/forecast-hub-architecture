"""PyTorch dataset of (series, origin) windows over precomputed arrays."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.domain.windows import SeriesArrays

EPOCH = pd.Timestamp("1970-01-01")


def origin_to_days(origin: pd.Timestamp) -> int:
    """Origin as days since 1970-01-01, so it can travel in an integer tensor."""
    return (pd.Timestamp(origin) - EPOCH).days


def days_to_origin(days: int) -> pd.Timestamp:
    """Inverse of ``origin_to_days``."""
    return EPOCH + pd.Timedelta(days=int(days))


def _windows_with_nan(
    has_nan: np.ndarray, first: np.ndarray, last: np.ndarray, series: np.ndarray
) -> np.ndarray:
    """True for each item whose day range first ... last (inclusive) contains a NaN."""
    counts = np.concatenate(
        [np.zeros((has_nan.shape[0], 1), dtype=np.int64), has_nan.cumsum(axis=1)],
        axis=1,
    )
    return counts[series, last + 1] - counts[series, first] > 0


class WindowDataset(Dataset):
    """Every (series, origin) pair as one example.

    Item tensors: ``past_x`` [lookback, F_past], ``future_x`` [horizon,
    F_future], ``static_ids`` [n_static], ``y`` [horizon] (scaled target),
    ``mask`` [horizon] (0 on closed days), ``series_id`` and ``origin`` (days
    since 1970-01-01). Windows are slices of the arrays: nothing is computed
    per item.
    """

    def __init__(
        self,
        arrays: SeriesArrays,
        origins: pd.DatetimeIndex,
        lookback: int,
        horizon: int,
    ) -> None:
        origin_index = arrays.dates.get_indexer(origins)
        if (origin_index < 0).any():
            raise ValueError("Some origins are not in the arrays' date range.")
        if origin_index.min() - lookback + 1 < 0:
            raise ValueError(
                "The lookback window of the first origin starts before the data."
            )
        if origin_index.max() + horizon >= len(arrays.dates):
            raise ValueError("The horizon of the last origin ends after the data.")

        self.arrays = arrays
        self.lookback = lookback
        self.horizon = horizon
        n_series = len(arrays.series)
        self.series_index = np.repeat(np.arange(n_series), len(origin_index))
        self.origin_index = np.tile(origin_index, n_series)
        self._check_no_nan()

    def _check_no_nan(self) -> None:
        """Fail if any window holds a NaN (for example a lag before the data start)."""
        series, origin = self.series_index, self.origin_index
        checks = {
            "past_x": (
                np.isnan(self.arrays.past).any(axis=2),
                origin - self.lookback + 1,
                origin,
            ),
            "future_x": (
                np.isnan(self.arrays.future).any(axis=2),
                origin + 1,
                origin + self.horizon,
            ),
            "y": (np.isnan(self.arrays.y), origin + 1, origin + self.horizon),
        }
        for name, (has_nan, first, last) in checks.items():
            bad = _windows_with_nan(has_nan, first, last, series)
            if bad.any():
                example = self.arrays.dates[origin[bad][0]].date()
                raise ValueError(
                    f"{bad.sum()} windows have NaN in {name} (first origin {example})."
                )

    def __len__(self) -> int:
        return len(self.series_index)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        series = self.series_index[index]
        origin = self.origin_index[index]
        past = slice(origin - self.lookback + 1, origin + 1)
        future = slice(origin + 1, origin + self.horizon + 1)
        arrays = self.arrays
        return {
            "past_x": torch.from_numpy(arrays.past[series, past]),
            "future_x": torch.from_numpy(arrays.future[series, future]),
            "static_ids": torch.from_numpy(arrays.static_ids[series]),
            "y": torch.from_numpy(arrays.y[series, future]),
            "mask": torch.from_numpy(arrays.mask[series, future]),
            "series_id": torch.tensor(series, dtype=torch.int64),
            "origin": torch.tensor(
                origin_to_days(arrays.dates[origin]), dtype=torch.int64
            ),
        }
