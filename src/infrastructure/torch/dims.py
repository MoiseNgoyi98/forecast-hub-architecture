"""Input and output sizes of the neural networks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelDims:
    """Input and output sizes a neural network is built for."""

    lookback: int
    horizon: int
    n_past: int
    n_future: int
    # Number of distinct ids of each static column (store, family, type, cluster).
    cardinalities: tuple[int, ...]
