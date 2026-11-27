"""Run-time leakage check around any forecaster (Decorator).

The harness cuts what a model may see (:func:`src.domain.evaluation.cut_inputs`),
following the availability of every column (principle P2). ``LeakageGuard``
checks, at every call, that a model really receives only that: a change of the
harness or of the schema that lets a future value or a flag through fails
loudly instead of improving a score.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.domain.evaluation import fit_columns, future_columns, past_columns
from src.domain.forecaster import Forecaster


class LeakageError(ValueError):
    """A model was about to receive information it may not use."""


class LeakageGuard(Forecaster):
    """Checks the inputs of ``fit`` and ``predict`` before passing them to ``model``.

    Forecasts are returned unchanged.

    Args:
        model: The forecaster to guard.
        horizon: Longest forecast step; the last date ``future_known`` may hold.
    """

    def __init__(self, model: Forecaster, horizon: int) -> None:
        self.model = model
        self.horizon = horizon
        self.name = model.name

    def run_info(self) -> dict[str, Any]:
        return self.model.run_info()

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        _check_columns(train_panel, fit_columns(), "fit rows")
        self.model.fit(train_panel, config)

    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        _check_columns(past, past_columns(), "past")
        _check_columns(future_known, future_columns(), "future_known")
        if len(past) and past["date"].max() > origin:
            raise LeakageError(
                f"{self.name}: past holds dates after the origin {origin.date()}."
            )
        last_target = origin + pd.Timedelta(days=self.horizon)
        if (
            len(future_known)
            and not future_known["date"]
            .between(origin + pd.Timedelta(days=1), last_target)
            .all()
        ):
            raise LeakageError(
                f"{self.name}: future_known holds dates outside "
                f"{(origin + pd.Timedelta(days=1)).date()} ... {last_target.date()}."
            )
        return self.model.predict(past, future_known, origin, config)


def _check_columns(frame: pd.DataFrame, allowed: list[str], what: str) -> None:
    extra = set(frame.columns) - set(allowed)
    if extra:
        raise LeakageError(f"{what} holds columns it may not: {sorted(extra)}.")
