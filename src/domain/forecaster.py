"""Port shared by every forecasting model.

The evaluation harness (src/domain/evaluation.py) cuts the inputs and joins the
actuals itself, so a model only ever receives what was known at the origin
(principle P2) and never sees the values it is scored on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

FORECAST_COLUMNS = ["store_nbr", "family", "h", "y_pred"]


class Forecaster(ABC):
    """A model that forecasts ``output_length`` days for every series at once."""

    name: str

    def run_info(self) -> dict[str, Any]:
        """Fields of the run registry that only the model knows (none for baselines)."""
        return {}

    @abstractmethod
    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        """Fit on the panel rows of the fitting period (train, or train + val for test)."""

    @abstractmethod
    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        """Forecast ``origin+1 ... origin+output_length`` for every series.

        Args:
            past: Panel rows dated <= origin, every column except flags.
            future_known: Rows ``origin+1 ... origin+output_length`` with
                known_future and static columns only (no sales, no past_only,
                no flag).
            origin: The forecast origin.
            config: The base configuration.

        Returns:
            One row per (store_nbr, family, h) with h = 1 ... output_length and
            the columns of ``FORECAST_COLUMNS``.
        """


class PretrainedForecaster(Forecaster):
    """A forecaster that is already trained (e.g. restored from a model store).

    ``fit`` does nothing, so the harness can score a stored model as it is,
    without retraining it; every other call goes to the trained forecaster.
    """

    def __init__(self, trained: Forecaster) -> None:
        self.trained = trained
        self.name = trained.name

    def run_info(self) -> dict[str, Any]:
        return self.trained.run_info()

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        """Nothing to fit: the model is already trained."""

    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        return self.trained.predict(past, future_known, origin, config)
