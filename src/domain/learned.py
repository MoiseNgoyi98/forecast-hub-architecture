"""Skeleton of ``fit`` shared by every model that learns from the panel (Template Method).

Both learned models fit the same way: the feature pipeline is fitted on the
rows up to the fit end (principle P3), the training origins leave room for the
look-back and the longest lag, the model trains on them, and a one-row
training summary is stored. Only the training itself, the room the model's
own features need before an origin, and the summary differ; they are hooks.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import pandas as pd

from src.domain.features import FeaturePipeline, max_lag_days
from src.domain.forecaster import Forecaster
from src.domain.periods import training_origins
from src.domain.ports import ResultStore


class LearnedForecaster(Forecaster):
    """A forecaster with a fitted feature pipeline and a training step.

    Subclasses set ``feature_config`` and ``name``, and implement :meth:`train`,
    :meth:`training_summary` and :meth:`summary_store`.
    """

    feature_config: dict[str, Any]
    pipeline: FeaturePipeline | None = None

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        fit_end = train_panel["date"].max()
        self.pipeline = FeaturePipeline.fit(
            train_panel, config, self.feature_config, fit_end
        )
        max_lag = max_lag_days(self.feature_config, config["panel"]["closed_days"])
        origins = training_origins(
            train_panel["date"].min(), self.origin_settings(config), max_lag, fit_end
        )
        self.train(train_panel, origins, config)
        self.summary_store(config).save_training_summary(
            self.name, self.training_summary()
        )

    def origin_settings(self, config: dict[str, Any]) -> dict[str, Any]:
        """Configuration that places the training origins; the base one by default."""
        return config

    @abstractmethod
    def train(
        self,
        train_panel: pd.DataFrame,
        origins: pd.DatetimeIndex,
        config: dict[str, Any],
    ) -> None:
        """Train on ``origins`` once the feature pipeline is fitted."""

    @abstractmethod
    def training_summary(self) -> dict[str, Any]:
        """One row describing the training (size, epochs, best epoch, seconds)."""

    @abstractmethod
    def summary_store(self, config: dict[str, Any]) -> ResultStore:
        """Where the training summary is stored."""
