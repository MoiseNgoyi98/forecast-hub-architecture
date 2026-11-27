"""Tests for the fit skeleton of the learned models (src/domain/learned.py)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.domain.learned import LearnedForecaster
from src.domain.periods import get_periods
from src.domain.ports import ResultStore
from tests.feature_fixtures import FEATURE_CONFIG, make_feature_panel
from tests.synthetic import SYNTHETIC_CONFIG
from tests.test_backtest import MemoryResultStore

EXTRA_LOOKBACK = 30


class RecordingModel(LearnedForecaster):
    """A learned model that records what the skeleton hands to its hooks."""

    name = "recording"

    def __init__(self, store: ResultStore) -> None:
        self.feature_config = FEATURE_CONFIG
        self.store = store
        self.calls: list[str] = []
        self.origins: pd.DatetimeIndex | None = None

    def origin_settings(self, config: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("origin_settings")
        return {**config, "lookback": config["lookback"] + EXTRA_LOOKBACK}

    def train(self, train_panel, origins, config) -> None:
        self.calls.append("train")
        self.origins = origins

    def training_summary(self) -> dict[str, Any]:
        self.calls.append("training_summary")
        return {"run_name": self.name, "epochs": 1}

    def summary_store(self, config: dict[str, Any]) -> ResultStore:
        return self.store

    def predict(self, past, future_known, origin, config) -> pd.DataFrame:
        raise NotImplementedError


def test_fit_runs_the_hooks_in_order_and_stores_the_summary() -> None:
    panel = make_feature_panel()
    train_end = get_periods(SYNTHETIC_CONFIG)["train"][1]
    store = MemoryResultStore()
    model = RecordingModel(store)
    model.fit(panel.loc[panel["date"] <= train_end], SYNTHETIC_CONFIG)

    assert model.calls == ["origin_settings", "train", "training_summary"]
    assert model.pipeline.fit_end == train_end
    # Every target date of a training origin stays within the fitted rows.
    horizon = SYNTHETIC_CONFIG["output_length"]
    assert model.origins.max() + pd.Timedelta(days=horizon) <= train_end
    stored = store.tables[("recording", "training", "_summary")]
    assert stored.iloc[0].to_dict() == {"run_name": "recording", "epochs": 1}


def test_origin_settings_move_the_first_origin() -> None:
    panel = make_feature_panel()
    train_end = get_periods(SYNTHETIC_CONFIG)["train"][1]
    fit_rows = panel.loc[panel["date"] <= train_end]
    wider = RecordingModel(MemoryResultStore())
    wider.fit(fit_rows, SYNTHETIC_CONFIG)

    class DefaultOrigins(RecordingModel):
        def origin_settings(self, config: dict[str, Any]) -> dict[str, Any]:
            return config

    default = DefaultOrigins(MemoryResultStore())
    default.fit(fit_rows, SYNTHETIC_CONFIG)
    assert wider.origins[0] - default.origins[0] == pd.Timedelta(days=EXTRA_LOOKBACK)
