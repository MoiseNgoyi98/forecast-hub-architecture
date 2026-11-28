"""In-memory ports and a synthetic configuration for the forecast service and the API."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.application.refit import PlannedRun
from src.application.serving import ForecastService
from src.domain.evaluation import future_columns
from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.domain.ports import ModelStore, PanelSource
from tests.synthetic import SYNTHETIC_CONFIG, make_synthetic_panel

CONFIG = {**SYNTHETIC_CONFIG, "baselines": {"seasons": [7, 364], "mean_weeks": 4}}
FEATURES = {"lag_days": 7, "lag_fallback_step_days": 7}  # 21 days of history
VAL_END = pd.Timestamp(CONFIG["periods"]["val"][1])
HORIZON = CONFIG["output_length"]
PLAN = [
    PlannedRun("naive_lag7", "naive_lag7", 0),
    PlannedRun("gru_B_refit_seed1", "gru", 1, "B", 5),
    PlannedRun("gru_B_refit_seed2", "gru", 2, "B", 5),
    PlannedRun("lgbm_B_refit_seed1", "lgbm", 1, "B", 80),
]


class FixedForecaster(Forecaster):
    """y_pred = offset + h for every series; records what it receives."""

    def __init__(self, name: str, offset: float) -> None:
        self.name = name
        self.offset = offset
        self.calls: list[tuple[pd.Timestamp, pd.DataFrame]] = []

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        raise AssertionError("the service never fits a model")

    def predict(self, past, future_known, origin, config) -> pd.DataFrame:
        self.calls.append((origin, future_known))
        series = past[["store_nbr", "family"]].drop_duplicates()
        rows = [
            (int(store), str(family), h, self.offset + h)
            for store, family in series.itertuples(index=False)
            for h in range(1, config["output_length"] + 1)
        ]
        return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


class MemoryModels(ModelStore):
    def __init__(self, names: dict[str, float]) -> None:
        self.models = {
            name: FixedForecaster(name, offset) for name, offset in names.items()
        }

    def run_names(self) -> list[str]:
        return sorted(self.models)

    def load(self, run_name: str) -> Forecaster:
        return self.models[run_name]


class MemoryPanels(PanelSource):
    """The synthetic panel; records how it is read."""

    def __init__(self) -> None:
        self.full = make_synthetic_panel()
        self.loaded_with: list[bool] = []
        self.known_calls: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def load(self, config: dict[str, Any]) -> pd.DataFrame:
        self.loaded_with.append(config["allow_test"])
        if config["allow_test"]:
            return self.full
        return self.full.loc[self.full["date"] <= VAL_END].reset_index(drop=True)

    def save(self, panel, config) -> None:
        raise AssertionError("the service never writes the panel")

    def known_future(self, config, after, until) -> pd.DataFrame:
        self.known_calls.append((after, until))
        rows = self.full.loc[(self.full["date"] > after) & (self.full["date"] <= until)]
        return rows[future_columns()].reset_index(drop=True)


def memory_ports() -> tuple[MemoryModels, MemoryPanels]:
    return (
        MemoryModels({"gru_B_refit_seed1": 100.0, "gru_B_refit_seed2": 200.0}),
        MemoryPanels(),
    )


def memory_service(ports=None, config=CONFIG, cache_size: int = 256) -> ForecastService:
    models, panels = ports or memory_ports()
    return ForecastService(config, FEATURES, models, panels, PLAN, "gru_B", cache_size)
