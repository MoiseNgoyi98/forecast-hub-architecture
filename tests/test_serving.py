"""Forecast service: catalogue, origin window, data rules, cache, and exactness.

The first part runs on in-memory ports and a synthetic panel. The second part
uses the stored models and the real panel (skipped when they are missing):
served forecasts must equal the golden master, and the sales after the
validation end must not reach any forecast.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.application.refit import PlannedRun, evaluation_plan
from src.application.serving import (
    BASELINE,
    NETWORK,
    NETWORK_MEAN,
    ForecastService,
    ModelNotServable,
    OriginOutOfRange,
    UnknownModel,
    UnknownSeries,
    catalogue,
)
from src.domain.evaluation import future_columns
from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.domain.ports import ModelStore, PanelSource
from src.infrastructure.config import load_config, load_feature_config
from src.infrastructure.model_configs import YamlConfigSource
from src.infrastructure.panel_store import ParquetPanelSource, panel_path
from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT, TEST_CONFIG_PATH
from tests.golden_master import golden_origins, read_fixture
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


@pytest.fixture
def ports() -> tuple[MemoryModels, MemoryPanels]:
    return MemoryModels(
        {"gru_B_refit_seed1": 100.0, "gru_B_refit_seed2": 200.0}
    ), MemoryPanels()


def service(ports, config=CONFIG, cache_size: int = 256) -> ForecastService:
    models, panels = ports
    return ForecastService(config, FEATURES, models, panels, PLAN, "gru_B", cache_size)


def test_catalogue_lists_baselines_seed_means_runs_and_refuses_lightgbm() -> None:
    entries = catalogue(PLAN, {"gru_B_refit_seed1", "gru_B_refit_seed2"})
    assert list(entries) == [
        "naive_lag7",
        "gru_B",
        "gru_B_refit_seed1",
        "gru_B_refit_seed2",
        "lgbm_B",
        "lgbm_B_refit_seed1",
    ]
    assert entries["naive_lag7"].kind == BASELINE
    assert entries["gru_B"].kind == NETWORK_MEAN
    assert entries["gru_B"].runs == ("gru_B_refit_seed1", "gru_B_refit_seed2")
    assert entries["gru_B_refit_seed1"].kind == NETWORK
    assert not entries["lgbm_B"].servable
    assert "no saved model" in entries["lgbm_B"].reason
    missing = catalogue(PLAN, {"gru_B_refit_seed1"})
    assert not missing["gru_B"].servable
    assert "gru_B_refit_seed2" in missing["gru_B"].reason


def test_the_lock_stays_closed_and_only_future_columns_come_after(ports) -> None:
    _, panels = ports
    service(ports, {**CONFIG, "allow_test": True})
    assert panels.loaded_with == [False]
    assert panels.known_calls == [(VAL_END, VAL_END + pd.Timedelta(days=HORIZON))]


def test_origin_window(ports) -> None:
    served = service(ports)
    assert served.status().last_origin == VAL_END
    first = served.status().first_origin
    served.forecast(1, "A", None, first)
    served.forecast(1, "A", None, VAL_END)
    for origin in (first - pd.Timedelta(days=1), VAL_END + pd.Timedelta(days=1)):
        with pytest.raises(OriginOutOfRange, match="origin must be between"):
            served.forecast(1, "A", None, origin)


def test_refusals(ports) -> None:
    served = service(ports)
    with pytest.raises(UnknownModel):
        served.forecast(1, "A", "prophet", VAL_END)
    with pytest.raises(UnknownSeries):
        served.forecast(9, "A", None, VAL_END)
    with pytest.raises(ModelNotServable, match="no saved model"):
        served.forecast(1, "A", "lgbm_B", VAL_END)


def test_seed_mean_single_runs_target_dates_and_in_sample(ports) -> None:
    served = service(ports)
    early = VAL_END - pd.Timedelta(days=HORIZON)
    mean = served.forecast(2, "B", "gru_B", early)
    one = served.forecast(2, "B", "gru_B_refit_seed1", early)
    assert mean.forecasts["y_pred"].tolist() == [150.0 + h for h in range(1, 15)]
    assert one.forecasts["y_pred"].tolist() == [100.0 + h for h in range(1, 15)]
    assert mean.forecasts["target_date"].iloc[0] == early + pd.Timedelta(days=1)
    assert mean.in_sample  # every target day is on or before the validation end
    assert not served.forecast(2, "B", "gru_B", VAL_END).in_sample
    assert not served.forecast(2, "B", "naive_lag7", early).in_sample
    assert served.forecast(2, "B", None, early).model == "gru_B"


def test_known_future_rows_fill_the_days_after_the_validation_end(ports) -> None:
    models, _ = ports
    served = service(ports)
    served.forecast(1, "A", "gru_B_refit_seed1", VAL_END)
    ((origin, future_known),) = models.models["gru_B_refit_seed1"].calls
    assert origin == VAL_END
    assert list(future_known.columns) == future_columns()
    assert future_known["date"].min() == VAL_END + pd.Timedelta(days=1)
    assert future_known["date"].max() == VAL_END + pd.Timedelta(days=HORIZON)
    assert len(future_known) == HORIZON * 2  # both series, every day


def test_an_origin_is_forecast_once_for_every_series(ports) -> None:
    models, _ = ports
    served = service(ports, cache_size=1)
    served.forecast(1, "A", "gru_B_refit_seed1", VAL_END)
    served.forecast(2, "B", "gru_B_refit_seed1", VAL_END)
    assert len(models.models["gru_B_refit_seed1"].calls) == 1
    earlier = VAL_END - pd.Timedelta(days=7)
    served.forecast(1, "A", "gru_B_refit_seed1", earlier)  # evicts VAL_END
    served.forecast(1, "A", "gru_B_refit_seed1", VAL_END)
    assert len(models.models["gru_B_refit_seed1"].calls) == 3


def test_served_models_cannot_be_fitted(ports) -> None:
    served = service(ports)
    # Behind the leakage guard, the wrapper's fit does nothing; the stored
    # model's fit would raise.
    served.forecasters["gru_B_refit_seed1"].model.fit(make_synthetic_panel(), CONFIG)


# Stored models and real panel

REAL_DATA = (
    all(
        (PROJECT_ROOT / "models" / f"gru_B_refit_seed{seed}" / "best.pt").exists()
        for seed in (42, 123, 2026)
    )
    and (PROJECT_ROOT / "data" / "processed" / "panel.parquet").exists()
)
real = pytest.mark.skipif(not REAL_DATA, reason="models/ or data/processed/ is missing")
GOLDEN_RUNS = ["gru_B_refit_seed42", "naive_lag7", "naive_lag364", "naive_mean4w"]


def real_service(panel_file=None) -> ForecastService:
    from src.infrastructure.torch.model_store import TorchModelStore

    config = load_config(BASE_CONFIG_PATH)
    return ForecastService(
        config,
        load_feature_config(),
        TorchModelStore(PROJECT_ROOT / "models"),
        ParquetPanelSource(panel_file),
        evaluation_plan(load_config(TEST_CONFIG_PATH), config, YamlConfigSource()),
        "gru_B",
    )


@pytest.fixture(scope="module")
def served() -> ForecastService:
    return real_service()


@real
def test_real_catalogue_and_status(served) -> None:
    status = served.status()
    assert status.networks_loaded == 9
    assert (status.first_origin, status.last_origin) == (
        pd.Timestamp("2014-03-11"),
        pd.Timestamp("2016-12-31"),
    )
    assert status.n_series == 50
    servable = {entry.name for entry in served.models() if entry.servable}
    assert {"gru_B", "transformer_B", "gru_A", *GOLDEN_RUNS} <= servable
    assert "lgbm_B" not in servable


@real
@pytest.mark.parametrize("run", GOLDEN_RUNS)
def test_served_forecasts_equal_the_golden_master(served, run: str) -> None:
    fixture = read_fixture(run)
    origins = golden_origins(load_config(BASE_CONFIG_PATH))
    assert sorted(fixture["origin_date"].unique()) == list(origins)
    for origin, rows in fixture.groupby("origin_date"):
        for (store, family), expected in rows.groupby(
            ["store_nbr", "family"], observed=True
        ):
            result = served.forecast(int(store), str(family), run, origin)
            expected = expected.sort_values("h")
            np.testing.assert_array_equal(
                result.forecasts["y_pred"].to_numpy(), expected["y_pred"].to_numpy()
            )
            assert (
                result.forecasts["target_date"].to_numpy()
                == expected["target_date"].to_numpy()
            ).all()


@real
def test_known_future_reads_only_future_columns_of_january() -> None:
    config = load_config(BASE_CONFIG_PATH)
    end = pd.Timestamp("2016-12-31")
    rows = ParquetPanelSource().known_future(config, end, end + pd.Timedelta(days=28))
    assert list(rows.columns) == future_columns()
    assert "sales" not in rows
    assert (rows["date"].min(), rows["date"].max()) == (
        pd.Timestamp("2017-01-01"),
        pd.Timestamp("2017-01-28"),
    )
    assert len(rows) == 28 * 50


@real
def test_inputs_at_the_validation_end(served) -> None:
    past, future_known = served.inputs(pd.Timestamp("2016-12-31"))
    assert past["date"].max() == pd.Timestamp("2016-12-31")
    assert list(future_known.columns) == future_columns()
    assert len(future_known) == 28 * 50
    ordered = future_known.sort_values(["date", "store_nbr", "family"], kind="stable")
    assert ordered.index.equals(future_known.index)


@real
@pytest.mark.slow
def test_sales_after_the_validation_end_never_reach_a_forecast(
    served, tmp_path
) -> None:
    config = load_config(BASE_CONFIG_PATH)
    panel = pd.read_parquet(panel_path(config))
    after = panel["date"] > pd.Timestamp("2016-12-31")
    panel.loc[after, "sales"] = panel.loc[after, "sales"] * 1000 + 7
    changed = tmp_path / "panel.parquet"
    panel.to_parquet(changed, index=False)
    other = real_service(changed)
    for model in ("gru_B", "transformer_B", "gru_A", "naive_mean4w"):
        for store, family in [(44, "GROCERY I"), (3, "DELI")]:
            for origin in ("2016-12-03", "2016-12-31"):
                np.testing.assert_array_equal(
                    other.forecast(store, family, model, origin).forecasts["y_pred"],
                    served.forecast(store, family, model, origin).forecasts["y_pred"],
                )
