"""Open/Closed: a new model is one new class and one registration.

The example model (tests/examples/drift_model.py) changes no existing file.
Importing it registers it; the model factory then builds it from a
configuration, and the evaluation harness scores it like every other model.
The registry is restored after each test, and the product's own registry is
checked in a fresh interpreter: the example never reaches it.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.application.backtest import run_backtest
from src.domain.baselines import SeasonalNaive
from src.infrastructure.model_factory import MODELS, RegistryModelFactory
from src.infrastructure.paths import PROJECT_ROOT
from tests.memory_ports import MemoryResultStore, MemoryRunRegistry
from tests.synthetic import SYNTHETIC_CONFIG, make_synthetic_panel

EXAMPLE = "tests.examples.drift_model"
PRODUCT_MODELS = ["gru", "lgbm", "transformer"]
DRIFT_CONFIG = {"model": {"name": "drift", "trend_days": 14}}


@pytest.fixture
def example(monkeypatch):
    """The example module, imported into a copy of the registry."""
    monkeypatch.setattr(MODELS, "_builders", dict(MODELS._builders))
    monkeypatch.delitem(sys.modules, EXAMPLE, raising=False)
    yield importlib.import_module(EXAMPLE)
    sys.modules.pop(EXAMPLE, None)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    synthetic = make_synthetic_panel()
    # Random calendar closures would make the weekly look-back meaningless.
    synthetic["is_closed_calendar"] = 0
    return synthetic


def test_importing_the_module_registers_the_model(example) -> None:
    assert "drift" in MODELS.names()
    forecaster = RegistryModelFactory().create(DRIFT_CONFIG, "B", "drift_B", {})
    assert isinstance(forecaster, example.DriftForecaster)
    assert forecaster.trend_days == 14


def test_the_harness_scores_the_new_model(example, panel) -> None:
    forecaster = RegistryModelFactory().create(DRIFT_CONFIG, "B", "drift_B", {})
    results, registry = MemoryResultStore(), MemoryRunRegistry()
    result = run_backtest(forecaster, panel, "val", SYNTHETIC_CONFIG, results, registry)

    assert [row["run_name"] for row in registry.registered] == ["drift"]
    assert results.has_metrics("drift", "val")
    assert list(result.metrics["h"]) == SYNTHETIC_CONFIG["horizons"]
    assert result.metrics["wape"].notna().all()

    # With the trend removed the forecasts are the seasonal naive's (sales are
    # float32, so to its precision).
    naive = run_backtest(
        SeasonalNaive(7), panel, "val", SYNTHETIC_CONFIG, results, registry
    )
    keys = ["origin_date", "store_nbr", "family", "h"]
    drift = result.predictions.sort_values(keys).reset_index(drop=True)
    expected = naive.predictions.sort_values(keys).reset_index(drop=True)
    days_back = 7 * np.ceil(drift["h"] / 7)
    trend = drift.apply(
        lambda row: forecaster.daily_trend[(row["store_nbr"], row["family"])], axis=1
    )
    np.testing.assert_allclose(
        drift["y_pred"] - trend * days_back, expected["y_pred"], rtol=1e-6
    )


def test_the_product_registry_is_unchanged() -> None:
    code = (
        "import src.interfaces.cli, src.interfaces.composition\n"
        "from src.infrastructure.model_factory import MODELS\n"
        "print(','.join(MODELS.names()))"
    )
    names = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert names.split(",") == PRODUCT_MODELS
    assert "drift" not in MODELS.names()
