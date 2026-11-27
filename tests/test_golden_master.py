"""Golden master: the current forecasts and validation scores must not change.

Forecasts at ten fixed validation origins are compared exactly with the
fixtures of tests/golden/ (built by ``python -m tests.golden_master write``,
see tests/golden/README.md). Validation scores recomputed through the harness
are compared with the stored tables of results/metrics/.

The saved networks are evaluated on the CPU, where repeated runs give
bit-identical forecasts. Their stored scores were computed on the MPS GPU;
float32 kernels of the two devices differ by up to 1.8e-7 relative per
forecast (about one float32 rounding step), which moves the stored scores
by at most 4.9e-8 relative. ``NEURAL_SCORE_RTOL`` allows 20 times that.

These tests need the panel (data/processed/) and the saved models (models/),
which are not under version control; they are skipped without them.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.application.refit import baseline_model
from src.infrastructure.panel_store import load_panel, panel_path
from src.infrastructure.paths import PROJECT_ROOT
from tests.golden_master import (
    BASELINES,
    LIGHTGBM_FORECASTS,
    LIGHTGBM_RUN,
    N_ORIGINS,
    NEURAL_RUNS,
    base_config,
    fixture_path,
    forecast_at_origins,
    golden_origins,
    lightgbm_in_subprocess,
    read_fixture,
    score_differences,
    score_period,
)

NEURAL_SCORE_RTOL = 1e-6
# Runs whose validation scores are stored (the refit was scored on test only).
SCORED_NEURAL_RUNS = ("gru_B", "transformer_B")

CONFIG = base_config()
pytestmark = pytest.mark.skipif(
    not panel_path(CONFIG).exists(),
    reason="the panel is not built (data/processed/panel.parquet)",
)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return load_panel(CONFIG)


@pytest.fixture(scope="module")
def origins() -> pd.DatetimeIndex:
    return golden_origins(CONFIG)


def saved_run(run_name: str):
    """A saved network, or a skip when models/ is not available."""
    golden_neural = pytest.importorskip("tests.golden_neural")
    run_dir = golden_neural.MODELS_DIR / run_name
    if not (run_dir / "best.pt").exists():
        pytest.skip(f"no saved model in {run_dir}")
    return golden_neural.load_saved_run(run_dir)


def test_golden_origins_are_fixed(origins) -> None:
    assert len(origins) == N_ORIGINS
    for run_name in (*BASELINES, *NEURAL_RUNS):
        stored = pd.DatetimeIndex(read_fixture(run_name)["origin_date"].unique())
        assert stored.equals(origins), run_name


@pytest.mark.parametrize("name", BASELINES)
def test_baseline_forecasts_match_the_golden_master(name, panel, origins) -> None:
    forecasts = forecast_at_origins(
        baseline_model(name, CONFIG), panel, origins, CONFIG
    )
    assert_frame_equal(forecasts, read_fixture(name), check_exact=True)


@pytest.mark.parametrize("run_name", NEURAL_RUNS)
def test_saved_network_forecasts_match_the_golden_master(
    run_name, panel, origins
) -> None:
    forecasts = forecast_at_origins(saved_run(run_name), panel, origins, CONFIG)
    assert_frame_equal(forecasts, read_fixture(run_name), check_exact=True)


@pytest.mark.parametrize("run_name", NEURAL_RUNS)
def test_saved_networks_are_the_registered_runs(run_name) -> None:
    registry = pd.read_csv(
        PROJECT_ROOT / CONFIG["paths"]["results"] / "runs" / "runs.csv"
    )
    registered = set(registry.loc[registry["run_name"] == run_name, "config_hash"])
    assert saved_run(run_name).config_hash in registered


@pytest.mark.parametrize("name", BASELINES)
def test_baseline_scores_match_the_stored_results(name, panel, tmp_path) -> None:
    result = score_period(baseline_model(name, CONFIG), panel, CONFIG, tmp_path)
    differences = score_differences(result, name, CONFIG)
    assert max(differences.values()) == 0.0, differences


@pytest.mark.parametrize("run_name", SCORED_NEURAL_RUNS)
def test_saved_network_scores_match_the_stored_results(
    run_name, panel, tmp_path
) -> None:
    result = score_period(saved_run(run_name), panel, CONFIG, tmp_path)
    differences = score_differences(result, run_name, CONFIG)
    assert max(differences.values()) <= NEURAL_SCORE_RTOL, differences


@pytest.mark.slow
def test_lightgbm_fit_matches_the_golden_master(tmp_path) -> None:
    if not fixture_path(LIGHTGBM_RUN).exists():
        pytest.skip("no LightGBM golden fixture")
    report = lightgbm_in_subprocess(tmp_path, fits=1)
    assert not report["torch_loaded"]
    forecasts = pd.read_parquet(tmp_path / "fit1" / LIGHTGBM_FORECASTS)
    assert_frame_equal(forecasts, read_fixture(LIGHTGBM_RUN), check_exact=True)
    differences = report["fits"][0]["score_differences"]
    assert max(differences.values()) == 0.0, differences
