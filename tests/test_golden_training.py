"""Training golden master: training and panel building must not change.

Fixtures in tests/golden/ (``training_*``, ``panel_build.parquet``), built by
``python -m tests.golden_training write``; see tests/golden/README.md. Seeded
training on the CPU is bit-reproducible, so every value is compared exactly.
The training data are synthetic and need neither data/ nor models/; the
panel rebuilt from the real raw files needs data/raw/ and data/processed/ and is
skipped without them.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tests.golden_training import (
    FORECASTS_FILE,
    HISTORY_FILE,
    PANEL_FILE,
    SCENARIOS,
    SUMMARY_FILE,
    build_real_panel,
    build_synthetic_panel,
    real_panel_inputs_exist,
    stored_panel,
    train_scenario,
)


@pytest.fixture(scope="module")
def recorded_summaries() -> dict:
    return json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_training_matches_the_golden_master(
    scenario, recorded_summaries, tmp_path
) -> None:
    run = train_scenario(scenario, tmp_path)
    assert run["summary"] == recorded_summaries[scenario]
    for produced, path in (
        (run["history"], HISTORY_FILE),
        (run["forecasts"], FORECASTS_FILE),
    ):
        recorded = pd.read_parquet(path)
        recorded = recorded.loc[recorded["scenario"] == scenario].reset_index(drop=True)
        assert_frame_equal(produced.reset_index(drop=True), recorded, check_exact=True)


def test_early_stopping_scenarios_stop_early_and_lower_the_rate(
    recorded_summaries,
) -> None:
    """The fixtures exercise both branches of the loop that later changes must keep."""
    history = pd.read_parquet(HISTORY_FILE)
    for scenario, (_, early_stopping) in SCENARIOS.items():
        runs = history.loc[history["scenario"] == scenario]
        summary = recorded_summaries[scenario]
        if early_stopping:
            assert summary["epochs"] > summary["best_epoch"]
            assert runs["lr"].nunique() > 1
        else:
            assert summary["epochs"] == summary["best_epoch"]


def test_panel_build_matches_the_golden_master() -> None:
    assert_frame_equal(
        build_synthetic_panel(), pd.read_parquet(PANEL_FILE), check_exact=True
    )


@pytest.mark.skipif(
    not real_panel_inputs_exist(),
    reason="data/raw/ (Kaggle files) or data/processed/panel.parquet is missing",
)
def test_real_panel_rebuilds_the_stored_panel() -> None:
    """The current code turns data/raw/ into exactly data/processed/panel.parquet."""
    assert_frame_equal(build_real_panel(), stored_panel(), check_exact=True)
