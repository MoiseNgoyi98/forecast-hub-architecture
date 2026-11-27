"""Tests for the pre-registered selection rules (src/application/analysis/selection.py)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.application.analysis.selection import (
    aggregate_over_seeds,
    config_label,
    grid_configurations,
    main_model,
    select_configuration,
    selection_score,
)
from src.domain.configuration import apply_overrides
from src.infrastructure.config import load_config
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.torch.neural import MODEL_BUILDERS

TUNING = load_config(PROJECT_ROOT / "configs" / "tuning.yaml")


def test_grid_has_six_configurations_per_model_in_fixed_order() -> None:
    grid = grid_configurations(
        {"model.hidden_size": [32, 64, 128], "training.lr": [1, 3]}
    )
    assert len(grid) == 6
    assert grid[0] == {"model.hidden_size": 32, "training.lr": 1}
    assert grid[1] == {"model.hidden_size": 32, "training.lr": 3}
    for model, model_grid in TUNING["grids"].items():
        assert len(grid_configurations(model_grid)) == 6, model


def test_every_grid_value_is_a_valid_override() -> None:
    """Each grid path exists in the model config (a typo would fail here, not mid-run)."""
    for model, model_grid in TUNING["grids"].items():
        config = load_config(PROJECT_ROOT / "configs" / "models" / f"{model}.yaml")
        for overrides in grid_configurations(model_grid):
            apply_overrides(config, overrides)


def test_neural_grid_stays_in_the_recommended_ranges() -> None:
    for model in MODEL_BUILDERS:
        for overrides in grid_configurations(TUNING["grids"][model]):
            for path, value in overrides.items():
                if path.endswith(("hidden_size", "d_model")):
                    assert 32 <= value <= 128
                if path.endswith("num_layers"):
                    assert 1 <= value <= 3


def test_config_label() -> None:
    label = config_label({"model.hidden_size": 32, "training.learning_rate": 0.001})
    assert label == "hidden_size=32, learning_rate=0.001"


def test_selection_score_is_the_mean_over_the_horizons() -> None:
    metrics = pd.DataFrame({"h": [7, 14, 28], "wape": [0.10, 0.12, 0.14]})
    assert selection_score(metrics, [7, 14, 28]) == pytest.approx(0.12)
    with pytest.raises(ValueError, match="missing"):
        selection_score(metrics, [7, 21])


def test_ties_go_to_the_smaller_model() -> None:
    grid = pd.DataFrame(
        {
            "config": ["big", "small", "worse"],
            "selection_score": [0.1100, 0.1108, 0.1150],
            "n_parameters": [100_000, 20_000, 5_000],
        }
    )
    assert select_configuration(grid, 0.001)["config"] == "small"  # 0.0008 apart: tied
    assert select_configuration(grid, 0.0005)["config"] == "big"  # not tied


def test_aggregate_over_seeds() -> None:
    tables = [
        pd.DataFrame({"h": [7, 14], "wape": [0.10, 0.20]}),
        pd.DataFrame({"h": [7, 14], "wape": [0.12, 0.22]}),
        pd.DataFrame({"h": [7, 14], "wape": [0.14, 0.24]}),
    ]
    stats = aggregate_over_seeds(tables, ["wape"]).set_index("h")
    assert stats.loc[7, "wape_mean"] == pytest.approx(0.12)
    assert stats.loc[7, "wape_std"] == pytest.approx(
        0.02
    )  # sample std of 0.10, 0.12, 0.14
    assert stats.loc[14, "wape_min"] == pytest.approx(0.20)
    assert stats.loc[14, "wape_max"] == pytest.approx(0.24)


def test_main_model_keeps_the_simpler_model_within_the_seed_spread() -> None:
    scores = {"gru": [0.115, 0.117, 0.113], "transformer": [0.114, 0.118, 0.110]}
    winner, reason = main_model(scores, ["gru", "transformer"])
    assert winner == "gru" and "smaller than the seed spread" in reason


def test_main_model_takes_the_lower_score_beyond_the_spread() -> None:
    scores = {"gru": [0.120, 0.121, 0.119], "transformer": [0.110, 0.111, 0.109]}
    winner, reason = main_model(scores, ["gru", "transformer"])
    assert winner == "transformer" and "larger than the seed spread" in reason
    assert not math.isnan(float(reason.split("gap ")[1].split(",")[0]))
