"""Tests for the experiment builder (src/application/experiments.py)."""

from __future__ import annotations

import pytest

from src.application.experiments import ExperimentBuilder
from src.domain.configuration import apply_overrides
from src.domain.experiment import training_length_setting
from src.infrastructure.model_configs import (
    YamlConfigSource,
    frozen_overrides,
    load_model_config,
)
from tests.synthetic import SYNTHETIC_CONFIG

CONFIGS = YamlConfigSource()


@pytest.mark.parametrize("model", ["gru", "transformer", "lgbm"])
def test_refit_settings_are_the_frozen_settings_with_a_fixed_length(model) -> None:
    """Same settings as the refit assembled them by hand before the builder."""
    by_hand = apply_overrides(
        load_model_config(model),
        {**frozen_overrides(model), training_length_setting(model): 123},
    )
    built = ExperimentBuilder(CONFIGS, model).frozen().training_length(123)
    assert built.model_settings() == by_hand


def test_training_length_setting_depends_on_the_model() -> None:
    assert training_length_setting("lgbm") == "model.num_boost_round"
    assert training_length_setting("gru") == "training.max_epochs"


def test_explicit_overrides_come_after_the_frozen_selection() -> None:
    frozen = frozen_overrides("gru")
    path = next(iter(frozen))
    settings = (
        ExperimentBuilder(CONFIGS, "gru").frozen().overrides({path: 7}).model_settings()
    )
    section, key = path.split(".")
    assert settings[section][key] == 7


def test_seed_and_default_run_name() -> None:
    experiment = (
        ExperimentBuilder(CONFIGS, "gru")
        .group("B")
        .base(SYNTHETIC_CONFIG)
        .seed(123)
        .build()
    )
    assert experiment.run_name == "gru_B_seed123"
    assert experiment.config["seed"] == 123
    assert SYNTHETIC_CONFIG["seed"] != 123  # the base configuration is untouched


def test_without_a_seed_the_base_configuration_is_kept() -> None:
    experiment = (
        ExperimentBuilder(CONFIGS, "lgbm")
        .group("B")
        .base(SYNTHETIC_CONFIG)
        .named("custom")
        .build()
    )
    assert experiment.run_name == "custom"
    assert experiment.config is SYNTHETIC_CONFIG


def test_an_experiment_needs_a_group_and_a_base_configuration() -> None:
    with pytest.raises(ValueError, match="feature group and a base configuration"):
        ExperimentBuilder(CONFIGS, "gru").base(SYNTHETIC_CONFIG).build()
