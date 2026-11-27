"""Tests for the registry (src/domain/registry.py) and its two uses: models and baselines."""

from __future__ import annotations

import subprocess
import sys

import pytest

from src.domain.baselines import BASELINE_FAMILIES, baseline_model
from src.domain.registry import Registry
from src.infrastructure.model_configs import TRAINABLE_MODELS
from src.infrastructure.model_factory import MODELS, RegistryModelFactory
from src.infrastructure.paths import PROJECT_ROOT
from tests.synthetic import SYNTHETIC_CONFIG


def test_registered_builders_are_created_by_name() -> None:
    shapes: Registry[str] = Registry("shape")

    @shapes.register("square", "box")
    def square(side: int) -> str:
        return f"square {side}"

    assert shapes.names() == ["box", "square"]
    assert shapes.create("box", 3) == "square 3"


def test_a_name_is_registered_once() -> None:
    shapes: Registry[str] = Registry("shape")
    shapes.register("square")(lambda: "a")
    with pytest.raises(ValueError, match="already registered"):
        shapes.register("square")(lambda: "b")


def test_unknown_names_list_the_known_ones() -> None:
    shapes: Registry[str] = Registry("shape")
    shapes.register("square")(lambda: "a")
    with pytest.raises(
        ValueError, match=r"Unknown shape 'circle'; known: \['square'\]"
    ):
        shapes.create("circle")


def test_every_model_config_has_a_registered_model() -> None:
    assert MODELS.names() == TRAINABLE_MODELS


def test_the_factory_rejects_an_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown model 'arima'"):
        RegistryModelFactory().create({"model": {"name": "arima"}}, "B", "x", {})


def test_registering_the_models_loads_no_framework() -> None:
    """Builders and the composition root import PyTorch or LightGBM only when used.

    One OpenMP runtime per process: a LightGBM run imports both modules.
    """
    code = (
        "import sys; import src.infrastructure.model_factory; "
        "import src.interfaces.composition; "
        "print('torch' in sys.modules, 'lightgbm' in sys.modules)"
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert output == "False False"


def test_baselines_come_from_their_registered_families() -> None:
    assert BASELINE_FAMILIES.names() == ["seasonal_mean", "seasonal_naive"]
    names = ["naive_lag7", "naive_lag364", "naive_mean4w"]
    config = {**SYNTHETIC_CONFIG, "baselines": {"seasons": [7, 364], "mean_weeks": 4}}
    assert [baseline_model(name, config).name for name in names] == names
    with pytest.raises(ValueError, match="Unknown baseline 'naive_lag14'"):
        baseline_model("naive_lag14", config)
