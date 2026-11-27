"""Tests for src/utils (seeding and config loading)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.domain.configuration import apply_overrides, config_hash
from src.infrastructure.config import load_config, parse_override
from src.infrastructure.torch.seed import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _draw() -> tuple[float, np.ndarray, torch.Tensor]:
    """Draw one sample from each seeded generator."""
    return random.random(), np.random.rand(5), torch.rand(5)


def test_set_seed_is_reproducible() -> None:
    """Two draws after seeding with the same value must be identical."""
    set_seed(42)
    first = _draw()
    set_seed(42)
    second = _draw()

    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    assert torch.equal(first[2], second[2])


def test_load_config_reads_base_yaml() -> None:
    """load_config must parse configs/base.yaml with the agreed horizons."""
    config = load_config(PROJECT_ROOT / "configs" / "base.yaml")

    assert config["horizons"] == [7, 14, 28]
    assert config["seed"] == 42
    assert config["allow_test"] is False


def test_config_hash_is_stable_and_order_independent() -> None:
    first = {"seed": 42, "periods": {"val": ["2016-04-01", "2016-12-31"]}}
    reordered = {"periods": {"val": ["2016-04-01", "2016-12-31"]}, "seed": 42}
    assert config_hash(first) == config_hash(reordered)
    assert len(config_hash(first)) == 12
    assert config_hash(first) != config_hash({**first, "seed": 43})


def test_apply_overrides_replaces_nested_values_without_mutating() -> None:
    config = {"model": {"hidden_size": 64, "params": {"num_leaves": 63}}, "seed": 1}
    updated = apply_overrides(
        config, {"model.hidden_size": 32, "model.params.num_leaves": 31}
    )
    assert updated["model"]["hidden_size"] == 32
    assert updated["model"]["params"]["num_leaves"] == 31
    assert config["model"]["hidden_size"] == 64  # the original is untouched


def test_apply_overrides_rejects_unknown_paths() -> None:
    with pytest.raises(KeyError, match="model.hiden_size"):
        apply_overrides({"model": {"hidden_size": 64}}, {"model.hiden_size": 32})
    with pytest.raises(KeyError, match="training.lr"):
        apply_overrides({"model": {}}, {"training.lr": 0.1})


def test_parse_override_reads_yaml_values() -> None:
    assert parse_override("training.learning_rate=3.0e-3") == (
        "training.learning_rate",
        0.003,
    )
    assert parse_override("model.num_layers=2") == ("model.num_layers", 2)
    with pytest.raises(ValueError, match="section.key=value"):
        parse_override("model.num_layers")
