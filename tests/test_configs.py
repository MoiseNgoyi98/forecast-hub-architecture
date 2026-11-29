"""Every model config stays within the recommended setup for compact neural models.

Recommended setup: 1-3 recurrent, convolutional or attention blocks with
hidden size 32-128, batch size 32-128, and a compact model (budget: fewer
than 200,000 parameters). A deviation must be justified in docs/forecasting/decisions.md
and reflected here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.infrastructure.config import load_config
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.torch.dims import ModelDims
from src.infrastructure.torch.neural import MODEL_BUILDERS


def neural_configs(directory: Path) -> list[Path]:
    """Neural model configs only; the LightGBM reference has no blocks or batches."""
    return sorted(
        path
        for path in directory.glob("*.yaml")
        if load_config(path)["model"]["name"] in MODEL_BUILDERS
    )


MODEL_CONFIGS = neural_configs(PROJECT_ROOT / "configs" / "models")
# The frozen settings used for the refit and the test evaluation.
FINAL_CONFIGS = neural_configs(PROJECT_ROOT / "configs" / "final")
CHECKED_CONFIGS = MODEL_CONFIGS + FINAL_CONFIGS
BATCH_RANGE = (32, 128)
HIDDEN_RANGE = (32, 128)
BLOCK_RANGE = (1, 3)
HEAD_RANGE = (2, 4)
MAX_PARAMETERS = 200_000
# Largest inputs of any feature group (group C: 22 past, 18 future features) and
# generous static cardinalities, so the parameter check is an upper bound.
LARGEST_DIMS = ModelDims(
    lookback=56, horizon=28, n_past=22, n_future=18, cardinalities=(10, 5, 5, 17)
)

HIDDEN_KEYS = (
    "hidden_size",
    "channels",
    "d_model",
    "decoder_hidden",
    "feedforward_dim",
)
BLOCK_KEYS = ("num_layers",)


def in_range(value: int, bounds: tuple[int, int]) -> bool:
    return bounds[0] <= value <= bounds[1]


def hidden_sizes(model: dict) -> list[int]:
    sizes = [model[key] for key in HIDDEN_KEYS if key in model]
    return sizes + list(model.get("hidden_sizes", []))


def block_counts(model: dict) -> list[int]:
    counts = [model[key] for key in BLOCK_KEYS if key in model]
    if "hidden_sizes" in model:
        counts.append(len(model["hidden_sizes"]))
    if "block_dilations" in model:  # one residual block per dilation pair
        counts.append(len(model["block_dilations"]))
    return counts


def config_id(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


def test_every_registered_model_has_a_config() -> None:
    assert {path.stem for path in MODEL_CONFIGS} == set(MODEL_BUILDERS)


def test_final_neural_models_are_checked() -> None:
    # An empty glob would make the parametrised checks below pass vacuously.
    assert {path.stem for path in FINAL_CONFIGS} == {"gru", "transformer"}


@pytest.mark.parametrize("path", CHECKED_CONFIGS, ids=config_id)
def test_model_config_ranges(path: Path) -> None:
    config = load_config(path)
    model, training = config["model"], config["training"]
    assert in_range(training["batch_size"], BATCH_RANGE)
    sizes, blocks = hidden_sizes(model), block_counts(model)
    assert sizes and blocks, "the test does not recognise this model's size keys"
    assert all(in_range(size, HIDDEN_RANGE) for size in sizes), sizes
    assert all(in_range(count, BLOCK_RANGE) for count in blocks), blocks
    if "num_heads" in model:
        assert in_range(model["num_heads"], HEAD_RANGE)


@pytest.mark.parametrize("path", CHECKED_CONFIGS, ids=config_id)
def test_parameter_budget(path: Path) -> None:
    model_config = load_config(path)["model"]
    network = MODEL_BUILDERS[model_config["name"]](model_config, LARGEST_DIMS)
    assert sum(p.numel() for p in network.parameters()) < MAX_PARAMETERS
