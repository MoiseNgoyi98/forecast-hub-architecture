"""An experiment: one fully specified run of a model.

The settings of a run come from several places (the model's configuration,
the overrides of a tuning grid, the frozen selection, a fixed training length
for the final refit, the seed of a stability run). They are assembled by
``src/application/experiments.py``; the result is an :class:`Experiment`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

LIGHTGBM = "lgbm"
# Without early stopping, this setting fixes how long a model trains: boosting
# rounds for LightGBM, epochs for the networks.
TRAINING_LENGTH_SETTINGS = {LIGHTGBM: "model.num_boost_round"}
DEFAULT_TRAINING_LENGTH_SETTING = "training.max_epochs"


@dataclass(frozen=True)
class Experiment:
    """One run: model settings, feature group, configuration with its seed, name."""

    run_name: str
    model: str
    group: str
    model_config: dict[str, Any]
    config: dict[str, Any]


@dataclass(frozen=True)
class TrainingRun:
    """A request to train and score one run in its own process.

    ``results_dir`` is the results root of the run, given relative to the
    project root as the ``--results-dir`` option takes it; ``None`` keeps the
    main results. ``official`` refuses the run unless the sources are committed.
    """

    model: str
    group: str
    seed: int
    run_name: str
    overrides: dict[str, Any] = field(default_factory=dict)
    results_dir: str | None = None
    official: bool = True


def run_name_for(model: str, group: str, seed: int | None = None) -> str:
    """``{model}_{group}``, with ``_seed{seed}`` for the stability runs."""
    name = f"{model}_{group}"
    return name if seed is None else f"{name}_seed{seed}"


def training_length_setting(model: str) -> str:
    """Dotted path of the setting that fixes the training length of ``model``."""
    return TRAINING_LENGTH_SETTINGS.get(model, DEFAULT_TRAINING_LENGTH_SETTING)
