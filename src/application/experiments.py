"""Builder of experiments: one place that assembles the settings of a run.

A run's model settings combine the model's configuration, the frozen
selection, the overrides of a tuning grid and, for the final refit, a fixed
training length; its configuration carries the run's seed. Every use case and
script that starts a run assembles it here, from a :class:`ConfigSource`.
"""

from __future__ import annotations

from typing import Any

from src.domain.configuration import apply_overrides
from src.domain.experiment import Experiment, run_name_for, training_length_setting
from src.domain.ports import ConfigSource


class ExperimentBuilder:
    """Assembles an :class:`Experiment` for one model, step by step.

    The overrides are applied once, in this order: the frozen selection
    (:meth:`frozen`), the explicit overrides (:meth:`overrides`), then the
    training length (:meth:`training_length`).

    Args:
        configs: Where the model settings come from.
        model: Model name (a file of configs/models/).
    """

    def __init__(self, configs: ConfigSource, model: str) -> None:
        self._configs = configs
        self._model = model
        self._group: str | None = None
        self._base: dict[str, Any] | None = None
        self._seed: int | None = None
        self._frozen = False
        self._overrides: dict[str, Any] = {}
        self._epochs: int | None = None
        self._run_name: str | None = None

    def group(self, group: str) -> ExperimentBuilder:
        """Feature group (A, B, C or an ablation variant)."""
        self._group = group
        return self

    def base(self, config: dict[str, Any]) -> ExperimentBuilder:
        """The base configuration (periods, horizons, seed)."""
        self._base = config
        return self

    def seed(self, seed: int | None) -> ExperimentBuilder:
        """Seed of the run; ``None`` keeps the seed of the base configuration."""
        self._seed = seed
        return self

    def frozen(self) -> ExperimentBuilder:
        """Use the settings frozen after the validation search."""
        self._frozen = True
        return self

    def overrides(self, overrides: dict[str, Any]) -> ExperimentBuilder:
        """Dotted-path settings to replace (a point of a tuning grid)."""
        self._overrides = dict(overrides)
        return self

    def training_length(self, epochs: int) -> ExperimentBuilder:
        """Train exactly ``epochs`` epochs (boosting rounds for LightGBM): the final refit."""
        self._epochs = epochs
        return self

    def named(self, run_name: str | None) -> ExperimentBuilder:
        """Name of the run; ``None`` keeps ``{model}_{group}`` (+ ``_seed{seed}``)."""
        self._run_name = run_name
        return self

    def model_settings(self) -> dict[str, Any]:
        """The model settings with every override of the builder applied."""
        overrides: dict[str, Any] = {}
        if self._frozen:
            overrides.update(self._configs.frozen_overrides(self._model))
        overrides.update(self._overrides)
        if self._epochs is not None:
            overrides[training_length_setting(self._model)] = self._epochs
        return apply_overrides(self._configs.model_config(self._model), overrides)

    def build(self) -> Experiment:
        """The experiment.

        Raises:
            ValueError: without a feature group or a base configuration.
        """
        if self._group is None or self._base is None:
            raise ValueError(
                "An experiment needs a feature group and a base configuration."
            )
        config = (
            self._base if self._seed is None else {**self._base, "seed": self._seed}
        )
        return Experiment(
            run_name=self._run_name
            or run_name_for(self._model, self._group, self._seed),
            model=self._model,
            group=self._group,
            model_config=self.model_settings(),
            config=config,
        )
