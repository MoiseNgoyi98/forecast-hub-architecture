"""Files of one trained network under ``{models}/{run_name}/``.

``config.yaml`` (run name, feature group, model, feature and base settings),
``scalers/`` (the fitted feature pipeline) and ``best.pt`` (the weights). The
layout is defined here only; the neural adapter writes it, the model store
reads it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.domain.features import FeaturePipeline
from src.infrastructure.feature_store import load_pipeline, save_pipeline


@dataclass(frozen=True)
class RunFiles:
    """Paths of the files of one saved run."""

    directory: Path

    @property
    def config(self) -> Path:
        return self.directory / "config.yaml"

    @property
    def scalers(self) -> Path:
        return self.directory / "scalers"

    @property
    def checkpoint(self) -> Path:
        return self.directory / "best.pt"


def save_settings(
    files: RunFiles, run_config: dict[str, Any], pipeline: FeaturePipeline
) -> None:
    """The run's settings and fitted scalers, next to its checkpoint."""
    files.directory.mkdir(parents=True, exist_ok=True)
    files.config.write_text(yaml.safe_dump(run_config, sort_keys=False))
    save_pipeline(pipeline, files.scalers)


def read_settings(files: RunFiles) -> dict[str, Any]:
    return yaml.safe_load(files.config.read_text(encoding="utf-8"))


def read_pipeline(files: RunFiles, feature_config: dict[str, Any]) -> FeaturePipeline:
    return load_pipeline(files.scalers, feature_config)
