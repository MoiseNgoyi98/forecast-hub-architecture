"""Model configuration files and the list of trainable models.

configs/models/ holds the settings searched on validation, configs/final/ the
frozen settings chosen there. Listing the models reads only these files, so it
imports neither PyTorch nor LightGBM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.domain.configuration import apply_overrides
from src.domain.ports import ConfigSource
from src.infrastructure.config import load_config
from src.infrastructure.paths import PROJECT_ROOT

MODEL_CONFIG_DIR = PROJECT_ROOT / "configs" / "models"
FINAL_CONFIG_DIR = PROJECT_ROOT / "configs" / "final"
# Sections of a frozen config that record how it was chosen, not model settings.
FROZEN_ONLY_KEYS = ("refit", "selection")
# Read from the config files, so that listing the models imports neither family.
TRAINABLE_MODELS = sorted(path.stem for path in MODEL_CONFIG_DIR.glob("*.yaml"))


def load_model_config(model: str) -> dict[str, Any]:
    """Configuration of one model from configs/models."""
    return load_config(MODEL_CONFIG_DIR / f"{model}.yaml")


def frozen_overrides(model: str, final_dir: Path = FINAL_CONFIG_DIR) -> dict[str, Any]:
    """Settings of configs/final/{model}.yaml as overrides of configs/models/{model}.yaml.

    The ``train`` command builds its configuration from configs/models/ plus
    overrides, so the frozen file is replayed through its selected overrides.
    The result is checked against the frozen file: a hand edit of either file
    then fails here instead of training a configuration that was never selected.

    Raises:
        ValueError: if the overrides do not rebuild the frozen settings.
    """
    frozen = load_config(final_dir / f"{model}.yaml")
    overrides = dict(frozen["selection"]["overrides"])
    rebuilt = apply_overrides(
        load_config(MODEL_CONFIG_DIR / f"{model}.yaml"), overrides
    )
    settings = {
        key: value for key, value in frozen.items() if key not in FROZEN_ONLY_KEYS
    }
    if rebuilt != settings:
        raise ValueError(
            f"configs/final/{model}.yaml does not match configs/models/{model}.yaml "
            f"with its selected overrides {overrides}."
        )
    return overrides


class YamlConfigSource(ConfigSource):
    """Model settings read from configs/models/ and configs/final/."""

    def __init__(self, final_dir: Path = FINAL_CONFIG_DIR) -> None:
        self.final_dir = final_dir

    def model_config(self, model: str) -> dict[str, Any]:
        return load_model_config(model)

    def frozen_overrides(self, model: str) -> dict[str, Any]:
        return frozen_overrides(model, self.final_dir)

    def final_config(self, model: str) -> dict[str, Any]:
        return load_config(self.final_dir / f"{model}.yaml")

    def save_final(self, model: str, config: dict[str, Any]) -> None:
        self.final_dir.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Frozen {model} configuration "
            "(selected on validation; see docs/forecasting/protocol.md).\n"
        )
        (self.final_dir / f"{model}.yaml").write_text(
            header + yaml.safe_dump(config, sort_keys=False)
        )
