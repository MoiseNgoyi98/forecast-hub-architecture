"""YAML configuration files: reading them (base, features) and parsing override values."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.infrastructure.paths import PROJECT_ROOT

FEATURES_CONFIG_PATH = PROJECT_ROOT / "configs" / "features.yaml"


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML configuration file into a dictionary.

    All hyperparameters live in YAML so that no magic numbers are hard-coded
    and every experiment can be reproduced from its config file alone.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed configuration as a dictionary (empty dict for an empty file).
    """
    with open(path, encoding="utf-8") as f:
        # safe_load: configs must contain plain data only, never Python objects.
        config = yaml.safe_load(f)
    return config or {}


def parse_override(text: str) -> tuple[str, Any]:
    """``"model.hidden_size=64"`` -> ``("model.hidden_size", 64)``; values parsed as YAML."""
    path, separator, value = text.partition("=")
    if not separator or not path:
        raise ValueError(f"Override must look like 'section.key=value', got '{text}'.")
    return path.strip(), yaml.safe_load(value)


def load_feature_config(path: Path = FEATURES_CONFIG_PATH) -> dict[str, Any]:
    """Feature groups and feature settings (configs/features.yaml)."""
    return load_config(path)
