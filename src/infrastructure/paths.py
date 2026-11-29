"""Absolute locations of the project files.

A leaf module: it imports nothing from ``src``, so every adapter can use it
without creating a dependency cycle.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
SUBSET_CONFIG_PATH = PROJECT_ROOT / "configs" / "subset.yaml"

TEST_CONFIG_PATH = PROJECT_ROOT / "configs" / "test.yaml"
TUNING_CONFIG_PATH = PROJECT_ROOT / "configs" / "tuning.yaml"
TUNING_DIR = PROJECT_ROOT / "results" / "tuning"
ABLATION_CONFIG_PATH = PROJECT_ROOT / "configs" / "ablation.yaml"
ANALYSIS_CONFIG_PATH = PROJECT_ROOT / "configs" / "analysis.yaml"
SERVING_CONFIG_PATH = PROJECT_ROOT / "configs" / "serving.yaml"
# Documents of the forecasting study, some written by the commands.
FORECASTING_DOCS = PROJECT_ROOT / "docs" / "forecasting"
ABLATION_DIR = PROJECT_ROOT / "results" / "ablation"
