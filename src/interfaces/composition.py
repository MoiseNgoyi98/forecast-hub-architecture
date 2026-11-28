"""Composition root: the adapters the use cases run with.

The use cases receive their ports as arguments (src/domain/ports.py). This
module builds the file-based adapters from the configuration, so that the
scripts, and later the command line and the API, wire them in one place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.domain.ports import (
    ConfigSource,
    ModelFactory,
    ModelStore,
    PanelSource,
    ResultStore,
    RunLauncher,
    RunRegistry,
)
from src.infrastructure.model_configs import YamlConfigSource
from src.infrastructure.model_factory import RegistryModelFactory
from src.infrastructure.panel_store import ParquetPanelSource
from src.infrastructure.paths import PROJECT_ROOT
from src.infrastructure.process_launcher import SubprocessLauncher
from src.infrastructure.result_store import FileResultStore
from src.infrastructure.run_registry import CsvRunRegistry


def main_results_dir(config: dict[str, Any]) -> Path:
    """The main results directory (``paths.results``)."""
    return PROJECT_ROOT / config["paths"]["results"]


def result_store(config: dict[str, Any], directory: Path | None = None) -> ResultStore:
    """Results stored under ``directory``; the main results directory by default."""
    return FileResultStore(directory or main_results_dir(config))


def run_registry(config: dict[str, Any]) -> RunRegistry:
    """The registry of every run, kept in the main results directory."""
    return CsvRunRegistry(main_results_dir(config) / "runs" / "runs.csv")


def panel_source() -> PanelSource:
    """The panel file of ``paths.processed``, read with the test lock of the configuration."""
    return ParquetPanelSource()


def config_source() -> ConfigSource:
    """Model settings from configs/models/ and configs/final/."""
    return YamlConfigSource()


def model_factory(results_dir: Path | None = None) -> ModelFactory:
    """Models registered by name; they write their training files under ``results_dir``."""
    return RegistryModelFactory(results_dir)


def run_launcher() -> RunLauncher:
    """Training runs started as ``train`` commands, one process per run, from the project root."""
    return SubprocessLauncher(PROJECT_ROOT)


def model_store(config: dict[str, Any], device: str = "cpu") -> ModelStore:
    """The trained networks of ``paths.models``, restored on ``device``.

    PyTorch is imported here, when a store is asked for: the composition root
    is also used by LightGBM runs, which must never load PyTorch's OpenMP runtime.
    """
    from src.infrastructure.torch.model_store import TorchModelStore

    return TorchModelStore(PROJECT_ROOT / config["paths"]["models"], device)


def forecast_service(config: dict[str, Any], serving: dict[str, Any]):
    """The forecast service over the stored final refit runs, restored on the CPU.

    ``serving`` is configs/serving.yaml. Restoring the networks imports PyTorch
    (and never LightGBM, which the service does not serve).
    """
    from src.application.refit import evaluation_plan
    from src.application.serving import ForecastService
    from src.infrastructure.config import load_config, load_feature_config
    from src.infrastructure.paths import TEST_CONFIG_PATH

    return ForecastService(
        config,
        load_feature_config(),
        model_store(config),
        panel_source(),
        evaluation_plan(load_config(TEST_CONFIG_PATH), config, config_source()),
        serving["default_model"],
        serving["cache_size"],
    )
