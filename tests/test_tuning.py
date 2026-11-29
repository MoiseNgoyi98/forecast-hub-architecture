"""Tuning use cases on in-memory ports: which runs start, what is selected and frozen."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
import yaml

from src.application.tuning import grid_run_name, run_grid, run_seeds
from src.domain.experiment import TrainingRun
from src.domain.ports import ConfigSource
from src.infrastructure.model_configs import YamlConfigSource
from src.infrastructure.result_store import FileResultStore
from src.infrastructure.run_registry import CsvRunRegistry
from tests.memory_ports import MemoryResultStore, MemoryRunRegistry, RecordingLauncher

TUNING = {
    "group": "B",
    "seed": 42,
    "tie_tolerance": 0.001,
    "selection_horizons": [7, 14],
    "main_model_candidates": ["gru", "transformer"],
    "grids": {
        "gru": {"model.hidden_size": [32, 64]},
        "transformer": {"model.d_model": [32, 64]},
    },
}
# Validation WAPE of each run; the gru grid has a near tie (smaller model wins).
WAPE = {
    "gru_B_grid1": 0.2004,
    "gru_B_grid2": 0.2000,
    "transformer_B_grid1": 0.30,
    "transformer_B_grid2": 0.25,
}


def trainer(results: MemoryResultStore, registry: MemoryRunRegistry):
    """Stores what a finished run would: scores, training summary, registry row."""

    def train(run: TrainingRun) -> None:
        size = next(iter(run.overrides.values()), 0)
        wape = WAPE.get(run.run_name, 0.2 + run.seed / 1000)
        results.replace_metrics(
            pd.DataFrame({"h": [7, 14], "wape": [wape, wape], "mae": 1.0, "rmse": 2.0}),
            run.run_name,
            "val",
        )
        results.save_training_summary(
            run.run_name,
            {"n_parameters": size * 10, "best_epoch": run.seed % 7 + 1, "epochs": 20},
        )
        registry.append({"run_name": run.run_name, "period": "val", "total_s": 5.0})

    return train


def test_grid_launches_every_point_and_selects_per_model() -> None:
    results, registry = MemoryResultStore(), MemoryRunRegistry()
    launcher = RecordingLauncher(trainer(results, registry))
    progress: list[str] = []
    grid = run_grid(
        TUNING,
        ["gru", "transformer"],
        launcher,
        results,
        registry,
        "results/tuning",
        progress=progress.append,
    )
    assert [run.run_name for run in launcher.runs] == list(WAPE)
    assert {run.results_dir for run in launcher.runs} == {"results/tuning"}
    assert {(run.seed, run.official) for run in launcher.runs} == {(42, True)}
    assert progress[0] == "run gru_B_grid1: hidden_size=32"
    assert list(grid.table["seconds"]) == [5.0] * 4
    # Within the tie tolerance, the smaller gru wins; the transformer's score decides.
    assert grid.selected["gru"]["run_name"] == "gru_B_grid1"
    assert grid.selected["transformer"]["run_name"] == "transformer_B_grid2"
    assert grid.selected["transformer"]["overrides"] == {"model.d_model": 64}


def test_grid_resume_skips_stored_runs_and_selects_only_complete_models() -> None:
    results, registry = MemoryResultStore(), MemoryRunRegistry()
    train = trainer(results, registry)
    train(TrainingRun("gru", "B", 42, grid_run_name("gru", "B", 1)))
    launcher = RecordingLauncher(train)
    progress: list[str] = []
    grid = run_grid(
        TUNING,
        ["gru"],
        launcher,
        results,
        registry,
        "results/tuning",
        resume=True,
        progress=progress.append,
    )
    assert [run.run_name for run in launcher.runs] == ["gru_B_grid2"]
    assert progress[0] == "skip gru_B_grid1 (results exist)"
    assert list(grid.selected) == ["gru"]


class MemoryConfigs(ConfigSource):
    def __init__(self) -> None:
        self.final: dict[str, dict[str, Any]] = {}

    def model_config(self, model: str) -> dict[str, Any]:
        return {"model": {"name": model, "hidden_size": 16}, "training": {}}

    def frozen_overrides(self, model: str) -> dict[str, Any]:
        raise AssertionError("the seeds start from the grid selection")

    def final_config(self, model: str) -> dict[str, Any]:
        return self.final[model]

    def save_final(self, model: str, config: dict[str, Any]) -> None:
        self.final[model] = config


def test_seeds_launch_every_seed_and_freeze_the_selected_settings() -> None:
    results, registry = MemoryResultStore(), MemoryRunRegistry()
    launcher = RecordingLauncher(trainer(results, registry))
    configs = MemoryConfigs()
    selected = {
        "gru": {"run_name": "gru_B_grid1", "overrides": {"model.hidden_size": 32}},
        "transformer": {"run_name": "transformer_B_grid2", "overrides": {}},
    }
    seeds = run_seeds(selected, [1, 2, 3], TUNING, launcher, results, registry, configs)
    assert [run.run_name for run in launcher.runs] == [
        f"{model}_B_seed{seed}" for model in selected for seed in (1, 2, 3)
    ]
    assert all(run.results_dir is None and run.official for run in launcher.runs)
    frozen = configs.final["gru"]
    assert frozen["model"]["hidden_size"] == 32
    assert frozen["refit"]["best_epochs_by_seed"] == [2, 3, 4]
    assert frozen["refit"]["epochs"] == 3
    assert frozen["selection"]["grid_run"] == "gru_B_grid1"
    assert list(seeds.table["model"]) == ["gru", "transformer"]
    assert seeds.main_model == "gru"  # identical seed scores: the simpler model is kept


# File adapters of the new port methods


def test_file_store_reads_back_scores_and_summaries(tmp_path) -> None:
    store = FileResultStore(tmp_path)
    assert not store.has_metrics("gru_B", "val")
    (tmp_path / "metrics").mkdir()
    pd.DataFrame({"h": [7], "wape": [0.2]}).to_csv(
        tmp_path / "metrics" / "gru_B_val.csv", index=False
    )
    store.save_training_summary("gru_B", {"n_parameters": 10, "best_epoch": 3})
    assert store.has_metrics("gru_B", "val")
    assert store.training_summary("gru_B") == {"n_parameters": 10, "best_epoch": 3}


def test_csv_registry_seconds_of_the_current_run(tmp_path) -> None:
    path = tmp_path / "runs.csv"
    pd.DataFrame(
        {
            "run_name": ["gru_B", "gru_B", "gru_B"],
            "period": ["val", "val", "test"],
            "status": ["superseded", "current", "current"],
            "total_s": [1.0, 2.5, 9.0],
        }
    ).to_csv(path, index=False)
    registry = CsvRunRegistry(path, tmp_path)
    assert registry.total_seconds("gru_B", "val") == 2.5
    with pytest.raises(ValueError, match="found 0"):
        registry.total_seconds("lgbm_B", "val")


def test_yaml_configs_freeze_with_a_header(tmp_path) -> None:
    configs = YamlConfigSource(tmp_path / "final")
    configs.save_final("gru", {"model": {"hidden_size": 32}, "refit": {"epochs": 3}})
    text = (tmp_path / "final" / "gru.yaml").read_text()
    assert text.startswith(
        "# Frozen gru configuration (selected on validation; see docs/forecasting/protocol.md).\n"
    )
    assert configs.final_config("gru") == yaml.safe_load(text)
