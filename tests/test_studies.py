"""Ablation and comparison use cases on in-memory ports."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from src.application.ablation import ablation_plan, run_ablation
from src.application.comparison import comparison_table, run_names
from src.domain.ports import ConfigSource
from tests.memory_ports import MemoryResultStore, RecordingLauncher

ABLATION = {"runs": {"gru": ["A", "B"], "lgbm": ["B"]}}
GROUPS = {"A": {}, "B": {}}


class FrozenConfigs(ConfigSource):
    def model_config(self, model: str) -> dict[str, Any]:
        raise AssertionError("not needed")

    def frozen_overrides(self, model: str) -> dict[str, Any]:
        return {f"model.{model}_size": 8}

    def final_config(self, model: str) -> dict[str, Any]:
        raise AssertionError("not needed")

    def save_final(self, model: str, config: dict[str, Any]) -> None:
        raise AssertionError("the ablation never freezes settings")


def test_ablation_plan_covers_every_variant_and_seed_with_frozen_settings() -> None:
    plan = ablation_plan(
        ABLATION, ["gru", "lgbm"], [1, 2], GROUPS, FrozenConfigs(), "results/ablation"
    )
    assert [run.run_name for run in plan] == [
        "gru_A_ablation_seed1",
        "gru_A_ablation_seed2",
        "gru_B_ablation_seed1",
        "gru_B_ablation_seed2",
        "lgbm_B_ablation_seed1",
        "lgbm_B_ablation_seed2",
    ]
    assert plan[0].overrides == {"model.gru_size": 8}
    assert {(run.results_dir, run.official) for run in plan} == {
        ("results/ablation", True)
    }


def test_ablation_plan_refuses_an_unknown_variant_before_any_run() -> None:
    with pytest.raises(ValueError, match="Unknown feature variant 'B' for lgbm"):
        ablation_plan(ABLATION, ["lgbm"], [1], {"A": {}}, FrozenConfigs(), "x")


def test_ablation_resume_skips_stored_runs() -> None:
    plan = ablation_plan(ABLATION, ["lgbm"], [1, 2], GROUPS, FrozenConfigs(), "x")
    results = MemoryResultStore()
    results.replace_metrics(pd.DataFrame({"h": [7]}), "lgbm_B_ablation_seed1", "val")
    launcher = RecordingLauncher()
    progress: list[str] = []
    run_ablation(plan, launcher, results, resume=True, progress=progress.append)
    assert [run.run_name for run in launcher.runs] == ["lgbm_B_ablation_seed2"]
    assert progress == [
        "skip lgbm_B_ablation_seed1 (results exist)",
        "run lgbm_B_ablation_seed2: lgbm_size=8",
    ]


def _scores(wape: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"h": [7, 14], "wape": [wape, wape], "gain_vs_best_naive": [0.1, 0.1]}
    )


def test_comparison_uses_the_seed_runs_when_all_exist() -> None:
    results = MemoryResultStore()
    results.replace_metrics(_scores(0.3), "naive_lag7", "val")
    for seed, wape in ((1, 0.2), (2, 0.4)):
        results.replace_metrics(_scores(wape), f"gru_B_seed{seed}", "val")
    # Only one of the two seeds of lgbm: the single run is used.
    results.replace_metrics(_scores(0.25), "lgbm_B", "val")
    results.replace_metrics(_scores(0.9), "lgbm_B_seed1", "val")

    assert run_names(results, "gru_B", [1, 2]) == ["gru_B_seed1", "gru_B_seed2"]
    assert run_names(results, "lgbm_B", [1, 2]) == ["lgbm_B"]
    with pytest.raises(FileNotFoundError, match="run it first"):
        run_names(results, "transformer_B", [1, 2])

    table = comparison_table(results, ["naive_lag7", "gru_B", "lgbm_B"], [1, 2])
    assert list(table["n_seeds"]) == [1, 2, 1]
    assert table["wape_h7"].round(6).tolist() == [0.3, 0.3, 0.25]
    assert table["wape_h7_std"].isna().tolist() == [True, False, True]
