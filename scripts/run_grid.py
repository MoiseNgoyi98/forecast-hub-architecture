"""Run the pre-registered tuning grid on the validation origins.

Usage (from the project root, committed code only):
    python scripts/run_grid.py [--models gru transformer lgbm] [--resume]

Each model gets 6 configurations (configs/tuning.yaml), seed 42, feature group
B, one process per run with --official. Results go to results/tuning/; every
run is registered in results/runs/runs.csv. Writes results/tuning/grid_val.csv
and results/tuning/selected.yaml (the configuration selected for each model).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.analysis.selection import (
    config_label,
    grid_configurations,
    select_configuration,
    selection_score,
)
from src.domain.experiment import TrainingRun
from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.run_registry import require_clean_worktree
from src.interfaces.composition import run_launcher
from src.interfaces.launch import (
    has_results,
    read_metrics,
    read_summary,
    registered_seconds,
)

TUNING_CONFIG_PATH = PROJECT_ROOT / "configs" / "tuning.yaml"
TUNING_DIR = PROJECT_ROOT / "results" / "tuning"


def parse_args(models: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=models, choices=models)
    parser.add_argument(
        "--resume", action="store_true", help="skip runs whose results already exist"
    )
    return parser.parse_args()


def grid_run_name(model: str, group: str, index: int) -> str:
    """Run name of one grid point."""
    return f"{model}_{group}_grid{index}"


def grid_table(tuning: dict, models: list[str], registry_path: Path) -> pd.DataFrame:
    """One row per grid run: configuration, scores, size, epochs and time."""
    rows = []
    for model in models:
        for index, overrides in enumerate(
            grid_configurations(tuning["grids"][model]), start=1
        ):
            run_name = grid_run_name(model, tuning["group"], index)
            metrics = read_metrics(TUNING_DIR, run_name).set_index("h")["wape"]
            summary = read_summary(TUNING_DIR, run_name)
            rows.append(
                {
                    "model": model,
                    "run_name": run_name,
                    "config": config_label(overrides),
                    "overrides": overrides,
                    "n_parameters": int(summary["n_parameters"]),
                    **{f"wape_h{h}": metrics[h] for h in tuning["selection_horizons"]},
                    "selection_score": selection_score(
                        read_metrics(TUNING_DIR, run_name), tuning["selection_horizons"]
                    ),
                    "best_epoch": int(summary["best_epoch"]),
                    "epochs": int(summary["epochs"]),
                    "seconds": registered_seconds(registry_path, run_name),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    tuning = load_config(TUNING_CONFIG_PATH)
    args = parse_args(list(tuning["grids"]))
    require_clean_worktree()
    config = load_config(BASE_CONFIG_PATH)
    registry_path = PROJECT_ROOT / config["paths"]["results"] / "runs" / "runs.csv"
    launcher = run_launcher()

    for model in args.models:
        for index, overrides in enumerate(
            grid_configurations(tuning["grids"][model]), start=1
        ):
            run_name = grid_run_name(model, tuning["group"], index)
            if args.resume and has_results(TUNING_DIR, run_name):
                print(f"skip {run_name} (results exist)")
                continue
            print(f"run {run_name}: {config_label(overrides)}", flush=True)
            launcher.launch(
                TrainingRun(
                    model,
                    tuning["group"],
                    tuning["seed"],
                    run_name,
                    overrides,
                    str(TUNING_DIR.relative_to(PROJECT_ROOT)),
                )
            )

    # Every model whose six runs exist is selected, not only those run now.
    complete = [
        model
        for model in tuning["grids"]
        if all(
            has_results(TUNING_DIR, grid_run_name(model, tuning["group"], index))
            for index in range(1, len(grid_configurations(tuning["grids"][model])) + 1)
        )
    ]
    table = grid_table(tuning, complete, registry_path)
    table.drop(columns="overrides").to_csv(TUNING_DIR / "grid_val.csv", index=False)
    selected = {}
    for model, runs in table.groupby("model", sort=False):
        best = select_configuration(runs, tuning["tie_tolerance"])
        selected[model] = {
            "run_name": best["run_name"],
            "overrides": best["overrides"],
            "selection_score": round(float(best["selection_score"]), 6),
            "n_parameters": int(best["n_parameters"]),
        }
    (TUNING_DIR / "selected.yaml").write_text(yaml.safe_dump(selected, sort_keys=False))

    shown = table.drop(columns="overrides")
    print("\nTuning grid on validation (h = 7, 14, 28 days)")
    print(shown.to_string(index=False, float_format="%.4f"))
    print("\nSelected:")
    for model, choice in selected.items():
        print(f"  {model}: {choice['run_name']} ({config_label(choice['overrides'])})")


if __name__ == "__main__":
    main()
