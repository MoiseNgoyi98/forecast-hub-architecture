"""Train each selected configuration with the stability seeds and freeze the final configs.

Usage (from the project root, committed code only):
    python scripts/run_seeds.py [--resume]

Reads results/tuning/selected.yaml (written by run_grid.py). For every model
and every seed of ``stability_seeds``, one process with --official. Writes:
- results/metrics/seeds_val.csv: mean and std over seeds of WAPE, MAE and RMSE
  at h = 7, 14, 28 days, selection score, best epoch / rounds, size, seconds;
- results/metrics/main_model.yaml: the main deep learning model and the rule;
- configs/final/{model}.yaml: selected settings + refit epochs / rounds
  (median best epoch over the seeds).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.analysis.selection import (
    aggregate_over_seeds,
    config_label,
    main_model,
    selection_score,
)
from src.application.experiments import ExperimentBuilder
from src.domain.experiment import TrainingRun, run_name_for
from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.run_registry import require_clean_worktree
from src.interfaces.composition import config_source, run_launcher
from src.interfaces.launch import (
    has_results,
    read_metrics,
    read_summary,
    registered_seconds,
)

TUNING_CONFIG_PATH = PROJECT_ROOT / "configs" / "tuning.yaml"
SELECTED_PATH = PROJECT_ROOT / "results" / "tuning" / "selected.yaml"
FINAL_CONFIG_DIR = PROJECT_ROOT / "configs" / "final"
METRIC_COLUMNS = ["wape", "mae", "rmse"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--resume", action="store_true", help="skip runs whose results already exist"
    )
    return parser.parse_args()


def seed_row(
    model: str,
    choice: dict,
    seeds: list[int],
    tuning: dict,
    results_dir: Path,
    registry: Path,
) -> tuple[dict, list[float], list[int]]:
    """Summary row of one model over its seed runs, its seed scores and best epochs."""
    run_names = [run_name_for(model, tuning["group"], seed) for seed in seeds]
    tables = [read_metrics(results_dir, name) for name in run_names]
    summaries = [read_summary(results_dir, name) for name in run_names]
    stats = aggregate_over_seeds(tables, METRIC_COLUMNS).set_index("h")
    scores = [selection_score(table, tuning["selection_horizons"]) for table in tables]
    best_epochs = [int(summary["best_epoch"]) for summary in summaries]

    row = {
        "model": model,
        "config": config_label(choice["overrides"]),
        "n_seeds": len(seeds),
    }
    for h in tuning["selection_horizons"]:
        for metric in METRIC_COLUMNS:
            row[f"{metric}_h{h}_mean"] = stats.loc[h, f"{metric}_mean"]
            row[f"{metric}_h{h}_std"] = stats.loc[h, f"{metric}_std"]
    row |= {
        "selection_score_mean": statistics.mean(scores),
        "selection_score_std": statistics.stdev(scores),
        "best_epoch_mean": statistics.mean(best_epochs),
        "best_epoch_median": statistics.median(best_epochs),
        "n_parameters": int(summaries[0]["n_parameters"]),
        "seconds_mean": statistics.mean(
            registered_seconds(registry, name) for name in run_names
        ),
    }
    return row, scores, best_epochs


def freeze_config(model: str, choice: dict, best_epochs: list[int], row: dict) -> Path:
    """configs/final/{model}.yaml: selected settings and the fixed epochs of the refit."""
    config = (
        ExperimentBuilder(config_source(), model)
        .overrides(choice["overrides"])
        .model_settings()
    )
    refit_epochs = round(statistics.median(best_epochs))
    config["refit"] = {
        # No validation data is left for early stopping in the final refit.
        "epochs": refit_epochs,
        "rule": "median best epoch (boosting round for LightGBM) over the stability seeds",
        "best_epochs_by_seed": best_epochs,
    }
    config["selection"] = {
        "grid_run": choice["run_name"],
        "overrides": choice["overrides"],
        "validation_score_mean": round(float(row["selection_score_mean"]), 6),
        "validation_score_std": round(float(row["selection_score_std"]), 6),
    }
    FINAL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FINAL_CONFIG_DIR / f"{model}.yaml"
    header = f"# Frozen {model} configuration (selected on validation; see docs/protocol.md).\n"
    path.write_text(header + yaml.safe_dump(config, sort_keys=False))
    return path


def main() -> None:
    args = parse_args()
    require_clean_worktree()
    config = load_config(BASE_CONFIG_PATH)
    tuning = load_config(TUNING_CONFIG_PATH)
    selected = yaml.safe_load(SELECTED_PATH.read_text())
    seeds = config["stability_seeds"]
    results_dir = PROJECT_ROOT / config["paths"]["results"]
    registry = results_dir / "runs" / "runs.csv"
    launcher = run_launcher()

    for model, choice in selected.items():
        for seed in seeds:
            run_name = run_name_for(model, tuning["group"], seed)
            if args.resume and has_results(results_dir, run_name):
                print(f"skip {run_name} (results exist)")
                continue
            print(f"run {run_name}: {config_label(choice['overrides'])}", flush=True)
            launcher.launch(
                TrainingRun(model, tuning["group"], seed, run_name, choice["overrides"])
            )

    rows, scores = [], {}
    for model, choice in selected.items():
        row, scores[model], best_epochs = seed_row(
            model, choice, seeds, tuning, results_dir, registry
        )
        rows.append(row)
        print(
            f"froze {freeze_config(model, choice, best_epochs, row).relative_to(PROJECT_ROOT)}"
        )
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "metrics" / "seeds_val.csv", index=False)

    winner, reason = main_model(scores, tuning["main_model_candidates"])
    (results_dir / "metrics" / "main_model.yaml").write_text(
        yaml.safe_dump({"main_model": winner, "rule": reason, "seed_scores": scores})
    )
    print("\nSeeds on validation (h = 7, 14, 28 days)")
    print(table.to_string(index=False, float_format="%.4f"))
    print(f"\nMain deep learning model: {winner}. {reason}")


if __name__ == "__main__":
    main()
