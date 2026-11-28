"""Run the pre-registered feature ablation on the validation origins.

Usage (from the project root, committed code only):
    python scripts/run_ablation.py [--models gru lgbm] [--resume]

Every (model, variant, seed) of configs/ablation.yaml is trained in its own
process with --official and the model's frozen settings (configs/final/), and
scored on the validation origins. Results go to results/ablation/; every run is
registered in results/runs/runs.csv. Run names carry an ``ablation`` tag so
that they never supersede the stability runs of the same model and group.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.analysis.ablation import ablation_run_name
from src.application.analysis.selection import config_label
from src.domain.experiment import TrainingRun
from src.infrastructure.config import load_config, load_feature_config
from src.infrastructure.model_configs import frozen_overrides
from src.infrastructure.paths import (
    ABLATION_CONFIG_PATH,
    ABLATION_DIR,
    BASE_CONFIG_PATH,
)
from src.infrastructure.run_registry import require_clean_worktree
from src.interfaces.composition import run_launcher
from src.interfaces.launch import has_results


def parse_args(models: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=models, choices=models)
    parser.add_argument(
        "--resume", action="store_true", help="skip runs whose results already exist"
    )
    return parser.parse_args()


def main() -> None:
    ablation = load_config(ABLATION_CONFIG_PATH)
    args = parse_args(list(ablation["runs"]))
    require_clean_worktree()
    seeds = load_config(BASE_CONFIG_PATH)["stability_seeds"]
    groups = load_feature_config()["groups"]

    # Check every variant and frozen config before the first (long) run starts.
    plan = []
    for model in args.models:
        overrides = frozen_overrides(model)
        for variant in ablation["runs"][model]:
            if variant not in groups:
                raise SystemExit(f"Unknown feature variant '{variant}' for {model}.")
            plan += [(model, variant, seed, overrides) for seed in seeds]

    print(f"{len(plan)} ablation runs")
    launcher = run_launcher()
    results_dir = str(ABLATION_DIR.relative_to(PROJECT_ROOT))
    for model, variant, seed, overrides in plan:
        run_name = ablation_run_name(model, variant, seed)
        if args.resume and has_results(ABLATION_DIR, run_name):
            print(f"skip {run_name} (results exist)")
            continue
        print(f"run {run_name}: {config_label(overrides)}", flush=True)
        launcher.launch(
            TrainingRun(model, variant, seed, run_name, overrides, results_dir)
        )


if __name__ == "__main__":
    main()
