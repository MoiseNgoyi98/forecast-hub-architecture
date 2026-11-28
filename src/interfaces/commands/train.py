"""``train``: train one model on the train period and score it on the validation origins.

Reads configs/models/{model}.yaml and the feature group from
configs/features.yaml. Writes models/{model}_{group}/ (checkpoint, config
copy, scalers), the training log and loss figure, the predictions and metrics
files of the harness, and one row of results/runs/runs.csv.
"""

from __future__ import annotations

import argparse
import os
import time

from src.interfaces.commands.base import Command, register

PERIOD = "val"
SHOWN_COLUMNS = [
    "h",
    "mae",
    "rmse",
    "wape",
    "mase",
    "gain_vs_naive",
    "gain_vs_best_naive",
]


@register
class TrainCommand(Command):
    """Train and score one run (one process per run, see ``RunLauncher``)."""

    name = "train"
    help = "Train a model on the train period and score it on the validation origins."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        from src.infrastructure.model_configs import TRAINABLE_MODELS

        parser.add_argument("--model", required=True, choices=TRAINABLE_MODELS)
        parser.add_argument(
            "--group", default=None, help="feature group (default: active_group)"
        )
        parser.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="SECTION.KEY=VALUE",
            help="replace one model setting, e.g. model.hidden_size=32 (repeatable)",
        )
        parser.add_argument(
            "--run-name",
            default=None,
            help="name of the run (default: {model}_{group})",
        )
        parser.add_argument(
            "--results-dir",
            default=None,
            help="results root for this run, relative to the project (default: paths.results)",
        )
        parser.add_argument(
            "--official",
            action="store_true",
            help="refuse to run unless the source paths are committed (reported runs)",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            help="seed of a stability run (default: the base seed, plain run name)",
        )

    def run(self, args: argparse.Namespace) -> int:
        # Must be set before PyTorch is imported, which happens below at the earliest.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        from src.application.training import train_and_evaluate
        from src.infrastructure.config import (
            load_config,
            load_feature_config,
            parse_override,
        )
        from src.infrastructure.panel_store import load_panel
        from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT
        from src.infrastructure.run_registry import require_clean_worktree
        from src.interfaces.composition import (
            config_source,
            model_factory,
            result_store,
            run_registry,
        )

        if args.official:
            require_clean_worktree()
        config = load_config(BASE_CONFIG_PATH)
        feature_config = load_feature_config()
        group = args.group or feature_config["active_group"]
        if group not in feature_config["groups"]:
            raise SystemExit(f"Unknown feature group '{group}'.")

        start = time.perf_counter()
        panel = load_panel(config)
        results_dir = PROJECT_ROOT / args.results_dir if args.results_dir else None
        outcome = train_and_evaluate(
            args.model,
            group,
            config,
            feature_config,
            panel,
            # Tuning and ablation runs store elsewhere but compare with, and
            # register in, the main results.
            results=result_store(config, results_dir),
            references=result_store(config),
            registry=run_registry(config),
            models=model_factory(results_dir),
            configs=config_source(),
            seed=args.seed,
            period=PERIOD,
            overrides=dict(parse_override(text) for text in args.overrides),
            run_name=args.run_name,
        )
        summary = outcome.summary

        print(f"\n{outcome.run_name} on {PERIOD}")
        print(
            outcome.backtest.metrics[SHOWN_COLUMNS].to_string(
                index=False, float_format="%.4f"
            )
        )
        print(
            f"\nParameters: {summary['n_parameters']:,} | device: {summary['device']} | "
            f"epochs: {summary['epochs']} (best {summary['best_epoch']}, "
            f"val WAPE {summary['best_val_wape']:.4f}) | "
            f"training {summary['training_seconds']:.1f} s | "
            f"total {time.perf_counter() - start:.1f} s"
        )
        return 0
