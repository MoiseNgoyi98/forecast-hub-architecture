"""Model commands on the validation origins: ``baseline``, ``grid``, ``seeds``."""

from __future__ import annotations

import argparse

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


def print_now(message: str) -> None:
    """Progress lines appear before the run they announce starts."""
    print(message, flush=True)


def _tuning() -> dict:
    from src.infrastructure.config import load_config
    from src.infrastructure.paths import TUNING_CONFIG_PATH

    return load_config(TUNING_CONFIG_PATH)


@register
class BaselineCommand(Command):
    """Score the simple baselines on the validation origins and draw their WAPE by horizon."""

    name = "baseline"
    help = "Evaluate the simple baselines on the validation period."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--official",
            action="store_true",
            help="refuse to run unless the source paths are committed (reported runs)",
        )

    def run(self, args: argparse.Namespace) -> int:
        from src.application.baselines import evaluate_baselines
        from src.infrastructure.config import load_config
        from src.infrastructure.panel_store import load_panel
        from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT
        from src.infrastructure.plotting.baselines import plot_wape_by_horizon
        from src.infrastructure.run_registry import require_clean_worktree
        from src.infrastructure.torch.seed import set_seed
        from src.interfaces.composition import result_store, run_registry

        if args.official:
            require_clean_worktree()
        config = load_config(BASE_CONFIG_PATH)
        set_seed(config["seed"])
        results = result_store(config)
        scores = evaluate_baselines(
            load_panel(config), config, results, run_registry(config), PERIOD
        )
        for name, runtime in scores.runtimes.items():
            metrics = results.metrics(name, PERIOD)
            print(f"\n{name} on {PERIOD} (runtime {runtime:.1f} s)")
            print(metrics[SHOWN_COLUMNS].to_string(index=False, float_format="%.4f"))

        figure_path = (
            PROJECT_ROOT
            / config["paths"]["results"]
            / "figures"
            / "baseline_wape_by_horizon_val.png"
        )
        plot_wape_by_horizon(
            scores.by_h, scores.n_origins, figure_path, config["figures"]["dpi"]
        )
        print(f"\nSaved {figure_path.relative_to(PROJECT_ROOT)}")
        return 0


@register
class GridCommand(Command):
    """Run the pre-registered tuning grid and select one configuration per model."""

    name = "grid"
    help = "Run the pre-registered tuning grid on the validation origins."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        models = list(_tuning()["grids"])
        parser.add_argument("--models", nargs="+", default=models, choices=models)
        parser.add_argument(
            "--resume",
            action="store_true",
            help="skip runs whose results already exist",
        )

    def run(self, args: argparse.Namespace) -> int:
        from src.application.analysis.selection import config_label
        from src.application.tuning import run_grid
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT, TUNING_DIR
        from src.infrastructure.reporting.tuning import write_grid_table, write_selected
        from src.interfaces.composition import result_store, run_launcher, run_registry

        tuning = _tuning()
        config = load_config(BASE_CONFIG_PATH)
        registry = run_registry(config)
        registry.require_committed_sources()

        grid = run_grid(
            tuning,
            args.models,
            run_launcher(),
            result_store(config, TUNING_DIR),
            registry,
            str(TUNING_DIR.relative_to(PROJECT_ROOT)),
            resume=args.resume,
            progress=print_now,
        )
        write_grid_table(grid.table, TUNING_DIR / "grid_val.csv")
        write_selected(grid.selected, TUNING_DIR / "selected.yaml")

        shown = grid.table.drop(columns="overrides")
        print("\nTuning grid on validation (h = 7, 14, 28 days)")
        print(shown.to_string(index=False, float_format="%.4f"))
        print("\nSelected:")
        for model, choice in grid.selected.items():
            print(
                f"  {model}: {choice['run_name']} ({config_label(choice['overrides'])})"
            )
        return 0


@register
class SeedsCommand(Command):
    """Train each selected configuration with the stability seeds; freeze the final settings."""

    name = "seeds"
    help = (
        "Train each selected configuration with the stability seeds "
        "and freeze the final configs."
    )

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--resume",
            action="store_true",
            help="skip runs whose results already exist",
        )

    def run(self, args: argparse.Namespace) -> int:
        from src.application.tuning import run_seeds
        from src.infrastructure.config import load_config
        from src.infrastructure.model_configs import FINAL_CONFIG_DIR
        from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT, TUNING_DIR
        from src.infrastructure.reporting.tuning import (
            read_selected,
            write_main_model,
            write_seed_table,
        )
        from src.interfaces.composition import (
            config_source,
            result_store,
            run_launcher,
            run_registry,
        )

        config = load_config(BASE_CONFIG_PATH)
        registry = run_registry(config)
        registry.require_committed_sources()
        tuning = _tuning()
        selected = read_selected(TUNING_DIR / "selected.yaml")

        seeds = run_seeds(
            selected,
            config["stability_seeds"],
            tuning,
            run_launcher(),
            result_store(config),
            registry,
            config_source(),
            resume=args.resume,
            progress=print_now,
        )
        for model in selected:
            frozen = FINAL_CONFIG_DIR / f"{model}.yaml"
            print(f"froze {frozen.relative_to(PROJECT_ROOT)}")
        metrics_dir = PROJECT_ROOT / config["paths"]["results"] / "metrics"
        write_seed_table(seeds.table, metrics_dir / "seeds_val.csv")
        write_main_model(
            seeds.main_model, seeds.rule, seeds.scores, metrics_dir / "main_model.yaml"
        )
        print("\nSeeds on validation (h = 7, 14, 28 days)")
        print(seeds.table.to_string(index=False, float_format="%.4f"))
        print(f"\nMain deep learning model: {seeds.main_model}. {seeds.rule}")
        return 0
