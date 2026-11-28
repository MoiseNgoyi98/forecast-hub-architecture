"""Studies on the validation origins: ``ablation`` and ``compare``."""

from __future__ import annotations

import argparse

from src.interfaces.commands.base import Command, register

PERIOD = "val"
# A WAPE whose denominator (total actual sales) is 0 cannot be computed.
UNDEFINED = "undefined"


def print_now(message: str) -> None:
    """Progress lines appear before the run they announce starts."""
    print(message, flush=True)


@register
class AblationCommand(Command):
    """Run the pre-registered feature ablation, then summarise it."""

    name = "ablation"
    help = "Run the pre-registered feature ablation on the validation origins and summarise it."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import ABLATION_CONFIG_PATH

        models = list(load_config(ABLATION_CONFIG_PATH)["runs"])
        parser.add_argument("--models", nargs="+", default=models, choices=models)
        parser.add_argument(
            "--resume",
            action="store_true",
            help="skip runs whose results already exist",
        )
        only = parser.add_mutually_exclusive_group()
        only.add_argument(
            "--summary-only",
            action="store_true",
            help="summarise the stored runs without starting any",
        )
        only.add_argument(
            "--runs-only",
            action="store_true",
            help="start the runs without summarising them",
        )

    def run(self, args: argparse.Namespace) -> int:
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import ABLATION_CONFIG_PATH, BASE_CONFIG_PATH

        config = load_config(BASE_CONFIG_PATH)
        ablation = load_config(ABLATION_CONFIG_PATH)
        if not args.summary_only:
            self.start_runs(args, config, ablation)
        if not args.runs_only:
            self.summarise(config, ablation)
        return 0

    @staticmethod
    def start_runs(args: argparse.Namespace, config: dict, ablation: dict) -> None:
        from src.application.ablation import ablation_plan, run_ablation
        from src.infrastructure.config import load_feature_config
        from src.infrastructure.paths import ABLATION_DIR, PROJECT_ROOT
        from src.interfaces.composition import (
            config_source,
            result_store,
            run_launcher,
            run_registry,
        )

        run_registry(config).require_committed_sources()
        try:
            # Every variant and frozen config is checked before the first run.
            plan = ablation_plan(
                ablation,
                args.models,
                config["stability_seeds"],
                load_feature_config()["groups"],
                config_source(),
                str(ABLATION_DIR.relative_to(PROJECT_ROOT)),
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print(f"{len(plan)} ablation runs")
        run_ablation(
            plan,
            run_launcher(),
            result_store(config, ABLATION_DIR),
            resume=args.resume,
            progress=print_now,
        )

    @staticmethod
    def summarise(config: dict, ablation: dict) -> None:
        from src.application.ablation import (
            ablation_choice,
            horizon_curves,
            slices_table,
            summary_table,
        )
        from src.infrastructure.config import load_feature_config
        from src.infrastructure.paths import ABLATION_DIR, PROJECT_ROOT
        from src.infrastructure.plotting.ablation import plot_by_horizon, plot_scores
        from src.infrastructure.reporting.ablation import (
            write_ablation_table,
            write_decision,
            write_slices,
        )
        from src.interfaces.composition import panel_source, result_store, run_registry

        seeds = config["stability_seeds"]
        results = result_store(config, ABLATION_DIR)
        dpi = config["figures"]["dpi"]

        # Each file is written as soon as it is computed, before the next reads.
        table, scores = summary_table(
            ablation, load_feature_config(), seeds, results, run_registry(config)
        )
        write_ablation_table(table, ABLATION_DIR / f"ablation_{PERIOD}.csv")
        decision = ablation_choice(ablation, scores)
        write_decision(decision, ABLATION_DIR / "ablation_decision.yaml")

        slices = slices_table(ablation, panel_source().load(config), seeds, results)
        write_slices(slices, ABLATION_DIR / f"ablation_slices_{PERIOD}.csv")

        figures = PROJECT_ROOT / config["paths"]["results"] / "figures"
        plot_scores(table, ablation, figures / f"ablation_{PERIOD}.png", dpi)
        plot_by_horizon(
            horizon_curves(ablation, seeds, results),
            figures / f"ablation_by_horizon_{PERIOD}.png",
            dpi,
        )

        shown = ["model", "variant", "score_mean", "score_std", "identical_to"]
        shown += [f"delta_vs_{name}" for name in ablation["reference_groups"]]
        print(
            "Feature ablation on validation (score: mean WAPE over h = 7, 14, 28 days)"
        )
        print(table[shown].to_string(index=False, float_format="%.4f"))
        print(f"\nDecision ({decision['model']}): {decision['rule']}")
        print("\nSlices (GRU, mean over seeds)")
        print(
            slices[
                ["variant", "slice", "value", "h", "n_scored", "wape_mean", "wape_std"]
            ].to_string(index=False, float_format="%.4f", na_rep=UNDEFINED)
        )


@register
class CompareCommand(Command):
    """Compare the baselines and the final models on the validation origins."""

    name = "compare"
    help = "Compare the baselines and the final models on the validation period."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        from src.application.comparison import DEFAULT_RUNS

        parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)

    def run(self, args: argparse.Namespace) -> int:
        from src.application.comparison import (
            FAMILY_HORIZON,
            FAMILY_RUNS,
            comparison_table,
            family_table,
            horizon_curves,
        )
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT
        from src.infrastructure.plotting.comparison import plot_wape_by_horizon
        from src.infrastructure.reporting.comparison import (
            write_comparison,
            write_family_table,
        )
        from src.interfaces.composition import result_store

        config = load_config(BASE_CONFIG_PATH)
        seeds = config["stability_seeds"]
        results = result_store(config)
        results_dir = PROJECT_ROOT / config["paths"]["results"]
        metrics_dir = results_dir / "metrics"

        comparison = comparison_table(results, args.runs, seeds)
        write_comparison(comparison, metrics_dir / f"compare_{PERIOD}.csv")
        print(
            "WAPE (mean over seeds, std) and gain_vs_best_naive on validation "
            "(h = 7, 14, 28 days)"
        )
        print(comparison.to_string(index=False, float_format="%.4f", na_rep="-"))

        family_runs = [run for run in FAMILY_RUNS if run in args.runs]
        families = family_table(results, family_runs, seeds, FAMILY_HORIZON)
        write_family_table(
            families, metrics_dir / f"compare_{PERIOD}_family_h{FAMILY_HORIZON}.csv"
        )
        print(f"\nWAPE by family at h = {FAMILY_HORIZON} days (mean over seeds)")
        print(families.to_string(float_format="%.4f", na_rep=UNDEFINED))

        figure_path = results_dir / "figures" / f"compare_wape_by_horizon_{PERIOD}.png"
        plot_wape_by_horizon(
            horizon_curves(results, args.runs, seeds),
            figure_path,
            config["figures"]["dpi"],
        )
        print(f"\nSaved {figure_path.relative_to(PROJECT_ROOT)}")
        return 0
