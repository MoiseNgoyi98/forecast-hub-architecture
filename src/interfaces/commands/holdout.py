"""The test period: ``evaluate-test`` (once, guarded) and ``summarize-test``.

``evaluate-test`` is the only code path that reads the test period. It refuses
to run without --unlock-test, with uncommitted source changes, or when the
freeze tag of configs/test.yaml does not point at HEAD; configs/base.yaml
keeps ``allow_test: false`` and the lock is opened in memory only. It refuses
to start when test results exist unless --resume is given, rebuilds every
refit configuration before the first run, and evaluates each planned run in
its own process (PyTorch and LightGBM cannot share one).
"""

from __future__ import annotations

import argparse
import os
import time

from src.interfaces.commands.base import Command, register

SHOWN_COLUMNS = ["h", "mae", "rmse", "wape", "mase", "gain_vs_naive"]
SUMMARY_COLUMNS = [
    "model",
    "h",
    "wape_mean",
    "wape_std",
    "mase_mean",
    "gain_vs_naive_mean",
]
SECONDS_PER_MINUTE = 60


def print_now(message: str) -> None:
    """Progress lines appear before the run they announce starts."""
    print(message, flush=True)


@register
class EvaluateTestCommand(Command):
    """Refit the final models and evaluate them once on the test period."""

    name = "evaluate-test"
    help = (
        "Refit the final models on train + validation and evaluate them once "
        "on the test period."
    )

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--unlock-test",
            action="store_true",
            help="required: confirms that the single test evaluation should run",
        )
        parser.add_argument(
            "--resume",
            action="store_true",
            help="skip runs whose test metrics exist (after an interrupted evaluation)",
        )
        # One planned run, in the process the evaluation starts for it.
        parser.add_argument(
            "--only", default=None, metavar="RUN_NAME", help=argparse.SUPPRESS
        )

    def run(self, args: argparse.Namespace) -> int:
        # Must be set before PyTorch is imported, which happens below at the earliest.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        from src.application.refit import (
            authorize_test_access,
            evaluation_plan,
            run_test_evaluation,
        )
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import (
            BASE_CONFIG_PATH,
            PROJECT_ROOT,
            TEST_CONFIG_PATH,
        )
        from src.interfaces.composition import (
            config_source,
            result_store,
            run_launcher,
            run_registry,
        )

        test_plan_config = load_config(TEST_CONFIG_PATH)
        config = load_config(BASE_CONFIG_PATH)
        authorize_test_access(
            args.unlock_test, test_plan_config["freeze_tag"], run_registry(config)
        )

        plan = evaluation_plan(test_plan_config, config, config_source())
        results_dir = PROJECT_ROOT / test_plan_config["results_dir"]

        if args.only is not None:
            runs = {run.name: run for run in plan}
            if args.only not in runs:
                raise SystemExit(f"'{args.only}' is not in the test plan.")
            evaluate_one(runs[args.only], config, results_dir)
            return 0

        start = time.perf_counter()
        run_test_evaluation(
            plan,
            config,
            run_launcher(),
            result_store(config, results_dir),
            config_source(),
            str(results_dir),
            resume=args.resume,
            progress=print_now,
        )
        print(f"\nTest evaluation finished in {time.perf_counter() - start:.1f} s.")
        return 0


def evaluate_one(run, config: dict, results_dir) -> None:
    """Evaluate one planned run in this process, with the test lock open in memory."""
    from src.application.refit import TEST_PERIOD, evaluate_planned_run, unlocked
    from src.infrastructure.config import load_feature_config
    from src.infrastructure.panel_store import load_panel
    from src.interfaces.composition import (
        config_source,
        model_factory,
        result_store,
        run_registry,
    )

    # No global set_seed here: it imports PyTorch, whose OpenMP runtime crashes
    # LightGBM in the same process. Each model seeds itself (the networks in fit,
    # LightGBM through its params); the baselines are deterministic.
    test_config = unlocked(config)
    panel = load_panel(test_config)
    result, summary = evaluate_planned_run(
        run,
        test_config,
        load_feature_config(),
        panel,
        result_store(config, results_dir),
        run_registry(config),
        model_factory(results_dir),
        config_source(),
    )
    if summary is not None:
        print(
            f"\n{run.name}: refit {summary['epochs']} epochs/rounds "
            f"on {summary['device']} in "
            f"{summary['training_seconds']:.1f} s"
        )
    print(f"\n{run.name} on {TEST_PERIOD}")
    print(result.metrics[SHOWN_COLUMNS].to_string(index=False, float_format="%.4f"))


@register
class SummarizeTestCommand(Command):
    """Summarise the single test evaluation from the stored results."""

    name = "summarize-test"
    help = "Summarise the single test evaluation (reads stored results only, never the panel)."

    def run(self, args: argparse.Namespace) -> int:
        from src.application.analysis.holdout import (
            group_wape,
            mark_undefined,
            seed_summary,
            val_vs_test,
        )
        from src.application.refit import TEST_PERIOD, evaluation_plan
        from src.application.test_summary import (
            SLICE_HORIZONS,
            horizon_curves,
            runs_by_label,
            runtime_table,
            test_tables,
            validation_tables,
        )
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import (
            ABLATION_DIR,
            BASE_CONFIG_PATH,
            PROJECT_ROOT,
            TEST_CONFIG_PATH,
        )
        from src.infrastructure.plotting.holdout import plot_wape_by_horizon
        from src.infrastructure.reporting.holdout import write_test_table
        from src.interfaces.composition import (
            config_source,
            result_store,
            run_registry,
        )

        config = load_config(BASE_CONFIG_PATH)
        test_config = load_config(TEST_CONFIG_PATH)
        seeds, horizons = config["stability_seeds"], config["horizons"]
        results_dir = PROJECT_ROOT / config["paths"]["results"]
        test_dir = PROJECT_ROOT / test_config["results_dir"]
        tests = result_store(config, test_dir)
        labels = runs_by_label(evaluation_plan(test_config, config, config_source()))

        # Each table is written as soon as it is computed, before the next reads.
        by_label = test_tables(labels, tests)
        summary = seed_summary(by_label, horizons)
        write_test_table(
            mark_undefined(summary, ["wape_mean"]), test_dir / "test_summary.csv"
        )
        print("Test scores, mean (std) over seeds, h = 7, 14, 28 days")
        print(
            summary[SUMMARY_COLUMNS].to_string(
                index=False, float_format="%.4f", na_rep="-"
            )
        )

        val_tables = {
            label: validation_tables(
                label, result_store(config), result_store(config, ABLATION_DIR), seeds
            )
            for label in labels
        }
        change = val_vs_test(val_tables, by_label, horizons)
        write_test_table(
            mark_undefined(change, ["val_wape_mean", "test_wape_mean"]),
            test_dir / "val_vs_test.csv",
        )
        print("\nValidation vs test WAPE (mean over seeds)")
        print(change.to_string(index=False, float_format="%.4f", na_rep="-"))

        for column, suffix in (("family", "_by_family"), ("store_nbr", "_by_store")):
            slices = group_wape(
                test_tables(labels, tests, suffix), column, SLICE_HORIZONS
            )
            name = "family" if column == "family" else "store"
            write_test_table(
                mark_undefined(slices, ["wape_mean"]),
                test_dir / f"test_wape_by_{name}.csv",
            )

        run_names = [name for names in labels.values() for name in names]
        runtimes = runtime_table(run_registry(config).rows(), run_names)
        write_test_table(runtimes, test_dir / "test_runtime.csv")
        print("\nRuntime per test run (s)")
        print(runtimes.to_string(index=False, float_format="%.1f"))
        total = runtimes["total_s"].sum()
        print(
            f"Total: {total:.1f} s ({total / SECONDS_PER_MINUTE:.1f} min) "
            f"over {len(runtimes)} runs"
        )

        curves = horizon_curves(test_tables(labels, tests, "_by_h"))
        predictions = tests.predictions(
            config["evaluation"]["baseline_model"], TEST_PERIOD
        )
        figure_path = results_dir / "figures" / "test_wape_by_horizon.png"
        plot_wape_by_horizon(
            curves,
            predictions["origin_date"].nunique(),
            figure_path,
            config["figures"]["dpi"],
        )
        print(f"\nSaved {figure_path.relative_to(PROJECT_ROOT)}")
        return 0
