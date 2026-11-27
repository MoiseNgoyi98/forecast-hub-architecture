"""Refit the final models on train + validation and evaluate them once on the test period.

Usage (from the project root, on the commit tagged by configs/test.yaml):
    python scripts/evaluate_test.py --unlock-test [--resume]

This is the only code path that reads the test period. It refuses to run
without --unlock-test, with uncommitted source changes, or when the freeze tag
does not point at HEAD. configs/base.yaml keeps ``allow_test: false``: the lock
is opened in memory only. The plan (configs/test.yaml) runs the baselines
first, then every learned run, each in its own process (PyTorch and LightGBM
cannot share one). Results go to results/test/; every run is registered in
results/runs/runs.csv with period = test.
"""

from __future__ import annotations

import os

# Must be set before torch is imported anywhere.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.backtest import fill_best_naive_gain
from src.application.refit import (
    TEST_PERIOD,
    PlannedRun,
    authorize_test_access,
    evaluate_baseline,
    evaluation_plan,
    refit_and_evaluate,
    refit_model_config,
    unlocked,
)
from src.infrastructure.config import load_config, load_feature_config
from src.infrastructure.panel_store import load_panel
from src.infrastructure.paths import BASE_CONFIG_PATH, TEST_CONFIG_PATH
from src.interfaces.composition import (
    config_source,
    model_factory,
    result_store,
    run_registry,
)

SHOWN_COLUMNS = ["h", "mae", "rmse", "wape", "mase", "gain_vs_naive"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    parser.add_argument(
        "--only", default=None, metavar="RUN_NAME", help=argparse.SUPPRESS
    )
    return parser.parse_args()


def metrics_path(results_dir: Path, run_name: str) -> Path:
    """Test metrics file of one run."""
    return results_dir / "metrics" / f"{run_name}_{TEST_PERIOD}.csv"


def run_one(run: PlannedRun, config: dict, results_dir: Path) -> None:
    """Evaluate one planned run in this process, with the test lock open in memory."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    # No global set_seed here: it imports PyTorch, whose OpenMP runtime crashes
    # LightGBM in the same process. Each model seeds itself (the networks in fit,
    # LightGBM through its params); the baselines are deterministic.
    test_config = unlocked(config)
    panel = load_panel(test_config)
    results, registry = result_store(config, results_dir), run_registry(config)
    if run.is_baseline:
        result = evaluate_baseline(run, test_config, panel, results, registry)
    else:
        outcome = refit_and_evaluate(
            run,
            test_config,
            load_feature_config(),
            panel,
            results,
            registry,
            model_factory(results_dir),
            config_source(),
        )
        result = outcome.backtest
        print(
            f"\n{run.name}: refit {outcome.summary['epochs']} epochs/rounds "
            f"on {outcome.summary['device']} in "
            f"{outcome.summary['training_seconds']:.1f} s"
        )
    print(f"\n{run.name} on {TEST_PERIOD}")
    print(result.metrics[SHOWN_COLUMNS].to_string(index=False, float_format="%.4f"))


def launch(run: PlannedRun) -> None:
    """Run one planned run in a fresh interpreter; fails if the run fails."""
    script = str(Path(__file__).resolve())
    command = [sys.executable, script, "--unlock-test", "--only", run.name]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    args = parse_args()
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
        run_one(runs[args.only], config, results_dir)
        return

    # Rebuild every refit configuration before the first run, so that a frozen
    # file that no longer matches its selection fails before any test score exists.
    for run in plan:
        if not run.is_baseline:
            refit_model_config(run.model, run.refit_epochs, config_source())
    done = [run for run in plan if metrics_path(results_dir, run.name).exists()]
    if done and not args.resume:
        raise SystemExit(
            f"{len(done)} test run(s) already have results in {results_dir}. The test "
            "period is evaluated once: use --resume after an interruption only."
        )

    start = time.perf_counter()
    print(f"{len(plan)} test runs")
    baselines = [run for run in plan if run.is_baseline]
    learned = [run for run in plan if not run.is_baseline]
    for run in baselines + learned:
        if metrics_path(results_dir, run.name).exists():
            print(f"skip {run.name} (results exist)")
        else:
            print(f"run {run.name}", flush=True)
            launch(run)
        # The baselines' own best-naive gain needs every seasonal-naive score first.
        if run == baselines[-1]:
            fill_best_naive_gain(TEST_PERIOD, config, result_store(config, results_dir))
    print(f"\nTest evaluation finished in {time.perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    main()
