"""Golden outputs of the commands: what every action writes must not change.

Each check runs the commands of the command line, in the order of
scripts/reproduce.sh, inside a sandbox: a copy of src/, scripts/, configs/,
docs/ and results/ in a temporary directory, with data/raw/ linked read-only
and the stored panel copied. The commands locate the project from the path of
src/, so they write only into the sandbox; the outputs are compared with the
files of the repository.

Two changes are made to every command run (:func:`run`): the git check of an
official run is skipped (the sandbox is not a checkout) and launching a
training run fails, so the grid, seed and ablation commands only rebuild their
summaries from the stored runs. See tests/golden/README.md.

The model analysis reads stored forecasts that are not part of the project, so
its golden outputs are recorded on substitute inputs built from validation
data only (:func:`run_analysis_sandbox`):

    python -m tests.golden_outputs write-analysis [--overwrite]

The ablation summary and the test summary then run on the same inputs, so
that their slices and figures, which need prediction files, are also checked:

    python -m tests.golden_outputs write-followup [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = Path(__file__).parent / "golden"
ANALYSIS_TABLES = GOLDEN_DIR / "analysis"
ANALYSIS_FIGURES = GOLDEN_DIR / "analysis_figures.json"
# On the same substitute inputs: the ablation slices and figures, and the
# test-summary figure, which the commands sandbox never reaches (they read
# prediction files that are not in the project).
FOLLOWUP_DIR = GOLDEN_DIR / "followup"
FOLLOWUP_RUNS: tuple[tuple[str, ...], ...] = (
    ("ablation", "--summary-only"),
    ("summarize-test",),
)
FOLLOWUP_TABLES = ("results/ablation/ablation_slices_val.csv",)
FOLLOWUP_FIGURES = (
    "results/figures/ablation_val.png",
    "results/figures/ablation_by_horizon_val.png",
    "results/figures/test_wape_by_horizon.png",
)
COPIED = ("src", "scripts", "configs", "docs", "results", "pytest.ini")
TIMEOUT_S = 600

# Commands in the order of scripts/reproduce.sh (report-env first: it reads the
# registry the baselines append to), with the options the golden outputs were
# recorded with. Training is never launched: every grid, seed and ablation run
# is stored.
COMMAND_RUNS: tuple[tuple[str, ...], ...] = (
    ("report-env",),
    ("audit",),
    ("select-subset",),
    ("build-panel",),
    ("build-features",),
    ("baseline",),
    ("grid", "--resume"),
    ("seeds", "--resume"),
    ("compare",),
    ("ablation", "--runs-only", "--resume"),
    ("ablation", "--summary-only"),
    ("summarize-test",),
)
# These two read stored prediction files that are not part of the project;
# they stop there, after writing every table that needs no predictions.
STOP_AT_MISSING_PREDICTIONS = {"ablation --summary-only", "summarize-test"}
MISSING_PREDICTIONS_EXIT = 3

# Fields that describe when or where a run happened, never what it computed.
REGISTRY_IDENTITY = ["run_name", "model", "group", "seed", "config_hash", "subset_hash"]
SUBSET_HASH_LENGTH = 12  # as src/infrastructure/run_registry.py
VOLATILE_METRIC_COLUMNS = ["runtime_s"]
VOLATILE_SUBSET_KEY = "generated"
# The stored subset file is frozen byte for byte (its fingerprint is in every
# run of the registry); its header still names the program that wrote it then.
SUBSET_HEADER_PREFIX = "# Written by "
ENVIRONMENT_SECTIONS = ("## Hardware", "## Software")
ENVIRONMENT_COMMIT_LINE = "- Code version when this file was written:"

NAIVE = ("naive_lag7", "naive_lag364", "naive_mean4w")
EXPECTED_OUTPUTS: dict[str, str] = {
    # report-env
    "docs/forecasting/compute_budget.md": "exact",
    "docs/forecasting/environment.md": "environment",
    # audit
    "docs/forecasting/audit_report.md": "exact",
    "results/audit/audit_summary.json": "exact",
    **{
        f"results/audit/{name}.csv": "exact"
        for name in (
            "family_monthly_level_ratio_train",
            "family_ranking_train",
            "never_selling_pairs_train",
            "store_closures_train",
            "store_first_sale_dates_train",
            "store_ranking_train",
            "zero_share_by_family_train",
            "zero_share_by_store_train",
        )
    },
    **{
        f"results/figures/audit_{name}.png": "pixels"
        for name in (
            "promo_share_by_year_train",
            "store_first_sale_dates",
            "total_daily_sales_train",
            "weekday_profile_train",
            "zero_share_by_family_train",
        )
    },
    # select-subset
    "configs/subset.yaml": "subset",
    "results/audit/subset_structural_check.json": "exact",
    # build-panel
    "data/processed/panel.parquet": "exact",
    "docs/forecasting/data_card.md": "exact",
    "results/figures/clean_example_series_train.png": "pixels",
    # build-features
    **{
        f"models/scalers/{name}.json": "exact"
        for name in ("category_encoder", "covariate_scaler", "target_scaler")
    },
    # baseline
    **{f"results/metrics/{name}_val.csv": "metrics" for name in NAIVE},
    **{f"results/metrics/{name}_val_by_h.csv": "metrics" for name in NAIVE},
    **{f"results/metrics/{name}_val_by_family.csv": "exact" for name in NAIVE},
    **{f"results/metrics/{name}_val_by_store.csv": "exact" for name in NAIVE},
    "results/figures/baseline_wape_by_horizon_val.png": "pixels",
    "results/runs/runs.csv": "registry",
    # grid, seeds
    "results/tuning/grid_val.csv": "exact",
    "results/tuning/selected.yaml": "exact",
    "results/metrics/seeds_val.csv": "exact",
    "results/metrics/main_model.yaml": "exact",
    **{
        f"configs/final/{name}.yaml": "exact" for name in ("gru", "lgbm", "transformer")
    },
    # compare
    "results/metrics/compare_val.csv": "exact",
    "results/metrics/compare_val_family_h14.csv": "exact",
    "results/figures/compare_wape_by_horizon_val.png": "pixels",
    # ablation --summary-only (tables written before the missing predictions)
    "results/ablation/ablation_val.csv": "exact",
    "results/ablation/ablation_decision.yaml": "exact",
    # summarize-test (tables from the stored test metrics, no panel, no model)
    **{
        f"results/test/{name}.csv": "exact"
        for name in (
            "test_summary",
            "val_vs_test",
            "test_wape_by_family",
            "test_wape_by_store",
            "test_runtime",
        )
    },
}
# Written by the baselines but not under version control (no stored copy).
UNTRACKED_OUTPUTS = {f"results/predictions/{name}_val.csv" for name in NAIVE}


# Sandbox


def make_sandbox(root: Path, panel: Path | None = None) -> Path:
    """A copy of the project in ``root`` (data/raw/ linked, panel copied)."""
    for name in COPIED:
        source = PROJECT_ROOT / name
        if source.is_dir():
            shutil.copytree(
                source, root / name, ignore=shutil.ignore_patterns("__pycache__")
            )
        else:
            shutil.copy2(source, root / name)
    (root / "data" / "processed").mkdir(parents=True)
    (root / "data" / "raw").symlink_to(PROJECT_ROOT / "data" / "raw")
    shutil.copy2(
        panel or PROJECT_ROOT / "data" / "processed" / "panel.parquet",
        root / "data" / "processed" / "panel.parquet",
    )
    (root / "models").mkdir()
    return root


def run_command(sandbox: Path, *command: str) -> subprocess.CompletedProcess:
    """Run one command in the sandbox through :func:`run`, in a fresh interpreter."""
    # The sandbox comes first on the path, so its src/ is the one imported;
    # the project root after it provides this module.
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "tests.golden_outputs", "run", *command],
        cwd=sandbox,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )


def run(command: list[str]) -> None:
    """Run a command of the command line in the current directory, without git check or training."""
    sys.path.insert(0, str(Path.cwd()))
    label = " ".join(command)

    def no_training(launcher: Any, run: Any) -> None:
        raise SystemExit(f"{label} tried to launch a run: {run}")

    def no_git_check(*check_args: Any, **kwargs: Any) -> None:
        """The sandbox is not a git checkout."""

    # Patched where they are defined; the commands import them when they run.
    importlib.import_module(
        "src.infrastructure.run_registry"
    ).require_clean_worktree = no_git_check
    # Every launcher the commands build refuses to train.
    launcher = importlib.import_module("src.infrastructure.process_launcher")
    launcher.SubprocessLauncher.launch = no_training
    launcher.SubprocessLauncher.launch_test = no_training

    cli = importlib.import_module("src.interfaces.cli")
    try:
        code = cli.main(command)
    except FileNotFoundError as missing:
        if label in STOP_AT_MISSING_PREDICTIONS and "/predictions/" in str(missing):
            print(f"stopped at missing stored predictions: {missing.filename}")
            raise SystemExit(MISSING_PREDICTIONS_EXIT) from missing
        raise
    raise SystemExit(code)


def written_files(sandbox: Path, since: float) -> set[str]:
    """Files of the sandbox modified after ``since`` (data/raw is a link, not scanned)."""
    return {
        str(path.relative_to(sandbox))
        for path in sandbox.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and "__pycache__" not in path.parts
        and path.stat().st_mtime > since
    }


def run_all_commands(sandbox: Path) -> tuple[dict[str, int], set[str]]:
    """Exit code of every command run and the set of files they wrote."""
    since = time.time()
    time.sleep(0.01)
    exit_codes = {}
    for command in COMMAND_RUNS:
        label = " ".join(command)
        result = run_command(sandbox, *command)
        exit_codes[label] = result.returncode
        if result.returncode not in (0, MISSING_PREDICTIONS_EXIT):
            raise RuntimeError(f"{label} failed:\n{result.stdout}\n{result.stderr}")
    return exit_codes, written_files(sandbox, since)


# Comparison


def pixel_sha256(path: Path) -> str:
    """Fingerprint of the decoded pixels of a PNG (metadata chunks are ignored)."""
    import matplotlib.image as mpimg
    import numpy as np

    pixels = np.ascontiguousarray(mpimg.imread(path))
    digest = hashlib.sha256(str(pixels.shape).encode())
    digest.update(pixels.tobytes())
    return digest.hexdigest()


def _without_volatile_columns(path: Path):
    import pandas as pd

    # Read as text: every remaining value is compared exactly as written.
    return pd.read_csv(path, dtype=str, keep_default_na=False).drop(
        columns=VOLATILE_METRIC_COLUMNS
    )


def _subset_lines(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.startswith((f"{VOLATILE_SUBSET_KEY}:", SUBSET_HEADER_PREFIX))
    ]


def _environment_lines(path: Path) -> list[str]:
    """The document without its commit line and the bullets of the machine sections."""
    kept, in_machine_section = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_machine_section = line.strip() in ENVIRONMENT_SECTIONS
        if line.startswith(ENVIRONMENT_COMMIT_LINE):
            continue
        if in_machine_section and line.startswith("- "):
            continue
        kept.append(line)
    return kept


def _registry_differences(produced: Path, stored: Path, subset_file: Path) -> list[str]:
    """Stored rows unchanged; every appended row repeats the identity of its stored run.

    ``subset_hash`` fingerprints the whole subset file, whose ``generated`` date
    is the date the file was written: an appended row must carry the
    fingerprint of the subset file the run used (``subset_file``), which the
    "subset" rule proves equal to the stored one apart from that date.
    """
    import pandas as pd

    new = pd.read_csv(produced, dtype=str, keep_default_na=False)
    old = pd.read_csv(stored, dtype=str, keep_default_na=False)
    problems = []
    if not new[REGISTRY_IDENTITY].iloc[: len(old)].equals(old[REGISTRY_IDENTITY]):
        problems.append("identity columns of the stored rows changed")
    subset_hash = hashlib.sha256(subset_file.read_bytes()).hexdigest()[
        :SUBSET_HASH_LENGTH
    ]
    compared = [column for column in REGISTRY_IDENTITY if column != "subset_hash"]
    for _, row in new.iloc[len(old) :].iterrows():
        current = old.loc[
            (old["run_name"] == row["run_name"])
            & (old["period"] == row["period"])
            & (old["status"] == "current"),
            compared,
        ]
        if len(current) != 1 or current.iloc[0].to_list() != row[compared].to_list():
            problems.append(
                f"appended row {row['run_name']} differs from its stored run"
            )
        if row["subset_hash"] != subset_hash:
            problems.append(f"appended row {row['run_name']} has another subset hash")
    return problems


def compare(rule: str, produced: Path, stored: Path, sandbox: Path) -> list[str]:
    """Differences between a produced file of ``sandbox`` and its stored copy under ``rule``."""
    if rule == "exact":
        same = produced.read_bytes() == stored.read_bytes()
    elif rule == "pixels":
        same = pixel_sha256(produced) == pixel_sha256(stored)
    elif rule == "metrics":
        same = _without_volatile_columns(produced).equals(
            _without_volatile_columns(stored)
        )
    elif rule == "subset":
        same = _subset_lines(produced) == _subset_lines(stored)
    elif rule == "environment":
        same = _environment_lines(produced) == _environment_lines(stored)
    elif rule == "registry":
        return _registry_differences(
            produced, stored, sandbox / "configs" / "subset.yaml"
        )
    else:
        raise ValueError(f"Unknown comparison rule '{rule}'.")
    return [] if same else [f"{produced.name} differs ({rule})"]


# Model analysis on validation data only

ANALYSIS_SEEDS = (42, 123, 2026)
LEARNED_LABELS = ("gru_B", "transformer_B", "lgbm_B", "gru_A")
ABLATION_SLICE_VARIANTS = ("A", "B", "C")  # configs/ablation.yaml, slices
# The analysis "test" window is the real validation period, its "val" window
# lies in the train period; one origin a week keeps the substitute files small.
SUBSTITUTE_PERIODS = {
    "train": ["2013-01-01", "2015-06-30"],
    "val": ["2015-07-01", "2016-03-31"],
    "test": ["2016-04-01", "2016-12-31"],
}
SUBSTITUTE_ORIGIN_STEP_DAYS = 7


def substitute_config(base: dict[str, Any]) -> dict[str, Any]:
    return {
        **base,
        "periods": SUBSTITUTE_PERIODS,
        "origin_step_days": SUBSTITUTE_ORIGIN_STEP_DAYS,
    }


def _forecast_files(config: dict[str, Any]) -> dict[str, tuple[str, str, int]]:
    """Every forecast file the analysis reads: path -> (period, source model, file index)."""
    files: dict[str, tuple[str, str, int]] = {}
    for baseline in NAIVE:
        files[f"results/test/predictions/{baseline}_test.csv"] = ("test", baseline, 0)
        files[f"results/predictions/{baseline}_val.csv"] = ("val", baseline, 0)
    index = 1
    for label in LEARNED_LABELS:
        model, _, group = label.rpartition("_")
        for seed in ANALYSIS_SEEDS:
            for path, period in (
                (f"results/test/predictions/{label}_refit_seed{seed}_test.csv", "test"),
                (f"results/predictions/{label}_seed{seed}_val.csv", "val"),
                (
                    f"results/ablation/predictions/{model}_{group}_ablation_seed{seed}_val.csv",
                    "val",
                ),
            ):
                files[path] = (period, "naive_lag7", index)
                index += 1
    # Added after the files above, so that their scaling factors do not change:
    # every ablation variant of the slice model that is not a label above.
    for variant in ABLATION_SLICE_VARIANTS:
        for seed in ANALYSIS_SEEDS:
            path = f"results/ablation/predictions/gru_{variant}_ablation_seed{seed}_val.csv"
            if path not in files:
                files[path] = ("val", "naive_lag7", index)
                index += 1
    return files


def write_substitute_forecasts(sandbox: Path, config: dict[str, Any]) -> int:
    """Forecast files of every label and seed, from the seasonal baselines (nothing trained).

    Baselines keep their own forecasts; each learned label and seed gets the
    weekly naive forecast scaled by its own fixed factor, so the seed means and
    the model comparisons have distinct, reproducible values.
    """
    import pandas as pd

    from src.domain.baselines import baseline_model
    from src.domain.evaluation import (
        SERIES_KEYS,
        attach_actuals,
        check_forecast,
        cut_inputs,
    )
    from src.domain.periods import evaluation_origins, slice_period
    from src.infrastructure.panel_store import load_panel

    unlocked = {**config, "allow_test": True}
    panel = load_panel(unlocked, sandbox / "data" / "processed" / "panel.parquet")
    horizon = config["output_length"]
    series = {
        (int(store), str(family))
        for store, family in panel[SERIES_KEYS]
        .drop_duplicates()
        .itertuples(index=False)
    }
    forecasts: dict[tuple[str, str], pd.DataFrame] = {}
    for period in ("val", "test"):
        targets = slice_period(panel, period, unlocked)
        for name in NAIVE:
            model = baseline_model(name, config)
            rows = []
            for origin in evaluation_origins(period, config):
                past, future_known = cut_inputs(panel, origin, horizon)
                forecast = model.predict(past, future_known, origin, config)
                check_forecast(forecast, series, horizon, name)
                rows.append(forecast.assign(origin_date=origin))
            forecasts[(period, name)] = attach_actuals(
                pd.concat(rows, ignore_index=True), targets, name
            )
    files = _forecast_files(config)
    for relative, (period, source, index) in files.items():
        table = forecasts[(period, source)]
        if index:
            table = table.assign(y_pred=table["y_pred"] * (1 + 0.02 * index))
        path = sandbox / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, date_format="%Y-%m-%d")
    return len(files)


def run_analysis_sandbox(root: Path) -> tuple[Path, set[str]]:
    """Run the model analysis on validation data only; return the sandbox and its outputs.

    The sandbox panel holds no row after the real validation end, so the
    analysis cannot read the test period even when it opens the lock.
    """
    import yaml

    from src.infrastructure.config import load_config
    from src.infrastructure.panel_store import load_panel
    from src.infrastructure.paths import BASE_CONFIG_PATH

    base = load_config(BASE_CONFIG_PATH)
    locked_panel = root / "locked_panel.parquet"
    load_panel(base).to_parquet(locked_panel, index=False)
    sandbox = make_sandbox(root / "sandbox", panel=locked_panel)
    config = substitute_config(base)
    (sandbox / "configs" / "base.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    shutil.rmtree(sandbox / "results" / "analysis", ignore_errors=True)
    for figure in (sandbox / "results" / "figures").glob("analysis_*.png"):
        figure.unlink()
    write_substitute_forecasts(sandbox, config)

    since = time.time()
    time.sleep(0.01)
    for command in (("analysis",), *FOLLOWUP_RUNS):
        result = run_command(sandbox, *command)
        if result.returncode != 0:
            raise RuntimeError(
                f"{' '.join(command)} failed:\n{result.stdout}\n{result.stderr}"
            )
    return sandbox, written_files(sandbox, since)


def analysis_outputs(
    sandbox: Path, written: set[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Tables (name -> CSV text) and figures (name -> pixel fingerprint) of the analysis."""
    tables = {
        Path(path).name: (sandbox / path).read_text(encoding="utf-8")
        for path in sorted(written)
        if path.startswith("results/analysis/")
    }
    figures = {
        Path(path).name: pixel_sha256(sandbox / path)
        for path in sorted(written)
        if path.startswith("results/figures/analysis_")
    }
    return tables, figures


def followup_outputs(
    sandbox: Path, written: set[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Ablation slices (name -> CSV text) and the follow-up figures (name -> fingerprint)."""
    missing = (set(FOLLOWUP_TABLES) | set(FOLLOWUP_FIGURES)) - written
    if missing:
        raise RuntimeError(f"Not written on the substitute inputs: {sorted(missing)}")
    tables = {
        Path(path).name: (sandbox / path).read_text(encoding="utf-8")
        for path in FOLLOWUP_TABLES
    }
    figures = {
        Path(path).name: pixel_sha256(sandbox / path) for path in FOLLOWUP_FIGURES
    }
    return tables, figures


def write_followup_fixtures(overwrite: bool) -> None:
    import tempfile

    if FOLLOWUP_DIR.exists() and not overwrite:
        raise FileExistsError(f"{FOLLOWUP_DIR} exists; pass --overwrite to replace it.")
    with tempfile.TemporaryDirectory() as tmp:
        sandbox, written = run_analysis_sandbox(Path(tmp))
        tables, figures = followup_outputs(sandbox, written)
    shutil.rmtree(FOLLOWUP_DIR, ignore_errors=True)
    FOLLOWUP_DIR.mkdir(parents=True)
    for name, text in tables.items():
        (FOLLOWUP_DIR / name).write_text(text, encoding="utf-8")
    (FOLLOWUP_DIR / "figures.json").write_text(
        json.dumps(figures, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(tables)} tables and {len(figures)} figure fingerprints")


def write_analysis_fixtures(overwrite: bool) -> None:
    import tempfile

    if ANALYSIS_TABLES.exists() and not overwrite:
        raise FileExistsError(
            f"{ANALYSIS_TABLES} exists; pass --overwrite to replace it."
        )
    with tempfile.TemporaryDirectory() as tmp:
        sandbox, written = run_analysis_sandbox(Path(tmp))
        tables, figures = analysis_outputs(sandbox, written)
    shutil.rmtree(ANALYSIS_TABLES, ignore_errors=True)
    ANALYSIS_TABLES.mkdir(parents=True)
    for name, text in tables.items():
        (ANALYSIS_TABLES / name).write_text(text, encoding="utf-8")
    ANALYSIS_FIGURES.write_text(json.dumps(figures, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(tables)} tables and {len(figures)} figure fingerprints")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    runner = actions.add_parser("run", help="run one command in the current sandbox")
    runner.add_argument("command", nargs=argparse.REMAINDER)
    writer = actions.add_parser("write-analysis", help="record the analysis fixtures")
    writer.add_argument("--overwrite", action="store_true")
    followup = actions.add_parser(
        "write-followup", help="record the ablation and test-summary fixtures"
    )
    followup.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run(args.command)
    elif args.action == "write-analysis":
        write_analysis_fixtures(args.overwrite)
    else:
        write_followup_fixtures(args.overwrite)


if __name__ == "__main__":
    main()
