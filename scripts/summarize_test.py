"""Summarise the single test evaluation (reads stored results only, never the panel).

Usage (from the project root, after scripts/evaluate_test.py):
    python scripts/summarize_test.py

Every model of configs/test.yaml is shown as the mean over its runs (three
seeds for a learned model, one run for a baseline). Writes, under results/test/:
- test_summary.csv: MAE, RMSE, WAPE, MASE and gains at h = 7, 14, 28 days
  (mean and std over seeds; WAPE min and max);
- val_vs_test.csv: validation vs test WAPE per model and horizon;
- test_wape_by_family.csv, test_wape_by_store.csv: WAPE per slice at h = 7, 28;
- test_runtime.csv: compute time of every test run (from the run registry);
and results/figures/test_wape_by_horizon.png (h = 1 ... 28, band: min-max over seeds).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.analysis.ablation import ablation_run_name
from src.application.analysis.holdout import (
    group_wape,
    mark_undefined,
    seed_summary,
    val_vs_test,
)
from src.application.analysis.selection import aggregate_over_seeds
from src.application.refit import TEST_PERIOD, evaluation_plan
from src.infrastructure.config import load_config
from src.infrastructure.paths import ABLATION_DIR, BASE_CONFIG_PATH, TEST_CONFIG_PATH
from src.infrastructure.plotting.style import run_style, style_axes
from src.interfaces.composition import config_source

VAL_PERIOD = "val"
# Slices are compared at the shortest and the longest official horizon.
SLICE_HORIZONS = [7, 28]
BAND_ALPHA = 0.2
SECONDS_PER_MINUTE = 60
SHOWN_COLUMNS = [
    "model",
    "h",
    "wape_mean",
    "wape_std",
    "mase_mean",
    "gain_vs_naive_mean",
]
RUNTIME_COLUMNS = [
    "run_name",
    "model",
    "group",
    "seed",
    "device",
    "epochs",
    "train_s",
    "inference_s",
    "total_s",
]


def runs_by_label(plan) -> dict[str, list[str]]:
    """Run names per reported model: a baseline name or ``{model}_{group}``."""
    labels: dict[str, list[str]] = defaultdict(list)
    for run in plan:
        label = run.name if run.is_baseline else f"{run.model}_{run.group}"
        labels[label].append(run.name)
    return dict(labels)


def read_runs(metrics_dir: Path, names: list[str], period: str, suffix: str = ""):
    """Metric tables of the given runs for one period."""
    return [pd.read_csv(metrics_dir / f"{name}_{period}{suffix}.csv") for name in names]


def validation_tables(
    label: str, metrics_dir: Path, seeds: list[int]
) -> list[pd.DataFrame]:
    """Validation metrics of a reported model, from the same kind of runs as on test.

    Group B models: the stability seed runs; ``gru_A``: its ablation seed runs;
    baselines: their single run. Seed runs are looked up first, because an
    earlier single run of the same model (``gru_B_val.csv``) also exists.
    """
    stability = [f"{label}_seed{seed}" for seed in seeds]
    if all((metrics_dir / f"{name}_{VAL_PERIOD}.csv").exists() for name in stability):
        return read_runs(metrics_dir, stability, VAL_PERIOD)
    model, _, group = label.rpartition("_")
    ablation = [ablation_run_name(model, group, seed) for seed in seeds]
    ablation_metrics = ABLATION_DIR / "metrics"
    if all(
        (ablation_metrics / f"{name}_{VAL_PERIOD}.csv").exists() for name in ablation
    ):
        return read_runs(ablation_metrics, ablation, VAL_PERIOD)
    return read_runs(metrics_dir, [label], VAL_PERIOD)


def plot_wape_by_horizon(
    tables_by_label: dict[str, list[pd.DataFrame]],
    n_origins: int,
    path: Path,
    dpi: int,
) -> None:
    """Test WAPE by horizon per model: seed mean with a min-max band."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, tables in tables_by_label.items():
        stats = aggregate_over_seeds(tables, ["wape"])
        style = run_style(label)
        name = f"{label} (mean of {len(tables)} seeds)" if len(tables) > 1 else label
        ax.plot(stats["h"], stats["wape_mean"], label=name, linewidth=1.6, **style)
        if len(tables) > 1:
            ax.fill_between(
                stats["h"],
                stats["wape_min"],
                stats["wape_max"],
                color=style["color"],
                alpha=BAND_ALPHA,
                linewidth=0,
            )
    style_axes(
        ax,
        title=f"WAPE by horizon on the test origins ({n_origins} origins; "
        "band: min-max over seeds)",
        xlabel="Horizon h (days after the origin)",
        ylabel="WAPE (total abs. error / total sales)",
    )
    # Outside the axes: with many runs, any inside position hides a curve.
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def runtime_table(registry_path: Path, run_names: list[str]) -> pd.DataFrame:
    """Current registry rows of the test runs, in plan order."""
    runs = pd.read_csv(registry_path)
    current = runs.loc[(runs["period"] == TEST_PERIOD) & (runs["status"] == "current")]
    table = current.set_index("run_name").reindex(run_names).reset_index()
    if table["total_s"].isna().any():
        raise ValueError("Some test runs have no current registry row.")
    return table[RUNTIME_COLUMNS]


def main() -> None:
    config = load_config(BASE_CONFIG_PATH)
    test_config = load_config(TEST_CONFIG_PATH)
    seeds, horizons = config["stability_seeds"], config["horizons"]
    results_dir = PROJECT_ROOT / config["paths"]["results"]
    test_dir = PROJECT_ROOT / test_config["results_dir"]
    test_metrics = test_dir / "metrics"
    labels = runs_by_label(evaluation_plan(test_config, config, config_source()))

    test_tables = {
        label: read_runs(test_metrics, names, TEST_PERIOD)
        for label, names in labels.items()
    }
    summary = seed_summary(test_tables, horizons)
    mark_undefined(summary, ["wape_mean"]).to_csv(
        test_dir / "test_summary.csv", index=False
    )
    print("Test scores, mean (std) over seeds, h = 7, 14, 28 days")
    print(
        summary[SHOWN_COLUMNS].to_string(index=False, float_format="%.4f", na_rep="-")
    )

    val_tables = {
        label: validation_tables(label, results_dir / "metrics", seeds)
        for label in labels
    }
    change = val_vs_test(val_tables, test_tables, horizons)
    mark_undefined(change, ["val_wape_mean", "test_wape_mean"]).to_csv(
        test_dir / "val_vs_test.csv", index=False
    )
    print("\nValidation vs test WAPE (mean over seeds)")
    print(change.to_string(index=False, float_format="%.4f", na_rep="-"))

    for column, suffix in (("family", "_by_family"), ("store_nbr", "_by_store")):
        slices = group_wape(
            {
                label: read_runs(test_metrics, names, TEST_PERIOD, suffix)
                for label, names in labels.items()
            },
            column,
            SLICE_HORIZONS,
        )
        name = "family" if column == "family" else "store"
        mark_undefined(slices, ["wape_mean"]).to_csv(
            test_dir / f"test_wape_by_{name}.csv", index=False
        )

    run_names = [name for names in labels.values() for name in names]
    runtimes = runtime_table(results_dir / "runs" / "runs.csv", run_names)
    runtimes.to_csv(test_dir / "test_runtime.csv", index=False)
    print("\nRuntime per test run (s)")
    print(runtimes.to_string(index=False, float_format="%.1f"))
    total = runtimes["total_s"].sum()
    print(
        f"Total: {total:.1f} s ({total / SECONDS_PER_MINUTE:.1f} min) over {len(runtimes)} runs"
    )

    by_h = {
        label: read_runs(test_metrics, names, TEST_PERIOD, "_by_h")
        for label, names in labels.items()
    }
    predictions = pd.read_csv(
        test_dir / "predictions" / f"{config['evaluation']['baseline_model']}_test.csv",
        usecols=["origin_date"],
    )
    figure_path = results_dir / "figures" / "test_wape_by_horizon.png"
    plot_wape_by_horizon(
        by_h,
        predictions["origin_date"].nunique(),
        figure_path,
        config["figures"]["dpi"],
    )
    print(f"\nSaved {figure_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
