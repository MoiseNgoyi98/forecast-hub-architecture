"""Compare the baselines and the final models on the validation period.

Usage (from the project root):
    python scripts/compare_models.py
    python scripts/compare_models.py --runs naive_lag364 gru_B lgbm_B

A model trained with the stability seeds (``{run}_seed{n}`` metrics files) is
shown as the mean over its seeds, with the standard deviation in the table and
the min-max range as a band in the figure. Writes:
- results/metrics/compare_val.csv: WAPE (mean, std) and gain_vs_best_naive at
  h = 7, 14, 28 days;
- results/metrics/compare_val_family_h{h}.csv: WAPE by family at one horizon;
- results/figures/compare_wape_by_horizon_val.png: WAPE for h = 1 ... 28.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.analysis.selection import aggregate_over_seeds
from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.plotting.style import run_style, style_axes

PERIOD = "val"
DEFAULT_RUNS = [
    "naive_lag7",
    "naive_lag364",
    "naive_mean4w",
    "gru_B",
    "transformer_B",
    "lgbm_B",
]
FAMILY_RUNS = ["naive_lag364", "gru_B", "transformer_B", "lgbm_B"]
FAMILY_HORIZON = 14
# A WAPE whose denominator (total actual sales) is 0 cannot be computed.
UNDEFINED = "undefined"
BAND_ALPHA = 0.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    return parser.parse_args()


def run_names(metrics_dir: Path, run: str, seeds: list[int]) -> list[str]:
    """The seed runs of ``run`` if they all exist, otherwise the single run."""
    seeded = [f"{run}_seed{seed}" for seed in seeds]
    if all((metrics_dir / f"{name}_{PERIOD}.csv").exists() for name in seeded):
        return seeded
    if not (metrics_dir / f"{run}_{PERIOD}.csv").exists():
        raise FileNotFoundError(f"No {PERIOD} metrics for {run}: run it first.")
    return [run]


def read_tables(
    metrics_dir: Path, names: list[str], suffix: str = ""
) -> list[pd.DataFrame]:
    """Validation metric tables of the given runs."""
    return [pd.read_csv(metrics_dir / f"{name}_{PERIOD}{suffix}.csv") for name in names]


def comparison_table(
    metrics_dir: Path, runs: list[str], seeds: list[int]
) -> pd.DataFrame:
    """One row per model: mean (and std over seeds) of WAPE and gain at each horizon."""
    rows = []
    for run in runs:
        names = run_names(metrics_dir, run, seeds)
        stats = aggregate_over_seeds(
            read_tables(metrics_dir, names), ["wape", "gain_vs_best_naive"]
        ).set_index("h")
        row = {"model": run, "n_seeds": len(names)}
        for h in stats.index:
            row[f"wape_h{h}"] = stats.loc[h, "wape_mean"]
            # A single run has no spread over seeds.
            row[f"wape_h{h}_std"] = (
                stats.loc[h, "wape_std"] if len(names) > 1 else float("nan")
            )
        for h in stats.index:
            row[f"gain_vs_best_naive_h{h}"] = stats.loc[h, "gain_vs_best_naive_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def family_table(
    metrics_dir: Path, runs: list[str], seeds: list[int], horizon: int
) -> pd.DataFrame:
    """WAPE by family at one horizon, averaged over seeds."""
    columns = {}
    for run in runs:
        tables = read_tables(
            metrics_dir, run_names(metrics_dir, run, seeds), "_by_family"
        )
        stacked = pd.concat(tables)
        columns[run] = (
            stacked.loc[stacked["h"] == horizon].groupby("family")["wape"].mean()
        )
    return pd.DataFrame(columns)


def plot_wape_by_horizon(
    metrics_dir: Path, runs: list[str], seeds: list[int], path: Path, dpi: int
) -> None:
    """Validation WAPE by horizon per run: seed mean with a min-max band."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for run in runs:
        names = run_names(metrics_dir, run, seeds)
        stats = aggregate_over_seeds(read_tables(metrics_dir, names, "_by_h"), ["wape"])
        style = run_style(run)
        label = f"{run} (mean of {len(names)} seeds)" if len(names) > 1 else run
        ax.plot(stats["h"], stats["wape_mean"], label=label, linewidth=1.6, **style)
        if len(names) > 1:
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
        title="WAPE by horizon on the validation origins (band: min-max over seeds)",
        xlabel="Horizon h (days after the origin)",
        ylabel="WAPE (total abs. error / total sales)",
    )
    # Outside the axes: with many runs, any inside position hides a curve.
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config(BASE_CONFIG_PATH)
    seeds = config["stability_seeds"]
    results_dir = PROJECT_ROOT / config["paths"]["results"]
    metrics_dir = results_dir / "metrics"

    comparison = comparison_table(metrics_dir, args.runs, seeds)
    comparison.to_csv(metrics_dir / f"compare_{PERIOD}.csv", index=False, na_rep="")
    print(
        "WAPE (mean over seeds, std) and gain_vs_best_naive on validation (h = 7, 14, 28 days)"
    )
    print(comparison.to_string(index=False, float_format="%.4f", na_rep="-"))

    family_runs = [run for run in FAMILY_RUNS if run in args.runs]
    families = family_table(metrics_dir, family_runs, seeds, FAMILY_HORIZON)
    families.to_csv(
        metrics_dir / f"compare_{PERIOD}_family_h{FAMILY_HORIZON}.csv", na_rep=UNDEFINED
    )
    print(f"\nWAPE by family at h = {FAMILY_HORIZON} days (mean over seeds)")
    print(families.to_string(float_format="%.4f", na_rep=UNDEFINED))

    figure_path = results_dir / "figures" / f"compare_wape_by_horizon_{PERIOD}.png"
    plot_wape_by_horizon(
        metrics_dir, args.runs, seeds, figure_path, config["figures"]["dpi"]
    )
    print(f"\nSaved {figure_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
