"""Evaluate the simple baselines on the validation period.

Usage (from the project root):
    python scripts/run_baseline.py [--official]

Writes the predictions and metrics CSV files of naive_lag7, naive_lag364 and
naive_mean4w under results/, and results/figures/baseline_wape_by_horizon_val.png.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

# Running `python scripts/run_baseline.py` puts scripts/ on sys.path, not the root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.backtest import fill_best_naive_gain, run_backtest
from src.domain.baselines import SeasonalMean, SeasonalNaive
from src.infrastructure.config import load_config
from src.infrastructure.panel_store import load_panel
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.plotting.style import model_color, style_axes
from src.infrastructure.run_registry import require_clean_worktree
from src.infrastructure.torch.seed import set_seed
from src.interfaces.composition import result_store, run_registry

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


def plot_wape_by_horizon(
    tables: dict[str, pd.DataFrame], n_origins: int, path: Path, dpi: int
) -> None:
    """Validation WAPE by horizon of each baseline."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, table in tables.items():
        ax.plot(
            table["h"],
            table["wape"],
            marker="o",
            markersize=3,
            color=model_color(name),
            label=name,
        )
    style_axes(
        ax,
        title=f"Simple baselines: WAPE by horizon (validation, {n_origins} origins)",
        xlabel="Horizon h (days after the origin)",
        ylabel="WAPE (total abs. error / total sales)",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--official",
        action="store_true",
        help="refuse to run unless the source paths are committed (reported runs)",
    )
    return parser.parse_args()


def main() -> None:
    if parse_args().official:
        require_clean_worktree()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(BASE_CONFIG_PATH)
    set_seed(config["seed"])
    panel = load_panel(config)
    baseline = config["evaluation"]["baseline_model"]
    results, registry = result_store(config), run_registry(config)

    # The reference baseline runs first: the gain of the others is read from its files.
    models = sorted(
        (SeasonalNaive(season) for season in config["baselines"]["seasons"]),
        key=lambda model: model.name != baseline,
    )
    by_h, runtimes = {}, {}
    for model in models:
        start = time.perf_counter()
        result = run_backtest(
            model, panel, PERIOD, config, results, registry, baseline=baseline
        )
        runtimes[model.name] = time.perf_counter() - start
        by_h[model.name] = result.metrics_by_h
        n_origins = result.predictions["origin_date"].nunique()

    # A baseline's gain vs the best baseline needs every baseline's scores first.
    fill_best_naive_gain(PERIOD, config, results)

    # The seasonal mean is a stronger simple comparison, scored against the stored
    # naive references like any other model.
    mean_model = SeasonalMean(config["baselines"]["mean_weeks"])
    start = time.perf_counter()
    result = run_backtest(
        mean_model, panel, PERIOD, config, results, registry, baseline=baseline
    )
    runtimes[mean_model.name] = time.perf_counter() - start
    by_h[mean_model.name] = result.metrics_by_h
    metrics_dir = PROJECT_ROOT / config["paths"]["results"] / "metrics"
    for name, runtime in runtimes.items():
        metrics = pd.read_csv(metrics_dir / f"{name}_{PERIOD}.csv")
        print(f"\n{name} on {PERIOD} (runtime {runtime:.1f} s)")
        print(metrics[SHOWN_COLUMNS].to_string(index=False, float_format="%.4f"))

    figure_path = (
        PROJECT_ROOT
        / config["paths"]["results"]
        / "figures"
        / "baseline_wape_by_horizon_val.png"
    )
    plot_wape_by_horizon(by_h, n_origins, figure_path, config["figures"]["dpi"])
    print(f"\nSaved {figure_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
