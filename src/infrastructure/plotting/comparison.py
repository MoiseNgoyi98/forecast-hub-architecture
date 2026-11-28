"""Figure of the model comparison: validation WAPE by horizon per run."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

from src.infrastructure.plotting.style import run_style, style_axes

BAND_ALPHA = 0.2


def plot_wape_by_horizon(
    curves: dict[str, tuple[pd.DataFrame, int]], path: Path, dpi: int
) -> None:
    """Validation WAPE by horizon per run: seed mean with a min-max band."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for run, (stats, n_seeds) in curves.items():
        style = run_style(run)
        label = f"{run} (mean of {n_seeds} seeds)" if n_seeds > 1 else run
        ax.plot(stats["h"], stats["wape_mean"], label=label, linewidth=1.6, **style)
        if n_seeds > 1:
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
