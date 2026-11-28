"""Figure of the test evaluation: test WAPE by horizon per model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

from src.infrastructure.plotting.style import run_style, style_axes

BAND_ALPHA = 0.2


def plot_wape_by_horizon(
    curves: dict[str, tuple[pd.DataFrame, int]],
    n_origins: int,
    path: Path,
    dpi: int,
) -> None:
    """Test WAPE by horizon per model: seed mean with a min-max band."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, (stats, n_runs) in curves.items():
        style = run_style(label)
        name = f"{label} (mean of {n_runs} seeds)" if n_runs > 1 else label
        ax.plot(stats["h"], stats["wape_mean"], label=name, linewidth=1.6, **style)
        if n_runs > 1:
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
