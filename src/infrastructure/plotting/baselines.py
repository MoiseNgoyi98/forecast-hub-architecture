"""Figure of the simple baselines: validation WAPE by horizon."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

from src.infrastructure.plotting.style import model_color, style_axes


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
