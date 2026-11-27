"""Shared figure style: one fixed colour per model across every figure."""

from __future__ import annotations

import matplotlib.pyplot as plt

# Colour-blind-safe Okabe-Ito colours; a model keeps its colour in every figure.
MODEL_COLORS = {
    "naive_lag7": "#7F7F7F",
    "naive_lag364": "#E69F00",
    "naive_mean4w": "#56B4E9",
    "gru": "#D55E00",
    "transformer": "#CC79A7",
    "lgbm": "#000000",
}
# Runs are named {model}_{feature group}: the colour follows the model, the
# line style the feature group.
GROUP_LINESTYLES = {"A": "--", "B": "-", "C": ":"}
# Observed sales: the remaining Okabe-Ito colour, distinct from every model.
ACTUAL_COLOR = "#009E73"
GRID_ALPHA = 0.3


def model_color(name: str) -> str:
    """Colour of a model; unknown models fail so every model gets a fixed colour."""
    if name not in MODEL_COLORS:
        raise KeyError(f"No colour defined for model '{name}' in MODEL_COLORS.")
    return MODEL_COLORS[name]


def run_style(run_name: str) -> dict[str, str]:
    """Colour and line style of a baseline name or of a ``{model}_{group}`` run."""
    if run_name in MODEL_COLORS:
        return {"color": MODEL_COLORS[run_name], "linestyle": "-"}
    model, _, group = run_name.rpartition("_")
    if group not in GROUP_LINESTYLES:
        raise KeyError(
            f"Run '{run_name}' is not a known model or a {{model}}_{{group}} name."
        )
    return {"color": model_color(model), "linestyle": GROUP_LINESTYLES[group]}


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Title, axis labels, legend and a light grid."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=GRID_ALPHA)
    ax.legend()
