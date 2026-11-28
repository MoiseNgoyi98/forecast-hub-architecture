"""Figures of the feature ablation on the validation origins."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import pandas as pd

from src.infrastructure.plotting.style import model_color, run_style, style_axes

BAND_ALPHA = 0.2
MODEL_LABELS = {"gru": "GRU", "lgbm": "LightGBM"}


def plot_scores(table: pd.DataFrame, ablation: dict, path: Path, dpi: int) -> None:
    """Selection score per variant, min-max over seeds; A and B highlighted."""
    models = list(ablation["runs"])
    widths = [len(ablation["runs"][model]) for model in models]
    fig, axes = plt.subplots(
        1, len(models), figsize=(12, 5), sharey=True, width_ratios=widths
    )
    references = ablation["reference_groups"]
    for ax, model in zip(axes, models, strict=True):
        rows = table.loc[table["model"] == model].reset_index(drop=True)
        color = model_color(model)
        for x, row in rows.iterrows():
            highlighted = row["variant"] in references
            ax.errorbar(
                x,
                row["score_mean"],
                yerr=[
                    [row["score_mean"] - row["score_min"]],
                    [row["score_max"] - row["score_mean"]],
                ],
                fmt="o",
                color=color,
                markerfacecolor=color if highlighted else "white",
                markersize=9 if highlighted else 6,
                capsize=4,
            )
        final = rows.loc[rows["variant"] == ablation["final_group"], "score_mean"].iloc[
            0
        ]
        ax.axhline(
            final,
            color=color,
            linestyle="--",
            linewidth=1,
            label=f"{ablation['final_group']} (final feature set), mean",
        )
        for x, row in rows.iterrows():
            if row["identical_to"]:
                ax.annotate(
                    f"identical to {row['identical_to']}\n(same inputs)",
                    (x, row["score_mean"]),
                    # Left of the point, clear of its error bar.
                    xytext=(-12, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=8,
                )
        ax.set_xticks(range(len(rows)), rows["variant"], rotation=35, ha="right")
        for label in ax.get_xticklabels():
            if label.get_text() in references:
                label.set_fontweight("bold")
        style_axes(
            ax,
            title=MODEL_LABELS[model],
            xlabel="Feature variant (A and B: filled, bold)",
            ylabel="Mean WAPE over h = 7, 14, 28 days" if ax is axes[0] else "",
        )
    fig.suptitle(
        "Feature ablation on the validation origins "
        "(point: mean of 3 seeds; bar: min-max over seeds)"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_by_horizon(
    curves: dict[str, dict[str, pd.DataFrame]], path: Path, dpi: int
) -> None:
    """WAPE for h = 1 ... 28 of groups A, B and C, mean over seeds with min-max band."""
    models = list(curves)
    fig, axes = plt.subplots(1, len(models), figsize=(12, 4.5), sharey=True)
    for ax, model in zip(axes, models, strict=True):
        for group, stats in curves[model].items():
            style = run_style(f"{model}_{group}")
            ax.plot(stats["h"], stats["wape_mean"], label=group, linewidth=1.6, **style)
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
            title=f"{MODEL_LABELS[model]}: groups A, B, C",
            xlabel="Horizon h (days after the origin)",
            ylabel="WAPE (total abs. error / total sales)" if ax is axes[0] else "",
        )
    fig.suptitle(
        "WAPE by horizon on the validation origins (line: mean of 3 seeds; "
        "band: min-max over seeds)"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
