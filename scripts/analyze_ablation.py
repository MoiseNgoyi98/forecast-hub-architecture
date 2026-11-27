"""Summarise the feature ablation on the validation origins.

Usage (from the project root, after scripts/run_ablation.py):
    python scripts/analyze_ablation.py

Reads the ablation runs in results/ablation/ and writes:
- results/ablation/ablation_val.csv: one row per (model, variant), mean and std
  over seeds of WAPE, MAE and RMSE at h = 7, 14, 28 days, selection score,
  differences from A and B, mean seconds per run;
- results/ablation/ablation_decision.yaml: the pre-registered rule applied;
- results/ablation/ablation_slices_val.csv: GRU A / B / C, WAPE by promotion
  day, holiday-or-event day and family, at the slice horizons;
- results/figures/ablation_val.png and results/figures/ablation_by_horizon_val.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.analysis.ablation import (
    DAY_TYPE_SLICE,
    PROMOTION_SLICE,
    ablation_decision,
    ablation_run_name,
    attach_target_slices,
    feature_changes,
    identical_variants,
    mean_over_seeds,
    slice_wape,
)
from src.application.analysis.selection import aggregate_over_seeds, selection_score
from src.infrastructure.config import load_config, load_feature_config
from src.infrastructure.panel_store import load_panel
from src.infrastructure.paths import (
    ABLATION_CONFIG_PATH,
    ABLATION_DIR,
    BASE_CONFIG_PATH,
)
from src.infrastructure.plotting.style import model_color, run_style, style_axes
from src.interfaces.launch import read_metrics, registered_seconds

PERIOD = "val"
METRIC_COLUMNS = ["wape", "mae", "rmse"]
# A WAPE whose denominator (total actual sales) is 0 cannot be computed.
UNDEFINED = "undefined"
BAND_ALPHA = 0.2
MODEL_LABELS = {"gru": "GRU", "lgbm": "LightGBM"}


def seed_runs(model: str, variant: str, seeds: list[int]) -> list[str]:
    """Run names of one ablation variant, one per seed."""
    return [ablation_run_name(model, variant, seed) for seed in seeds]


def summary_table(
    ablation: dict, feature_config: dict, seeds: list[int], registry: Path
) -> tuple[pd.DataFrame, dict[str, dict[str, list[float]]]]:
    """One row per (model, variant) and the per-seed selection scores."""
    horizons = ablation["score_horizons"]
    rows, scores = [], {}
    for model, variants in ablation["runs"].items():
        scores[model] = {}
        for variant in variants:
            names = seed_runs(model, variant, seeds)
            tables = [read_metrics(ABLATION_DIR, name) for name in names]
            stats = aggregate_over_seeds(tables, METRIC_COLUMNS).set_index("h")
            scores[model][variant] = [selection_score(t, horizons) for t in tables]
            row = {
                "model": model,
                "variant": variant,
                "features": feature_changes(variant, feature_config),
                "n_seeds": len(names),
            }
            for h in horizons:
                for metric in METRIC_COLUMNS:
                    row[f"{metric}_h{h}_mean"] = stats.loc[h, f"{metric}_mean"]
                    row[f"{metric}_h{h}_std"] = stats.loc[h, f"{metric}_std"]
            row["score_mean"] = float(np.mean(scores[model][variant]))
            row["score_std"] = float(np.std(scores[model][variant], ddof=1))
            row["score_min"] = float(np.min(scores[model][variant]))
            row["score_max"] = float(np.max(scores[model][variant]))
            row["seconds_mean"] = float(
                np.mean([registered_seconds(registry, name) for name in names])
            )
            rows.append(row)
    table = pd.DataFrame(rows)
    same = {
        (model, variant): earlier
        for model in scores
        for variant, earlier in identical_variants(scores[model]).items()
    }
    # Empty unless the variant's scores repeat another variant's on every seed.
    table["identical_to"] = [
        same.get((model, variant), "")
        for model, variant in zip(table["model"], table["variant"], strict=True)
    ]
    for reference in ablation["reference_groups"]:
        reference_score = table.loc[table["variant"] == reference].set_index("model")[
            "score_mean"
        ]
        # Positive: the variant has a higher (worse) score than the reference.
        table[f"delta_vs_{reference}"] = table["score_mean"] - table["model"].map(
            reference_score
        )
    return table, scores


def slices_table(ablation: dict, config: dict, seeds: list[int]) -> pd.DataFrame:
    """GRU A / B / C: WAPE by slice at the slice horizons, mean over seeds."""
    panel = load_panel(config)
    model = ablation["slices"]["model"]
    horizons = ablation["slices"]["horizons"]
    slices = [PROMOTION_SLICE, DAY_TYPE_SLICE, "family"]
    parts = []
    for variant in ablation["slices"]["variants"]:
        per_slice = {name: [] for name in slices}
        for run_name in seed_runs(model, variant, seeds):
            predictions = pd.read_csv(
                ABLATION_DIR / "predictions" / f"{run_name}_{PERIOD}.csv",
                parse_dates=["origin_date", "target_date"],
            )
            predictions = attach_target_slices(predictions, panel)
            for name in slices:
                per_slice[name].append(slice_wape(predictions, name, horizons))
        for name in slices:
            stats = mean_over_seeds(per_slice[name], ["h", name])
            stats = stats.rename(columns={name: "value"})
            stats.insert(0, "slice", name)
            stats.insert(0, "variant", variant)
            stats.insert(0, "model", model)
            parts.append(stats)
    return pd.concat(parts, ignore_index=True)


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


def plot_by_horizon(ablation: dict, seeds: list[int], path: Path, dpi: int) -> None:
    """WAPE for h = 1 ... 28 of groups A, B and C, mean over seeds with min-max band."""
    models = list(ablation["runs"])
    fig, axes = plt.subplots(1, len(models), figsize=(12, 4.5), sharey=True)
    for ax, model in zip(axes, models, strict=True):
        for group in ablation["horizon_curves"]:
            names = seed_runs(model, group, seeds)
            tables = [
                pd.read_csv(ABLATION_DIR / "metrics" / f"{name}_{PERIOD}_by_h.csv")
                for name in names
            ]
            stats = aggregate_over_seeds(tables, ["wape"])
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


def main() -> None:
    config = load_config(BASE_CONFIG_PATH)
    ablation = load_config(ABLATION_CONFIG_PATH)
    feature_config = load_feature_config()
    seeds = config["stability_seeds"]
    results_dir = PROJECT_ROOT / config["paths"]["results"]
    registry = results_dir / "runs" / "runs.csv"
    dpi = config["figures"]["dpi"]

    table, scores = summary_table(ablation, feature_config, seeds, registry)
    table.to_csv(ABLATION_DIR / f"ablation_{PERIOD}.csv", index=False)

    decision_model = ablation["decision_model"]
    group, reason = ablation_decision(
        scores[decision_model], ablation["final_group"], ablation["margin_factor"]
    )
    decision = {
        "model": decision_model,
        "final_group": group,
        "rule": reason,
        "seed_scores": scores,
    }
    (ABLATION_DIR / "ablation_decision.yaml").write_text(
        yaml.safe_dump(decision, sort_keys=False)
    )

    slices = slices_table(ablation, config, seeds)
    slices.to_csv(
        ABLATION_DIR / f"ablation_slices_{PERIOD}.csv", index=False, na_rep=UNDEFINED
    )

    figures = results_dir / "figures"
    plot_scores(table, ablation, figures / f"ablation_{PERIOD}.png", dpi)
    plot_by_horizon(ablation, seeds, figures / f"ablation_by_horizon_{PERIOD}.png", dpi)

    shown = ["model", "variant", "score_mean", "score_std", "identical_to"]
    shown += [f"delta_vs_{name}" for name in ablation["reference_groups"]]
    print("Feature ablation on validation (score: mean WAPE over h = 7, 14, 28 days)")
    print(table[shown].to_string(index=False, float_format="%.4f"))
    print(f"\nDecision ({decision_model}): {reason}")
    print("\nSlices (GRU, mean over seeds)")
    print(
        slices[
            ["variant", "slice", "value", "h", "n_scored", "wape_mean", "wape_std"]
        ].to_string(index=False, float_format="%.4f", na_rep=UNDEFINED)
    )


if __name__ == "__main__":
    main()
