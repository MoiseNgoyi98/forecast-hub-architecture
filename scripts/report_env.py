"""Write the environment and compute-budget documents from the run registry.

Usage (from the project root):
    python scripts/report_env.py

Reads results/runs/runs.csv and writes docs/environment.md (hardware,
software, seeds, subset, configuration files) and docs/compute_budget.md
(compute time per model and in total).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.run_registry import environment, git_state, subset_hash

TEST_PERIOD = "test"
SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600


def markdown_table(table: pd.DataFrame) -> str:
    """Render a table as Markdown."""
    header = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in table.itertuples(index=False)
    ]
    return "\n".join([header, rule, *rows])


def environment_document(config: dict, runs: pd.DataFrame) -> str:
    """Text of docs/environment.md: hardware, software, seeds and devices."""
    env = environment()
    commit, dirty = git_state()
    devices = (
        ", ".join(sorted(runs["device"].dropna().astype(str).unique())) or "none yet"
    )
    lines = [
        "# Environment",
        "",
        "Hardware and software used for every run reported in this project. Each run",
        "also records its own environment in `results/runs/runs.csv`.",
        "",
        "## Hardware",
        "",
        f"- Chip: {env['chip']}",
        f"- Memory: {env['ram_gb']} GB",
        f"- Operating system: {env['os']}",
        f"- Training devices used: {devices} (MPS = Apple GPU through PyTorch).",
        "",
        "## Software",
        "",
        f"- Python {env['python']}",
        *(f"- {name} {env[name]}" for name in ("torch", "numpy", "pandas", "lightgbm")),
        "- Exact versions of every package: `requirements.txt`.",
        "",
        "## Reproducibility",
        "",
        f"- Code version when this file was written: commit `{commit}`"
        + (" with uncommitted changes" if dirty else "")
        + ".",
        f"- Base seed: {config['seed']}; stability seeds: "
        + ", ".join(str(seed) for seed in config["stability_seeds"])
        + ".",
        f"- Data subset: `configs/subset.yaml` (fingerprint `{subset_hash()}`).",
        (
            "- Configuration: `configs/base.yaml`, `configs/features.yaml`,"
            " `configs/models/*.yaml`; each run stores the hash of its configuration."
        ),
        "- Mixed precision is not used; every model trains in float32.",
        (
            "- Seeded runs are bit-for-bit reproducible on the CPU; on the MPS GPU,"
            " repeated runs can differ slightly because some GPU kernels are not deterministic."
        ),
        "",
    ]
    return "\n".join(lines)


def minutes_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Runs and compute minutes per model, largest first."""
    per_model = (
        runs.groupby("model")
        .agg(
            runs=("run_name", "size"),
            train_s=("train_s", "sum"),
            inference_s=("inference_s", "sum"),
            total_s=("total_s", "sum"),
        )
        .sort_values("total_s", ascending=False)
    )
    return pd.DataFrame(
        {
            "model": per_model.index,
            "runs": per_model["runs"].to_numpy(),
            "training (min)": (per_model["train_s"] / SECONDS_PER_MINUTE)
            .round(2)
            .to_numpy(),
            "inference (min)": (per_model["inference_s"] / SECONDS_PER_MINUTE)
            .round(2)
            .to_numpy(),
            "total (min)": (per_model["total_s"] / SECONDS_PER_MINUTE)
            .round(2)
            .to_numpy(),
        }
    )


def duration(seconds: float) -> str:
    """Seconds as minutes and hours."""
    return f"{seconds / SECONDS_PER_MINUTE:.1f} minutes ({seconds / SECONDS_PER_HOUR:.2f} hours)"


def compute_budget_document(runs: pd.DataFrame) -> str:
    """Text of docs/compute_budget.md: run time of final, dropped and test runs."""
    is_dropped = runs["status"] == "dropped"
    is_test = runs["period"] == TEST_PERIOD
    final, dropped = runs.loc[~is_dropped & ~is_test], runs.loc[is_dropped]
    test = runs.loc[is_test]
    lines = [
        "# Compute budget",
        "",
        "Compute time of every registered run (`results/runs/runs.csv`), including",
        "repeated runs. Training covers fitting (with early stopping on validation,",
        "or a fixed number of epochs for the final refit); inference covers the",
        "forecasts of every evaluation origin; the total also includes scoring.",
        "",
        "## Models of the final set (validation)",
        "",
        "Current runs and earlier runs of the same models (superseded).",
        "",
        markdown_table(minutes_table(final)),
        "",
        f"Subtotal: {duration(final['total_s'].sum())} over {len(final)} runs.",
        "",
        "## Final refit and test evaluation",
        "",
    ]
    if test.empty:
        lines += ["Not run yet.", ""]
    else:
        lines += [
            markdown_table(minutes_table(test)),
            "",
            f"Subtotal: {duration(test['total_s'].sum())} over {len(test)} runs.",
            "",
        ]
    lines += [
        "## Models tried during development and dropped",
        "",
    ]
    if dropped.empty:
        lines += ["None.", ""]
    else:
        lines += [
            markdown_table(minutes_table(dropped)),
            "",
            f"Subtotal: {duration(dropped['total_s'].sum())} over {len(dropped)} runs.",
            "",
        ]
    lines += [
        f"**Total: {duration(runs['total_s'].sum())} over {len(runs)} runs.**",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    config = load_config(BASE_CONFIG_PATH)
    registry = PROJECT_ROOT / config["paths"]["results"] / "runs" / "runs.csv"
    if not registry.exists():
        raise SystemExit(
            f"No run registry at {registry}: run the baselines or a model first."
        )
    runs = pd.read_csv(registry)

    docs = PROJECT_ROOT / "docs"
    (docs / "environment.md").write_text(
        environment_document(config, runs), encoding="utf-8"
    )
    budget = compute_budget_document(runs)
    (docs / "compute_budget.md").write_text(budget, encoding="utf-8")
    print(budget)
    print("Wrote docs/environment.md and docs/compute_budget.md")


if __name__ == "__main__":
    main()
