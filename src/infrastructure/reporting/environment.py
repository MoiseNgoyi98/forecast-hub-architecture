"""docs/forecasting/environment.md and docs/forecasting/compute_budget.md."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.infrastructure.reporting.markdown import plain_markdown_table

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600
# Minutes per model, total seconds, number of runs.
Section = tuple[pd.DataFrame, float, int]


def environment_document(
    config: dict[str, Any],
    env: dict[str, Any],
    commit: str,
    dirty: bool | None,
    subset_fingerprint: str,
    devices: str,
) -> str:
    """Text of docs/forecasting/environment.md: hardware, software, seeds and devices."""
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
        f"- Data subset: `configs/subset.yaml` (fingerprint `{subset_fingerprint}`).",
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


def duration(seconds: float) -> str:
    """Seconds as minutes and hours."""
    return f"{seconds / SECONDS_PER_MINUTE:.1f} minutes ({seconds / SECONDS_PER_HOUR:.2f} hours)"


def compute_budget_document(
    final: Section, test: Section | None, dropped: Section | None, total: Section
) -> str:
    """Text of docs/forecasting/compute_budget.md: run time of final, dropped and test runs.

    Each section is (minutes per model, total seconds, number of runs); None
    when the section has no run.
    """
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
        plain_markdown_table(final[0]),
        "",
        f"Subtotal: {duration(final[1])} over {final[2]} runs.",
        "",
        "## Final refit and test evaluation",
        "",
    ]
    if test is None:
        lines += ["Not run yet.", ""]
    else:
        lines += [
            plain_markdown_table(test[0]),
            "",
            f"Subtotal: {duration(test[1])} over {test[2]} runs.",
            "",
        ]
    lines += [
        "## Models tried during development and dropped",
        "",
    ]
    if dropped is None:
        lines += ["None.", ""]
    else:
        lines += [
            plain_markdown_table(dropped[0]),
            "",
            f"Subtotal: {duration(dropped[1])} over {dropped[2]} runs.",
            "",
        ]
    lines += [
        f"**Total: {duration(total[1])} over {total[2]} runs.**",
        "",
    ]
    return "\n".join(lines)
