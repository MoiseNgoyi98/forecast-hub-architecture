"""Compute budget and run facts for the environment documents, from the run registry."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TEST_PERIOD = "test"
SECONDS_PER_MINUTE = 60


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


@dataclass(frozen=True)
class BudgetSection:
    """Minutes per model of a group of runs, their total seconds and their number."""

    minutes: pd.DataFrame
    total_s: float
    n_runs: int


def budget_section(runs: pd.DataFrame) -> BudgetSection | None:
    """The section of ``runs``; None when there is no run."""
    if runs.empty:
        return None
    return BudgetSection(minutes_table(runs), runs["total_s"].sum(), len(runs))


def compute_budget(runs: pd.DataFrame) -> dict[str, BudgetSection | None]:
    """Final (validation), test and dropped runs, and every run (``all``)."""
    is_dropped = runs["status"] == "dropped"
    is_test = runs["period"] == TEST_PERIOD
    final = runs.loc[~is_dropped & ~is_test]
    return {
        # The final section is shown even when empty.
        "final": BudgetSection(
            minutes_table(final), final["total_s"].sum(), len(final)
        ),
        "test": budget_section(runs.loc[is_test]),
        "dropped": budget_section(runs.loc[is_dropped]),
        "all": BudgetSection(minutes_table(runs), runs["total_s"].sum(), len(runs)),
    }


def training_devices(runs: pd.DataFrame) -> str:
    """The devices runs trained on, e.g. ``cpu, mps``."""
    return ", ".join(sorted(runs["device"].dropna().astype(str).unique())) or "none yet"
