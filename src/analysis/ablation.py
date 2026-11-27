"""Pre-registered feature ablation rules (docs/protocol.md, "Ablation")."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.domain.features import SERIES_KEYS, group_features
from src.domain.metrics import wape
from src.infrastructure.paths import PROJECT_ROOT

ABLATION_CONFIG_PATH = PROJECT_ROOT / "configs" / "ablation.yaml"
ABLATION_DIR = PROJECT_ROOT / "results" / "ablation"


def ablation_run_name(model: str, variant: str, seed: int) -> str:
    """Run name of one ablation run.

    The ``ablation`` tag keeps it distinct from the stability run of the same
    model, group and seed, which a reused name would mark as superseded.
    """
    return f"{model}_{variant}_ablation_seed{seed}"


def feature_changes(variant: str, feature_config: dict[str, Any]) -> str:
    """Readable change of a variant against the group it extends, e.g. ``B + oil_price_scaled``.

    A base group without ``extends`` (A) is described as ``base``.
    """
    spec = feature_config["groups"][variant]
    parent = spec.get("extends")
    if parent is None:
        return "base"
    before = set(group_features(parent, feature_config))
    after = group_features(variant, feature_config)
    added = [name for name in after if name not in before]
    removed = [
        name for name in group_features(parent, feature_config) if name not in after
    ]
    parts = [parent]
    parts += [f"+ {name}" for name in added]
    parts += [f"- {name}" for name in removed]
    return " ".join(parts)


def ablation_decision(
    seed_scores: dict[str, Sequence[float]], final_group: str, margin_factor: float
) -> tuple[str, str]:
    """Feature set kept after the ablation, with the reason.

    ``final_group`` stays unless a variant's mean-over-seeds score is lower by
    more than ``margin_factor`` x the larger of the two seed standard deviations
    (sample std, ddof 1). If several variants pass, the one with the lowest mean
    score is adopted.
    """
    means = {name: float(np.mean(scores)) for name, scores in seed_scores.items()}
    stds = {name: float(np.std(scores, ddof=1)) for name, scores in seed_scores.items()}
    reference = means[final_group]
    passing = {}
    for name in seed_scores:
        if name == final_group:
            continue
        margin = margin_factor * max(stds[name], stds[final_group])
        gain = reference - means[name]
        if gain > margin:
            passing[name] = (gain, margin)

    if not passing:
        reason = (
            f"no variant beats {final_group} (mean score {reference:.4f}) by more than "
            f"{margin_factor:g} x the larger seed std, so {final_group} stays."
        )
        return final_group, reason
    winner = min(passing, key=means.get)
    gain, margin = passing[winner]
    reason = (
        f"{winner} beats {final_group} by {gain:.4f} (mean score {means[winner]:.4f} vs "
        f"{reference:.4f}), more than the margin {margin:.4f}; {winner} is adopted."
    )
    return winner, reason


def identical_variants(seed_scores: dict[str, Sequence[float]]) -> dict[str, str]:
    """Variants whose per-seed scores equal those of an earlier variant, mapped to it.

    Identical scores over every seed mean the model saw the same inputs (a
    deterministic model ignores the added features), so the variant measures
    nothing and must not be read as "the feature did not help".
    """
    identical = {}
    names = list(seed_scores)
    for position, name in enumerate(names):
        for earlier in names[:position]:
            if list(seed_scores[name]) == list(seed_scores[earlier]):
                identical[name] = earlier
                break
    return identical


# Slices (descriptive only; docs/protocol.md, "Ablation")

PROMOTION_SLICE = "promotion"
DAY_TYPE_SLICE = "day_type"
TARGET_COVARIATES = ["onpromotion", "is_holiday_any", "is_event"]


def attach_target_slices(
    predictions: pd.DataFrame, panel: pd.DataFrame
) -> pd.DataFrame:
    """Predictions with the promotion and day-type slice of each target day.

    The slices describe the target day (``target_date``), not the origin: the
    question is how the error differs on promotion or holiday days. Promotion:
    ``onpromotion > 0`` for the series on that day. Day type: a day-off holiday
    of any scope for the store, or an event day, versus every other day.

    Raises:
        ValueError: if a prediction row has no panel row for its target day.
    """
    covariates = panel[["date", *SERIES_KEYS, *TARGET_COVARIATES]].rename(
        columns={"date": "target_date"}
    )
    merged = predictions.merge(
        covariates,
        on=["target_date", *SERIES_KEYS],
        how="left",
        validate="many_to_one",
    )
    if merged[TARGET_COVARIATES].isna().any().any():
        raise ValueError("Some target days have no panel row.")
    merged[PROMOTION_SLICE] = np.where(
        merged["onpromotion"] > 0, "promotion", "no promotion"
    )
    holiday_or_event = (merged["is_holiday_any"] == 1) | (merged["is_event"] == 1)
    merged[DAY_TYPE_SLICE] = np.where(holiday_or_event, "holiday or event", "other day")
    return merged


def slice_wape(
    predictions: pd.DataFrame, slice_column: str, horizons: Sequence[int]
) -> pd.DataFrame:
    """WAPE per horizon and slice value, on the scored rows (mask 1) only.

    Columns: h, ``slice_column``, n_scored, actual_sum, wape. A slice whose
    scored actuals sum to 0 has WAPE NaN (shown as "undefined" in the tables).
    """
    rows = []
    selected = predictions.loc[predictions["h"].isin(horizons)]
    for (h, value), rows_of_slice in selected.groupby(["h", slice_column], sort=True):
        scored = rows_of_slice.loc[rows_of_slice["mask"] == 1]
        actual_sum = float(scored["y_true"].abs().sum())
        with warnings.catch_warnings():
            # A zero denominator is an expected slice outcome here, not a fault.
            warnings.simplefilter("ignore")
            value_wape = wape(scored["y_true"], scored["y_pred"])
        rows.append(
            {
                "h": int(h),
                slice_column: value,
                "n_scored": len(scored),
                "actual_sum": actual_sum,
                "wape": value_wape,
            }
        )
    return pd.DataFrame(rows)


def mean_over_seeds(tables: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """Mean, sample std, min and max of ``wape`` per key across seed tables.

    A slice that is undefined (NaN) for any seed stays undefined: its actuals
    do not depend on the seed, so it is undefined for every seed.
    """
    stacked = pd.concat(tables, ignore_index=True)
    grouped = stacked.groupby(keys, sort=True)
    stats = grouped.agg(
        n_seeds=("wape", "size"),
        n_scored=("n_scored", "first"),
        wape_mean=("wape", lambda x: x.mean(skipna=False)),
        wape_std=("wape", lambda x: x.std(ddof=1, skipna=False)),
        wape_min=("wape", lambda x: x.min(skipna=False)),
        wape_max=("wape", lambda x: x.max(skipna=False)),
    )
    return stats.reset_index()
