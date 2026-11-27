"""Model analysis on stored forecasts: error slices, representative series, failures, residuals.

Everything here reads forecasts already written by the evaluation runs and the
panel covariates of their target days; nothing fits or runs a model. Errors
are ``y_pred - y_true`` (positive = over-forecast) and only scored rows
(``mask`` 1, open days) enter any statistic. A ratio whose denominator (total
actual sales) is 0 is NaN, written as "undefined" in tables.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.domain.features import SERIES_KEYS
from src.domain.ports import PanelSource

FORECAST_KEYS = ["origin_date", *SERIES_KEYS, "h"]
SPIKE, HOLIDAY, CLOSURE_NEIGHBOUR, OTHER = (
    "spike or drop",
    "holiday",
    "closure neighbour",
    "other",
)


def load_analysis_panel(
    config: dict[str, Any], test_summary: Path, panels: PanelSource
) -> pd.DataFrame:
    """The full panel, test period included, once the single test evaluation is complete.

    The analysis needs the covariates of the test target days (promotions,
    holidays, closures). The lock is opened in memory only, and only when the
    test summary exists: the test evaluation has then been run, and the
    analysis reads its stored forecasts without producing new ones.

    Raises:
        PermissionError: if the test evaluation has not been summarised yet.
    """
    if not test_summary.exists():
        raise PermissionError(
            f"{test_summary} is missing: the test period stays locked until the "
            "single test evaluation is complete."
        )
    return panels.load({**config, "allow_test": True})


def seed_mean_forecast(runs: Sequence[pd.DataFrame], label: str) -> pd.DataFrame:
    """One forecast per row: the mean of ``y_pred`` over the seed runs of a model.

    Runs must cover the same rows with the same actuals and mask; they differ
    only in ``y_pred``.

    Raises:
        ValueError: if a run's rows, actuals or mask differ from the first run.
    """
    ordered = [run.sort_values(FORECAST_KEYS).reset_index(drop=True) for run in runs]
    reference = ordered[0]
    for run in ordered[1:]:
        same_rows = run[FORECAST_KEYS].equals(reference[FORECAST_KEYS])
        same_targets = run[["y_true", "mask"]].equals(reference[["y_true", "mask"]])
        if not (same_rows and same_targets):
            raise ValueError(f"Seed runs of {label} do not cover the same rows.")
    mean = reference.drop(columns="y_pred").copy()
    mean["y_pred"] = np.mean([run["y_pred"].to_numpy() for run in ordered], axis=0)
    mean["model"] = label
    return mean


def error_table(predictions: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """WAPE and bias per group of ``keys``, on scored rows.

    Columns: ``keys``, n_scored, actual_sum, abs_error_sum, wape, bias, with
    bias = sum(y_hat - y) / sum(y) (> 0: over-forecast). Both ratios are NaN
    for a group whose actuals sum to 0.
    """
    scored = predictions.loc[predictions["mask"] == 1].copy()
    scored["error"] = scored["y_pred"] - scored["y_true"]
    scored["abs_error"] = scored["error"].abs()
    scored["abs_actual"] = scored["y_true"].abs()
    table = (
        scored.groupby(keys, observed=True, sort=True)
        .agg(
            n_scored=("error", "size"),
            actual_sum=("abs_actual", "sum"),
            abs_error_sum=("abs_error", "sum"),
            error_sum=("error", "sum"),
        )
        .reset_index()
    )
    denominator = table["actual_sum"].where(table["actual_sum"] > 0)
    table["wape"] = table["abs_error_sum"] / denominator
    table["bias"] = table["error_sum"] / denominator
    return table.drop(columns="error_sum")


def representative_series(
    train_rows: pd.DataFrame, roles: Sequence[str]
) -> pd.DataFrame:
    """Pick one series per role from the open days of the train period.

    Roles: ``highest_volume`` / ``lowest_volume`` (total sales),
    ``most_promotion_days`` (days with ``onpromotion > 0``) and
    ``most_irregular`` (highest coefficient of variation of daily sales). Each
    role takes the best-ranked series not already chosen, so the series differ.

    Returns:
        One row per role: role, store_nbr, family, statistic, value.
    """
    open_days = train_rows.loc[train_rows["is_closed"] == 0]
    grouped = open_days.groupby(SERIES_KEYS, observed=True)
    statistics = pd.DataFrame(
        {
            "total_sales": grouped["sales"].sum(),
            "promotion_days": grouped["onpromotion"].apply(
                lambda x: int((x > 0).sum())
            ),
            "sales_cv": grouped["sales"].std(ddof=0) / grouped["sales"].mean(),
        }
    )
    rules = {
        "highest_volume": ("total_sales", False),
        "lowest_volume": ("total_sales", True),
        "most_promotion_days": ("promotion_days", False),
        "most_irregular": ("sales_cv", False),
    }
    chosen: list[dict[str, Any]] = []
    taken: set[tuple[int, str]] = set()
    for role in roles:
        statistic, ascending = rules[role]
        # Ties are broken by the series key, so the choice is reproducible.
        ranking = (
            statistics[statistic]
            .sort_index()
            .sort_values(ascending=ascending, kind="stable")
        )
        for key, value in ranking.items():
            if key not in taken:
                taken.add(key)
                chosen.append(
                    {
                        "role": role,
                        "store_nbr": key[0],
                        "family": key[1],
                        "statistic": statistic,
                        "value": float(value),
                    }
                )
                break
    return pd.DataFrame(chosen)


def spaced_origins(origins: Sequence[pd.Timestamp], n: int) -> list[pd.Timestamp]:
    """``n`` origins spread evenly from the first to the last (both included)."""
    ordered = sorted(pd.to_datetime(pd.Series(origins)).unique())
    positions = np.linspace(0, len(ordered) - 1, n).round().astype(int)
    return [pd.Timestamp(ordered[i]) for i in positions]


def holiday_episodes(panel: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Runs of consecutive dates with a national day-off holiday or an event.

    These days apply to every store, so one episode describes the whole
    subset. Local holidays are store-specific and are left to the slice tables.
    """
    flagged = panel.loc[
        (panel["holiday_national"] == 1) | (panel["is_event"] == 1), "date"
    ]
    dates = pd.DatetimeIndex(sorted(flagged.unique()))
    episodes: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for date in dates:
        if episodes and date - episodes[-1][1] == pd.Timedelta(days=1):
            episodes[-1] = (episodes[-1][0], date)
        else:
            episodes.append((date, date))
    return episodes


def rolling_level(panel: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Centred rolling median of open-day sales per series (``level``), by date.

    It describes the usual sales level around a day, using the days on both
    sides; it is a diagnostic of what happened, never a model input.
    """
    ordered = panel.sort_values([*SERIES_KEYS, "date"])
    open_sales = ordered["sales"].where(ordered["is_closed"] == 0)
    level = open_sales.groupby(
        [ordered[key] for key in SERIES_KEYS], observed=True
    ).transform(lambda x: x.rolling(window_days, center=True, min_periods=1).median())
    return ordered[["date", *SERIES_KEYS]].assign(level=level.to_numpy())


def classify_errors(
    errors: pd.DataFrame, panel: pd.DataFrame, rules: dict[str, Any]
) -> pd.DataFrame:
    """Add a ``category`` to each forecast row: closure neighbour, holiday, spike or drop, other.

    The first matching category wins, in that order. Closure neighbour: a
    closed day of the series within ``closure_neighbour_days`` of the target.
    Holiday: a day-off holiday (any scope) or an event for the store within
    ``holiday_neighbour_days``. Spike or drop: actual sales at least
    ``spike_ratio`` times the series' centred rolling median, or at most its
    inverse (a near-zero day that is not a full closure falls here).
    """
    keyed = panel.set_index(["date", *SERIES_KEYS]).sort_index()
    levels = rolling_level(panel, rules["level_window_days"]).set_index(
        ["date", *SERIES_KEYS]
    )["level"]

    def any_flag_near(row: pd.Series, column: str, days: int) -> bool:
        window = pd.date_range(
            row["target_date"] - pd.Timedelta(days=days),
            row["target_date"] + pd.Timedelta(days=days),
        )
        index = pd.MultiIndex.from_tuples(
            [(date, row["store_nbr"], row["family"]) for date in window]
        )
        return bool(keyed[column].reindex(index).fillna(0).astype(bool).any())

    def category(row: pd.Series) -> str:
        if any_flag_near(row, "is_closed", rules["closure_neighbour_days"]):
            return CLOSURE_NEIGHBOUR
        days = rules["holiday_neighbour_days"]
        if any_flag_near(row, "is_holiday_any", days) or any_flag_near(
            row, "is_event", days
        ):
            return HOLIDAY
        level = levels.get((row["target_date"], row["store_nbr"], row["family"]))
        if level and level > 0:
            ratio = row["y_true"] / level
            if ratio >= rules["spike_ratio"] or ratio <= 1 / rules["spike_ratio"]:
                return SPIKE
        return OTHER

    classified = errors.copy()
    classified["category"] = classified.apply(category, axis=1)
    return classified


def largest_errors(predictions: pd.DataFrame, n: int) -> pd.DataFrame:
    """The ``n`` scored rows with the largest absolute error, with error and direction."""
    scored = predictions.loc[predictions["mask"] == 1].copy()
    scored["error"] = scored["y_pred"] - scored["y_true"]
    scored["abs_error"] = scored["error"].abs()
    scored["direction"] = np.where(scored["error"] > 0, "over", "under")
    return scored.nlargest(n, "abs_error").reset_index(drop=True)


def example_cases(classified: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rows to illustrate failures: largest over-forecast, largest under-forecast, then new categories.

    After the two directions, each further case is the largest error of a
    category not shown yet; if none is left, the next largest error.
    """
    ordered = classified.sort_values("abs_error", ascending=False)
    picks: list[int] = []
    for direction in ("over", "under"):
        rows = ordered.loc[ordered["direction"] == direction]
        if len(rows):
            picks.append(rows.index[0])
    while len(picks) < min(n, len(ordered)):
        shown = set(ordered.loc[picks, "category"])
        remaining = ordered.drop(index=picks)
        new = remaining.loc[~remaining["category"].isin(shown)]
        picks.append((new if len(new) else remaining).index[0])
    return ordered.loc[picks[:n]].reset_index(drop=True)


def residual_acf(residuals: Sequence[float], max_lag: int) -> np.ndarray:
    """Autocorrelation at lags 1 ... ``max_lag``; NaN values (closed days) are skipped pairwise.

    Standard sample estimator: the series is centred on its mean, and each lag
    sums the products of the available pairs, divided by the sum of squares of
    all available values (so a series without gaps gives the usual ACF).
    """
    values = np.asarray(residuals, dtype=np.float64)
    centred = values - np.nanmean(values)
    denominator = np.nansum(centred**2)
    if denominator == 0:
        raise ValueError("Constant residuals: the autocorrelation is undefined.")
    acf = np.empty(max_lag)
    for lag in range(1, max_lag + 1):
        products = centred[lag:] * centred[:-lag]
        acf[lag - 1] = np.nansum(products) / denominator
    return acf


def acf_bound(n_values: int, z: float) -> float:
    """Half-width of the white-noise band of a sample autocorrelation: z / sqrt(n)."""
    return z / np.sqrt(n_values)


def promotion_shares(
    panel: pd.DataFrame, periods: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
) -> pd.DataFrame:
    """Share of open series-days with a promotion, per period and family (and over all).

    ``share_recorded`` uses only days on which promotions were recorded
    (``promo_recorded`` 1), the fairer comparison for the early train years.
    """
    rows = []
    for name, (start, end) in periods.items():
        in_period = panel.loc[
            panel["date"].between(start, end) & (panel["is_closed"] == 0)
        ]
        groups = [("all", in_period)] + [
            (family, rows_of_family)
            for family, rows_of_family in in_period.groupby("family", observed=True)
        ]
        for family, rows_of_group in groups:
            recorded = rows_of_group.loc[rows_of_group["promo_recorded"] == 1]
            rows.append(
                {
                    "period": name,
                    "family": family,
                    "n_open_days": len(rows_of_group),
                    "share": float((rows_of_group["onpromotion"] > 0).mean()),
                    "share_recorded": float((recorded["onpromotion"] > 0).mean())
                    if len(recorded)
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def with_reference_flag(
    predictions: pd.DataFrame, panel: pd.DataFrame, lag: int, flag: str
) -> pd.DataFrame:
    """Add the reference date ``target_date - lag`` and the panel ``flag`` of that date.

    For a seasonal-naive forecast with season ``lag`` the reference date is
    the day whose sales are copied. The flag is taken per date (it must be
    the same for every series on a day, as for the earthquake period).

    Raises:
        ValueError: if the flag varies across series on a date or a reference date is missing.
    """
    per_date = panel.groupby("date")[flag].agg(["min", "max"])
    if (per_date["min"] != per_date["max"]).any():
        raise ValueError(f"{flag} is not the same for every series on some dates.")
    flagged = predictions.assign(
        reference_date=predictions["target_date"] - pd.Timedelta(days=lag)
    )
    flagged[f"reference_{flag}"] = flagged["reference_date"].map(per_date["min"])
    if flagged[f"reference_{flag}"].isna().any():
        raise ValueError("Some reference dates are outside the panel.")
    return flagged
