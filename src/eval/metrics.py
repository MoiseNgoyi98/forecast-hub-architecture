"""Point-forecast metrics shared by every model.

All metrics take an optional ``mask`` (1 = scored, 0 = closed day). Closed
days are excluded because their sales are 0 by construction and would reward
any model that learns the calendar closure (docs/protocol.md). Values must be
on the original sales scale, after any inverse transform.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH

PREDICTION_KEYS = ["model", "origin_date", "store_nbr", "family", "h"]
PREDICTION_COLUMNS = {
    "origin_date": "datetime",
    "store_nbr": "integer",
    "family": "label",
    "h": "integer",
    "target_date": "datetime",
    "y_true": "numeric",
    "y_pred": "numeric",
    "model": "label",
    "mask": "integer",
}
_DTYPE_CHECKS = {
    "datetime": pd.api.types.is_datetime64_any_dtype,
    "integer": pd.api.types.is_integer_dtype,
    "numeric": pd.api.types.is_numeric_dtype,
    "label": lambda s: (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
    ),
}


def _scored(
    y_true: ArrayLike, y_pred: ArrayLike, mask: ArrayLike | None
) -> tuple[np.ndarray, np.ndarray]:
    """Actuals and forecasts of the scored rows, as float64 arrays."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}."
        )
    if mask is None:
        keep = np.ones(y_true.shape, dtype=bool)
    else:
        mask = np.asarray(mask)
        if mask.shape != y_true.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError(
                "mask must have the shape of y_true and contain only 0 and 1."
            )
        keep = mask == 1
    y_true, y_pred = y_true[keep], y_pred[keep]
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("NaN in scored y_true or y_pred.")
    return y_true, y_pred


def _nan_with_warning(message: str) -> float:
    warnings.warn(message, RuntimeWarning, stacklevel=3)
    return float("nan")


def mae(y_true: ArrayLike, y_pred: ArrayLike, mask: ArrayLike | None = None) -> float:
    """Mean absolute error over the scored rows (NaN and a warning if none)."""
    y_true, y_pred = _scored(y_true, y_pred, mask)
    if y_true.size == 0:
        return _nan_with_warning("MAE of zero scored rows is undefined.")
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike, mask: ArrayLike | None = None) -> float:
    """Root mean squared error over the scored rows (NaN and a warning if none)."""
    y_true, y_pred = _scored(y_true, y_pred, mask)
    if y_true.size == 0:
        return _nan_with_warning("RMSE of zero scored rows is undefined.")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true: ArrayLike, y_pred: ArrayLike, mask: ArrayLike | None = None) -> float:
    """Weighted absolute percentage error: sum|y - y_hat| / sum|y| over scored rows.

    Returns NaN and emits a warning when sum|y| is 0, where the ratio is undefined.
    """
    y_true, y_pred = _scored(y_true, y_pred, mask)
    denominator = np.abs(y_true).sum()
    if denominator == 0:
        return _nan_with_warning("WAPE is undefined: the scored actuals sum to 0.")
    return float(np.abs(y_true - y_pred).sum() / denominator)


def bias(y_true: ArrayLike, y_pred: ArrayLike, mask: ArrayLike | None = None) -> float:
    """Relative bias: sum(y_hat - y) / sum(y) over scored rows; > 0 means over-forecasting.

    It has the denominator of WAPE (sales are non-negative), so the two read on
    the same scale: |bias| <= WAPE, with equality when every error has the same
    sign. Returns NaN and emits a warning when the scored actuals sum to 0.
    """
    y_true, y_pred = _scored(y_true, y_pred, mask)
    denominator = np.abs(y_true).sum()
    if denominator == 0:
        return _nan_with_warning("Bias is undefined: the scored actuals sum to 0.")
    return float((y_pred - y_true).sum() / denominator)


def mase_scale(train_sales: ArrayLike, mask: ArrayLike, lag: int = 7) -> float:
    """In-sample MAE of the seasonal-naive forecast ``y[t-lag]`` on one training series.

    ``train_sales`` must be one series of consecutive days from the train
    period only. A pair (t - lag, t) counts only if both days are open, so
    the scale is not inflated by the drop to 0 on closed days.

    Raises:
        ValueError: if no pair of open days exists or the scale is 0 (MASE would
            be infinite).
    """
    sales = np.asarray(train_sales, dtype=np.float64)
    is_open = np.asarray(mask) == 1
    if sales.shape != is_open.shape:
        raise ValueError("train_sales and mask must have the same shape.")
    both_open = is_open[lag:] & is_open[:-lag]
    if not both_open.any():
        raise ValueError(f"No pair of open days {lag} days apart.")
    scale = float(np.mean(np.abs(sales[lag:] - sales[:-lag])[both_open]))
    if scale == 0:
        raise ValueError("The seasonal-naive scale is 0: MASE is undefined.")
    return scale


def mase(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    scale: float,
    mask: ArrayLike | None = None,
) -> float:
    """Mean absolute scaled error: MAE over the scored rows / :func:`mase_scale`."""
    return mae(y_true, y_pred, mask) / scale


def gain_vs_baseline(wape_model: float, wape_baseline: float) -> float:
    """1 - WAPE_model / WAPE_baseline; positive when the model has the lower error."""
    if wape_baseline == 0:
        return _nan_with_warning("Gain is undefined: the baseline WAPE is 0.")
    return 1.0 - wape_model / wape_baseline


def validate_predictions(
    predictions: pd.DataFrame, max_horizon: int | None = None
) -> None:
    """Fail loudly unless ``predictions`` follows the shared predictions format.

    Checks the columns and their dtypes, unique (model, origin_date,
    store_nbr, family, h) keys, h in 1 ... max_horizon, target_date ==
    origin_date + h days, a 0/1 mask and no NaN in the scored rows.

    Args:
        predictions: The predictions table.
        max_horizon: Longest valid h; defaults to ``output_length`` in
            configs/base.yaml.
    """
    if max_horizon is None:
        max_horizon = load_config(BASE_CONFIG_PATH)["output_length"]
    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}.")
    for column, kind in PREDICTION_COLUMNS.items():
        if not _DTYPE_CHECKS[kind](predictions[column]):
            raise TypeError(
                f"Column '{column}' must be {kind}, got {predictions[column].dtype}."
            )

    duplicated = predictions.duplicated(PREDICTION_KEYS)
    if duplicated.any():
        raise ValueError(f"{duplicated.sum()} duplicate {PREDICTION_KEYS} keys.")
    if not predictions["h"].between(1, max_horizon).all():
        raise ValueError(f"h must lie in 1 ... {max_horizon}.")
    expected_dates = predictions["origin_date"] + pd.to_timedelta(
        predictions["h"], unit="D"
    )
    wrong_dates = predictions["target_date"] != expected_dates
    if wrong_dates.any():
        raise ValueError(
            f"{wrong_dates.sum()} rows with target_date != origin_date + h."
        )
    if not predictions["mask"].isin((0, 1)).all():
        raise ValueError("mask must contain only 0 and 1.")
    scored = predictions.loc[predictions["mask"] == 1, ["y_true", "y_pred"]]
    if scored.isna().any().any():
        raise ValueError("NaN in y_true or y_pred on scored rows.")


def metrics_by_horizon(
    predictions: pd.DataFrame,
    horizons: Sequence[int] = (7, 14, 28),
    group_cols: Sequence[str] | None = None,
    max_horizon: int | None = None,
) -> pd.DataFrame:
    """MAE, RMSE and WAPE per horizon (and per group) over all series and origins.

    WAPE is aggregated as total absolute error / total sales of each group,
    NOT as the mean of per-series WAPE: a mean would give a series selling 1
    unit a day the same weight as one selling 1,000, and per-series WAPE is
    undefined for a series whose actuals sum to 0.

    Returns:
        One row per (h, *group_cols) with columns h, *group_cols, n_scored,
        mae, rmse, wape. Closed days (mask 0) are excluded; a group with no
        scored row gets NaN metrics. ``max_horizon`` is passed to
        :func:`validate_predictions`.
    """
    validate_predictions(predictions, max_horizon)
    group_cols = list(group_cols or [])
    absent = set(horizons) - set(predictions["h"])
    if absent:
        raise ValueError(f"No predictions for horizons {sorted(absent)}.")

    rows = predictions.loc[predictions["h"].isin(horizons)]
    scored = rows["mask"] == 1
    error = (rows["y_pred"] - rows["y_true"]).where(scored, 0.0)
    terms = pd.DataFrame(
        {
            "n_scored": scored.astype(int),
            "abs_error": error.abs(),
            "squared_error": error**2,
            "abs_actual": rows["y_true"].abs().where(scored, 0.0),
        }
    )
    keys = [rows["h"], *(rows[c] for c in group_cols)]
    totals = terms.groupby(keys, observed=True).sum()

    n = totals["n_scored"].where(totals["n_scored"] > 0)
    result = pd.DataFrame(
        {
            "n_scored": totals["n_scored"],
            "mae": totals["abs_error"] / n,
            "rmse": np.sqrt(totals["squared_error"] / n),
            "wape": totals["abs_error"]
            / totals["abs_actual"].where(totals["abs_actual"] > 0),
        }
    )
    undefined = result["wape"].isna().sum()
    if undefined:
        warnings.warn(
            f"WAPE is NaN for {undefined} groups whose scored actuals sum to 0.",
            RuntimeWarning,
            stacklevel=2,
        )
    return result.reset_index()


def mean_series_mase(
    predictions: pd.DataFrame, scales: pd.Series, horizons: Sequence[int]
) -> pd.DataFrame:
    """MASE per horizon as the mean over series of each series' MASE.

    Each series is scaled by its own seasonal-naive error (:func:`mase_scale`
    on the train period), so the mean compares series of very different
    volumes on one footing. A series with no scored row at a horizon is left
    out of that horizon's mean.

    Args:
        predictions: Predictions table (validated by the caller).
        scales: MASE scale per series, indexed by (store_nbr, family).
        horizons: Horizons to report.

    Returns:
        Columns h and mase, one row per horizon.
    """
    rows = predictions.loc[predictions["h"].isin(horizons) & (predictions["mask"] == 1)]
    series_mae = (
        (rows["y_true"] - rows["y_pred"])
        .abs()
        .groupby([rows["h"], rows["store_nbr"], rows["family"]], observed=True)
        .mean()
    )
    series_scale = scales.reindex(series_mae.index.droplevel("h"))
    if series_scale.isna().any():
        raise ValueError("Missing MASE scale for some series.")
    series_mase = series_mae / series_scale.to_numpy()
    return series_mase.groupby(level="h").mean().rename("mase").reset_index()
