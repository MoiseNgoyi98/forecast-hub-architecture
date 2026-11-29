"""Chronological periods, the test lock and rolling forecast origins.

The periods come from ``periods`` in configs/base.yaml (principle P1). The
evaluation origins follow docs/forecasting/protocol.md: the first origin is the day before
the period starts, so the first target is the first day of the period, and the
last origin still has its whole horizon inside the period.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

PERIOD_NAMES = ("train", "val", "test")


def get_periods(config: dict[str, Any]) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) of the train, val and test periods, both ends inclusive.

    Raises:
        ValueError: if a period is empty or the periods overlap or are out of order.
    """
    periods = {
        name: tuple(pd.Timestamp(day) for day in config["periods"][name])
        for name in PERIOD_NAMES
    }
    for name, (start, end) in periods.items():
        if start > end:
            raise ValueError(f"Period '{name}' starts after it ends: {start} > {end}.")
    if not periods["train"][1] < periods["val"][0]:
        raise ValueError("train must end before val starts.")
    if not periods["val"][1] < periods["test"][0]:
        raise ValueError("val must end before test starts.")
    return periods


def slice_period(
    panel: pd.DataFrame, name: str, config: dict[str, Any]
) -> pd.DataFrame:
    """Rows of ``panel`` dated inside the named period.

    Raises:
        PermissionError: for the test period while ``allow_test`` is false (P4).
    """
    if name == "test" and not config["allow_test"]:
        raise PermissionError("The test period is locked (allow_test is false).")
    start, end = get_periods(config)[name]
    return panel.loc[panel["date"].between(start, end)]


def get_origins(
    period_start: pd.Timestamp | str,
    period_end: pd.Timestamp | str,
    step_days: int,
    horizon: int,
) -> pd.DatetimeIndex:
    """Forecast origins whose targets ``origin+1 ... origin+horizon`` lie in the period.

    Raises:
        ValueError: if the period is shorter than one horizon.
    """
    start, end = pd.Timestamp(period_start), pd.Timestamp(period_end)
    first_origin = start - pd.Timedelta(days=1)
    last_allowed = end - pd.Timedelta(days=horizon)
    if last_allowed < first_origin:
        raise ValueError(
            f"Period {start.date()} -> {end.date()} is shorter than the horizon ({horizon} days)."
        )
    return pd.date_range(first_origin, last_allowed, freq=f"{step_days}D")


def evaluation_origins(name: str, config: dict[str, Any]) -> pd.DatetimeIndex:
    """Origins of the val or test period with the settings of the config.

    The longest horizon (``output_length``) fixes the origins, so that the
    scores at h = 7, 14 and 28 are computed on the same origins.
    """
    if name == "train":
        raise ValueError("Training origins are not evaluation origins.")
    start, end = get_periods(config)[name]
    return get_origins(start, end, config["origin_step_days"], config["output_length"])


def check_training_targets(
    origins: pd.DatetimeIndex,
    horizon: int,
    config: dict[str, Any],
    fit_end: pd.Timestamp | None = None,
) -> None:
    """Fail if any target date of a training origin falls after the fit end.

    ``fit_end`` defaults to the train end; the final refit passes the val end.

    Raises:
        ValueError: listing the offending origins.
    """
    fit_end = (
        get_periods(config)["train"][1] if fit_end is None else pd.Timestamp(fit_end)
    )
    too_late = origins[origins + pd.Timedelta(days=horizon) > fit_end]
    if len(too_late) > 0:
        raise ValueError(
            f"{len(too_late)} training origins have targets after {fit_end.date()}; "
            f"first: {too_late[0].date()}."
        )


def training_origins(
    data_start: pd.Timestamp,
    config: dict[str, Any],
    max_lag_days: int,
    fit_end: pd.Timestamp | None = None,
) -> pd.DatetimeIndex:
    """Daily training origins whose inputs and targets all exist up to ``fit_end``.

    The first origin leaves room for the lookback window and for the longest
    lag of its first day (``max_lag_days``); the last one keeps every target
    on or before ``fit_end`` (default: the train end; the final refit passes
    the val end).
    """
    lookback, horizon = config["lookback"], config["output_length"]
    fit_end = (
        get_periods(config)["train"][1] if fit_end is None else pd.Timestamp(fit_end)
    )
    first = pd.Timestamp(data_start) + pd.Timedelta(days=max_lag_days + lookback - 1)
    last = fit_end - pd.Timedelta(days=horizon)
    if last < first:
        raise ValueError("The fit period is too short for the lookback and the lag.")
    origins = pd.date_range(first, last, freq="D")
    check_training_targets(origins, horizon, config, fit_end)
    return origins
