"""Anti-leakage tests for the split, the forecast origins and the example builder.

The perturbation tests change values dated after the origin and check that the
input blocks stay exactly the same (principle P2). They run on a synthetic
panel and, when data/processed/panel.parquet exists, on the real panel for a
few seeded random validation origins. No sales value is printed.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.domain.periods import (
    check_training_targets,
    evaluation_origins,
    get_origins,
    get_periods,
    slice_period,
)
from src.domain.schema import PANEL_COLUMNS, columns_with
from src.domain.windows import Example, build_example, input_columns
from src.infrastructure.config import load_config
from src.infrastructure.panel_store import load_panel, panel_path
from src.infrastructure.paths import BASE_CONFIG_PATH
from tests.synthetic import SYNTHETIC_CONFIG, SYNTHETIC_SERIES, make_synthetic_panel

BASE_CONFIG = load_config(BASE_CONFIG_PATH)
N_REAL_ORIGINS = 3


def perturb_after(
    panel: pd.DataFrame, columns: list[str], origin: pd.Timestamp, seed: int
) -> pd.DataFrame:
    """Copy of ``panel`` where every value of ``columns`` dated after ``origin`` changes."""
    rng = np.random.default_rng(seed)
    perturbed = panel.copy()
    after = (perturbed["date"] > origin).to_numpy()
    for column in columns:
        values = perturbed[column].to_numpy().copy()
        if np.issubdtype(values.dtype, np.floating):
            # Out of the range of real values, NaN included, so every value changes.
            values[after] = rng.uniform(1e6, 2e6, after.sum())
        else:
            values[after] = values[after] + 1
        perturbed[column] = pd.Series(values, index=perturbed.index).astype(
            perturbed[column].dtype
        )
    return perturbed


def assert_same_inputs(first: Example, second: Example) -> None:
    pd.testing.assert_frame_equal(first.past, second.past, check_exact=True)
    pd.testing.assert_frame_equal(first.future, second.future, check_exact=True)
    pd.testing.assert_series_equal(first.static, second.static, check_exact=True)


def check_perturbation_a(
    panel: pd.DataFrame, series: tuple[int, str], origin: pd.Timestamp, config: dict
) -> None:
    """Changing targets and past_only values after the origin leaves every input unchanged."""
    columns = columns_with("target") + columns_with("past_only")
    perturbed = perturb_after(panel, columns, origin, config["seed"])
    args = (*series, origin, config["lookback"], config["output_length"])
    clean_example = build_example(panel, *args)
    perturbed_example = build_example(perturbed, *args)

    assert_same_inputs(clean_example, perturbed_example)
    # Guard against a perturbation that silently missed the target window.
    assert np.all(clean_example.y != perturbed_example.y)


def check_perturbation_b(
    panel: pd.DataFrame, series: tuple[int, str], origin: pd.Timestamp, config: dict
) -> None:
    """Changing known_future values after the origin changes the future block only."""
    # The date column locates the windows, so it is the one known_future column kept.
    columns = [c for c in columns_with("known_future") if c != "date"]
    perturbed = perturb_after(panel, columns, origin, config["seed"])
    args = (*series, origin, config["lookback"], config["output_length"])
    clean_example = build_example(panel, *args)
    perturbed_example = build_example(perturbed, *args)

    pd.testing.assert_frame_equal(
        clean_example.past, perturbed_example.past, check_exact=True
    )
    pd.testing.assert_series_equal(
        clean_example.static, perturbed_example.static, check_exact=True
    )
    np.testing.assert_array_equal(clean_example.y, perturbed_example.y)
    for column in columns:
        assert not clean_example.future[column].equals(
            perturbed_example.future[column]
        ), column


def check_flags_never_inputs(
    panel: pd.DataFrame, series: tuple[int, str], origin: pd.Timestamp, config: dict
) -> None:
    """Flags are absent from the input blocks and changing them changes no input."""
    flags = columns_with("flag")
    args = (*series, origin, config["lookback"], config["output_length"])
    example = build_example(panel, *args)
    inputs = (
        set(example.past.columns)
        | set(example.future.columns)
        | set(example.static.index)
    )
    assert not inputs & set(flags)

    everywhere = panel["date"].min() - pd.Timedelta(days=1)
    perturbed = perturb_after(panel, flags, everywhere, config["seed"])
    assert_same_inputs(example, build_example(perturbed, *args))


# Periods and test lock


def test_periods_are_ordered_without_overlap() -> None:
    periods = get_periods(BASE_CONFIG)
    assert periods["train"][1] < periods["val"][0]
    assert periods["val"][1] < periods["test"][0]
    for start, end in periods.values():
        assert start <= end


def test_overlapping_periods_raise() -> None:
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    config["periods"]["val"] = ["2020-03-15", "2020-05-31"]
    with pytest.raises(ValueError, match="train must end before val"):
        get_periods(config)


def test_slice_period_test_is_locked() -> None:
    assert BASE_CONFIG["allow_test"] is False
    with pytest.raises(PermissionError):
        slice_period(make_synthetic_panel(), "test", BASE_CONFIG)
    with pytest.raises(PermissionError):
        slice_period(make_synthetic_panel(), "test", SYNTHETIC_CONFIG)


def test_slice_period_returns_only_period_rows() -> None:
    panel = make_synthetic_panel()
    unlocked = {**SYNTHETIC_CONFIG, "allow_test": True}
    for name, (start, end) in get_periods(SYNTHETIC_CONFIG).items():
        rows = slice_period(panel, name, unlocked)
        assert rows["date"].min() == start
        assert rows["date"].max() == end
        assert len(rows) == ((end - start).days + 1) * len(SYNTHETIC_SERIES)


# Origins


@pytest.mark.parametrize(
    ("name", "n_origins", "first", "last"),
    [
        ("val", 248, "2016-03-31", "2016-12-03"),
        ("test", 200, "2016-12-31", "2017-07-18"),
    ],
)
def test_origin_counts_and_bounds(
    name: str, n_origins: int, first: str, last: str
) -> None:
    origins = evaluation_origins(name, BASE_CONFIG)
    assert len(origins) == n_origins
    assert origins[0] == pd.Timestamp(first)
    assert origins[-1] == pd.Timestamp(last)
    step = pd.Timedelta(days=BASE_CONFIG["origin_step_days"])
    assert (origins[1:] - origins[:-1] == step).all()
    # Daily origins: every horizon is scored on all seven weekdays.
    assert origins.day_of_week.nunique() == 7


@pytest.mark.parametrize(
    "config", [BASE_CONFIG, SYNTHETIC_CONFIG], ids=["base", "synthetic"]
)
@pytest.mark.parametrize("name", ["val", "test"])
def test_every_target_date_is_after_origin_and_inside_period(
    config: dict[str, Any], name: str
) -> None:
    start, end = get_periods(config)[name]
    horizon = config["output_length"]
    origins = evaluation_origins(name, config)
    assert origins[0] + pd.Timedelta(days=1) == start
    for origin in origins:
        target_dates = origin + pd.to_timedelta(np.arange(1, horizon + 1), unit="D")
        assert (target_dates > origin).all()
        assert target_dates.min() >= start
        assert target_dates.max() <= end
    # One more step would push the last target out of the period.
    next_origin = origins[-1] + pd.Timedelta(days=config["origin_step_days"])
    assert next_origin + pd.Timedelta(days=horizon) > end


def test_period_shorter_than_horizon_raises() -> None:
    with pytest.raises(ValueError, match="shorter than the horizon"):
        get_origins("2020-01-01", "2020-01-10", step_days=7, horizon=28)


def test_check_training_targets() -> None:
    train_end = get_periods(SYNTHETIC_CONFIG)["train"][1]
    horizon = SYNTHETIC_CONFIG["output_length"]
    last_valid = train_end - pd.Timedelta(days=horizon)
    check_training_targets(pd.DatetimeIndex([last_valid]), horizon, SYNTHETIC_CONFIG)
    with pytest.raises(ValueError, match="targets after"):
        check_training_targets(
            pd.DatetimeIndex([last_valid + pd.Timedelta(days=1)]),
            horizon,
            SYNTHETIC_CONFIG,
        )


# Example builder on synthetic data


@pytest.fixture(scope="module")
def synthetic_panel() -> pd.DataFrame:
    return make_synthetic_panel()


@pytest.fixture(scope="module")
def synthetic_origin() -> pd.Timestamp:
    return evaluation_origins("val", SYNTHETIC_CONFIG)[2]


def test_example_blocks_dates_and_columns(
    synthetic_panel: pd.DataFrame, synthetic_origin: pd.Timestamp
) -> None:
    lookback, horizon = SYNTHETIC_CONFIG["lookback"], SYNTHETIC_CONFIG["output_length"]
    example = build_example(
        synthetic_panel, 1, "A", synthetic_origin, lookback, horizon
    )
    columns = input_columns(PANEL_COLUMNS)

    assert len(example.past) == lookback
    assert (example.past["date"] <= synthetic_origin).all()
    assert example.past["date"].iloc[-1] == synthetic_origin
    expected_future = pd.date_range(
        synthetic_origin + pd.Timedelta(days=1), periods=horizon
    )
    assert (example.future["date"].to_numpy() == expected_future.to_numpy()).all()
    assert list(example.past.columns) == columns["past"]
    assert list(example.future.columns) == columns_with("known_future")
    assert list(example.static.index) == columns_with("static")
    assert example.y.shape == example.mask.shape == (horizon,)


def test_mask_is_one_minus_is_closed(
    synthetic_panel: pd.DataFrame, synthetic_origin: pd.Timestamp
) -> None:
    horizon = SYNTHETIC_CONFIG["output_length"]
    example = build_example(
        synthetic_panel, 2, "B", synthetic_origin, SYNTHETIC_CONFIG["lookback"], horizon
    )
    series = synthetic_panel.loc[synthetic_panel["store_nbr"] == 2].set_index("date")
    future_dates = pd.date_range(
        synthetic_origin + pd.Timedelta(days=1), periods=horizon
    )
    np.testing.assert_array_equal(
        example.mask, 1 - series.loc[future_dates, "is_closed"]
    )
    np.testing.assert_array_equal(example.y, series.loc[future_dates, "sales"])


def test_window_outside_panel_raises(synthetic_panel: pd.DataFrame) -> None:
    too_early = synthetic_panel["date"].min()
    with pytest.raises(ValueError, match="expected"):
        build_example(synthetic_panel, 1, "A", too_early, lookback=7, horizon=7)


@pytest.mark.parametrize("series", SYNTHETIC_SERIES)
def test_perturbation_a_synthetic(
    synthetic_panel: pd.DataFrame,
    synthetic_origin: pd.Timestamp,
    series: tuple[int, str],
) -> None:
    check_perturbation_a(synthetic_panel, series, synthetic_origin, SYNTHETIC_CONFIG)


@pytest.mark.parametrize("series", SYNTHETIC_SERIES)
def test_perturbation_b_synthetic(
    synthetic_panel: pd.DataFrame,
    synthetic_origin: pd.Timestamp,
    series: tuple[int, str],
) -> None:
    check_perturbation_b(synthetic_panel, series, synthetic_origin, SYNTHETIC_CONFIG)


def test_flags_never_inputs_synthetic(
    synthetic_panel: pd.DataFrame, synthetic_origin: pd.Timestamp
) -> None:
    check_flags_never_inputs(
        synthetic_panel, (1, "A"), synthetic_origin, SYNTHETIC_CONFIG
    )


# Real panel: a few seeded random validation origins


@pytest.fixture(scope="module")
def real_panel() -> pd.DataFrame:
    if not panel_path(BASE_CONFIG).exists():
        pytest.skip("data/processed/panel.parquet not built")
    return load_panel(BASE_CONFIG)


@pytest.fixture(scope="module")
def real_cases(real_panel: pd.DataFrame) -> list[tuple[tuple[int, str], pd.Timestamp]]:
    """Seeded random (series, validation origin) pairs."""
    rng = np.random.default_rng(BASE_CONFIG["seed"])
    origins = evaluation_origins("val", BASE_CONFIG)
    series = real_panel[["store_nbr", "family"]].drop_duplicates().to_numpy()
    picked_origins = rng.choice(len(origins), N_REAL_ORIGINS, replace=False)
    picked_series = rng.choice(len(series), N_REAL_ORIGINS, replace=False)
    return [
        ((int(series[s][0]), str(series[s][1])), origins[o])
        for o, s in zip(picked_origins, picked_series, strict=True)
    ]


def test_real_panel_test_period_is_locked(real_panel: pd.DataFrame) -> None:
    with pytest.raises(PermissionError):
        slice_period(real_panel, "test", BASE_CONFIG)


def test_real_panel_past_dates_not_after_origin(
    real_panel: pd.DataFrame, real_cases
) -> None:
    for series, origin in real_cases:
        example = build_example(
            real_panel,
            *series,
            origin,
            BASE_CONFIG["lookback"],
            BASE_CONFIG["output_length"],
        )
        assert (example.past["date"] <= origin).all()
        assert (example.future["date"] > origin).all()


def test_real_panel_perturbation_a(real_panel: pd.DataFrame, real_cases) -> None:
    for series, origin in real_cases:
        check_perturbation_a(real_panel, series, origin, BASE_CONFIG)


def test_real_panel_perturbation_b(real_panel: pd.DataFrame, real_cases) -> None:
    for series, origin in real_cases:
        check_perturbation_b(real_panel, series, origin, BASE_CONFIG)


def test_real_panel_flags_never_inputs(real_panel: pd.DataFrame, real_cases) -> None:
    for series, origin in real_cases:
        check_flags_never_inputs(real_panel, series, origin, BASE_CONFIG)
