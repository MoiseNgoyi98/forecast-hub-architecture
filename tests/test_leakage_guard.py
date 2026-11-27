"""Tests for the run-time leakage guard (src/domain/leakage.py)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.domain.baselines import SeasonalNaive
from src.domain.evaluation import cut_inputs, fit_columns
from src.domain.leakage import LeakageError, LeakageGuard
from src.domain.periods import evaluation_origins
from tests.synthetic import SYNTHETIC_CONFIG, make_synthetic_panel

HORIZON = SYNTHETIC_CONFIG["output_length"]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_synthetic_panel(first_date="2018-12-01")


@pytest.fixture(scope="module")
def origin() -> pd.Timestamp:
    return evaluation_origins("val", SYNTHETIC_CONFIG)[0]


@pytest.fixture
def guarded() -> LeakageGuard:
    return LeakageGuard(SeasonalNaive(7), HORIZON)


def test_harness_inputs_pass_and_the_forecast_is_unchanged(panel, origin, guarded):
    past, future_known = cut_inputs(panel, origin, HORIZON)
    pd.testing.assert_frame_equal(
        guarded.predict(past, future_known, origin, SYNTHETIC_CONFIG),
        SeasonalNaive(7).predict(past, future_known, origin, SYNTHETIC_CONFIG),
    )
    assert guarded.name == "naive_lag7"


def test_a_past_row_after_the_origin_is_rejected(panel, origin, guarded):
    future_known = cut_inputs(panel, origin, HORIZON)[1]
    later = cut_inputs(panel, origin + pd.Timedelta(days=1), HORIZON)[0]
    with pytest.raises(LeakageError, match="after the origin"):
        guarded.predict(later, future_known, origin, SYNTHETIC_CONFIG)


@pytest.mark.parametrize("flag", ["is_closed", "earthquake_period"])
def test_a_flag_in_past_is_rejected(panel, origin, guarded, flag):
    past, future_known = cut_inputs(panel, origin, HORIZON)
    leaking = past.assign(**{flag: panel.loc[past.index, flag].to_numpy()})
    with pytest.raises(LeakageError, match=flag):
        guarded.predict(leaking, future_known, origin, SYNTHETIC_CONFIG)


@pytest.mark.parametrize("column", ["sales", "transactions", "oil_price"])
def test_a_future_value_that_is_not_known_in_advance_is_rejected(
    panel, origin, guarded, column
):
    past, future_known = cut_inputs(panel, origin, HORIZON)
    leaking = future_known.assign(**{column: 1.0})
    with pytest.raises(LeakageError, match=column):
        guarded.predict(past, leaking, origin, SYNTHETIC_CONFIG)


def test_future_rows_beyond_the_horizon_are_rejected(panel, origin, guarded):
    past = cut_inputs(panel, origin, HORIZON)[0]
    longer = cut_inputs(panel, origin, HORIZON + 1)[1]
    with pytest.raises(LeakageError, match="outside"):
        guarded.predict(past, longer, origin, SYNTHETIC_CONFIG)


def test_fit_rows_without_flags_pass_and_with_a_flag_fail(panel, guarded):
    guarded.fit(panel[fit_columns()], SYNTHETIC_CONFIG)
    with pytest.raises(LeakageError, match="earthquake_period"):
        guarded.fit(panel, SYNTHETIC_CONFIG)
