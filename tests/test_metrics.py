"""Tests for src/domain/metrics.py against values computed by hand."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.domain.metrics import (
    bias,
    gain_vs_baseline,
    mae,
    mase,
    mase_scale,
    mean_series_mase,
    metrics_by_horizon,
    rmse,
    validate_predictions,
    wape,
)
from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH

# The longest valid h of the project (output_length), as used by the harness.
MAX_HORIZON = load_config(BASE_CONFIG_PATH)["output_length"]
Y_TRUE = [10.0, 0.0, 5.0]
Y_PRED = [8.0, 1.0, 5.0]


def make_predictions(rows: list[dict]) -> pd.DataFrame:
    """Predictions table from (origin_date, store_nbr, family, h, y_true, y_pred, mask) rows."""
    table = pd.DataFrame(rows)
    table["origin_date"] = pd.to_datetime(table["origin_date"])
    table["target_date"] = table["origin_date"] + pd.to_timedelta(table["h"], unit="D")
    table["model"] = "toy"
    return table


@pytest.fixture
def predictions() -> pd.DataFrame:
    """Two series, h = 7 and 14, one closed day at h = 14 for series B."""
    return make_predictions(
        [
            {"origin_date": "2016-03-31", "store_nbr": 1, "family": "A", "h": 7,
             "y_true": 100.0, "y_pred": 90.0, "mask": 1},
            {"origin_date": "2016-03-31", "store_nbr": 2, "family": "B", "h": 7,
             "y_true": 1.0, "y_pred": 2.0, "mask": 1},
            {"origin_date": "2016-03-31", "store_nbr": 1, "family": "A", "h": 14,
             "y_true": 50.0, "y_pred": 56.0, "mask": 1},
            {"origin_date": "2016-03-31", "store_nbr": 2, "family": "B", "h": 14,
             "y_true": 0.0, "y_pred": 30.0, "mask": 0},
        ]
    )  # fmt: skip


def test_mae_rmse_wape_without_mask() -> None:
    assert mae(Y_TRUE, Y_PRED) == pytest.approx(1.0)
    assert rmse(Y_TRUE, Y_PRED) == pytest.approx(math.sqrt(5 / 3))
    assert rmse(Y_TRUE, Y_PRED) == pytest.approx(1.2910, abs=1e-4)
    assert wape(Y_TRUE, Y_PRED) == pytest.approx(0.20)


def test_mae_rmse_wape_with_mask() -> None:
    mask = [1, 1, 0]
    assert mae(Y_TRUE, Y_PRED, mask) == pytest.approx(1.5)
    assert rmse(Y_TRUE, Y_PRED, mask) == pytest.approx(math.sqrt(5 / 2))
    assert rmse(Y_TRUE, Y_PRED, mask) == pytest.approx(1.5811, abs=1e-4)
    assert wape(Y_TRUE, Y_PRED, mask) == pytest.approx(0.30)


def test_wape_all_zero_actuals_is_nan_with_warning() -> None:
    with pytest.warns(RuntimeWarning, match="sum to 0"):
        assert math.isnan(wape([0.0, 0.0], [1.0, 2.0]))


def test_bias_sign_and_mask() -> None:
    # Errors y_hat - y: -2, +1, 0 over actuals summing to 15.
    assert bias(Y_TRUE, Y_PRED) == pytest.approx(-1 / 15)
    assert bias([10.0, 10.0], [12.0, 13.0]) == pytest.approx(0.25)  # over-forecast > 0
    # Equal to WAPE when every error has the same sign, smaller in size otherwise.
    assert bias([10.0, 10.0], [12.0, 13.0]) == pytest.approx(
        wape([10.0, 10.0], [12.0, 13.0])
    )
    assert abs(bias(Y_TRUE, Y_PRED)) < wape(Y_TRUE, Y_PRED)
    # The closed day (mask 0) is left out: only the first row counts.
    assert bias(Y_TRUE, Y_PRED, [1, 0, 0]) == pytest.approx(-0.2)


def test_bias_all_zero_actuals_is_nan_with_warning() -> None:
    with pytest.warns(RuntimeWarning, match="sum to 0"):
        assert math.isnan(bias([0.0, 0.0], [1.0, 2.0]))


def test_invalid_mask_and_nan_raise() -> None:
    with pytest.raises(ValueError, match="mask"):
        mae(Y_TRUE, Y_PRED, [1, 2, 0])
    with pytest.raises(ValueError, match="NaN"):
        mae(Y_TRUE, [8.0, np.nan, 5.0])
    # A NaN forecast on a closed day is not scored, so it is allowed.
    assert mae(Y_TRUE, [8.0, 1.0, np.nan], [1, 1, 0]) == pytest.approx(1.5)


def test_aggregated_wape_differs_from_mean_of_series_wape() -> None:
    # Series A: y = 100, error 10; series B: y = 1, error 1.
    y_true, y_pred = [100.0, 1.0], [110.0, 2.0]
    per_series = [wape([100.0], [110.0]), wape([1.0], [2.0])]
    assert wape(y_true, y_pred) == pytest.approx(11 / 101)
    assert wape(y_true, y_pred) == pytest.approx(0.1089, abs=1e-4)
    assert np.mean(per_series) == pytest.approx(0.55)


def test_mase_scale_and_mase() -> None:
    # Two weeks of a repeating weekly pattern, then +2 in week 3: every
    # lag-7 difference is 0 in week 2 and 2 in week 3, so the scale is 1.
    week = np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
    sales = np.concatenate([week, week, week + 2])
    mask = np.ones_like(sales, dtype=int)
    assert mase_scale(sales, mask) == pytest.approx(1.0)
    assert mase([10.0, 20.0], [12.0, 20.0], scale=2.0) == pytest.approx(0.5)


def test_mase_scale_skips_pairs_with_a_closed_day() -> None:
    week = np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
    sales = np.concatenate([week, week + 2])
    sales[8] = 0.0
    mask = np.ones_like(sales, dtype=int)
    mask[8] = 0
    # Six open pairs with |diff| = 2; the pair ending on the closed day is skipped.
    assert mase_scale(sales, mask) == pytest.approx(2.0)


def test_mase_scale_zero_raises() -> None:
    with pytest.raises(ValueError, match="scale is 0"):
        mase_scale(np.ones(14), np.ones(14, dtype=int))


def test_gain_vs_baseline() -> None:
    assert gain_vs_baseline(0.15, 0.20) == pytest.approx(0.25)
    assert gain_vs_baseline(0.30, 0.20) == pytest.approx(-0.5)


def test_metrics_by_horizon(predictions: pd.DataFrame) -> None:
    result = metrics_by_horizon(predictions, horizons=(7, 14), max_horizon=MAX_HORIZON)
    assert list(result.columns) == ["h", "n_scored", "mae", "rmse", "wape"]

    h7 = result.loc[result["h"] == 7].iloc[0]
    assert h7["n_scored"] == 2
    assert h7["mae"] == pytest.approx(5.5)
    assert h7["rmse"] == pytest.approx(math.sqrt(101 / 2))
    assert h7["wape"] == pytest.approx(11 / 101)

    h14 = result.loc[result["h"] == 14].iloc[0]
    assert h14["n_scored"] == 1  # the closed day of series B is excluded
    assert h14["mae"] == pytest.approx(6.0)
    assert h14["wape"] == pytest.approx(6 / 50)


def test_metrics_by_horizon_per_group(predictions: pd.DataFrame) -> None:
    result = metrics_by_horizon(
        predictions, horizons=(7,), group_cols=["family"], max_horizon=MAX_HORIZON
    )
    assert list(result.columns) == ["h", "family", "n_scored", "mae", "rmse", "wape"]
    by_family = result.set_index("family")["wape"]
    assert by_family["A"] == pytest.approx(0.10)
    assert by_family["B"] == pytest.approx(1.0)


def test_metrics_by_horizon_missing_horizon_raises(predictions: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="No predictions for horizons"):
        metrics_by_horizon(predictions, horizons=(7, 28), max_horizon=MAX_HORIZON)


def test_validate_predictions_accepts_valid_table(predictions: pd.DataFrame) -> None:
    validate_predictions(predictions, max_horizon=MAX_HORIZON)


def test_validate_predictions_rejects_wrong_target_date(
    predictions: pd.DataFrame,
) -> None:
    predictions.loc[0, "target_date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="target_date"):
        validate_predictions(predictions, max_horizon=MAX_HORIZON)


def test_validate_predictions_rejects_duplicate_key(predictions: pd.DataFrame) -> None:
    duplicated = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_predictions(duplicated, max_horizon=MAX_HORIZON)


def test_validate_predictions_rejects_bad_columns_and_values(
    predictions: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Missing"):
        validate_predictions(predictions.drop(columns="mask"), max_horizon=MAX_HORIZON)
    with pytest.raises(TypeError, match="origin_date"):
        validate_predictions(
            predictions.assign(origin_date="2016-03-31"), max_horizon=MAX_HORIZON
        )
    out_of_range = predictions.assign(h=predictions["h"] + 28)
    out_of_range["target_date"] = out_of_range["origin_date"] + pd.to_timedelta(
        out_of_range["h"], unit="D"
    )
    with pytest.raises(ValueError, match="h must lie"):
        validate_predictions(out_of_range, max_horizon=MAX_HORIZON)


def test_metrics_by_horizon_zero_sales_group_warns(predictions: pd.DataFrame) -> None:
    zero_sales = predictions.assign(y_true=0.0)
    with pytest.warns(RuntimeWarning, match="WAPE is NaN for 2 groups"):
        result = metrics_by_horizon(
            zero_sales, horizons=(7, 14), max_horizon=MAX_HORIZON
        )
    assert result["wape"].isna().all()


def test_mean_series_mase_is_mean_of_per_series_mase(predictions: pd.DataFrame) -> None:
    # h = 7: series A error 10, scale 5 -> MASE 2.0; series B error 1, scale 1 -> 1.0.
    # Mean over series = 1.5; the pooled ratio mean error / mean scale = 5.5 / 3 differs.
    scales = pd.Series({(1, "A"): 5.0, (2, "B"): 1.0}).rename_axis(
        ["store_nbr", "family"]
    )
    result = mean_series_mase(predictions, scales, horizons=[7])
    assert result.loc[0, "h"] == 7
    assert result.loc[0, "mase"] == pytest.approx(1.5)
    assert result.loc[0, "mase"] != pytest.approx((10 + 1) / 2 / 3)


def test_mean_series_mase_skips_masked_rows(predictions: pd.DataFrame) -> None:
    # h = 14: series B is closed, so only series A counts (error 6, scale 5).
    scales = pd.Series({(1, "A"): 5.0, (2, "B"): 1.0}).rename_axis(
        ["store_nbr", "family"]
    )
    result = mean_series_mase(predictions, scales, horizons=[14])
    assert result.loc[0, "mase"] == pytest.approx(6 / 5)


def test_mean_series_mase_missing_scale_raises(predictions: pd.DataFrame) -> None:
    scales = pd.Series({(1, "A"): 5.0}).rename_axis(["store_nbr", "family"])
    with pytest.raises(ValueError, match="Missing MASE scale"):
        mean_series_mase(predictions, scales, horizons=[7])


def test_validate_predictions_max_horizon(predictions: pd.DataFrame) -> None:
    validate_predictions(predictions, max_horizon=14)
    with pytest.raises(ValueError, match="1 ... 7"):
        validate_predictions(predictions, max_horizon=7)
