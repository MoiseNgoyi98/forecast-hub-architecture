"""Tests for the feature pipeline (src/domain/features.py) and its file store.

Scalers, lag feature, feature groups and availability; saving and loading a
fitted pipeline (src/infrastructure/feature_store.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.domain.features import (
    CategoryEncoder,
    FeaturePipeline,
    TargetScaler,
    availability,
    block_columns,
    can_enter_future,
    group_features,
    lag_feature_name,
    lag_source_dates,
    max_lag_days,
)
from src.domain.schema import columns_with
from src.infrastructure.feature_store import load_pipeline, save_pipeline
from src.infrastructure.paths import PROJECT_ROOT
from tests.feature_fixtures import (
    CLOSED_DAYS,
    FEATURE_CONFIG,
    HORIZON,
    TRAIN_END,
    fit_pipeline,
    make_feature_panel,
)
from tests.synthetic import SYNTHETIC_CONFIG

LAG = lag_feature_name(FEATURE_CONFIG)
# Scalers stored with a trained model (not under version control).
SAVED_SCALERS = PROJECT_ROOT / "models" / "gru_B" / "scalers"
PROMO_HOLIDAY_OIL_TRANSACTIONS = {
    "onpromotion_scaled",
    "promo_recorded",
    "holiday_national",
    "holiday_local",
    "is_holiday_any",
    "is_event",
    "is_work_day",
    "oil_price_scaled",
    "transactions_scaled",
    "transactions_missing",
}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_feature_panel()


@pytest.fixture(scope="module")
def pipeline(panel: pd.DataFrame) -> FeaturePipeline:
    return fit_pipeline(panel)


@pytest.fixture(scope="module")
def features(panel: pd.DataFrame, pipeline: FeaturePipeline) -> pd.DataFrame:
    return pipeline.transform(panel, HORIZON)


def perturb_after(
    panel: pd.DataFrame, date: pd.Timestamp, columns: list[str]
) -> pd.DataFrame:
    perturbed = panel.copy()
    after = perturbed["date"] > date
    for column in columns:
        perturbed.loc[after, column] = perturbed.loc[after, column] * 3 + 7
    return perturbed


# Target scaler


def test_target_scaler_round_trip(
    panel: pd.DataFrame, pipeline: FeaturePipeline
) -> None:
    keys = (panel["store_nbr"], panel["family"])
    z = pipeline.target.transform(panel["sales"], *keys)
    restored = pipeline.target.inverse_transform(z, *keys)
    np.testing.assert_allclose(
        restored, panel["sales"].astype("float64"), rtol=1e-9, atol=1e-9
    )


def test_target_scaler_is_standard_on_train_open_days(features: pd.DataFrame) -> None:
    rows = features.loc[(features["date"] <= TRAIN_END) & (features["mask"] == 1)]
    by_series = rows.groupby(["store_nbr", "family"])["sales_scaled"]
    np.testing.assert_allclose(by_series.mean(), 0.0, atol=1e-9)
    np.testing.assert_allclose(by_series.std(ddof=0), 1.0)


def test_target_scaler_ignores_dates_after_fit_end(panel: pd.DataFrame) -> None:
    before = TargetScaler().fit(panel, TRAIN_END).params
    after = (
        TargetScaler().fit(perturb_after(panel, TRAIN_END, ["sales"]), TRAIN_END).params
    )
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_target_scaler_ignores_closed_days(panel: pd.DataFrame) -> None:
    closed_changed = panel.copy()
    closed_changed.loc[closed_changed["is_closed"] == 1, "sales"] = 1e6
    pd.testing.assert_frame_equal(
        TargetScaler().fit(panel, TRAIN_END).params,
        TargetScaler().fit(closed_changed, TRAIN_END).params,
        check_exact=True,
    )


def test_inverse_transform_clips_at_zero(pipeline: FeaturePipeline) -> None:
    restored = pipeline.target.inverse_transform(
        np.array([-100.0]), np.array([1]), np.array(["A"])
    )
    assert restored[0] == 0.0


# Covariates and categories


def test_covariate_scaler_ignores_dates_after_fit_end(panel: pd.DataFrame) -> None:
    columns = ["onpromotion", "oil_price", "transactions"]
    perturbed = perturb_after(panel, TRAIN_END, columns)
    first = FeaturePipeline.fit(
        panel, SYNTHETIC_CONFIG, FEATURE_CONFIG
    ).covariates.stats
    second = FeaturePipeline.fit(
        perturbed, SYNTHETIC_CONFIG, FEATURE_CONFIG
    ).covariates.stats
    assert first == second


def test_missing_transactions_become_zero(
    panel: pd.DataFrame, features: pd.DataFrame
) -> None:
    missing = (
        panel.sort_values(["date", "store_nbr", "family"])["transactions"]
        .isna()
        .to_numpy()
    )
    assert missing.sum() > 0
    assert (features.loc[missing, "transactions_scaled"] == 0.0).all()
    assert (features.loc[missing, "transactions_missing"] == 1.0).all()


def test_category_encoder_rejects_unseen_values(panel: pd.DataFrame) -> None:
    encoder = CategoryEncoder().fit(panel, TRAIN_END, ["store_nbr"])
    unseen = panel.head(1).assign(store_nbr=99)
    with pytest.raises(KeyError, match="store_nbr"):
        encoder.transform(unseen)


def test_pipeline_save_and_load(
    panel: pd.DataFrame,
    pipeline: FeaturePipeline,
    features: pd.DataFrame,
    tmp_path: Path,
) -> None:
    save_pipeline(pipeline, tmp_path)
    loaded = load_pipeline(tmp_path, FEATURE_CONFIG)
    assert loaded.fit_end == TRAIN_END
    pd.testing.assert_frame_equal(loaded.transform(panel, HORIZON), features)


@pytest.mark.skipif(
    not SAVED_SCALERS.exists(), reason="saved models are not available (models/)"
)
def test_saved_scalers_are_rewritten_byte_for_byte(tmp_path: Path) -> None:
    """Loading and saving a stored pipeline reproduces the files of models/ exactly."""
    save_pipeline(load_pipeline(SAVED_SCALERS, FEATURE_CONFIG), tmp_path)
    stored = sorted(SAVED_SCALERS.glob("*.json"))
    assert len(stored) == 3
    for path in stored:
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name


# Lag feature


def test_lag_reads_the_same_weekday_one_year_earlier(features: pd.DataFrame) -> None:
    series = features.loc[features["store_nbr"] == 1].set_index("date")
    day = pd.Timestamp("2020-02-10")
    source = day - pd.Timedelta(days=364)
    assert series.loc[day, LAG] == series.loc[source, "sales_scaled"]
    assert pd.isna(series.loc[series.index.min(), LAG])  # before the data start


def test_closed_lag_source_steps_back_one_week(features: pd.DataFrame) -> None:
    series = features.loc[features["store_nbr"] == 1].set_index("date")
    # 2019-12-24 - 364 days = 2018-12-25, a closed day.
    day = pd.Timestamp("2019-12-24")
    assert series.loc[day - pd.Timedelta(days=364), "mask"] == 0.0
    assert (
        series.loc[day, LAG] == series.loc[day - pd.Timedelta(days=371), "sales_scaled"]
    )


def test_lag_shorter_than_horizon_raises(panel: pd.DataFrame) -> None:
    short = {**FEATURE_CONFIG, "lag_days": 7}
    pipeline = FeaturePipeline.fit(panel, SYNTHETIC_CONFIG, short)
    with pytest.raises(ValueError, match="lag_days"):
        pipeline.transform(panel, HORIZON)


# Groups and availability


@pytest.mark.parametrize("group", ["A", "B", "C"])
def test_future_block_has_no_past_only_target_or_flag(group: str) -> None:
    past, future = block_columns(group, HORIZON, FEATURE_CONFIG)
    forbidden = {"past_only", "target", "flag"}
    assert not {availability(name, FEATURE_CONFIG) for name in future} & forbidden
    assert not set(past) & set(columns_with("flag"))
    assert LAG in future  # 364 >= horizon
    assert "sales_scaled" in past and "sales_scaled" not in future


def test_group_a_has_no_covariates_and_c_has_them() -> None:
    group_a = set(group_features("A", FEATURE_CONFIG))
    group_c = set(group_features("C", FEATURE_CONFIG))
    assert not group_a & PROMO_HOLIDAY_OIL_TRANSACTIONS
    assert PROMO_HOLIDAY_OIL_TRANSACTIONS <= group_c
    assert group_a < set(group_features("B", FEATURE_CONFIG)) < group_c


def test_oil_and_transactions_stay_out_of_the_future_block() -> None:
    past, future = block_columns("C", HORIZON, FEATURE_CONFIG)
    for name in ("oil_price_scaled", "transactions_scaled", "transactions_missing"):
        assert name in past
        assert name not in future


def test_lag_enters_future_only_if_long_enough() -> None:
    assert can_enter_future(LAG, 28, FEATURE_CONFIG)
    assert not can_enter_future(LAG, 365, FEATURE_CONFIG)


def test_unknown_feature_raises() -> None:
    with pytest.raises(KeyError, match="Unknown feature"):
        availability("not_a_feature", FEATURE_CONFIG)


def test_realised_lag_never_exceeds_max_lag_days() -> None:
    dates = pd.date_range("2010-01-01", "2020-12-31")
    closed = set(dates[dates.strftime("%m-%d").isin(CLOSED_DAYS)])
    sources = lag_source_dates(dates, closed, FEATURE_CONFIG["lag_days"], 7)
    lags = (sources.index - pd.DatetimeIndex(sources.to_numpy())).days
    assert lags.max() == max_lag_days(FEATURE_CONFIG, CLOSED_DAYS) == 378


def test_pipeline_fit_end_defaults_to_train_end_and_can_be_moved(
    panel: pd.DataFrame,
) -> None:
    default = FeaturePipeline.fit(panel, SYNTHETIC_CONFIG, FEATURE_CONFIG)
    assert default.fit_end == TRAIN_END
    val_end = pd.Timestamp(SYNTHETIC_CONFIG["periods"]["val"][1])
    refit = FeaturePipeline.fit(
        panel, SYNTHETIC_CONFIG, FEATURE_CONFIG, fit_end=val_end
    )
    assert refit.fit_end == val_end
    assert not refit.target.params.equals(default.target.params)
