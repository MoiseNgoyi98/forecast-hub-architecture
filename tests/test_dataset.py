"""Tests for the array windows and the PyTorch dataset.

src/domain/windows.py and src/infrastructure/torch/dataset.py.
"""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.domain.features import FeaturePipeline, arrays_for_group, max_lag_days
from src.domain.periods import (
    check_training_targets,
    evaluation_origins,
    get_periods,
    training_origins,
)
from src.domain.schema import columns_with
from src.infrastructure.torch.dataset import (
    WindowDataset,
    days_to_origin,
    origin_to_days,
)
from tests.feature_fixtures import (
    CLOSED_DAYS,
    FEATURE_CONFIG,
    HORIZON,
    LOOKBACK,
    fit_pipeline,
    make_feature_panel,
)
from tests.synthetic import SYNTHETIC_CONFIG, SYNTHETIC_SERIES

BATCH_SIZE = 64
GROUPS = ["A", "B", "C"]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_feature_panel()


@pytest.fixture(scope="module")
def pipeline(panel: pd.DataFrame) -> FeaturePipeline:
    return fit_pipeline(panel)


@pytest.fixture(scope="module")
def features(panel: pd.DataFrame, pipeline: FeaturePipeline) -> pd.DataFrame:
    return pipeline.transform(panel, HORIZON)


@pytest.fixture(scope="module")
def train_origins(panel: pd.DataFrame) -> pd.DatetimeIndex:
    return training_origins(
        panel["date"].min(), SYNTHETIC_CONFIG, max_lag_days(FEATURE_CONFIG, CLOSED_DAYS)
    )


def make_dataset(
    features: pd.DataFrame, group: str, origins: pd.DatetimeIndex
) -> WindowDataset:
    arrays = arrays_for_group(features, group, HORIZON, FEATURE_CONFIG)
    return WindowDataset(arrays, origins, LOOKBACK, HORIZON)


def test_training_origins_bounds(
    panel: pd.DataFrame, train_origins: pd.DatetimeIndex
) -> None:
    data_start = panel["date"].min()
    first_input_day = train_origins[0] - pd.Timedelta(days=LOOKBACK - 1)
    assert (
        first_input_day - pd.Timedelta(days=max_lag_days(FEATURE_CONFIG, CLOSED_DAYS))
        == data_start
    )
    assert (
        train_origins[-1] + pd.Timedelta(days=HORIZON)
        == get_periods(SYNTHETIC_CONFIG)["train"][1]
    )
    assert (train_origins[1:] - train_origins[:-1] == pd.Timedelta(days=1)).all()


@pytest.mark.parametrize("group", GROUPS)
def test_item_shapes_and_dtypes(
    features: pd.DataFrame, train_origins: pd.DatetimeIndex, group: str
) -> None:
    dataset = make_dataset(features, group, train_origins)
    arrays = dataset.arrays
    assert len(dataset) == len(train_origins) * len(SYNTHETIC_SERIES)

    item = dataset[0]
    assert item["past_x"].shape == (LOOKBACK, len(arrays.past_columns))
    assert item["future_x"].shape == (HORIZON, len(arrays.future_columns))
    assert item["static_ids"].shape == (len(FEATURE_CONFIG["static"]),)
    assert item["y"].shape == item["mask"].shape == (HORIZON,)
    for name in ("past_x", "future_x", "y", "mask"):
        assert item[name].dtype == torch.float32
    for name in ("static_ids", "series_id", "origin"):
        assert item[name].dtype == torch.int64


def test_dataloader_batch_shapes_and_no_nan(
    features: pd.DataFrame, train_origins: pd.DatetimeIndex
) -> None:
    dataset = make_dataset(features, FEATURE_CONFIG["active_group"], train_origins)
    batch = next(iter(DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)))
    n_past, n_future = (
        len(dataset.arrays.past_columns),
        len(dataset.arrays.future_columns),
    )
    assert batch["past_x"].shape == (BATCH_SIZE, LOOKBACK, n_past)
    assert batch["future_x"].shape == (BATCH_SIZE, HORIZON, n_future)
    assert batch["static_ids"].shape == (BATCH_SIZE, len(FEATURE_CONFIG["static"]))
    assert batch["y"].shape == batch["mask"].shape == (BATCH_SIZE, HORIZON)

    everything = next(iter(DataLoader(dataset, batch_size=len(dataset))))
    for name in ("past_x", "future_x", "y", "mask"):
        assert not torch.isnan(everything[name]).any(), name


def test_targets_and_mask_match_the_feature_table(
    features: pd.DataFrame, train_origins: pd.DatetimeIndex
) -> None:
    dataset = make_dataset(features, "A", train_origins)
    item = dataset[len(dataset) - 1]  # last series, last origin
    store, family = dataset.arrays.series[int(item["series_id"])]
    origin = days_to_origin(int(item["origin"]))
    rows = features.loc[
        (features["store_nbr"] == store)
        & (features["family"] == family)
        & (features["date"] > origin)
        & (features["date"] <= origin + pd.Timedelta(days=HORIZON))
    ].sort_values("date")
    assert item["y"].tolist() == pytest.approx(rows["sales_scaled"].tolist())
    assert item["mask"].tolist() == rows["mask"].tolist()


def test_origin_days_round_trip() -> None:
    origin = pd.Timestamp("2016-03-31")
    assert days_to_origin(origin_to_days(origin)) == origin


def test_window_reaching_before_the_lag_raises(
    features: pd.DataFrame, train_origins: pd.DatetimeIndex
) -> None:
    too_early = pd.DatetimeIndex([train_origins[0] - pd.Timedelta(days=30)])
    with pytest.raises(ValueError, match="NaN in past_x"):
        make_dataset(features, "A", too_early)


@pytest.mark.parametrize("group", GROUPS)
def test_perturbation_after_origin_leaves_inputs_unchanged(
    panel: pd.DataFrame, pipeline: FeaturePipeline, group: str
) -> None:
    """Changing sales, oil and transactions after the origin changes no input block.

    The fitted pipeline is reused, so the test isolates the window construction,
    the lag feature included; the scalers are tested on their own.
    """
    origin = evaluation_origins("val", SYNTHETIC_CONFIG)[3]
    perturbed = panel.copy()
    after = perturbed["date"] > origin
    for column in columns_with("target") + columns_with("past_only"):
        perturbed.loc[after, column] = perturbed.loc[after, column] * 5 + 11

    origins = pd.DatetimeIndex([origin])
    clean = make_dataset(pipeline.transform(panel, HORIZON), group, origins)
    changed = make_dataset(pipeline.transform(perturbed, HORIZON), group, origins)
    for index in range(len(clean)):
        for name in ("past_x", "future_x", "static_ids"):
            assert torch.equal(clean[index][name], changed[index][name]), (group, name)
        assert not torch.equal(clean[index]["y"], changed[index]["y"])


def test_training_origins_with_a_later_fit_end(panel: pd.DataFrame) -> None:
    val_end = get_periods(SYNTHETIC_CONFIG)["val"][1]
    max_lag = max_lag_days(FEATURE_CONFIG, CLOSED_DAYS)
    origins = training_origins(
        panel["date"].min(), SYNTHETIC_CONFIG, max_lag, fit_end=val_end
    )
    assert origins[-1] + pd.Timedelta(days=HORIZON) == val_end
    with pytest.raises(ValueError, match="targets after"):
        check_training_targets(origins, HORIZON, SYNTHETIC_CONFIG)
