"""Feature scalers fitted on the train period, and the origins of the training windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.domain.features import FeaturePipeline, max_lag_days
from src.domain.periods import evaluation_origins, get_periods, training_origins


@dataclass(frozen=True)
class FeatureBuild:
    """The fitted pipeline, the transformed panel and the origins of the windows."""

    pipeline: FeaturePipeline
    features: pd.DataFrame
    train_end: pd.Timestamp
    train_origins: pd.DatetimeIndex
    val_origins: pd.DatetimeIndex


def fit_feature_scalers(
    panel: pd.DataFrame, config: dict[str, Any], feature_config: dict[str, Any]
) -> FeatureBuild:
    """Fit the scalers on dates up to the train end and transform the whole panel.

    Args:
        panel: The panel read with the test lock closed.
        config: The base configuration (``periods``, ``output_length``, ``panel``).
        feature_config: configs/features.yaml.
    """
    train_end = get_periods(config)["train"][1]
    pipeline = FeaturePipeline.fit(panel, config, feature_config, train_end)
    features = pipeline.transform(panel, config["output_length"])
    train_origins = training_origins(
        panel["date"].min(),
        config,
        max_lag_days(feature_config, config["panel"]["closed_days"]),
    )
    return FeatureBuild(
        pipeline,
        features,
        train_end,
        train_origins,
        evaluation_origins("val", config),
    )
