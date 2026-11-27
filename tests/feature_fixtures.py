"""Synthetic panel long enough for the 364-day lag, shared by the feature tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.domain.features import FeaturePipeline
from src.domain.periods import get_periods
from src.infrastructure.config import load_feature_config
from tests.synthetic import SYNTHETIC_CONFIG, make_synthetic_panel

FEATURE_CONFIG = load_feature_config()
LONG_FIRST_DATE = "2018-06-01"
TRAIN_END = get_periods(SYNTHETIC_CONFIG)["train"][1]
HORIZON = SYNTHETIC_CONFIG["output_length"]
LOOKBACK = SYNTHETIC_CONFIG["lookback"]
N_MISSING_TRANSACTIONS = 10
CLOSED_DAYS = ["12-25", "01-01"]


def make_feature_panel(seed: int = 0) -> pd.DataFrame:
    """Synthetic panel with realistic closures, positive sales and a few missing transactions."""
    rng = np.random.default_rng(seed)
    panel = make_synthetic_panel(seed, first_date=LONG_FIRST_DATE)
    calendar_closed = panel["date"].dt.strftime("%m-%d").isin(CLOSED_DAYS)
    panel["is_closed_calendar"] = calendar_closed.astype("int8")
    panel["is_closed"] = calendar_closed.astype("int8")
    panel["sales"] = rng.uniform(1, 100, len(panel)).astype("float32")
    panel.loc[calendar_closed, "sales"] = 0.0
    panel["onpromotion"] = rng.integers(0, 20, len(panel)).astype("int32")
    missing = rng.choice(len(panel), N_MISSING_TRANSACTIONS, replace=False)
    panel.loc[missing, "transactions"] = np.nan
    panel.loc[missing, "transactions_missing"] = 1
    return panel


def fit_pipeline(panel: pd.DataFrame) -> FeaturePipeline:
    return FeaturePipeline.fit(panel, SYNTHETIC_CONFIG, FEATURE_CONFIG)
