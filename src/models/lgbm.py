"""LightGBM reference model: one direct multi-horizon model with h as a feature.

Each example is one (series, origin, h): the recent scaled sales up to the
origin, the known-in-advance covariates and the year-ago lag of the target
date, the series ids and h. The target is the same scaled sales value as for
the neural models, so the two families are trained on identical information.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.domain.configuration import config_hash
from src.domain.features import (
    TARGET_FEATURE,
    FeaturePipeline,
    TargetScaler,
    arrays_for_group,
    arrays_from_frames,
    max_lag_days,
)
from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.domain.metrics import wape
from src.domain.periods import evaluation_origins, training_origins
from src.domain.windows import SeriesArrays
from src.infrastructure.paths import PROJECT_ROOT

CLOSED_CALENDAR = "is_closed_calendar"
TARGET_PREFIX = "target_"

logger = logging.getLogger(__name__)


def window_features(
    arrays: SeriesArrays,
    series_index: np.ndarray,
    origin_index: np.ndarray,
    horizon: int,
    model_config: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Feature table, scaled target and mask of every (series, origin, h).

    Rows are ordered by (series, origin) pair, then h = 1 ... horizon. Sales
    features only read days <= origin; target-date features are known in
    advance or the lag of at least 364 days.
    """
    sales = arrays.past[:, :, arrays.past_columns.index(TARGET_FEATURE)]
    closed = arrays.past[:, :, arrays.past_columns.index(CLOSED_CALENDAR)] == 1
    s, o = series_index[:, None], origin_index[:, None]

    n_history = model_config["history_days"]
    columns: dict[str, np.ndarray] = {}
    history = sales[s, o - np.arange(n_history)]
    for days_back in range(n_history):
        columns[f"sales_{days_back}d_before_origin"] = history[:, days_back]

    # Means over open days only: a closed day's 0 is not a sales level.
    open_sales = np.where(closed, 0.0, sales)
    sum_before = np.concatenate(
        [np.zeros((len(sales), 1)), open_sales.cumsum(axis=1)], axis=1
    )
    open_before = np.concatenate(
        [np.zeros((len(sales), 1)), (~closed).cumsum(axis=1)], axis=1
    )
    for window in model_config["mean_windows"]:
        total = sum_before[s, o + 1] - sum_before[s, o + 1 - window]
        count = open_before[s, o + 1] - open_before[s, o + 1 - window]
        columns[f"sales_mean_{window}d"] = (total / count)[:, 0]

    pair_features = pd.DataFrame(columns)
    rows = pair_features.loc[pair_features.index.repeat(horizon)].reset_index(drop=True)

    target_days = o + np.arange(1, horizon + 1)
    future = arrays.future[s, target_days].reshape(-1, len(arrays.future_columns))
    for i, name in enumerate(arrays.future_columns):
        rows[f"{TARGET_PREFIX}{name}"] = future[:, i]
    rows["h"] = np.tile(np.arange(1, horizon + 1), len(series_index))
    for name in model_config["static_features"]:
        ids = arrays.static_ids[series_index, arrays.static_columns.index(name)]
        rows[name] = np.repeat(ids, horizon)

    y = arrays.y[s, target_days].ravel()
    mask = arrays.mask[s, target_days].ravel()
    return rows, y, mask


def all_pairs(
    arrays: SeriesArrays, origins: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Every (series, origin) pair as index arrays, series-major."""
    origin_index = arrays.dates.get_indexer(origins)
    if (origin_index < 0).any():
        raise ValueError("Some origins are not in the arrays' date range.")
    n_series = len(arrays.series)
    return np.repeat(np.arange(n_series), len(origin_index)), np.tile(
        origin_index, n_series
    )


def wape_on_original_scale(
    target_scaler: TargetScaler,
    stores: np.ndarray,
    families: np.ndarray,
    y_scaled: np.ndarray,
):
    """LightGBM evaluation function: WAPE after the inverse target transform."""
    y_true = target_scaler.inverse_transform(y_scaled, stores, families)

    def evaluate(predictions: np.ndarray, _: lgb.Dataset) -> tuple[str, float, bool]:
        y_pred = target_scaler.inverse_transform(predictions, stores, families)
        return "wape", wape(y_true, y_pred), False

    return evaluate


class LightGBMForecaster(Forecaster):
    """Gradient-boosted trees on hand-built window features, through the shared harness.

    Args:
        model_config: Model config (configs/models/lgbm.yaml, ``model`` section).
        feature_config: Feature configuration.
        group: Feature group whose known-in-advance covariates are used.
        run_name: Name of the run, used for the result files.
        validation_panel: Rows used for early stopping on the validation origins.
        results_dir: Root of the results; defaults to ``paths.results``.
    """

    def __init__(
        self,
        model_config: dict[str, Any],
        feature_config: dict[str, Any],
        group: str,
        run_name: str,
        validation_panel: pd.DataFrame | None = None,
        results_dir: Path | None = None,
    ) -> None:
        self.name = run_name
        self.model_config = model_config
        self.feature_config = feature_config
        self.group = group
        self.validation_panel = validation_panel
        self.results_dir = results_dir
        self.pipeline: FeaturePipeline | None = None
        self.booster: lgb.Booster | None = None
        self.summary: dict[str, Any] = {}

    @property
    def history_days(self) -> int:
        """Past days the window features read, origin included."""
        return max(
            self.model_config["history_days"], *self.model_config["mean_windows"]
        )

    def _examples(
        self, panel: pd.DataFrame, origins: pd.DatetimeIndex, horizon: int
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Open-day examples (closed targets dropped) with their series keys."""
        arrays = arrays_for_group(
            self.pipeline.transform(panel, horizon),
            self.group,
            horizon,
            self.feature_config,
        )
        series_index, origin_index = all_pairs(arrays, origins)
        features, y, mask = window_features(
            arrays, series_index, origin_index, horizon, self.model_config
        )
        keys = np.array(arrays.series, dtype=object)[np.repeat(series_index, horizon)]
        is_open = mask == 1
        return (
            features.loc[is_open].reset_index(drop=True),
            y[is_open],
            keys[is_open, 0].astype(int),
            keys[is_open, 1].astype(str),
            is_open,
        )

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        horizon, seed = config["output_length"], config["seed"]
        fit_end = train_panel["date"].max()
        self.pipeline = FeaturePipeline.fit(
            train_panel, config, self.feature_config, fit_end
        )
        max_lag = max_lag_days(self.feature_config, config["panel"]["closed_days"])
        # The window features may reach further back than the networks' lookback.
        origin_config = {
            **config,
            "lookback": max(config["lookback"], self.history_days),
        }
        origins = training_origins(
            train_panel["date"].min(), origin_config, max_lag, fit_end
        )
        features, y, *_ = self._examples(train_panel, origins, horizon)

        n_rows, max_rows = len(features), self.model_config["max_train_rows"]
        if n_rows > max_rows:
            keep = np.sort(
                np.random.default_rng(seed).choice(n_rows, max_rows, replace=False)
            )
            features, y = features.iloc[keep].reset_index(drop=True), y[keep]
        logger.info(
            "%s: %s training rows (of %s).",
            self.name,
            f"{len(features):,}",
            f"{n_rows:,}",
        )

        categorical = self.model_config["static_features"]
        params = {**self.model_config["params"], "seed": seed, "metric": "None"}
        train_set = lgb.Dataset(
            features, y, categorical_feature=categorical, free_raw_data=False
        )
        valid_sets, feval, callbacks = [], None, []
        if self.validation_panel is not None:
            val_features, val_y, stores, families, _ = self._examples(
                self.validation_panel, evaluation_origins("val", config), horizon
            )
            valid_sets = [lgb.Dataset(val_features, val_y, reference=train_set)]
            feval = wape_on_original_scale(
                self.pipeline.target, stores, families, val_y
            )
            callbacks = [
                lgb.early_stopping(
                    self.model_config["early_stopping_rounds"], verbose=False
                ),
                lgb.log_evaluation(self.model_config["log_period"]),
            ]

        # After early stopping the booster keeps only the trees up to the best
        # round, so the rounds actually trained are counted by a callback.
        rounds_trained = [0]

        def count_round(env: lgb.callback.CallbackEnv) -> None:
            rounds_trained[0] = env.iteration + 1

        start = time.perf_counter()
        self.booster = lgb.train(
            params,
            train_set,
            num_boost_round=self.model_config["num_boost_round"],
            valid_sets=valid_sets,
            feval=feval,
            callbacks=[*callbacks, count_round],
        )
        seconds = time.perf_counter() - start
        best = self.booster.best_iteration or self.booster.current_iteration()
        self.summary = {
            "run_name": self.name,
            "group": self.group,
            "n_parameters": self.n_leaves(),
            "device": "cpu",
            "epochs": rounds_trained[0],
            "best_epoch": best,
            "best_val_wape": self.booster.best_score.get("valid_0", {}).get(
                "wape", np.nan
            ),
            "seconds_per_epoch": seconds / rounds_trained[0],
            "training_seconds": seconds,
            "train_rows": len(features),
        }
        self.config_hash = config_hash(
            {"model": self.model_config, "base": config, "group": self.group}
        )
        results_dir = self.results_dir or PROJECT_ROOT / config["paths"]["results"]
        path = results_dir / "metrics" / f"{self.name}_training_summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([self.summary]).to_csv(path, index=False)

    def n_leaves(self) -> int:
        """Leaves of the trees up to the best iteration: the model's size in fitted values."""
        best = self.booster.best_iteration or self.booster.current_iteration()
        trees = self.booster.dump_model(num_iteration=best)["tree_info"]
        return sum(tree["num_leaves"] for tree in trees)

    def run_info(self) -> dict[str, Any]:
        return {
            "model": "lgbm",
            "group": self.group,
            "device": "cpu",
            "n_params": self.summary["n_parameters"],
            "epochs": self.summary["epochs"],
            "best_epoch": self.summary["best_epoch"],
            "config_hash": self.config_hash,
        }

    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        if self.booster is None:
            raise RuntimeError(f"{self.name} is not fitted.")
        horizon = config["output_length"]
        arrays, position = arrays_from_frames(
            self.pipeline,
            past,
            future_known,
            origin,
            self.history_days,
            self.group,
            horizon,
            config["panel"]["closed_days"],
        )
        n_series = len(arrays.series)
        features, _, _ = window_features(
            arrays,
            np.arange(n_series),
            np.full(n_series, position),
            horizon,
            self.model_config,
        )
        if features.isna().any().any():
            raise ValueError(
                f"{self.name}: NaN in the features at origin {origin.date()}."
            )
        z = self.booster.predict(
            features, num_iteration=self.booster.best_iteration or None
        )
        stores = np.array([store for store, _ in arrays.series])
        families = np.array([family for _, family in arrays.series])
        y_pred = self.pipeline.target.inverse_transform(
            z.reshape(n_series, horizon), stores, families
        )
        return pd.DataFrame(
            {
                "store_nbr": np.repeat(stores, horizon),
                "family": np.repeat(families, horizon),
                "h": np.tile(np.arange(1, horizon + 1), n_series),
                "y_pred": y_pred.ravel(),
            }
        )[FORECAST_COLUMNS]
