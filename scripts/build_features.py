"""Fit the feature scalers on the train period and check the training windows.

Usage (from the project root):
    python scripts/build_features.py

Writes the fitted scalers to models/scalers/*.json and prints, for each
ablation group, the number of training and validation examples, the number
of past and future features, the memory of the arrays and the build time.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.domain.features import FeaturePipeline, arrays_for_group, max_lag_days
from src.domain.periods import evaluation_origins, get_periods, training_origins
from src.infrastructure.config import load_config, load_feature_config
from src.infrastructure.feature_store import save_pipeline
from src.infrastructure.panel_store import load_panel
from src.infrastructure.paths import BASE_CONFIG_PATH
from src.infrastructure.torch.dataset import WindowDataset

MEGABYTE = 1024**2


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(BASE_CONFIG_PATH)
    feature_config = load_feature_config()
    lookback, horizon = config["lookback"], config["output_length"]

    start = time.perf_counter()
    panel = load_panel(config)
    train_end = get_periods(config)["train"][1]
    pipeline = FeaturePipeline.fit(panel, config, feature_config, train_end)
    scaler_dir = PROJECT_ROOT / config["paths"]["models"] / "scalers"
    save_pipeline(pipeline, scaler_dir)
    features = pipeline.transform(panel, horizon)
    print(
        f"Features of {len(features):,} panel rows in {time.perf_counter() - start:.1f} s"
    )
    print(
        f"Scalers fitted on dates <= {train_end.date()}, saved to {scaler_dir.relative_to(PROJECT_ROOT)}/"
    )

    train_origins = training_origins(
        panel["date"].min(),
        config,
        max_lag_days(feature_config, config["panel"]["closed_days"]),
    )
    val_origins = evaluation_origins("val", config)
    print(
        f"Training origins: {len(train_origins)} days "
        f"({train_origins[0].date()} ... {train_origins[-1].date()}); "
        f"validation origins: {len(val_origins)}"
    )

    print("\ngroup  F_past  F_future  n_train  n_val  arrays_MB  build_s")
    for group in feature_config["groups"]:
        group_start = time.perf_counter()
        arrays = arrays_for_group(features, group, horizon, feature_config)
        train_set = WindowDataset(arrays, train_origins, lookback, horizon)
        val_set = WindowDataset(arrays, val_origins, lookback, horizon)
        elapsed = time.perf_counter() - group_start
        active = " (active)" if group == feature_config["active_group"] else ""
        print(
            f"{group:<6} {arrays.past.shape[2]:>6}  {arrays.future.shape[2]:>8}  "
            f"{len(train_set):>7,}  {len(val_set):>5,}  {arrays.nbytes / MEGABYTE:>9.2f}  "
            f"{elapsed:>7.2f}{active}"
        )


if __name__ == "__main__":
    main()
