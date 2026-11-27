"""Tests for the evaluation harness on a synthetic panel.

Rules in src/domain/evaluation.py, the run in src/application/backtest.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.application.backtest import fill_best_naive_gain, run_backtest
from src.domain.baselines import SeasonalNaive
from src.domain.evaluation import METRIC_ORDER, PREDICTION_ORDER
from src.domain.forecaster import FORECAST_COLUMNS, Forecaster
from src.domain.metrics import validate_predictions
from src.domain.periods import evaluation_origins, get_periods
from src.domain.ports import ResultStore, RunRegistry
from src.domain.schema import CLOSED_FLAG, columns_with
from src.infrastructure.plotting.style import GROUP_LINESTYLES, model_color, run_style
from src.infrastructure.result_store import FileResultStore
from src.infrastructure.run_registry import REGISTRY_COLUMNS
from tests.synthetic import (
    SYNTHETIC_CONFIG,
    SYNTHETIC_SERIES,
    file_stores,
    make_synthetic_panel,
)

HORIZON = SYNTHETIC_CONFIG["output_length"]


class SpyForecaster(Forecaster):
    """Forecasts 1.0 everywhere and asserts that it only receives allowed inputs."""

    name = "spy"

    def __init__(self) -> None:
        self.fit_last_date: pd.Timestamp | None = None
        self.fit_columns: list[str] = []
        self.origins: list[pd.Timestamp] = []

    def fit(self, train_panel: pd.DataFrame, config: dict[str, Any]) -> None:
        self.fit_last_date = train_panel["date"].max()
        self.fit_columns = list(train_panel.columns)

    def predict(
        self,
        past: pd.DataFrame,
        future_known: pd.DataFrame,
        origin: pd.Timestamp,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        flags = set(columns_with("flag"))
        assert past["date"].max() <= origin
        assert not flags & set(past.columns)

        allowed_future = set(columns_with("known_future") + columns_with("static"))
        assert set(future_known.columns) <= allowed_future
        forbidden = set(columns_with("target") + columns_with("past_only")) | flags
        assert not forbidden & set(future_known.columns)
        expected_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON)
        assert set(future_known["date"]) == set(expected_dates)

        self.origins.append(origin)
        keys = future_known[["store_nbr", "family"]].drop_duplicates()
        forecast = keys.merge(pd.DataFrame({"h": range(1, HORIZON + 1)}), how="cross")
        return forecast.assign(y_pred=1.0)[FORECAST_COLUMNS]


class IncompleteForecaster(SpyForecaster):
    """Drops the last horizon: the harness must refuse the forecast."""

    name = "incomplete"

    def predict(self, past, future_known, origin, config) -> pd.DataFrame:
        forecast = super().predict(past, future_known, origin, config)
        return forecast.loc[forecast["h"] < HORIZON]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    synthetic = make_synthetic_panel()
    # Random calendar closures would chain the naive look-back past the panel start.
    synthetic["is_closed_calendar"] = 0
    return synthetic


def test_spy_model_sees_only_allowed_inputs(
    panel: pd.DataFrame, tmp_path: Path
) -> None:
    spy = SpyForecaster()
    result = run_backtest(spy, panel, "val", SYNTHETIC_CONFIG, **file_stores(tmp_path))

    assert spy.origins == list(evaluation_origins("val", SYNTHETIC_CONFIG))
    assert spy.fit_last_date == get_periods(SYNTHETIC_CONFIG)["train"][1]
    validate_predictions(result.predictions, HORIZON)


def test_only_is_closed_flag_reaches_fit(panel: pd.DataFrame, tmp_path: Path) -> None:
    spy = SpyForecaster()
    run_backtest(spy, panel, "val", SYNTHETIC_CONFIG, **file_stores(tmp_path))
    assert len(columns_with("flag")) > 1  # otherwise the check below is vacuous
    assert set(spy.fit_columns) & set(columns_with("flag")) == {CLOSED_FLAG}
    assert "sales" in spy.fit_columns
    # predict() itself asserts that no flag column reaches past or future_known.


def test_test_period_is_locked(panel: pd.DataFrame, tmp_path: Path) -> None:
    spy = SpyForecaster()
    with pytest.raises(PermissionError):
        run_backtest(spy, panel, "test", SYNTHETIC_CONFIG, **file_stores(tmp_path))
    assert spy.fit_last_date is None  # nothing was fitted
    assert not (tmp_path / "predictions").exists()


def test_incomplete_forecast_is_rejected(panel: pd.DataFrame, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one row per series"):
        run_backtest(
            IncompleteForecaster(),
            panel,
            "val",
            SYNTHETIC_CONFIG,
            **file_stores(tmp_path),
        )


def test_actuals_and_mask_come_from_the_panel(
    panel: pd.DataFrame, tmp_path: Path
) -> None:
    result = run_backtest(
        SpyForecaster(), panel, "val", SYNTHETIC_CONFIG, **file_stores(tmp_path)
    )
    actuals = panel.assign(family=panel["family"].astype(str)).rename(
        columns={"date": "target_date"}
    )
    joined = result.predictions.merge(
        actuals, on=["target_date", "store_nbr", "family"]
    )
    assert len(joined) == len(result.predictions)
    assert (joined["y_true"] == joined["sales"].astype("float64")).all()
    assert (joined["mask"] == 1 - joined["is_closed"]).all()


def test_written_files_and_columns(panel: pd.DataFrame, tmp_path: Path) -> None:
    run_backtest(
        SeasonalNaive(7), panel, "val", SYNTHETIC_CONFIG, **file_stores(tmp_path)
    )

    predictions = pd.read_csv(tmp_path / "predictions" / "naive_lag7_val.csv")
    assert list(predictions.columns) == PREDICTION_ORDER
    n_origins = len(evaluation_origins("val", SYNTHETIC_CONFIG))
    assert len(predictions) == n_origins * len(SYNTHETIC_SERIES) * HORIZON
    predictions[["origin_date", "target_date"]] = predictions[
        ["origin_date", "target_date"]
    ].apply(pd.to_datetime)
    validate_predictions(predictions, HORIZON)

    metrics = pd.read_csv(tmp_path / "metrics" / "naive_lag7_val.csv")
    assert list(metrics.columns) == METRIC_ORDER
    assert list(metrics["h"]) == SYNTHETIC_CONFIG["horizons"]
    by_h = pd.read_csv(tmp_path / "metrics" / "naive_lag7_val_by_h.csv")
    assert list(by_h["h"]) == list(range(1, HORIZON + 1))
    for group in ("family", "store_nbr"):
        suffix = "family" if group == "family" else "store"
        table = pd.read_csv(tmp_path / "metrics" / f"naive_lag7_val_by_{suffix}.csv")
        assert list(table.columns[:4]) == ["model", "split", "h", group]
        assert len(table) == len(SYNTHETIC_CONFIG["horizons"]) * len(SYNTHETIC_SERIES)


def write_fake_lag364(metrics_dir: Path) -> None:
    """naive_lag364 metrics with half the naive_lag7 WAPE at h = 7, double elsewhere.

    The synthetic panel is too short for a real 364-day look-back.
    """
    for suffix in ("", "_by_h"):
        table = pd.read_csv(metrics_dir / f"naive_lag7_val{suffix}.csv")
        factor = table["h"].map(lambda h: 0.5 if h == 7 else 2.0)
        table.assign(model="naive_lag364", wape=table["wape"] * factor).to_csv(
            metrics_dir / f"naive_lag364_val{suffix}.csv", index=False
        )


def test_gains_read_the_baseline_metrics(panel: pd.DataFrame, tmp_path: Path) -> None:
    baseline = run_backtest(
        SeasonalNaive(7),
        panel,
        "val",
        SYNTHETIC_CONFIG,
        baseline="naive_lag7",
        **file_stores(tmp_path),
    )
    assert (baseline.metrics["gain_vs_naive"] == 0.0).all()
    assert baseline.metrics["gain_vs_best_naive"].isna().all()  # filled later
    write_fake_lag364(tmp_path / "metrics")

    spy = run_backtest(
        SpyForecaster(),
        panel,
        "val",
        SYNTHETIC_CONFIG,
        baseline="naive_lag7",
        **file_stores(tmp_path),
    ).metrics.set_index("h")
    lag7_wape = baseline.metrics.set_index("h")["wape"]
    assert spy["gain_vs_naive"].to_numpy() == pytest.approx(
        (1 - spy["wape"] / lag7_wape).to_numpy()
    )
    # Best naive: naive_lag364 at h = 7 (half the WAPE), naive_lag7 at h = 14.
    assert spy.loc[7, "gain_vs_best_naive"] == pytest.approx(
        1 - spy.loc[7, "wape"] / (0.5 * lag7_wape[7])
    )
    assert spy.loc[14, "gain_vs_best_naive"] == pytest.approx(
        spy.loc[14, "gain_vs_naive"]
    )


def test_fill_best_naive_gain_for_the_baselines(
    panel: pd.DataFrame, tmp_path: Path
) -> None:
    run_backtest(
        SeasonalNaive(7),
        panel,
        "val",
        SYNTHETIC_CONFIG,
        baseline="naive_lag7",
        **file_stores(tmp_path),
    )
    write_fake_lag364(tmp_path / "metrics")
    fill_best_naive_gain("val", SYNTHETIC_CONFIG, FileResultStore(tmp_path))

    lag7 = pd.read_csv(tmp_path / "metrics" / "naive_lag7_val.csv").set_index("h")
    lag364 = pd.read_csv(tmp_path / "metrics" / "naive_lag364_val.csv").set_index("h")
    assert lag7.loc[7, "gain_vs_best_naive"] == pytest.approx(-1.0)
    assert lag7.loc[14, "gain_vs_best_naive"] == pytest.approx(0.0)
    assert lag364.loc[7, "gain_vs_best_naive"] == pytest.approx(0.0)
    assert lag364.loc[14, "gain_vs_best_naive"] == pytest.approx(-1.0)
    by_h = pd.read_csv(tmp_path / "metrics" / "naive_lag7_val_by_h.csv")
    assert by_h["gain_vs_best_naive"].notna().all()


def test_missing_naive_metrics_raise(panel: pd.DataFrame, tmp_path: Path) -> None:
    run_backtest(
        SeasonalNaive(7),
        panel,
        "val",
        SYNTHETIC_CONFIG,
        baseline="naive_lag7",
        **file_stores(tmp_path),
    )
    with pytest.raises(FileNotFoundError, match="naive_lag364"):
        run_backtest(
            SpyForecaster(),
            panel,
            "val",
            SYNTHETIC_CONFIG,
            baseline="naive_lag7",
            **file_stores(tmp_path),
        )


def test_missing_baseline_metrics_raise(panel: pd.DataFrame, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="naive_lag7"):
        run_backtest(
            SpyForecaster(),
            panel,
            "val",
            SYNTHETIC_CONFIG,
            baseline="naive_lag7",
            **file_stores(tmp_path),
        )


def test_run_style_follows_model_and_group() -> None:
    assert run_style("naive_lag7") == {
        "color": model_color("naive_lag7"),
        "linestyle": "-",
    }
    assert run_style("gru_A") == {
        "color": model_color("gru"),
        "linestyle": GROUP_LINESTYLES["A"],
    }
    with pytest.raises(KeyError):
        run_style("unknown_model")


def test_every_run_is_registered(panel: pd.DataFrame, tmp_path: Path) -> None:
    registry = tmp_path / "runs" / "runs.csv"
    run_backtest(
        SeasonalNaive(7), panel, "val", SYNTHETIC_CONFIG, **file_stores(tmp_path)
    )
    run_backtest(
        SpyForecaster(), panel, "val", SYNTHETIC_CONFIG, **file_stores(tmp_path)
    )
    runs = pd.read_csv(registry)
    assert list(runs.columns) == REGISTRY_COLUMNS
    assert list(runs["run_name"]) == ["naive_lag7", "spy"]
    assert (runs["seed"] == SYNTHETIC_CONFIG["seed"]).all()
    assert (runs["device"] == "cpu").all()
    assert (runs["total_s"] >= runs["train_s"] + runs["inference_s"] - 0.02).all()
    assert runs["subset_hash"].str.len().eq(12).all()


class MemoryResultStore(ResultStore):
    """Results kept in a dict: a backtest needs no file system."""

    def __init__(self) -> None:
        self.tables: dict[tuple[str, str, str], pd.DataFrame] = {}

    def save_backtest(self, result, model_name: str, period: str) -> None:
        self.tables[(model_name, period, "")] = result.metrics
        self.tables[(model_name, period, "_by_h")] = result.metrics_by_h

    def metrics(self, model_name: str, period: str, suffix: str = "") -> pd.DataFrame:
        if (model_name, period, suffix) not in self.tables:
            raise FileNotFoundError(model_name)
        return self.tables[(model_name, period, suffix)].copy()

    def replace_metrics(self, table, model_name: str, period: str, suffix: str = ""):
        self.tables[(model_name, period, suffix)] = table

    def save_training_summary(self, run_name: str, summary: dict[str, Any]) -> None:
        self.tables[(run_name, "training", "_summary")] = pd.DataFrame([summary])


class MemoryRunRegistry(RunRegistry):
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def append(self, row: dict[str, Any]) -> None:
        self.rows.append(row)

    def require_committed_sources(self) -> None:
        """Nothing to check in memory."""

    def tags_at_head(self) -> list[str] | None:
        return None


def test_backtest_runs_on_in_memory_ports(panel: pd.DataFrame) -> None:
    """The use case reaches storage only through its ports: no file is involved."""
    results, registry = MemoryResultStore(), MemoryRunRegistry()
    baseline = run_backtest(
        SeasonalNaive(7), panel, "val", SYNTHETIC_CONFIG, results, registry,
        baseline="naive_lag7",
    )  # fmt: skip
    # Same fake second baseline as write_fake_lag364, built in memory.
    for suffix in ("", "_by_h"):
        table = results.metrics("naive_lag7", "val", suffix)
        factor = table["h"].map(lambda h: 0.5 if h == 7 else 2.0)
        lag364 = table.assign(model="naive_lag364", wape=table["wape"] * factor)
        results.replace_metrics(lag364, "naive_lag364", "val", suffix)
    fill_best_naive_gain("val", SYNTHETIC_CONFIG, results)
    spy = run_backtest(
        SpyForecaster(), panel, "val", SYNTHETIC_CONFIG, results, registry,
        baseline="naive_lag7",
    )  # fmt: skip
    assert [row["run_name"] for row in registry.rows] == ["naive_lag7", "spy"]
    stored = results.metrics("naive_lag7", "val")
    assert stored.loc[stored["h"] == 7, "gain_vs_best_naive"].item() == pytest.approx(
        -1.0
    )
    assert (baseline.metrics["wape"] == stored["wape"]).all()
    assert spy.metrics["gain_vs_best_naive"].notna().all()
