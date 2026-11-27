"""Model features: target scaling, covariate scaling, lag and calendar features.

Every statistic (target mean and spread, covariate scales, category ids) is
fitted on the rows dated up to ``fit_end`` only (principle P3): the train end
for model selection, the validation end for the final refit.

Derived columns get an availability in :data:`DERIVED_SPECS`, raw columns keep
the one of src/domain/schema.py. Whether a feature may enter the future window
follows from that availability only (:func:`can_enter_future`), never from a
list in the model code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.domain.periods import get_periods
from src.domain.schema import CLOSED_FLAG, PANEL_COLUMNS
from src.domain.windows import SeriesArrays, build_series_arrays
from src.infrastructure.config import load_config
from src.infrastructure.paths import PROJECT_ROOT

FEATURES_CONFIG_PATH = PROJECT_ROOT / "configs" / "features.yaml"
SERIES_KEYS = ["store_nbr", "family"]
TARGET_FEATURE = "sales_scaled"
# A lagged copy of the target: usable after the origin only if its lag is at
# least the forecast horizon.
TARGET_LAG = "target_lag"


@dataclass(frozen=True)
class DerivedSpec:
    """Availability of a derived feature and the panel column it comes from."""

    availability: str
    source: str
    min_lag_days: int = 0


def load_feature_config(path: Path = FEATURES_CONFIG_PATH) -> dict[str, Any]:
    """Feature groups and feature settings (configs/features.yaml)."""
    return load_config(path)


def lag_feature_name(feature_config: dict[str, Any]) -> str:
    """Column name of the seasonal sales lag, for example ``sales_lag364``."""
    return f"sales_lag{feature_config['lag_days']}"


def derived_specs(feature_config: dict[str, Any]) -> dict[str, DerivedSpec]:
    """Registry of derived features, checked against the availability of their source."""
    specs = {
        TARGET_FEATURE: DerivedSpec("target", "sales"),
        lag_feature_name(feature_config): DerivedSpec(
            TARGET_LAG, "sales", min_lag_days=feature_config["lag_days"]
        ),
        "onpromotion_scaled": DerivedSpec("known_future", "onpromotion"),
        "oil_price_scaled": DerivedSpec("past_only", "oil_price"),
        "transactions_scaled": DerivedSpec("past_only", "transactions"),
    }
    for name in feature_config["cyclic_periods"]:
        specs[f"{name}_sin"] = DerivedSpec("known_future", name)
        specs[f"{name}_cos"] = DerivedSpec("known_future", name)

    for name, spec in specs.items():
        source = PANEL_COLUMNS[spec.source].availability
        # A transformation can never make a value known earlier than its source.
        if spec.availability == "known_future" and source != "known_future":
            raise ValueError(f"{name} cannot be known_future: its source is {source}.")
    return specs


def availability(name: str, feature_config: dict[str, Any]) -> str:
    """Availability of a feature: the derived registry first, then the panel schema."""
    specs = derived_specs(feature_config)
    if name in specs:
        return specs[name].availability
    if name in PANEL_COLUMNS:
        return PANEL_COLUMNS[name].availability
    raise KeyError(f"Unknown feature '{name}'.")


def can_enter_future(name: str, horizon: int, feature_config: dict[str, Any]) -> bool:
    """True if the feature's value for origin+1 ... origin+horizon is known at the origin."""
    kind = availability(name, feature_config)
    if kind == TARGET_LAG:
        return derived_specs(feature_config)[name].min_lag_days >= horizon
    return kind == "known_future"


def group_features(group: str, feature_config: dict[str, Any]) -> list[str]:
    """Features of an ablation group: those of the group it extends, minus ``remove``, plus ``features``.

    ``remove`` exists for the one-variable ablation variants (e.g. B without one
    flag); it may only name inherited features, so a typo fails instead of
    silently leaving the group unchanged.

    Raises:
        ValueError: if a feature is listed twice or a removed feature is not inherited.
    """
    spec = feature_config["groups"][group]
    inherited = (
        group_features(spec["extends"], feature_config) if "extends" in spec else []
    )
    removed = list(spec.get("remove", []))
    unknown = sorted(set(removed) - set(inherited))
    if unknown:
        raise ValueError(
            f"Group {group} removes features it does not inherit: {unknown}."
        )
    features = [name for name in inherited if name not in removed]
    features += list(spec.get("features", []))
    if len(set(features)) != len(features):
        raise ValueError(f"Group {group} lists a feature twice.")
    return features


def block_columns(
    group: str, horizon: int, feature_config: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Columns of the past block and of the future block for a feature group.

    Past: every feature of the group (values dated <= origin). Future: only
    the features whose values after the origin are known at the origin.
    """
    features = group_features(group, feature_config)
    for name in features:
        if availability(name, feature_config) == "flag":
            raise ValueError(f"Flag column '{name}' can never be a feature.")
    future = [
        name for name in features if can_enter_future(name, horizon, feature_config)
    ]
    return features, future


class TargetScaler:
    """Per-series standardisation of log1p(sales): z = (log1p(y) - mu_s) / sd_s.

    mu_s and sd_s are fitted on open days only: closed days are 0 by
    construction and would pull both statistics down.
    """

    def __init__(self, params: pd.DataFrame | None = None) -> None:
        self.params = params

    def fit(self, panel: pd.DataFrame, fit_end: pd.Timestamp) -> TargetScaler:
        """Per-series mean and std of log1p(sales) on open days dated <= ``fit_end``."""
        rows = panel.loc[(panel["date"] <= fit_end) & (panel[CLOSED_FLAG] == 0)]
        log_sales = np.log1p(rows["sales"].astype("float64"))
        keys = [rows["store_nbr"].astype(int), rows["family"].astype(str)]
        params = log_sales.groupby(keys).agg(mu="mean", sd=lambda x: x.std(ddof=0))
        if (params["sd"] == 0).any():
            raise ValueError("A series has constant sales over the fit period.")
        self.params = params.rename_axis(SERIES_KEYS)
        return self

    def _series_params(
        self, store_nbr: np.ndarray, family: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.params is None:
            raise RuntimeError("TargetScaler is not fitted.")
        keys = pd.MultiIndex.from_arrays(
            [np.asarray(store_nbr).astype(int), np.asarray(family).astype(str)]
        )
        rows = self.params.reindex(keys)
        if rows.isna().any().any():
            raise KeyError("TargetScaler has no parameters for some series.")
        return rows["mu"].to_numpy(), rows["sd"].to_numpy()

    def transform(
        self, sales: np.ndarray, store_nbr: np.ndarray, family: np.ndarray
    ) -> np.ndarray:
        """Standardised log1p(sales) with the statistics of each row's series."""
        mu, sd = self._series_params(store_nbr, family)
        return (np.log1p(np.asarray(sales, dtype="float64")) - mu) / sd

    def inverse_transform(
        self, z: np.ndarray, store_nbr: np.ndarray, family: np.ndarray
    ) -> np.ndarray:
        """Back to the sales scale; clipped at 0 because sales are never negative.

        ``z`` may carry trailing axes (for example [series, horizon]); the
        series parameters are broadcast over them.
        """
        z = np.asarray(z, dtype="float64")
        mu, sd = self._series_params(store_nbr, family)
        trailing = (1,) * (z.ndim - 1)
        return np.clip(
            np.expm1(z * sd.reshape(-1, *trailing) + mu.reshape(-1, *trailing)),
            0.0,
            None,
        )

    def to_dict(self) -> list[dict[str, Any]]:
        """One JSON-ready row of statistics per series."""
        return [
            {"store_nbr": int(store), "family": family, "mu": row.mu, "sd": row.sd}
            for (store, family), row in self.params.iterrows()
        ]

    @classmethod
    def from_dict(cls, rows: list[dict[str, Any]]) -> TargetScaler:
        """Rebuild a fitted scaler from the rows of ``to_dict``."""
        return cls(pd.DataFrame(rows).set_index(SERIES_KEYS))


def _mean_std(values: pd.Series) -> dict[str, float]:
    std = float(values.std(ddof=0))
    if not std > 0:
        raise ValueError(f"Cannot standardise '{values.name}': zero spread.")
    return {"mean": float(values.mean()), "std": std}


class CovariateScaler:
    """Standardisation of onpromotion (after log1p), oil price and transactions.

    - onpromotion: fitted on recorded days only (``promo_recorded`` = 1), since
      the zeros before 2014-04-01 are missing records, not absent promotions (D5);
    - oil price: one value per day, shared by all series;
    - transactions: per store, because store sizes differ by an order of
      magnitude; missing values become 0 after scaling (their indicator is
      ``transactions_missing``).
    """

    def __init__(self, stats: dict[str, Any] | None = None) -> None:
        self.stats = stats

    def fit(self, panel: pd.DataFrame, fit_end: pd.Timestamp) -> CovariateScaler:
        """Statistics of onpromotion (recorded days only), oil and transactions dated <= ``fit_end``."""
        rows = panel.loc[panel["date"] <= fit_end]
        promo = np.log1p(
            rows.loc[rows["promo_recorded"] == 1, "onpromotion"].astype("float64")
        )
        oil = rows.drop_duplicates("date")["oil_price"].astype("float64")
        store_days = rows.drop_duplicates(["date", "store_nbr"]).dropna(
            subset=["transactions"]
        )
        self.stats = {
            "onpromotion_log1p": _mean_std(promo),
            "oil_price": _mean_std(oil),
            "transactions_by_store": {
                str(store): _mean_std(group["transactions"].astype("float64"))
                for store, group in store_days.groupby("store_nbr")
            },
        }
        return self

    def transform(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Scaled covariates; a missing transactions value becomes 0 (its indicator is a separate column)."""
        if self.stats is None:
            raise RuntimeError("CovariateScaler is not fitted.")
        promo, oil = self.stats["onpromotion_log1p"], self.stats["oil_price"]
        by_store = self.stats["transactions_by_store"]
        stores = panel["store_nbr"].astype(str)
        unknown = set(stores) - set(by_store)
        if unknown:
            raise KeyError(f"No transactions statistics for stores {sorted(unknown)}.")
        store_mean = stores.map({s: v["mean"] for s, v in by_store.items()}).to_numpy()
        store_std = stores.map({s: v["std"] for s, v in by_store.items()}).to_numpy()
        transactions = (
            panel["transactions"].to_numpy(dtype="float64") - store_mean
        ) / store_std
        return pd.DataFrame(
            {
                "onpromotion_scaled": (
                    np.log1p(panel["onpromotion"].to_numpy(dtype="float64"))
                    - promo["mean"]
                )
                / promo["std"],
                "oil_price_scaled": (
                    panel["oil_price"].to_numpy(dtype="float64") - oil["mean"]
                )
                / oil["std"],
                "transactions_scaled": np.nan_to_num(transactions, nan=0.0),
            },
            index=panel.index,
        )


class CategoryEncoder:
    """Integer ids 0 ... n-1 for the static columns, from the values seen when fitting."""

    def __init__(self, mapping: dict[str, dict[str, int]] | None = None) -> None:
        self.mapping = mapping

    def fit(
        self, panel: pd.DataFrame, fit_end: pd.Timestamp, columns: list[str]
    ) -> CategoryEncoder:
        """Integer id per category seen up to ``fit_end``, in sorted order."""
        rows = panel.loc[panel["date"] <= fit_end]
        self.mapping = {
            column: {
                value: i
                for i, value in enumerate(sorted(rows[column].astype(str).unique()))
            }
            for column in columns
        }
        return self

    def transform(self, panel: pd.DataFrame) -> pd.DataFrame:
        """One ``<column>_id`` column per encoded column; an unseen value raises."""
        if self.mapping is None:
            raise RuntimeError("CategoryEncoder is not fitted.")
        ids = {}
        for column, mapping in self.mapping.items():
            encoded = panel[column].astype(str).map(mapping)
            if encoded.isna().any():
                raise KeyError(f"Unseen value in '{column}'.")
            ids[f"{column}_id"] = encoded.astype("int64")
        return pd.DataFrame(ids, index=panel.index)


def lag_source_dates(
    dates: pd.DatetimeIndex,
    closed_dates: set[pd.Timestamp],
    lag_days: int,
    step_days: int,
) -> pd.Series:
    """Source date of the lag feature for each date: d - lag, one week earlier while closed."""
    sources = {}
    for date in dates:
        source = date - pd.Timedelta(days=lag_days)
        while source in closed_dates:
            source -= pd.Timedelta(days=step_days)
        sources[date] = source
    return pd.Series(sources, name="source_date")


@dataclass
class FeaturePipeline:
    """Fitted scalers and encoders, and the transformation of the panel into features."""

    feature_config: dict[str, Any]
    fit_end: pd.Timestamp
    target: TargetScaler
    covariates: CovariateScaler
    categories: CategoryEncoder

    @classmethod
    def fit(
        cls,
        panel: pd.DataFrame,
        config: dict[str, Any],
        feature_config: dict[str, Any],
        fit_end: pd.Timestamp | None = None,
    ) -> FeaturePipeline:
        """Fit every scaler and encoder on the rows dated <= ``fit_end``.

        ``fit_end`` defaults to the train end; the final refit passes the val end.
        """
        fit_end = (
            get_periods(config)["train"][1]
            if fit_end is None
            else pd.Timestamp(fit_end)
        )
        return cls(
            feature_config=feature_config,
            fit_end=pd.Timestamp(fit_end),
            target=TargetScaler().fit(panel, fit_end),
            covariates=CovariateScaler().fit(panel, fit_end),
            categories=CategoryEncoder().fit(panel, fit_end, feature_config["static"]),
        )

    def transform(self, panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Every feature of every group, the mask and the static ids, one row per panel row."""
        lag_days = self.feature_config["lag_days"]
        if lag_days < horizon:
            raise ValueError(
                f"lag_days ({lag_days}) must be >= the horizon ({horizon})."
            )
        panel = panel.sort_values(["date", *SERIES_KEYS]).reset_index(drop=True)
        features = panel[["date", *SERIES_KEYS]].copy()
        features["family"] = features["family"].astype(str)
        # At prediction time the frame carries no flag, so the mask is unknown (NaN).
        features["mask"] = (
            (1 - panel[CLOSED_FLAG]).astype("float32")
            if CLOSED_FLAG in panel
            else np.nan
        )
        features[TARGET_FEATURE] = self.target.transform(
            panel["sales"], panel["store_nbr"], panel["family"]
        )
        features[lag_feature_name(self.feature_config)] = self._lag(features, panel)
        for name, period in self.feature_config["cyclic_periods"].items():
            angle = 2 * np.pi * panel[name].to_numpy(dtype="float64") / period
            features[f"{name}_sin"] = np.sin(angle)
            features[f"{name}_cos"] = np.cos(angle)
        features = features.join(self.covariates.transform(panel))
        features = features.join(self.categories.transform(panel))

        raw_features = {
            name
            for group in self.feature_config["groups"]
            for name in group_features(group, self.feature_config)
            if name in PANEL_COLUMNS
        }
        for name in sorted(raw_features):
            features[name] = panel[name].astype("float64")
        return features

    def _lag(self, features: pd.DataFrame, panel: pd.DataFrame) -> np.ndarray:
        """Scaled sales of the source date; NaN when the source is before the panel start."""
        closed = set(panel.loc[panel["is_closed_calendar"] == 1, "date"])
        sources = lag_source_dates(
            pd.DatetimeIndex(features["date"].unique()),
            closed,
            self.feature_config["lag_days"],
            self.feature_config["lag_fallback_step_days"],
        )
        lookup = features[["date", *SERIES_KEYS, TARGET_FEATURE]].rename(
            columns={"date": "source_date", TARGET_FEATURE: "lag_value"}
        )
        with_source = features[["date", *SERIES_KEYS]].assign(
            source_date=features["date"].map(sources)
        )
        merged = with_source.merge(
            lookup, on=["source_date", *SERIES_KEYS], how="left", validate="many_to_one"
        )
        return merged["lag_value"].to_numpy()

    def save(self, directory: Path) -> None:
        """Write the fitted parameters as JSON, so a model can be scored without refitting."""
        directory.mkdir(parents=True, exist_ok=True)
        fit_end = str(self.fit_end.date())
        files = {
            "target_scaler.json": {"fit_end": fit_end, "series": self.target.to_dict()},
            "covariate_scaler.json": {"fit_end": fit_end, **self.covariates.stats},
            "category_encoder.json": {"fit_end": fit_end, **self.categories.mapping},
        }
        for name, content in files.items():
            (directory / name).write_text(
                json.dumps(content, indent=2) + "\n", encoding="utf-8"
            )

    @classmethod
    def load(cls, directory: Path, feature_config: dict[str, Any]) -> FeaturePipeline:
        """Rebuild a fitted pipeline from the files written by ``save``."""

        def read(name: str) -> dict[str, Any]:
            return json.loads((directory / name).read_text(encoding="utf-8"))

        target, covariates, categories = (
            read("target_scaler.json"),
            read("covariate_scaler.json"),
            read("category_encoder.json"),
        )
        fit_end = pd.Timestamp(target.pop("fit_end"))
        covariates.pop("fit_end")
        categories.pop("fit_end")
        return cls(
            feature_config=feature_config,
            fit_end=fit_end,
            target=TargetScaler.from_dict(target["series"]),
            covariates=CovariateScaler(covariates),
            categories=CategoryEncoder(categories),
        )


def arrays_for_group(
    features: pd.DataFrame, group: str, horizon: int, feature_config: dict[str, Any]
) -> SeriesArrays:
    """Per-block arrays of one ablation group from the transformed feature table."""
    past, future = block_columns(group, horizon, feature_config)
    static = [f"{column}_id" for column in feature_config["static"]]
    return build_series_arrays(features, past, future, static, TARGET_FEATURE)


def max_lag_days(feature_config: dict[str, Any], closed_days: list[str]) -> int:
    """Longest possible look-back of the lag feature.

    Each closed source day adds one fallback step. A chain of sources one week
    apart can hit at most one closure per closed calendar day: with December 25
    and January 1 (exactly one week apart) this gives 364 + 2 x 7 = 378 days.
    """
    return feature_config["lag_days"] + feature_config["lag_fallback_step_days"] * len(
        closed_days
    )


def arrays_from_frames(
    pipeline: FeaturePipeline,
    past: pd.DataFrame,
    future_known: pd.DataFrame,
    origin: pd.Timestamp,
    history_days: int,
    group: str,
    horizon: int,
    closed_days: list[str],
) -> tuple[SeriesArrays, int]:
    """Feature arrays rebuilt from the frames the harness gives a model at ``origin``.

    Only the rows needed are transformed: ``history_days`` up to the origin and
    the lag sources of those days. Returns the arrays and the origin's position.
    """
    max_lag = max_lag_days(pipeline.feature_config, closed_days)
    first_needed = origin - pd.Timedelta(days=history_days - 1 + max_lag)
    frame = pd.concat(
        [past.loc[past["date"] >= first_needed], future_known], ignore_index=True
    )
    features = pipeline.transform(frame, horizon)
    arrays = arrays_for_group(features, group, horizon, pipeline.feature_config)
    return arrays, arrays.dates.get_loc(origin)
