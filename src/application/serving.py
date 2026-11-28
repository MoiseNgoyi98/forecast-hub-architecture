"""Forecast service: the single entry point for forecasts of the stored final models.

A Facade over the domain rules and the ports. It answers "the 28-day forecast
of one series, by one model, from one origin" for the REST API and the command
line, and it never trains, never scores, and never reads sales after the
validation end:

- the panel is read with the test lock closed, whatever the configuration
  says; the target days after the validation end get only their
  known-in-advance and static columns (``PanelSource.known_future``);
- every model is a stored final refit run or a baseline, wrapped so that
  ``fit`` does nothing (``PretrainedForecaster``) and its inputs are checked
  (``LeakageGuard``), as in the harness;
- the 50 series of an origin are forecast together, as in the harness, so a
  served forecast is the harness's forecast exactly; the result is cached.

A learned model is served as the mean of its seed runs (``gru_B``), or one run
at a time (``gru_B_refit_seed42``). LightGBM is listed but not served: no
LightGBM model is saved, and training one would be retraining.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.application.refit import PlannedRun
from src.domain.baselines import baseline_model
from src.domain.evaluation import (
    SERIES_KEYS,
    check_forecast,
    cut_inputs,
    future_columns,
)
from src.domain.experiment import LIGHTGBM
from src.domain.features import max_lag_days
from src.domain.forecaster import Forecaster, PretrainedForecaster
from src.domain.leakage import LeakageGuard
from src.domain.periods import get_periods, training_origins
from src.domain.ports import ModelStore, PanelSource

BASELINE = "baseline"
NETWORK = "network"
NETWORK_MEAN = "network, mean over seeds"
NOT_SAVED = (
    "{name}: no saved model. The LightGBM adapter keeps its booster in memory "
    "only, and the service never trains."
)


class ServingError(Exception):
    """A request the service refuses; the message says why."""


class UnknownModel(ServingError, LookupError):
    """No model of that name is listed."""


class UnknownSeries(ServingError, LookupError):
    """The series is not one of the panel's."""


class ModelNotServable(ServingError):
    """The model is listed but cannot be served (no saved model)."""


class OriginOutOfRange(ServingError, ValueError):
    """The origin is before the first origin with full history or after the validation end."""


@dataclass(frozen=True)
class ServedModel:
    """One entry of the catalogue."""

    name: str
    kind: str
    runs: tuple[str, ...]
    feature_group: str | None
    servable: bool
    reason: str = ""


@dataclass(frozen=True)
class SeriesForecast:
    """The forecast of one series: one row per step, ``h``, ``target_date``, ``y_pred``.

    ``in_sample`` is true when every target day lies in the dates the final
    refit was fitted on (up to the validation end).
    """

    model: str
    runs: tuple[str, ...]
    store_nbr: int
    family: str
    origin: pd.Timestamp
    in_sample: bool
    forecasts: pd.DataFrame


@dataclass(frozen=True)
class ServiceStatus:
    """What the service holds: loaded networks, origin window, series."""

    networks_loaded: int
    first_origin: pd.Timestamp
    last_origin: pd.Timestamp
    n_series: int


def catalogue(plan: list[PlannedRun], stored: set[str]) -> dict[str, ServedModel]:
    """Baselines, then each learned model (seed mean) and each of its runs.

    A learned model is servable when every one of its runs is stored and it is
    not LightGBM (whose runs keep no saved model).
    """
    entries: dict[str, ServedModel] = {}
    learned: dict[str, list[PlannedRun]] = {}
    for run in plan:
        if run.is_baseline:
            entries[run.name] = ServedModel(run.name, BASELINE, (run.name,), None, True)
        else:
            learned.setdefault(f"{run.model}_{run.group}", []).append(run)
    for label, runs in learned.items():
        names = tuple(run.name for run in runs)
        missing = [name for name in names if name not in stored]
        is_lightgbm = runs[0].model == LIGHTGBM
        reason = ""
        if is_lightgbm or missing:
            reason = (
                NOT_SAVED.format(name=label)
                if is_lightgbm
                else (f"{label}: runs not stored: {', '.join(missing)}.")
            )
        entries[label] = ServedModel(
            label, NETWORK_MEAN, names, runs[0].group, not reason, reason
        )
        for run in runs:
            run_reason = ""
            if is_lightgbm or run.name not in stored:
                run_reason = (
                    NOT_SAVED.format(name=run.name)
                    if is_lightgbm
                    else f"{run.name}: not stored."
                )
            entries[run.name] = ServedModel(
                run.name,
                NETWORK,
                (run.name,),
                run.group,
                not run_reason,
                run_reason,
            )
    return entries


class ForecastService:
    """Forecasts of the stored final models and the baselines, for one series at a time.

    Args:
        config: The base configuration (periods, horizon, lookback, closed days).
        feature_config: configs/features.yaml (history needed before an origin).
        models: The stored networks.
        panels: The panel and the known-in-advance columns after the validation end.
        plan: The test plan (``evaluation_plan``): the models that may be served.
        default_model: Model of a request that names none.
        cache_size: Forecasts of one run at one origin kept in memory.
    """

    def __init__(
        self,
        config: dict[str, Any],
        feature_config: dict[str, Any],
        models: ModelStore,
        panels: PanelSource,
        plan: list[PlannedRun],
        default_model: str,
        cache_size: int = 256,
    ) -> None:
        # The lock stays closed here whatever the configuration says.
        self.config = {**config, "allow_test": False}
        self.horizon = config["output_length"]
        self.validation_end = get_periods(config)["val"][1]
        self.default_model = default_model
        self.cache_size = cache_size

        self.panel = panels.load(self.config)
        self.after_validation = panels.known_future(
            self.config,
            self.validation_end,
            self.validation_end + pd.Timedelta(days=self.horizon),
        )
        self.series = {
            (int(store), str(family))
            for store, family in self.panel[SERIES_KEYS]
            .drop_duplicates()
            .itertuples(index=False)
        }
        self.first_origin = training_origins(
            self.panel["date"].min(),
            self.config,
            max_lag_days(feature_config, config["panel"]["closed_days"]),
        )[0]

        self.catalogue = catalogue(plan, set(models.run_names()))
        self.forecasters: dict[str, Forecaster] = {}
        for entry in self.catalogue.values():
            if not entry.servable or len(entry.runs) != 1:
                continue
            (name,) = entry.runs
            model = (
                baseline_model(name, self.config)
                if entry.kind == BASELINE
                else models.load(name)
            )
            self.forecasters[name] = LeakageGuard(
                PretrainedForecaster(model), self.horizon
            )
        self._cache: OrderedDict[tuple[str, pd.Timestamp], pd.DataFrame] = OrderedDict()

    def status(self) -> ServiceStatus:
        """Loaded networks, the origin window and the number of series."""
        networks = sum(
            1 for name in self.forecasters if self.catalogue[name].kind == NETWORK
        )
        return ServiceStatus(
            networks, self.first_origin, self.validation_end, len(self.series)
        )

    def models(self) -> list[ServedModel]:
        """Every catalogue entry, servable or not."""
        return list(self.catalogue.values())

    def series_attributes(self) -> pd.DataFrame:
        """The series with their store's city and type, in store and family order."""
        columns = ["store_nbr", "family", "city", "type"]
        table = self.panel[columns].drop_duplicates(SERIES_KEYS)
        return (
            table.astype({"family": str, "city": str, "type": str})
            .sort_values(SERIES_KEYS)
            .reset_index(drop=True)
        )

    def forecast(
        self, store: int, family: str, model: str | None, origin: Any
    ) -> SeriesForecast:
        """The forecast of one series for h = 1 ... horizon from ``origin``.

        Raises:
            UnknownModel, ModelNotServable, UnknownSeries, OriginOutOfRange:
                the request is refused, with the reason.
        """
        name = model or self.default_model
        entry = self.catalogue.get(name)
        if entry is None:
            raise UnknownModel(f"Unknown model '{name}'; see the model list.")
        if not entry.servable:
            raise ModelNotServable(entry.reason)
        if (store, family) not in self.series:
            raise UnknownSeries(f"Unknown series: store {store}, family '{family}'.")
        origin = pd.Timestamp(origin).normalize()
        if not self.first_origin <= origin <= self.validation_end:
            raise OriginOutOfRange(
                f"origin must be between {self.first_origin.date()} and "
                f"{self.validation_end.date()}"
            )

        values = []
        for run in entry.runs:
            forecast = self.run_forecast(run, origin)
            rows = forecast.loc[
                (forecast["store_nbr"] == store) & (forecast["family"] == family)
            ].sort_values("h")
            values.append(rows["y_pred"].to_numpy())
        steps = np.arange(1, self.horizon + 1)
        forecasts = pd.DataFrame(
            {
                "h": steps,
                "target_date": origin + pd.to_timedelta(steps, unit="D"),
                # One run: its values unchanged; several: the mean over seeds.
                "y_pred": values[0] if len(values) == 1 else np.mean(values, axis=0),
            }
        )
        last_target = origin + pd.Timedelta(days=self.horizon)
        in_sample = entry.kind != BASELINE and last_target <= self.validation_end
        return SeriesForecast(
            name, entry.runs, store, family, origin, in_sample, forecasts
        )

    def run_forecast(self, run: str, origin: pd.Timestamp) -> pd.DataFrame:
        """Forecast of every series by one run at ``origin`` (cached)."""
        key = (run, origin)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        past, future_known = self.inputs(origin)
        model = self.forecasters[run]
        forecast = model.predict(past, future_known, origin, self.config)
        check_forecast(forecast, self.series, self.horizon, model.name)
        self._cache[key] = forecast
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return forecast

    def inputs(self, origin: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
        """``past`` and ``future_known`` at ``origin``, as the harness cuts them.

        Target days after the validation end come from the known-in-advance
        rows (their known-in-advance and static columns only).
        """
        past, future_known = cut_inputs(self.panel, origin, self.horizon)
        last_target = origin + pd.Timedelta(days=self.horizon)
        if last_target > self.validation_end:
            later = self.after_validation.loc[
                self.after_validation["date"] <= last_target, future_columns()
            ]
            future_known = pd.concat([future_known, later], ignore_index=True)
        return past, future_known
