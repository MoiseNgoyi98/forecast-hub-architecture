# ADR 0014: Facade for forecasts, and the data rules of serving

- Status: accepted
- Date: 2026-11-28

## Context

The trained models are to answer forecast requests (one series, one model,
one origin) through a REST API and the command line. Forecasting needs the
same steps as the evaluation harness: restore the model, read the panel, cut
the inputs at the origin, check them, predict. Done in each entry point, these
steps would be repeated and could drift from the harness. Serving also adds
rules of its own: no training, no scoring, and no sales after the validation
end, while origins up to the validation end (2016-12-31) need the
known-in-advance columns of January 2017 (calendar, holidays, promotions,
store attributes).

## Decision

- **Facade**: `ForecastService` (`src/application/serving.py`) is the one
  entry point for forecasts: `status`, `models`, `series_attributes`,
  `forecast(store, family, model, origin)`. It is a use case over the ports
  `ModelStore` and `PanelSource`; it knows no HTTP and no file. The
  composition root builds it (`forecast_service`); the `forecast` command and
  the REST API use it.
- **What is served**: the catalogue comes from the test plan
  (`configs/test.yaml`): the baselines, each learned model as the mean of its
  final refit runs (`gru_B`), and each run (`gru_B_refit_seed42`). LightGBM is
  listed and refused: no LightGBM model is saved. `ModelFactory` is not used:
  it builds untrained models.
- **No training, guarded inputs**: every served model is a
  `PretrainedForecaster` (`fit` does nothing) inside a `LeakageGuard`
  (ADR 0010), as in the harness.
- **Data rules**: the panel is read with the test lock closed, whatever the
  configuration says. The target days after the validation end get their
  known-in-advance and static columns from a new port method,
  `PanelSource.known_future(config, after, until)`; its Parquet adapter reads
  only `future_columns()` and only those days, so the sales of the test
  period are not read from disk. Origins run from the first origin with full
  history (2014-03-11) to the validation end, both computed from the
  configuration.
- **Exactness and cache**: the 50 series of an origin are forecast together,
  as in the harness (one series alone differs by up to 1.4e-7 relative, from
  float32 batch arithmetic); the result of one run at one origin is kept in a
  bounded cache (`configs/serving.yaml`, 256 entries).
- **In-sample flag**: the final refit runs were fitted on every date up to the
  validation end; a forecast whose target days all lie in that range says so
  (`in_sample`).

## Alternatives considered

- **Endpoints calling the ports directly**: the forecasting steps would exist
  twice (API, command line) beside the harness.
- **Open the test lock for the service**: every column of the test period,
  sales included, would be in memory.
- **Refuse origins after 2016-12-03** (every target day in the validation
  period): the window would end four weeks before the validation end.
- **Forecast one series per request**: faster for a single request, but not
  equal to the harness's forecast.
- **Serve the validation seed runs**: out-of-sample at validation origins,
  but not the final models of the reported results.

## Consequences

- A served forecast equals the harness's forecast for the same run, series
  and origin: tested bit for bit against the golden master (one network and
  the three baselines, 10 origins, 50 series).
- The service reads no sale after the validation end: the lock is forced
  closed, `known_future` returns only future columns (tested), and changing
  the 2017 sales of the panel changes no forecast (tested).
- Restoring the networks imports PyTorch (and Matplotlib, through the
  training observers); LightGBM is never imported by the service.
- Serving LightGBM later needs a saved booster, a `ModelStore` for it and a
  separate serving process, so that one process never loads both OpenMP
  runtimes.
