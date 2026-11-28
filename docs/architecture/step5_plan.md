# REST API and container: plan

Goal: the trained models answer forecast requests through one entry point (a
Facade) and a REST API, and the service runs in a container whose data and
models are mounted, never copied. The API serves stored models only: it never
trains, never scores, never reads or returns sales after the validation end,
and the test lock of configs/base.yaml stays closed. Every forecast it returns
is the forecast the evaluation harness computes for the same model, series
and origin, and the tests check this exactly.

## 0. Facts checked before planning

| Fact | Value | Consequence |
|------|-------|-------------|
| Docker | installed: Docker 29.8.2, Docker Desktop running, linux/aarch64 | the image is built and tested locally (sub-step 5.4); nothing is installed |
| FastAPI, Uvicorn, httpx | not installed | added, pinned, in sub-step 5.0 |
| Stored networks | `models/{gru_A,gru_B,transformer_B}_refit_seed{42,123,2026}/` (final refit, fitted on train + validation), plus the validation, grid and ablation runs | the API serves the final refit runs |
| Stored LightGBM model | none (the LightGBM adapter keeps its booster in memory only) | LightGBM is listed but not served (section 2.4) |
| Restore 6 networks | 0.06 s (after a 1.2 s import of PyTorch); loading a network also imports Matplotlib (training observers) | load once at start-up; Matplotlib stays in the image (section 5) |
| One network, one origin | 8 to 23 ms for one series; 39 ms for the 50 series at once | far below 500 ms |
| One series alone vs its row of the 50-series forecast | relative difference up to 1.4e-7 (float32 batch arithmetic) | forecast the 50 series of an origin together, so that a served forecast is bit-identical to the harness's (section 3) |
| Validation origins | 2016-03-31 ... 2016-12-03 (248); validation end 2016-12-31 | origins 2016-12-04 ... 12-31 have target days in January 2017 (section 1.3) |
| First origin with full history | 2014-03-11 (lookback 56 days and the 364-day lag after the panel start 2013-01-02) | lower bound of the origin |
| Golden master | `forecasts_gru_B_refit_seed42.parquet` and the three baselines at 10 validation origins, 50 series, h = 1 ... 28 | the API is checked against them exactly |

## 1. Facade: `ForecastService`

### 1.1 Place and role

`ForecastService` (`src/application/serving.py`) is the single entry point
for forecasts: it validates a request, chooses the model, cuts the inputs and
returns the forecast. It sits in the application layer because it is a use
case that coordinates domain rules (origins, input cutting, the leakage
guard, baselines) through ports; it has no HTTP concept, so the REST API and a
`forecast` command of the command line both use it. The composition root
builds it (`forecast_service(config)` in `src/interfaces/composition.py`).

```python
class ForecastService:
    def __init__(self, config, models: ModelStore, panels: PanelSource, catalogue: Catalogue): ...
    def status(self) -> ServiceStatus                  # models loaded, origin window, panel end
    def models(self) -> list[ServedModel]              # name, kind, runs, servable, reason
    def series(self) -> list[tuple[int, str]]          # the 50 store x family series
    def forecast(self, store: int, family: str, model: str, origin: date) -> SeriesForecast
```

Ports used: `ModelStore` (restore the stored networks) and `PanelSource`
(sales history up to the origin; known-in-advance covariates of the target
days, section 1.3). `ModelFactory` is not used: it builds untrained models,
and the service never trains. Baselines are built from the domain registry
(`baseline_model`), as in the harness; they need only past sales.

### 1.2 What it serves

The catalogue comes from the test plan (`configs/test.yaml`, through
`evaluation_plan`), so the served models are the frozen final models and
nothing else:

| Name | Kind | Forecast |
|------|------|----------|
| `gru_B` (main model), `transformer_B`, `gru_A` | network, final refit | mean of the three seed runs, as in the reported results |
| `gru_B_refit_seed42`, ... (each run) | network, one run | that run |
| `naive_lag7`, `naive_lag364`, `naive_mean4w` | baseline | computed from past sales |
| `lgbm_B` | LightGBM | listed, not servable: no saved model |

Every served model is wrapped in `PretrainedForecaster` (`fit` does nothing)
and in `LeakageGuard` (ADR 0010): every forecast is checked for the columns
and dates it receives, as in the harness.

### 1.3 Data rules

- **Origin window**: from the first origin with full history (2014-03-11)
  to the validation end (2016-12-31), both read from the configuration, not
  hard-coded. Anything else is refused.
- **Past sales**: `PanelSource.load(config)` with the lock closed: no row
  after 2016-12-31 is in memory.
- **Target days after the validation end** (origins 2016-12-04 ... 12-31):
  the model needs the known-in-advance and static columns of these days
  (calendar, holidays, promotions, store attributes), never their sales. A new
  port method `PanelSource.known_future(config, days)` returns exactly
  `future_columns()` of the panel for the days after the validation end:
  the adapter reads the Parquet file with that column projection, so the
  sales column of the test period is not even read from disk. A test checks
  that no target, past-only or flag column can come out of it. The
  alternative is to refuse origins after 2016-12-03 (question 1).
- **Responses** hold forecasts only: no actual sales, no score.
- **In-sample origins**: the final refit runs were fitted on every date up to
  the validation end, so their forecasts at earlier origins are in-sample
  (as `tests/golden/README.md` already notes for the golden master). The
  response says so (`in_sample: true` when the last target day is on or
  before the validation end); the API does not evaluate anything.

## 2. REST API (`src/interfaces/api/`)

### 2.1 Package

| Module | Content |
|--------|---------|
| `app.py` | `create_app(service_factory)`: FastAPI application, start-up (lifespan) builds the service once, routes registered |
| `schemas.py` | Pydantic request and response models |
| `routes.py` | the endpoints; each calls the service and maps its results to the schemas |
| `errors.py` | the service's errors mapped to HTTP status codes |

Commands: `serve` (Uvicorn, `--host`, `--port`) and `forecast` (prints one
forecast through the same service), both in `src/interfaces/commands/`.

### 2.2 Endpoints

| Method and path | Answer |
|-----------------|--------|
| `GET /health` | `{"status": "ok", "networks_loaded": 9, "origins": {"first": "2014-03-11", "last": "2016-12-31"}}` (3 labels x 3 seeds) |
| `GET /models` | every catalogue entry: `name`, `kind`, `runs`, `feature_group`, `servable`, `reason` |
| `GET /series` | the 50 series: `store_nbr`, `family`, `city`, `type` |
| `POST /forecast` | request `{"store_nbr": 44, "family": "GROCERY I", "model": "gru_B", "origin": "2016-12-03"}`; response `{"model", "runs", "store_nbr", "family", "origin", "in_sample", "forecasts": [{"h": 1, "target_date": "2016-12-04", "y_pred": 1234.5}, ... 28 rows]}` |

`model` defaults to the main model (`gru_B`). OpenAPI documentation at
`/docs`.

### 2.3 Errors

| Case | Status | Body |
|------|-------:|------|
| Malformed request (types, missing field, bad date) | 422 | FastAPI validation detail |
| Origin outside the window (after the validation end, or before 2014-03-11) | 422 | `{"detail": "origin must be between 2014-03-11 and 2016-12-31"}` |
| Unknown series or model | 404 | `{"detail": "..."}` |
| Known model that cannot be served (`lgbm_B`) | 409 | `{"detail": "lgbm_B has no saved model ..."}` |
| Service not started (missing models or panel at start-up) | the process fails at start-up with the missing path; no half-started service |

### 2.4 LightGBM

No LightGBM model is saved, and training one would be retraining, which the
API never does. `lgbm_B` is therefore listed with `servable: false` and a
reason, and a forecast request for it is refused (409). The extension path,
not implemented in this step: a LightGBM adapter that saves its booster in a
future training run, a `ModelStore` for it, and a second serving process (or
container) for LightGBM, so that one process never loads both OpenMP
runtimes. The API process loads PyTorch only; a test checks in a fresh
interpreter that serving a forecast never loads LightGBM.

## 3. Performance scenario

| | |
|-|-|
| Source / stimulus | a client requests the 28-day forecast of one series |
| Environment | the container, CPU only, service started (models and panel loaded) |
| Response | the forecast of the requested model |
| Measure | **under 500 ms per request at the 95th percentile**, cold origin included |

Design:

- **At start-up**: the panel (lock closed) and the known-in-advance rows of
  January 2017 are read once; every servable network is restored once
  (about 1.3 s, mostly the PyTorch import).
- **Per origin**: the first request for a (model, origin) forecasts the 50
  series at once (about 40 ms per network, 3 networks for a seed mean) and
  keeps the 50 x 28 forecast in a bounded cache (least recently used, 256
  entries, under 30 MB). Later requests at that origin are a cache lookup.
  Forecasting the 50 series together also makes the served values
  bit-identical to the harness's (section 0).
- **Measurement**: a slow test sends 200 requests through FastAPI's test
  client after start-up (random series, models and origins, half of them on
  new origins) and reports the 50th and 95th percentiles for cold and cached
  requests; it fails above 500 ms at the 95th percentile. The same requests
  are timed over HTTP against the container (a small client script in
  `tests/`), and both sets of numbers go into `04_api.md`.

## 4. Tests and contracts

### 4.1 Tests

- Facade on in-memory ports (no files): origin window, unknown series and
  models, LightGBM refused, `fit` never called, seed mean equal to the mean
  of the runs, known-future rows used only after the validation end.
- Exactness (needs `models/` and `data/processed/`, skipped otherwise):
  `gru_B_refit_seed42` and the three baselines through `POST /forecast`, at
  the 10 golden origins and all 50 series, equal the golden master exactly.
- No sales after the validation end: in a sandbox copy of the panel, the
  sales of 2017 are replaced by other values; forecasts at 2016-12-31 are
  unchanged. `PanelSource.known_future` returns only `future_columns()`.
- API with `fastapi.testclient.TestClient`: every endpoint, every error of
  section 2.3, response schema, OpenAPI document generated.
- Fresh interpreter: creating the app and serving a forecast loads neither
  LightGBM nor, for a baseline, PyTorch before the first network forecast
  (models are restored at start-up; the check is on LightGBM).
- Existing safety nets unchanged: golden masters, golden outputs, contracts.

### 4.2 Contracts (`.importlinter`)

| Contract | Rule |
|----------|------|
| Web frameworks out of the core | `fastapi`, `starlette`, `pydantic`, `uvicorn` forbidden in `src.domain` and `src.application` (added to the existing contracts) |
| API through the composition root | `src.interfaces.api` imports no `src.infrastructure` module directly (forbidden, direct only): it gets the service from the composition root |
| Interfaces frameworks (existing) | no direct import of torch, lightgbm, matplotlib in `src.interfaces`, the API included |

The command-line test that `--list` loads no framework is extended: listing
the commands does not import FastAPI either (the `serve` command imports it
when it runs).

## 5. Container

- **Checked**: Docker 29.8.2 is installed and running (Docker Desktop,
  linux/aarch64). Nothing is installed by this plan.
- **Image** (`Dockerfile`): `python:3.11-slim`; a serving requirements file
  (`requirements-serve.txt`: the pinned versions of numpy, pandas, pyarrow,
  PyYAML, Matplotlib, FastAPI, Uvicorn, Pydantic) and PyTorch 2.15.0 CPU-only
  (`--index-url https://download.pytorch.org/whl/cpu`; on linux/aarch64 the
  default wheel is CPU-only). No LightGBM, no development tools, no compiler.
  Copies `src/` and `configs/` only; runs as a non-root user; `EXPOSE 8000`;
  `CMD python -m src.interfaces.cli serve --host 0.0.0.0 --port 8000`;
  a health check that calls `/health` with Python's standard library.
- **Data and models are mounted, never copied**: `.dockerignore` excludes
  `data/`, `models/`, `results/`, `.venv/`, `.git/`; the panel (derived from
  the Kaggle files, which may not be redistributed) and the models are
  mounted read-only:

  ```bash
  docker build -t forecast-hub-api .
  docker run --rm -p 8000:8000 \
    -v "$PWD/data/processed:/app/data/processed:ro" \
    -v "$PWD/models:/app/models:ro" \
    forecast-hub-api
  ```

  A `compose.yaml` holds the same two mounts. Without them the service stops
  at start-up and names the missing path.
- **Size target**: under 1.2 GB (CPU PyTorch is about 700 MB installed);
  measured with `docker image inspect` and reported. A test (slow, skipped
  without Docker) builds the image, checks that `/app` holds no `data/`,
  `models/` or `results/`, runs it with the mounts, and compares `/health`
  and one forecast per served model with the local service.

## 6. Sub-steps

One commit each; after each: ruff, `lint-imports`, the full suite, golden
masters and golden outputs, `cli --list`.

| # | Content | ADR |
|---|---------|-----|
| 5.0 | Dependencies: FastAPI, Uvicorn, httpx pinned in `requirements.txt` / `requirements-dev.txt`; no code. | |
| 5.1 | `PanelSource.known_future`; `ForecastService`, catalogue, origin window, cache; composition root; `forecast` command; facade and exactness tests. | 0014 Facade and serving data rules |
| 5.2 | FastAPI app, schemas, errors, `serve` command; API tests; new contracts; fresh-interpreter test. | 0015 REST API (FastAPI, error model, LightGBM not served) |
| 5.3 | Performance test and measurements; cache size settled from them. | |
| 5.4 | `Dockerfile`, `.dockerignore`, `requirements-serve.txt`, `compose.yaml`; container test; image size. | 0016 Container with mounted data and models |
| 5.5 | `04_api.md` (endpoints, measurements, image size, sequence diagram of a request), README usage, decision log. | |

## 7. Risks

| Risk | Mitigation |
|------|------------|
| The API reads test-period sales. | Column projection in `known_future` (sales not read from disk); lock closed for `load`; perturbation test on 2017 sales; contract tests on the returned columns. |
| A served forecast differs from the harness's. | 50 series per origin, as the harness; golden-master equality test, exact. |
| Forecasts in the container differ from macOS (another CPU, another PyTorch build). | The container test compares with a documented tolerance (relative 1e-5), and records the largest difference; exactness is claimed for the local service only. |
| LightGBM and PyTorch in one process. | LightGBM is never served; fresh-interpreter test. |
| The latency test is flaky on a loaded machine. | Percentiles over 200 requests after warm-up; the 500 ms bound is about 4 times the cold cost measured here. |
| The image grows (CUDA wheels, development tools). | CPU-only index, serving requirements only, size reported and checked against 1.2 GB. |
| Data or models end up in the image. | `.dockerignore`; the container test lists `/app`. |

## 8. What does not change

Forecasts, scores, models, panel, configurations; the stored results; the
test lock (`allow_test: false`) and the single test evaluation (no new test
evaluation, no training); the command line and its commands (two commands
added); the golden outputs; `docs/decisions.md`.

## 9. Questions for review

1. **Origins 2016-12-04 ... 12-31**: read the known-in-advance and static
   columns of January 2017 through the column-projected `known_future`
   (recommended: forecasts up to the validation end as asked, no sales read),
   or refuse origins after 2016-12-03 (every target day inside the validation
   period, but the window ends four weeks before the validation end)?
2. **Served runs**: the final refit runs (recommended: the frozen models of
   the reported results; earlier origins are in-sample and flagged), or the
   validation seed runs (out-of-sample at validation origins, but not the
   final models)?
3. **LightGBM**: listed and refused (recommended), with the extension path of
   section 2.4 left for later?
4. **Matplotlib in the image**: keep it (recommended: restoring a network
   imports the training observers, which draw the loss curve), or make the
   observers import it only when they draw (one more change in training code,
   checked by the training golden master)?
