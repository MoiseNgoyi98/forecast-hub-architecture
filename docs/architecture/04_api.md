# Forecast service, REST API and container

Measured on 2026-11-28 on the machine of `docs/environment.md` (Apple M5,
CPU only). Plan: `step5_plan.md`; decisions: ADR 0014 (forecast service),
0015 (REST API), 0016 (container), `decision_log.md`. Nothing in this step
changes a forecast, a score, a model or the panel: the service serves the
stored final models, and its forecasts are the harness's forecasts.

## 1. Summary

| | Use cases (03) | API (now) |
|-|---------------:|----------:|
| Import-linter contracts | 6 | 7 |
| Commands of the command line | 14 | 16 (`forecast`, `serve`) |
| REST endpoints | 0 | 4 |
| Served models | | 3 seed means, 9 runs, 3 baselines; LightGBM listed, refused |
| Served forecast vs harness | | equal bit for bit (golden master, 10 origins x 50 series) |
| Latency per request, 95th percentile (cold, HTTP) | | 137 ms local, 172 to 178 ms container (target 500) |
| Container image, unpacked | | 1,185 MiB (1.16 GiB) |
| Tests (full suite) | 452 | 500 |

## 2. Forecast service (Facade, ADR 0014)

`ForecastService` (`src/application/serving.py`) is the single entry point
for forecasts; the REST API and the `forecast` command call it, and the
composition root builds it (`forecast_service`).

| Rule | How it holds |
|------|--------------|
| Served models: the final models only | catalogue from `configs/test.yaml`: `gru_B`, `transformer_B`, `gru_A` (mean of the 3 refit runs), each refit run, the 3 baselines |
| No training | every model is a `PretrainedForecaster` (`fit` does nothing); `ModelFactory` is not used |
| Inputs checked as in the harness | every model inside a `LeakageGuard` |
| No sales after the validation end | panel read with the lock closed (forced, whatever the configuration says); the days after 2016-12-31 come from `PanelSource.known_future`, which reads only `future_columns()` from the Parquet file (sales not read from disk); a copy of the panel with other 2017 sales gives the same forecasts |
| No scoring, no actuals | responses hold forecasts only |
| Origins | 2014-03-11 (first origin with 364 days of lag and 56 of lookback) to 2016-12-31, from the configuration |
| In-sample forecasts flagged | `in_sample` is true when every target day lies in the refit's fitting dates |
| Same values as the harness | the 50 series of an origin forecast together (one series alone differs by up to 1.4e-7 relative) |
| LightGBM | listed with its reason (no saved model), refused; serving it needs a saved booster and its own process |

## 3. REST API (ADR 0015)

```bash
python -m src.interfaces.cli serve                 # http://127.0.0.1:8000, docs at /docs
```

| Endpoint | Answer |
|----------|--------|
| `GET /health` | `{"status": "ok", "networks_loaded": 9, "n_series": 50, "origins": {"first": "2014-03-11", "last": "2016-12-31"}}` |
| `GET /models` | every catalogue entry: `name`, `kind`, `runs`, `feature_group`, `servable`, `reason` |
| `GET /series` | the 50 series with city and store type |
| `POST /forecast` | `{"store_nbr": 44, "family": "GROCERY I", "model": "gru_B", "origin": "2016-12-31"}` -> `model`, `runs`, `origin`, `in_sample`, 28 x (`h`, `target_date`, `y_pred`) |

| Refusal | Status |
|---------|-------:|
| Unknown model or series | 404 |
| Listed but not servable (LightGBM) | 409 |
| Origin outside the window | 422 |
| Malformed request (types, missing or unknown field, bad date) | 422 |

```mermaid
sequenceDiagram
    participant C as client
    participant R as routes (FastAPI)
    participant S as ForecastService
    participant K as cache
    participant G as LeakageGuard(PretrainedForecaster)
    C->>R: POST /forecast {store, family, model, origin}
    R->>S: forecast(store, family, model, origin)
    S->>S: check model, series, origin window
    loop each run of the model (3 for a seed mean)
        S->>K: run forecast at origin?
        alt not cached
            S->>S: inputs(origin): past <= origin, future_known (known_future after 2016-12-31)
            S->>G: predict(past, future_known, origin)
            G-->>S: 50 series x 28 days
            S->>K: keep
        end
    end
    S-->>R: SeriesForecast (mean over runs, in_sample)
    R-->>C: 200 ForecastResponse
```

### Contracts

| Contract | Rule |
|----------|------|
| Domain, application | no FastAPI, Starlette, Pydantic, Uvicorn (added to the existing contracts) |
| REST API through the composition root | `src.interfaces.api` imports no `src.infrastructure` module |
| Interfaces frameworks (existing) | no direct torch, lightgbm, matplotlib in `src.interfaces` |

Each new rule fails on a probe module. Listing the commands loads neither
FastAPI nor Uvicorn; serving every model in a fresh interpreter never loads
LightGBM (tests).

## 4. Performance scenario

Source: a client; stimulus: a forecast request for one series; environment:
the service started (networks and panel loaded), CPU only; response: the
forecast; measure: under 500 ms per request at the 95th percentile, cold
requests included.

Measurement (`tests/api_timing.py`): 200 seeded requests over six models
(seed means, a single run, baselines) and random series and origins; half ask
for a new model and origin (the service forecasts the 50 series: cold), half
repeat one (cache).

| Where | Cold p50 | Cold p95 | Cached p50 | Cached p95 | Slowest |
|-------|---------:|---------:|-----------:|-----------:|--------:|
| test client (2 runs) | 39.8 | 121 to 126 | 1.1 to 1.2 | 1.6 to 1.8 | 187 |
| HTTP, `cli serve` | 41.0 | 137.1 | 1.2 | 1.6 | 222 |
| HTTP, container (2 runs) | 57 to 90 | 172 to 178 | 1.9 to 2.0 | 2.5 to 2.7 | 267 |

Milliseconds. Start-up: 1.3 s for the networks (mostly the PyTorch import)
and the panel; 2.7 s to the first healthy answer in the container. Cache: 256
entries of one run at one origin (56 KB each, 14 MB when full).

## 5. Container (ADR 0016)

```bash
docker build -t forecast-hub-api .
docker run --rm -p 8000:8000 \
  -v "$PWD/data/processed:/app/data/processed:ro" \
  -v "$PWD/models:/app/models:ro" \
  forecast-hub-api
# or: docker compose up --build
```

| | |
|-|-|
| Base | `python:3.11-slim`, PyTorch 2.15.0 CPU-only, serving packages at the project's versions (`requirements-serve.txt`); no LightGBM, scikit-learn or test tools |
| Content | `src/`, `configs/` (allow-list in `.dockerignore`); `data/processed` and `models` empty mount points |
| Data and models | mounted read-only, never copied (the Kaggle data may not be redistributed) |
| User | `forecast` (uid 10001); on a Linux host the mounted files must be readable by that user |
| Size, unpacked | 1,185 MiB = 1.16 GiB = 1.24 GB (PyTorch 693 MiB, PyArrow 156 MiB); 1,408 MiB with bytecode caches; Docker Desktop lists 1.58 GB (compressed layers counted too). The 1.2 GB target holds in GiB only |
| Forecasts vs local service | at most 7.9e-8 relative (Linux and macOS builds of PyTorch) |
| Registry | built and run locally only, not pushed |

## 6. Tests and measurements of the new code

48 tests more than after the use-case step: the service on in-memory ports
and on the stored models (`test_serving.py`, 16), the API through FastAPI's
test client (`test_api.py`, 18), the two commands (`test_serving_commands.py`,
5), the container files (`test_container_files.py`, 4), the latency scenario
(`test_api_timing.py`, 1, slow) and the container (`test_container.py`, 4,
slow, skipped without Docker). The test client of Starlette 1.10 reports
httpx as deprecated (one warning per run).

| Module | Lines | Coverage | Average complexity | Maintainability |
|--------|------:|---------:|-------------------:|----------------:|
| `application/serving.py` | 314 | 100% | A | 50.6 |
| `interfaces/api/*` (4 modules) | 239 | 100% | A (1.3) | 52.0 to 100 |

The most complex blocks are `catalogue` and `ForecastService.forecast` (9,
rank B); `catalogue` was 14 (rank C) before its reasons moved to
`unavailable`.

## 7. How to reproduce

```bash
source .venv/bin/activate
pytest -q -m "" tests/test_serving.py tests/test_api.py tests/test_serving_commands.py
pytest -q -m "" -s tests/test_api_timing.py          # latency through the test client
python -m src.interfaces.cli serve &                 # then:
python -m tests.api_timing http://127.0.0.1:8000     # latency over HTTP
pytest -q -m "" -s tests/test_container.py           # image, container, latency (Docker)
lint-imports --no-cache
```

The Mermaid source above is rendered with the other diagrams in the
documentation step.
