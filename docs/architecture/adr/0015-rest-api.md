# ADR 0015: REST API with FastAPI over the forecast service

- Status: accepted
- Date: 2026-11-28

## Context

The forecast service (ADR 0014) answers forecast requests in the process
that calls it. Clients outside Python, and the container of the next
sub-step, need the same answers over HTTP, with validated requests,
documented answers and refusals that say why. The API must add no
forecasting logic of its own, and the web framework must stay out of the
domain and the use cases.

## Decision

- **FastAPI** application in `src/interfaces/api/`: `app.py`
  (`create_app(service_factory)`), `schemas.py` (Pydantic bodies),
  `routes.py` (one function per endpoint, each one call of the service),
  `errors.py` (refusals to HTTP status codes). Served by Uvicorn through the
  `serve` command (host and port from `configs/serving.yaml`).
- **Endpoints**: `GET /health` (networks loaded, series, origin window),
  `GET /models` (every catalogue entry, servable or not, with the reason),
  `GET /series` (the 50 series with city and store type), `POST /forecast`
  (store, family, optional model, origin -> 28 forecasts with their target
  dates and the `in_sample` flag). OpenAPI document at `/openapi.json`,
  interactive page at `/docs`.
- **Errors**: unknown model or series 404; listed but not servable
  (LightGBM) 409; origin outside the window 422; malformed request 422
  (FastAPI's validation detail; unknown fields are refused). The body of a
  refusal is `{"detail": reason}`.
- **Start-up**: the service is built once, in the application's lifespan, by
  the factory the caller passes: the composition root in production,
  in-memory ports in tests. A missing model or panel stops the start-up.
- **Contracts**: FastAPI, Starlette, Pydantic and Uvicorn are forbidden in
  the domain and the application, directly or indirectly; the API package
  imports no infrastructure module (it gets the service from the composition
  root). Each contract fails on a probe module. Listing the commands loads
  neither FastAPI nor Uvicorn (fresh-interpreter test).
- **LightGBM**: listed with `servable: false` and its reason; a forecast
  request for it is refused with 409. Serving it later needs a saved booster
  and a separate process (ADR 0014).

## Alternatives considered

- **Flask**: no request validation or OpenAPI document without extensions.
- **Endpoints that call the ports**: the forecasting steps would be repeated
  beside the service and the harness.
- **Service built at import time**: a test or a `--help` would restore every
  network; a factory at start-up builds it once, where it is needed.
- **One status code for every refusal** (400): clients could not tell a
  wrong name from a model that exists but cannot be served.

## Consequences

- Every answer of the API is an answer of the service: the exactness tests of
  the service hold for the API (a golden-master forecast checked through
  `POST /forecast` too).
- The API and its tests run without data on in-memory ports; the tests on the
  stored models are skipped when `models/` or `data/processed/` is missing.
- FastAPI's test client uses httpx; Starlette 1.10 reports this use as
  deprecated (in favour of `httpx2`), which shows as one warning in the test
  run.
