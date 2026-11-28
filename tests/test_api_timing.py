"""Performance scenario of the API: under 500 ms per request at the 95th percentile.

200 requests through FastAPI's test client after start-up (tests/api_timing.py),
on the stored models and the real panel, CPU only. Needs models/ and
data/processed/; marked ``slow``. The numbers are printed for the record.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH, SERVING_CONFIG_PATH
from src.interfaces.api.app import create_app
from tests.api_timing import LIMIT_MS, planned_requests, time_requests
from tests.test_serving import REAL_DATA

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not REAL_DATA, reason="models/ or data/processed/ is missing"),
]


def test_forecast_latency_under_500_ms_at_the_95th_percentile() -> None:
    from src.interfaces.composition import forecast_service

    config = load_config(BASE_CONFIG_PATH)
    serving = load_config(SERVING_CONFIG_PATH)
    with TestClient(create_app(lambda: forecast_service(config, serving))) as client:
        series = [
            (row["store_nbr"], row["family"]) for row in client.get("/series").json()
        ]
        stats = time_requests(
            lambda body: client.post("/forecast", json=body).status_code,
            planned_requests(series),
        )
    print(json.dumps(stats, indent=2))
    assert stats["cold"]["n"] > 0 and stats["cached"]["n"] > 0
    assert stats["cold"]["p95_ms"] < LIMIT_MS
    assert stats["all"]["p95_ms"] < LIMIT_MS
