"""Latency of the forecast API: a fixed set of requests, timed one by one.

The same requests are sent through FastAPI's test client (tests/test_api_timing.py)
and over HTTP to a running service or container:

    python -m tests.api_timing http://localhost:8000

Half of the requests ask for an origin not asked before (the service forecasts
the 50 series of that origin: a cold request), half repeat an origin already
asked for that model (answered from the cache).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

N_REQUESTS = 200
SEED = 0
# Seed means (3 networks each), single runs and baselines.
MODELS = [
    "gru_B",
    "transformer_B",
    "gru_A",
    "gru_B_refit_seed42",
    "naive_lag7",
    "naive_mean4w",
]
FIRST_ORIGIN = pd.Timestamp("2014-03-11")
LAST_ORIGIN = pd.Timestamp("2016-12-31")
LIMIT_MS = 500.0


def planned_requests(
    series: list[tuple[int, str]], n: int = N_REQUESTS, seed: int = SEED
) -> list[tuple[dict[str, Any], bool]]:
    """``n`` request bodies and whether each is cold (a new model and origin)."""
    rng = np.random.default_rng(seed)
    days = (LAST_ORIGIN - FIRST_ORIGIN).days
    asked: list[tuple[str, str]] = []
    plan = []
    for index in range(n):
        store, family = series[rng.integers(len(series))]
        if index % 2 == 0 or not asked:
            model = MODELS[rng.integers(len(MODELS))]
            origin = (
                FIRST_ORIGIN + pd.Timedelta(days=int(rng.integers(days + 1)))
            ).date()
            cold = (model, origin.isoformat()) not in asked
            asked.append((model, origin.isoformat()))
        else:
            model, origin = asked[rng.integers(len(asked))]
            cold = False
        body = {
            "store_nbr": int(store),
            "family": family,
            "model": model,
            "origin": str(origin),
        }
        plan.append((body, cold))
    return plan


def time_requests(
    send: Callable[[dict[str, Any]], int], plan: list[tuple[dict[str, Any], bool]]
) -> dict[str, dict[str, float]]:
    """Milliseconds per request (50th, 95th percentile, maximum), cold, cached and all.

    Raises:
        AssertionError: if a request is not answered with 200.
    """
    times: dict[str, list[float]] = {"cold": [], "cached": []}
    for body, cold in plan:
        start = time.perf_counter()
        status = send(body)
        elapsed = (time.perf_counter() - start) * 1000
        assert status == 200, (status, body)
        times["cold" if cold else "cached"].append(elapsed)
    times["all"] = times["cold"] + times["cached"]
    return {
        name: {
            "n": len(values),
            "p50_ms": round(float(np.percentile(values, 50)), 1),
            "p95_ms": round(float(np.percentile(values, 95)), 1),
            "max_ms": round(float(np.max(values)), 1),
        }
        for name, values in times.items()
    }


def main() -> None:
    import httpx

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "url", help="base URL of the service, e.g. http://localhost:8000"
    )
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=30) as client:
        series = [
            (row["store_nbr"], row["family"]) for row in client.get("/series").json()
        ]
        stats = time_requests(
            lambda body: client.post("/forecast", json=body).status_code,
            planned_requests(series),
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
