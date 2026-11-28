"""The container: what the image holds, and that it serves what the local service serves.

Builds the image (Dockerfile, layers cached after the first build), checks that
/app holds no data, models or results and that LightGBM is not installed, runs
the container with data/processed and models mounted read-only, and compares
its answers with the local forecast service. Never pushes the image.

Needs Docker, models/ and data/processed/; marked ``slow``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time

import httpx
import numpy as np
import pytest

from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT, SERVING_CONFIG_PATH
from tests.api_timing import LIMIT_MS, planned_requests, time_requests
from tests.test_serving import REAL_DATA

IMAGE = "forecast-hub-api:test"
# 1.2 GiB, unpacked image (the files of the container).
SIZE_LIMIT_MIB = 1228
# PyTorch's CPU build for Linux is not the macOS one: forecasts may differ in
# the last float32 digits.
RTOL = 1e-5
MODELS = [
    "gru_B",
    "transformer_B",
    "gru_A",
    "gru_B_refit_seed42",
    "naive_lag7",
    "naive_lag364",
    "naive_mean4w",
]
ORIGINS = ["2014-03-11", "2016-06-01", "2016-12-03", "2016-12-31"]
SERIES = [(44, "GROCERY I"), (3, "DELI"), (51, "CLEANING")]


def docker_available() -> bool:
    """True if the Docker daemon answers (can take tens of seconds: asked only when needed)."""
    if shutil.which("docker") is None:
        return False
    try:
        answer = subprocess.run(
            ["docker", "info"], capture_output=True, check=False, timeout=120
        )
    except subprocess.TimeoutExpired:
        return False
    return answer.returncode == 0


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not REAL_DATA, reason="models/ or data/processed/ is missing"),
]


def docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, check=True, timeout=1200
    ).stdout.strip()


def in_image(command: str) -> str:
    return docker("run", "--rm", "--entrypoint", "sh", IMAGE, "-c", command)


@pytest.fixture(scope="module")
def image() -> str:
    # Checked here, not at import: collecting the default suite must not wait for Docker.
    if not docker_available():
        pytest.skip("Docker is not running")
    docker("build", "-q", "-t", IMAGE, str(PROJECT_ROOT))
    return IMAGE


@pytest.fixture(scope="module")
def container(image):
    name = f"forecast-hub-test-{int(time.time())}"
    docker(
        "run", "-d", "--name", name, "-p", "127.0.0.1::8000",
        "-v", f"{PROJECT_ROOT / 'data' / 'processed'}:/app/data/processed:ro",
        "-v", f"{PROJECT_ROOT / 'models'}:/app/models:ro",
        image,
    )  # fmt: skip
    try:
        port = docker("port", name, "8000/tcp").splitlines()[0].rsplit(":", 1)[1]
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.25)
        else:
            raise RuntimeError(docker("logs", name))
        yield url
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


@pytest.fixture(scope="module")
def local():
    from src.interfaces.composition import forecast_service

    return forecast_service(
        load_config(BASE_CONFIG_PATH), load_config(SERVING_CONFIG_PATH)
    )


def test_the_image_holds_code_and_configuration_only(image) -> None:
    assert set(in_image("ls -A /app").split()) == {
        "configs",
        "data",
        "models",
        "requirements-serve.txt",
        "src",
    }
    assert in_image("ls -A /app/data /app/models /app/data/processed").split() == [
        "/app/data:",
        "processed",
        "/app/data/processed:",
        "/app/models:",
    ]
    versions = in_image(
        "python -c 'import importlib.util as u, torch; "
        "print(torch.__version__, torch.cuda.is_available(), "
        'u.find_spec("lightgbm") is None, u.find_spec("sklearn") is None)\''
    )
    assert versions == "2.15.0+cpu False True True"
    # Every process of the image, the service included, runs unprivileged.
    assert docker("image", "inspect", "-f", "{{.Config.User}}", image) == "forecast"
    assert in_image("id -u") == "10001"


def test_the_image_stays_under_its_size_target(image) -> None:
    mib = int(in_image("du -sxm / 2>/dev/null | cut -f1"))
    print(f"unpacked image: {mib} MiB")
    assert mib < SIZE_LIMIT_MIB


def test_the_container_serves_what_the_local_service_serves(container, local) -> None:
    health = httpx.get(f"{container}/health").json()
    status = local.status()
    assert health["networks_loaded"] == status.networks_loaded == 9
    assert health["origins"]["last"] == "2016-12-31"
    largest = 0.0
    for model in MODELS:
        for origin in ORIGINS:
            for store, family in SERIES:
                body = httpx.post(
                    f"{container}/forecast",
                    json={
                        "store_nbr": store,
                        "family": family,
                        "model": model,
                        "origin": origin,
                    },
                    timeout=30,
                ).json()
                served = np.array([point["y_pred"] for point in body["forecasts"]])
                expected = local.forecast(store, family, model, origin).forecasts[
                    "y_pred"
                ]
                np.testing.assert_allclose(served, expected.to_numpy(), rtol=RTOL)
                scale = np.maximum(np.abs(expected.to_numpy()), 1e-9)
                largest = max(largest, float(np.max(np.abs(served - expected) / scale)))
    print(f"largest relative difference container vs local: {largest:.2e}")


def test_the_container_meets_the_latency_scenario(container) -> None:
    with httpx.Client(base_url=container, timeout=30) as client:
        series = [
            (row["store_nbr"], row["family"]) for row in client.get("/series").json()
        ]
        stats = time_requests(
            lambda body: client.post("/forecast", json=body).status_code,
            planned_requests(series, seed=1),
        )
    print(json.dumps(stats, indent=2))
    assert stats["cold"]["p95_ms"] < LIMIT_MS
