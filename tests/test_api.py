"""REST API through FastAPI's test client: endpoints, refusals, schemas, exactness.

Most tests run the API over the forecast service on in-memory ports; the last
ones use the stored models and the real panel (skipped when they are missing).
"""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.infrastructure.config import load_config
from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT, SERVING_CONFIG_PATH
from src.interfaces.api.app import create_app
from tests.golden_master import read_fixture
from tests.serving_fakes import HORIZON, VAL_END, memory_service
from tests.test_serving import REAL_DATA

EARLY = (VAL_END - pd.Timedelta(days=HORIZON)).date().isoformat()


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(memory_service)) as test_client:
        yield test_client


def ask(client, **body):
    return client.post("/forecast", json={"store_nbr": 1, "family": "A", **body})


def test_health(client) -> None:
    answer = client.get("/health")
    assert answer.status_code == 200
    body = answer.json()
    assert body["status"] == "ok"
    assert body["networks_loaded"] == 2
    assert body["n_series"] == 2
    assert body["origins"]["last"] == VAL_END.date().isoformat()


def test_models_list_every_entry_and_why_lightgbm_is_not_served(client) -> None:
    entries = {entry["name"]: entry for entry in client.get("/models").json()}
    assert set(entries) == {
        "naive_lag7",
        "gru_B",
        "gru_B_refit_seed1",
        "gru_B_refit_seed2",
        "lgbm_B",
        "lgbm_B_refit_seed1",
    }
    assert entries["gru_B"]["runs"] == ["gru_B_refit_seed1", "gru_B_refit_seed2"]
    assert entries["gru_B"]["servable"] and entries["gru_B"]["reason"] == ""
    assert not entries["lgbm_B"]["servable"]
    assert "no saved model" in entries["lgbm_B"]["reason"]


def test_series(client) -> None:
    series = client.get("/series").json()
    assert [(row["store_nbr"], row["family"]) for row in series] == [(1, "A"), (2, "B")]
    assert set(series[0]) == {"store_nbr", "family", "city", "type"}


def test_forecast_of_the_default_model(client) -> None:
    answer = ask(client, origin=EARLY)
    assert answer.status_code == 200
    body = answer.json()
    assert body["model"] == "gru_B"
    assert body["runs"] == ["gru_B_refit_seed1", "gru_B_refit_seed2"]
    assert body["in_sample"] is True
    assert [point["h"] for point in body["forecasts"]] == list(range(1, HORIZON + 1))
    assert [point["y_pred"] for point in body["forecasts"]] == [
        150.0 + h for h in range(1, HORIZON + 1)
    ]
    first_target = (pd.Timestamp(EARLY) + pd.Timedelta(days=1)).date().isoformat()
    assert body["forecasts"][0]["target_date"] == first_target
    assert "y_true" not in body["forecasts"][0]


def test_forecast_of_one_run_and_of_a_baseline(client) -> None:
    run = ask(client, origin=EARLY, model="gru_B_refit_seed2").json()
    assert run["runs"] == ["gru_B_refit_seed2"]
    assert run["forecasts"][0]["y_pred"] == 201.0
    baseline = ask(client, origin=VAL_END.date().isoformat(), model="naive_lag7")
    assert baseline.status_code == 200
    assert baseline.json()["in_sample"] is False


@pytest.mark.parametrize(
    ("body", "status", "detail"),
    [
        ({"model": "prophet"}, 404, "Unknown model 'prophet'"),
        ({"store_nbr": 9}, 404, "Unknown series: store 9"),
        ({"model": "lgbm_B"}, 409, "no saved model"),
        ({"origin": "2020-06-01"}, 422, "origin must be between"),
        ({"origin": "2019-12-02"}, 422, "origin must be between"),
    ],
)
def test_refusals(client, body, status: int, detail: str) -> None:
    answer = ask(client, **{"origin": VAL_END.date().isoformat(), **body})
    assert answer.status_code == status
    assert detail in answer.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"store_nbr": 1, "family": "A"},  # no origin
        {"store_nbr": "one", "family": "A", "origin": "2020-05-01"},
        {"store_nbr": 1, "family": "A", "origin": "May 1st"},
        {"store_nbr": 1, "family": "A", "origin": "2020-05-01", "seed": 3},
    ],
)
def test_malformed_requests_are_refused(client, body) -> None:
    answer = client.post("/forecast", json=body)
    assert answer.status_code == 422
    assert isinstance(answer.json()["detail"], list)


def test_openapi_document(client) -> None:
    document = client.get("/openapi.json").json()
    assert {"/health", "/models", "/series", "/forecast"} <= set(document["paths"])
    responses = document["paths"]["/forecast"]["post"]["responses"]
    assert {"200", "404", "409", "422"} <= set(responses)


# Stored models and real panel

real = pytest.mark.skipif(not REAL_DATA, reason="models/ or data/processed/ is missing")


@pytest.fixture(scope="module")
def real_client():
    from src.interfaces.composition import forecast_service

    config = load_config(BASE_CONFIG_PATH)
    serving = load_config(SERVING_CONFIG_PATH)
    with TestClient(
        create_app(lambda: forecast_service(config, serving))
    ) as test_client:
        yield test_client


@real
def test_real_service_through_the_api(real_client) -> None:
    health = real_client.get("/health").json()
    assert health["networks_loaded"] == 9
    assert health["origins"] == {"first": "2014-03-11", "last": "2016-12-31"}
    assert len(real_client.get("/series").json()) == 50
    late = real_client.post(
        "/forecast",
        json={"store_nbr": 44, "family": "GROCERY I", "origin": "2016-12-31"},
    ).json()
    assert late["model"] == "gru_B" and late["in_sample"] is False
    assert late["forecasts"][-1]["target_date"] == "2017-01-28"


@real
def test_api_forecast_equals_the_golden_master(real_client) -> None:
    fixture = read_fixture("gru_B_refit_seed42")
    origin = fixture["origin_date"].max()
    expected = fixture.loc[
        (fixture["origin_date"] == origin)
        & (fixture["store_nbr"] == 44)
        & (fixture["family"] == "GROCERY I")
    ].sort_values("h")
    body = real_client.post(
        "/forecast",
        json={
            "store_nbr": 44,
            "family": "GROCERY I",
            "model": "gru_B_refit_seed42",
            "origin": origin.date().isoformat(),
        },
    ).json()
    # JSON carries the float64 value exactly (shortest round-trip representation).
    assert [point["y_pred"] for point in body["forecasts"]] == expected[
        "y_pred"
    ].astype(float).tolist()


@real
def test_serving_never_loads_lightgbm() -> None:
    code = (
        "import sys\n"
        "from fastapi.testclient import TestClient\n"
        "from src.infrastructure.config import load_config\n"
        "from src.infrastructure.paths import BASE_CONFIG_PATH, SERVING_CONFIG_PATH\n"
        "from src.interfaces.api.app import create_app\n"
        "from src.interfaces.composition import forecast_service\n"
        "config, serving = load_config(BASE_CONFIG_PATH), load_config(SERVING_CONFIG_PATH)\n"
        "app = create_app(lambda: forecast_service(config, serving))\n"
        "with TestClient(app) as client:\n"
        "    for model in ('gru_B', 'transformer_B', 'naive_mean4w', 'lgbm_B'):\n"
        "        client.post('/forecast', json={'store_nbr': 44, 'family': 'GROCERY I',\n"
        "                    'model': model, 'origin': '2016-12-31'})\n"
        "print('LIGHTGBM', 'lightgbm' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LIGHTGBM False" in result.stdout
