"""The ``forecast`` and ``serve`` commands: wiring of the service and of the API."""

from __future__ import annotations

import pytest
import uvicorn
from fastapi.testclient import TestClient

from src.infrastructure.config import load_config
from src.infrastructure.paths import SERVING_CONFIG_PATH
from src.interfaces import cli
from tests.test_serving import REAL_DATA

real = pytest.mark.skipif(not REAL_DATA, reason="models/ or data/processed/ is missing")


@real
def test_forecast_prints_the_28_days(capsys) -> None:
    code = cli.main(
        ["forecast", "--store", "44", "--family", "GROCERY I", "--origin", "2016-12-31"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith(
        "gru_B (gru_B_refit_seed42, gru_B_refit_seed123, gru_B_refit_seed2026)"
    )
    assert "2017-01-28" in out and "in-sample" not in out
    assert "in-sample" in _forecast_output(capsys, "2016-06-01")


def _forecast_output(capsys, origin: str) -> str:
    cli.main(["forecast", "--store", "44", "--family", "GROCERY I", "--origin", origin])
    return capsys.readouterr().out


@real
@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        (["--origin", "2017-01-05"], "origin must be between"),
        (["--origin", "2016-12-31", "--model", "lgbm_B"], "no saved model"),
        (["--origin", "2016-12-31", "--model", "prophet"], "Unknown model"),
    ],
)
def test_forecast_refusals_stop_with_the_reason(extra, reason: str) -> None:
    with pytest.raises(SystemExit, match=reason):
        cli.main(["forecast", "--store", "44", "--family", "GROCERY I", *extra])


@real
def test_serve_starts_uvicorn_with_the_api_and_the_configured_address(
    monkeypatch,
) -> None:
    started = {}

    def fake_run(app, host, port) -> None:
        started.update(app=app, host=host, port=port)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert cli.main(["serve"]) == 0
    serving = load_config(SERVING_CONFIG_PATH)
    assert (started["host"], started["port"]) == (serving["host"], serving["port"])
    with TestClient(started["app"]) as client:
        assert client.get("/health").json()["networks_loaded"] == 9

    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "9000"]) == 0
    assert (started["host"], started["port"]) == ("0.0.0.0", 9000)
