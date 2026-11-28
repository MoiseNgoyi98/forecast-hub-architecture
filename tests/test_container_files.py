"""The container files keep data and models out and the serving versions in line.

Runs without Docker: reads Dockerfile, .dockerignore and requirements-serve.txt.
"""

from __future__ import annotations

import re

from src.infrastructure.paths import PROJECT_ROOT


def lines(name: str) -> list[str]:
    text = (PROJECT_ROOT / name).read_text(encoding="utf-8")
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    ]


def pins(name: str) -> dict[str, str]:
    return dict(line.split("==") for line in lines(name) if "==" in line)


def test_build_context_is_an_allow_list_of_code_and_configuration() -> None:
    assert lines(".dockerignore") == [
        "*",
        "!src/",
        "!configs/",
        "!requirements-serve.txt",
        "**/__pycache__",
    ]


def test_the_image_copies_no_data_models_or_results() -> None:
    copies = [line for line in lines("Dockerfile") if line.startswith("COPY")]
    assert copies == [
        "COPY requirements-serve.txt .",
        "COPY src/ src/",
        "COPY configs/ configs/",
    ]


def test_serving_versions_are_those_of_the_project() -> None:
    project = pins("requirements.txt")
    serving = pins("requirements-serve.txt")
    assert serving == {name: project[name] for name in serving}
    assert "lightgbm" not in serving and "scikit-learn" not in serving
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(
        r"--index-url https://download\.pytorch\.org/whl/cpu torch=="
        + re.escape(project["torch"]),
        dockerfile,
    )


def test_the_service_runs_unprivileged_and_mounts_are_read_only() -> None:
    assert "USER forecast" in lines("Dockerfile")
    compose = (PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "./data/processed:/app/data/processed:ro" in compose
    assert "./models:/app/models:ro" in compose
