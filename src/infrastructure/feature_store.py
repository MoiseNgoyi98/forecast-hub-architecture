"""Fitted feature pipelines stored as JSON files next to a model checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.domain.features import (
    CategoryEncoder,
    CovariateScaler,
    FeaturePipeline,
    TargetScaler,
)


def save_pipeline(pipeline: FeaturePipeline, directory: Path) -> None:
    """Write the fitted parameters as JSON, so a model can be scored without refitting."""
    directory.mkdir(parents=True, exist_ok=True)
    fit_end = str(pipeline.fit_end.date())
    files = {
        "target_scaler.json": {"fit_end": fit_end, "series": pipeline.target.to_dict()},
        "covariate_scaler.json": {"fit_end": fit_end, **pipeline.covariates.stats},
        "category_encoder.json": {"fit_end": fit_end, **pipeline.categories.mapping},
    }
    for name, content in files.items():
        (directory / name).write_text(
            json.dumps(content, indent=2) + "\n", encoding="utf-8"
        )


def load_pipeline(directory: Path, feature_config: dict[str, Any]) -> FeaturePipeline:
    """Rebuild a fitted pipeline from the files written by :func:`save_pipeline`."""

    def read(name: str) -> dict[str, Any]:
        return json.loads((directory / name).read_text(encoding="utf-8"))

    target, covariates, categories = (
        read("target_scaler.json"),
        read("covariate_scaler.json"),
        read("category_encoder.json"),
    )
    fit_end = pd.Timestamp(target.pop("fit_end"))
    covariates.pop("fit_end")
    categories.pop("fit_end")
    return FeaturePipeline(
        feature_config=feature_config,
        fit_end=fit_end,
        target=TargetScaler.from_dict(target["series"]),
        covariates=CovariateScaler(covariates),
        categories=CategoryEncoder(categories),
    )
