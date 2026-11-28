"""Endpoints: each one calls the forecast service and returns its answer as a schema."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.application.serving import ForecastService
from src.interfaces.api.schemas import (
    ErrorBody,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    Health,
    ModelEntry,
    OriginWindow,
    SeriesEntry,
)

router = APIRouter()
REFUSALS = {
    404: {"model": ErrorBody, "description": "Unknown model or series"},
    409: {"model": ErrorBody, "description": "Model listed but not servable"},
    422: {"description": "Malformed request, or origin outside the window"},
}


def service(request: Request) -> ForecastService:
    """The service built once at start-up."""
    return request.app.state.service


@router.get("/health", response_model=Health)
def health(request: Request) -> Health:
    status = service(request).status()
    return Health(
        status="ok",
        networks_loaded=status.networks_loaded,
        n_series=status.n_series,
        origins=OriginWindow(
            first=status.first_origin.date(), last=status.last_origin.date()
        ),
    )


@router.get("/models", response_model=list[ModelEntry])
def models(request: Request) -> list[ModelEntry]:
    return [
        ModelEntry(
            name=entry.name,
            kind=entry.kind,
            runs=list(entry.runs),
            feature_group=entry.feature_group,
            servable=entry.servable,
            reason=entry.reason,
        )
        for entry in service(request).models()
    ]


@router.get("/series", response_model=list[SeriesEntry])
def series(request: Request) -> list[SeriesEntry]:
    table = service(request).series_attributes()
    return [SeriesEntry(**row) for row in table.to_dict(orient="records")]


@router.post("/forecast", response_model=ForecastResponse, responses=REFUSALS)
def forecast(body: ForecastRequest, request: Request) -> ForecastResponse:
    result = service(request).forecast(
        body.store_nbr, body.family, body.model, body.origin
    )
    table = result.forecasts
    return ForecastResponse(
        model=result.model,
        runs=list(result.runs),
        store_nbr=result.store_nbr,
        family=result.family,
        origin=result.origin.date(),
        in_sample=result.in_sample,
        forecasts=[
            ForecastPoint(h=h, target_date=day.date(), y_pred=value)
            for h, day, value in zip(
                table["h"].tolist(),
                table["target_date"],
                table["y_pred"].tolist(),
                strict=True,
            )
        ],
    )
