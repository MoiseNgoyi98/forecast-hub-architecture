"""Request and response bodies of the REST API."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class ForecastRequest(BaseModel):
    """One series, one model (default: the main model), one origin."""

    model_config = ConfigDict(extra="forbid")

    store_nbr: int = Field(description="Store number", examples=[44])
    family: str = Field(description="Product family", examples=["GROCERY I"])
    model: str | None = Field(
        default=None,
        description="Model name (GET /models); the main model when omitted",
        examples=["gru_B"],
    )
    origin: date = Field(
        description="Last day of known sales; at most the validation end",
        examples=["2016-12-31"],
    )


class ForecastPoint(BaseModel):
    h: int = Field(description="Days after the origin")
    target_date: date
    y_pred: float = Field(
        description="Forecast sales (units, or kg for weighed families)"
    )


class ForecastResponse(BaseModel):
    model: str
    runs: list[str] = Field(
        description="Runs averaged (one for a single run or a baseline)"
    )
    store_nbr: int
    family: str
    origin: date
    in_sample: bool = Field(
        description="True when the final refit was fitted on every target day"
    )
    forecasts: list[ForecastPoint]


class ModelEntry(BaseModel):
    name: str
    kind: str
    runs: list[str]
    feature_group: str | None
    servable: bool
    reason: str = Field(description="Why the model cannot be served; empty otherwise")


class OriginWindow(BaseModel):
    first: date
    last: date


class Health(BaseModel):
    status: str
    networks_loaded: int
    n_series: int
    origins: OriginWindow


class SeriesEntry(BaseModel):
    store_nbr: int
    family: str
    city: str
    type: str


class ErrorBody(BaseModel):
    detail: str
