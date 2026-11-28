"""The FastAPI application of the forecast service.

The service is built once, at start-up, by the factory the caller passes (the
composition root in production, in-memory ports in tests): the networks are
restored and the panel is read before the first request, and a missing model
or panel stops the start-up with the missing path.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.application.serving import ForecastService
from src.interfaces.api.errors import register_error_handlers
from src.interfaces.api.routes import router

TITLE = "forecast-hub"
DESCRIPTION = (
    "28-day sales forecasts of the stored final models for 10 stores x 5 "
    "families. Forecasts only: no training, no scoring, no sales after the "
    "validation end."
)


def create_app(service_factory: Callable[[], ForecastService]) -> FastAPI:
    """The application; ``service_factory`` builds the service at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service_factory()
        yield

    app = FastAPI(title=TITLE, description=DESCRIPTION, lifespan=lifespan)
    register_error_handlers(app)
    app.include_router(router)
    return app
