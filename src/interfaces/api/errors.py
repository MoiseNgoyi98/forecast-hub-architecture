"""Refusals of the forecast service as HTTP answers: 404, 409, 422 with a reason."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.application.serving import (
    ModelNotServable,
    OriginOutOfRange,
    UnknownModel,
    UnknownSeries,
)

STATUS = {
    UnknownModel: 404,
    UnknownSeries: 404,
    ModelNotServable: 409,
    OriginOutOfRange: 422,
}


def register_error_handlers(app: FastAPI) -> None:
    """Answer each refusal with its status and ``{"detail": reason}``."""

    async def refused(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=STATUS[type(error)], content={"detail": str(error)}
        )

    for error_type in STATUS:
        app.add_exception_handler(error_type, refused)
