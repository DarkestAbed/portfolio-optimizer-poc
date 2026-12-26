"""FastAPI application factory, middleware, and exception handlers."""

from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import Settings
from app.errors import APIError

logger = logging.getLogger("app")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="Portfolio Optimization Service",
        description="CVaR95-constrained portfolio optimization API",
        version="2.0.0",
    )
    app.state.settings = settings or Settings.from_env()

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.monotonic()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round((time.monotonic() - started) * 1000, 3),
                }
            )
        )
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        headers = {}
        request_id = getattr(request.state, "request_id", None)
        if request_id:
            headers["X-Request-ID"] = request_id
        if exc.status_code >= 500:
            logger.error(
                json.dumps(
                    {
                        "request_id": request_id,
                        "event": "api_error",
                        "code": exc.code,
                        "detail": exc.message,
                    }
                )
            )
            content = {
                "detail": {
                    "code": exc.code,
                    "message": "Internal server error",
                    "context": {},
                }
            }
        else:
            content = {
                "detail": {
                    "code": exc.code,
                    "message": exc.message,
                    "context": exc.context,
                }
            }
        return JSONResponse(status_code=exc.status_code, content=content, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
            for err in exc.errors()
        ]
        headers = {}
        request_id = getattr(request.state, "request_id", None)
        if request_id:
            headers["X-Request-ID"] = request_id
        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "code": "validation_error",
                    "message": "Invalid request",
                    "context": {"errors": errors},
                }
            },
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            json.dumps(
                {
                    "request_id": request_id,
                    "event": "unhandled_exception",
                    "error_type": type(exc).__name__,
                }
            )
        )
        headers = {"X-Request-ID": request_id} if request_id else None
        return JSONResponse(
            status_code=500,
            content={
                "detail": {
                    "code": "internal_error",
                    "message": "Internal server error",
                    "context": {},
                }
            },
            headers=headers,
        )

    app.include_router(router)
    return app


app = create_app()
