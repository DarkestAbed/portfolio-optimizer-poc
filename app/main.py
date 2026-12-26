"""FastAPI application factory, middleware, and exception handlers."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.body_limit import MaxBodySizeMiddleware
from app.config import Settings
from app.errors import APIError
from app.idempotency import IdempotencyStore
from app.limits import ActiveWorkTracker, ConcurrencyLimiter, RateLimiter
from app.observability import Metrics

logger = logging.getLogger("app")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}

# Swagger UI / ReDoc pages load CDN assets, inline bootstrap code, web fonts and a
# blob: worker; the strict API policy above would block them. Scoped to docs pages only.
DOCS_CSP = (
    "default-src 'none'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; "
    "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.redoc.ly; "
    "connect-src 'self'; "
    "worker-src blob:; "
    "frame-ancestors 'none'"
)
DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc"})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        deadline = time.monotonic() + settings.shutdown_grace_s
        while app.state.active_work.active > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        logger.info(
            json.dumps(
                {
                    "event": "shutdown_complete",
                    "active_workers": app.state.active_work.active,
                }
            )
        )

    app = FastAPI(
        title="Portfolio Optimization Service",
        description="CVaR95-constrained portfolio optimization API (v1)",
        version="1.0.0",
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.metrics = Metrics()
    app.state.rate_limiter = RateLimiter()
    app.state.concurrency_limiter = ConcurrencyLimiter(settings.max_concurrent_requests)
    app.state.active_work = ActiveWorkTracker()
    app.state.idempotency_store = IdempotencyStore(
        ttl_s=settings.idempotency_ttl_s,
        max_entries=settings.idempotency_max_entries,
    )
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.max_body_bytes)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.monotonic()
        metrics: Metrics = app.state.metrics
        response = None
        try:
            response = await call_next(request)
        finally:
            duration = time.monotonic() - started
            route = request.scope.get("route")
            path_label = getattr(route, "path", None) or request.url.path
            status_label = str(response.status_code) if response is not None else "500"
            metric_labels = {"method": request.method, "path": path_label}
            metrics.inc_counter(
                "portfolio_optimize_requests_total",
                {**metric_labels, "status": status_label},
            )
            metrics.observe_histogram(
                "portfolio_optimize_request_duration_seconds", duration, metric_labels
            )
            logger.info(
                json.dumps(
                    {
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code if response is not None else 500,
                        "duration_ms": round(duration * 1000, 3),
                    }
                )
            )
        response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault("X-API-Version", "v1")
        if request.url.path in DOCS_PATHS:
            response.headers["Content-Security-Policy"] = DOCS_CSP
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").lower() == "https"
        ):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response

    def _common_headers(request: Request, exc: APIError) -> dict[str, str]:
        headers = dict(getattr(request.state, "limit_headers", {}))
        headers.update(exc.headers)
        request_id = getattr(request.state, "request_id", None)
        if request_id:
            headers["X-Request-ID"] = request_id
        return headers

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        headers = _common_headers(request, exc)
        if exc.status_code >= 500:
            logger.error(
                json.dumps(
                    {
                        "request_id": getattr(request.state, "request_id", None),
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
        headers = dict(getattr(request.state, "limit_headers", {}))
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
        headers = dict(getattr(request.state, "limit_headers", {}))
        if request_id:
            headers["X-Request-ID"] = request_id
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
