"""HTTP routes for the portfolio optimization service."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from typing import Annotated

import anyio
import polars as pl
from fastapi import APIRouter, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import PlainTextResponse

from app.api.schemas import FallbackResponse, OptimizePortfolioResponse
from app.auth import Principal, resolve_principal
from app.config import EffectiveSettings, OverrideFields, Settings, resolve_effective_settings
from app.domain.csv_parser import parse_returns_csv
from app.domain.optimizer import OptimizationOutcome, optimize_portfolio
from app.errors import (
    ConcurrencyLimitError,
    FileTooLargeError,
    IdempotencyConflictError,
    QuotaExceededError,
    RateLimitedError,
    RequestTimeoutError,
    UnsupportedFileTypeError,
    ValidationAPIError,
)
from app.limits import LimitDecision, policy_for_principal

router = APIRouter()


def _validate_filename(filename: str | None) -> None:
    if not filename:
        raise UnsupportedFileTypeError("Only .csv files are accepted")
    if (
        not filename.lower().endswith(".csv")
        or "/" in filename
        or "\\" in filename
        or any(ord(ch) < 32 for ch in filename)
    ):
        raise UnsupportedFileTypeError("Only .csv files are accepted")


def _validate_idempotency_key(key: str | None) -> str | None:
    if key is None:
        return None
    if not key or len(key) > 128 or any(ord(ch) < 33 or ord(ch) > 126 for ch in key):
        raise ValidationAPIError(
            "Idempotency-Key must be 1-128 printable ASCII characters",
            context={"field": "Idempotency-Key"},
        )
    return key


def _client_host(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _principal_subject(request: Request, principal: Principal) -> str:
    if principal.key_id:
        return f"key:{principal.key_id}"
    return f"ip:{_client_host(request)}"


def _fingerprint(
    raw: bytes,
    risk_level: float,
    max_weight: float,
    overrides: OverrideFields,
) -> str:
    digest = hashlib.sha256()
    digest.update(raw)
    digest.update(b"\x00")
    fields = (
        f"{risk_level:.17g}|{max_weight:.17g}|"
        f"{overrides.min_observations}|{overrides.max_assets}|"
        f"{overrides.max_observations}|{overrides.max_cells}"
    )
    digest.update(fields.encode("utf-8"))
    return digest.hexdigest()


def _limit_error(decision: LimitDecision) -> RateLimitedError | QuotaExceededError:
    headers = decision.headers()
    context = {"retry_after_s": decision.retry_after_s}
    if decision.code == "quota_exceeded":
        return QuotaExceededError(decision.message, context=context, headers=headers)
    return RateLimitedError(decision.message, context=context, headers=headers)


def _apply_limit_headers(response: Response, decision: LimitDecision) -> None:
    for name, value in decision.headers().items():
        response.headers[name] = value


def _parse_and_optimize(
    raw: bytes,
    effective: EffectiveSettings,
    risk_level: float,
    max_weight: float,
    deadline: float,
) -> tuple[list[str], OptimizationOutcome]:
    data = parse_returns_csv(raw, effective)
    outcome = optimize_portfolio(data.returns, risk_level, max_weight, effective, deadline)
    return data.tickers, outcome


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
def ready() -> dict[str, str]:
    return {"status": "ready"}


@router.get("/metrics")
def metrics_endpoint(request: Request) -> PlainTextResponse:
    settings: Settings = request.app.state.settings
    if not settings.metrics_enabled:
        raise HTTPException(status_code=404, detail="Not Found")
    return PlainTextResponse(
        request.app.state.metrics.render(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.post(
    "/optimize-portfolio",
    response_model=OptimizePortfolioResponse,
    response_model_exclude_none=True,
    deprecated=True,
)
@router.post(
    "/v1/optimize-portfolio",
    response_model=OptimizePortfolioResponse,
    response_model_exclude_none=True,
)
async def optimize_portfolio_endpoint(
    request: Request,
    response: Response,
    file: Annotated[UploadFile, File(...)],
    risk_level: Annotated[float, Form(gt=0, le=1.0)],
    max_weight: Annotated[float, Form(gt=0, le=1.0)],
    min_observations: Annotated[int | None, Form()] = None,
    max_assets: Annotated[int | None, Form()] = None,
    max_observations: Annotated[int | None, Form()] = None,
    max_cells: Annotated[int | None, Form()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> OptimizePortfolioResponse:
    settings: Settings = request.app.state.settings
    principal = resolve_principal(x_api_key, settings.api_keys)
    overrides = OverrideFields(
        min_observations=min_observations,
        max_assets=max_assets,
        max_observations=max_observations,
        max_cells=max_cells,
    )
    effective = resolve_effective_settings(
        settings, principal, None if overrides.is_empty else overrides
    )
    idem_key = _validate_idempotency_key(idempotency_key)

    policy = policy_for_principal(principal, effective)
    subject = _principal_subject(request, principal)
    decision = request.app.state.rate_limiter.check(subject, policy)
    request.state.limit_headers = decision.headers()
    if not decision.allowed:
        request.app.state.metrics.inc_counter(
            "portfolio_rate_limited_total", {"reason": decision.code or "rate_limited"}
        )
        raise _limit_error(decision)

    deadline = time.monotonic() + effective.request_timeout_s
    _validate_filename(file.filename)
    raw = await file.read(effective.max_upload_bytes + 1)
    if len(raw) > effective.max_upload_bytes:
        raise FileTooLargeError(
            "Uploaded file exceeds the maximum size",
            context={"limit": effective.max_upload_bytes, "observed": len(raw)},
        )

    fingerprint = _fingerprint(raw, risk_level, max_weight, overrides)
    scope = _principal_subject(request, principal)
    store_key = f"{scope}:{idem_key}" if idem_key else None
    store = request.app.state.idempotency_store
    if store_key:
        lookup = store.lookup(store_key, fingerprint)
        if lookup.state == "conflict":
            raise IdempotencyConflictError(
                "Idempotency-Key was reused with a different request payload",
                context={"idempotency_key": idem_key},
            )
        if lookup.state == "hit" and lookup.record is not None:
            request.app.state.metrics.inc_counter("portfolio_idempotency_replays_total")
            response.headers.update(lookup.record.headers)
            response.headers["Idempotency-Key"] = idem_key or ""
            response.headers["Idempotency-Replayed"] = "true"
            _apply_limit_headers(response, decision)
            return OptimizePortfolioResponse.model_validate(lookup.record.body)

    lease = request.app.state.concurrency_limiter.acquire()
    if lease is None:
        request.app.state.metrics.inc_counter(
            "portfolio_rate_limited_total", {"reason": "concurrency_limit"}
        )
        headers = {**decision.headers(), "Retry-After": "1"}
        raise ConcurrencyLimitError(
            "Too many concurrent optimization requests",
            context={"retry_after_s": 1},
            headers=headers,
        )

    active = request.app.state.active_work
    started = threading.Event()

    def worker() -> tuple[list[str], OptimizationOutcome]:
        started.set()
        active.enter()
        try:
            return _parse_and_optimize(raw, effective, risk_level, max_weight, deadline)
        finally:
            active.leave()
            lease.release()

    try:
        async with asyncio.timeout(effective.request_timeout_s):
            tickers, outcome = await anyio.to_thread.run_sync(worker, abandon_on_cancel=True)
    except TimeoutError as exc:
        if not started.is_set():
            lease.release()
        request.app.state.metrics.inc_counter("portfolio_timeouts_total")
        raise RequestTimeoutError("Request exceeded the 45-second processing limit") from exc

    weights_raw = pl.DataFrame([outcome.weights], schema=tickers, orient="row").to_dicts()[0]
    weights_dict = {k: float(v) for k, v in weights_raw.items()}

    optimization_headers = {
        "X-Optimization-Objective": outcome.objective,
        "X-Optimization-Fallback": outcome.fallback.reason if outcome.fallback else "none",
        "X-CVaR95-Achieved": f"{outcome.achieved_cvar:.8f}",
    }
    response.headers.update(optimization_headers)
    _apply_limit_headers(response, decision)

    fallback = None
    if outcome.fallback is not None:
        fallback = FallbackResponse(
            used=True,
            reason=outcome.fallback.reason,
            objective=outcome.fallback.objective,
            message=outcome.fallback.message,
            achieved_cvar=float(outcome.achieved_cvar),
            risk_level=float(risk_level),
        )
    result = OptimizePortfolioResponse(optimal_portfolio=weights_dict, fallback=fallback)

    request.app.state.metrics.inc_counter(
        "portfolio_optimize_outcomes_total",
        {
            "objective": outcome.objective,
            "fallback": outcome.fallback.reason if outcome.fallback else "none",
        },
    )

    if store_key and idem_key is not None:
        store.save(
            store_key,
            fingerprint,
            result.model_dump(exclude_none=True),
            optimization_headers,
        )
        response.headers["Idempotency-Key"] = idem_key
        response.headers["Idempotency-Replayed"] = "false"

    return result
