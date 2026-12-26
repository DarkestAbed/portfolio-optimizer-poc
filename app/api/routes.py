"""HTTP routes for the portfolio optimization service."""

from __future__ import annotations

import asyncio
import time
from typing import Annotated

import anyio
import polars as pl
from fastapi import APIRouter, File, Form, Header, Request, Response, UploadFile

from app.api.schemas import FallbackResponse, OptimizePortfolioResponse
from app.auth import Principal, resolve_principal
from app.config import EffectiveSettings, OverrideFields, Settings, resolve_effective_settings
from app.domain.csv_parser import parse_returns_csv
from app.domain.optimizer import OptimizationOutcome, optimize_portfolio
from app.errors import FileTooLargeError, RequestTimeoutError, UnsupportedFileTypeError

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


@router.post(
    "/optimize-portfolio",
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
) -> OptimizePortfolioResponse:
    settings: Settings = request.app.state.settings
    principal: Principal = resolve_principal(x_api_key, settings.api_keys)
    overrides = OverrideFields(
        min_observations=min_observations,
        max_assets=max_assets,
        max_observations=max_observations,
        max_cells=max_cells,
    )
    effective = resolve_effective_settings(
        settings, principal, None if overrides.is_empty else overrides
    )
    deadline = time.monotonic() + effective.request_timeout_s

    _validate_filename(file.filename)
    raw = await file.read(effective.max_upload_bytes + 1)
    if len(raw) > effective.max_upload_bytes:
        raise FileTooLargeError(
            "Uploaded file exceeds the maximum size",
            context={"limit": effective.max_upload_bytes, "observed": len(raw)},
        )

    try:
        async with asyncio.timeout(effective.request_timeout_s):
            tickers, outcome = await anyio.to_thread.run_sync(
                _parse_and_optimize,
                raw,
                effective,
                risk_level,
                max_weight,
                deadline,
                abandon_on_cancel=True,
            )
    except TimeoutError as exc:
        raise RequestTimeoutError("Request exceeded the 45-second processing limit") from exc

    weights_raw = pl.DataFrame([outcome.weights], schema=tickers, orient="row").to_dicts()[0]
    weights_dict = {k: float(v) for k, v in weights_raw.items()}

    response.headers["X-Optimization-Objective"] = outcome.objective
    response.headers["X-Optimization-Fallback"] = (
        outcome.fallback.reason if outcome.fallback else "none"
    )
    response.headers["X-CVaR95-Achieved"] = f"{outcome.achieved_cvar:.8f}"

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
    return OptimizePortfolioResponse(optimal_portfolio=weights_dict, fallback=fallback)
