"""HTTP routes for the portfolio optimization service."""

from __future__ import annotations

import time

import anyio
import polars as pl
from fastapi import APIRouter, File, Form, Request, Response, UploadFile

from app.api.schemas import OptimizePortfolioResponse
from app.auth import ANONYMOUS
from app.config import EffectiveSettings, Settings, resolve_effective_settings
from app.domain.csv_parser import parse_returns_csv
from app.domain.optimizer import OptimizationOutcome, optimize_portfolio
from app.errors import FileTooLargeError, UnsupportedFileTypeError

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


@router.post("/optimize-portfolio", response_model=OptimizePortfolioResponse)
async def optimize_portfolio_endpoint(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    risk_level: float = Form(..., gt=0, le=1.0),
    max_weight: float = Form(..., gt=0, le=1.0),
) -> OptimizePortfolioResponse:
    settings: Settings = request.app.state.settings
    effective = resolve_effective_settings(settings, ANONYMOUS, None)
    deadline = time.monotonic() + effective.request_timeout_s

    _validate_filename(file.filename)
    raw = await file.read(effective.max_upload_bytes + 1)
    if len(raw) > effective.max_upload_bytes:
        raise FileTooLargeError(
            "Uploaded file exceeds the maximum size",
            context={"limit": effective.max_upload_bytes, "observed": len(raw)},
        )

    tickers, outcome = await anyio.to_thread.run_sync(
        _parse_and_optimize, raw, effective, risk_level, max_weight, deadline
    )
    weights_raw = pl.DataFrame([outcome.weights], schema=tickers, orient="row").to_dicts()[0]
    weights_dict = {k: float(v) for k, v in weights_raw.items()}

    response.headers["X-Optimization-Objective"] = outcome.objective
    response.headers["X-Optimization-Fallback"] = (
        outcome.fallback.reason if outcome.fallback else "none"
    )
    response.headers["X-CVaR95-Achieved"] = f"{outcome.achieved_cvar:.8f}"
    return OptimizePortfolioResponse(optimal_portfolio=weights_dict)
