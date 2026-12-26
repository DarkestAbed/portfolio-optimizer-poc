"""Pydantic response schemas."""

from __future__ import annotations

from pydantic import BaseModel


class FallbackResponse(BaseModel):
    used: bool = True
    reason: str
    objective: str
    message: str
    achieved_cvar: float
    risk_level: float


class OptimizePortfolioResponse(BaseModel):
    optimal_portfolio: dict[str, float]
    fallback: FallbackResponse | None = None
