"""Pydantic response schemas."""

from __future__ import annotations

from pydantic import BaseModel


class OptimizePortfolioResponse(BaseModel):
    optimal_portfolio: dict[str, float]
