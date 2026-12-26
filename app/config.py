"""Configuration dataclasses for the portfolio optimization service."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EffectiveSettings:
    min_observations: int = 60
    max_assets: int = 500
    max_observations: int = 10_000
    max_cells: int = 1_000_000
    max_upload_bytes: int = 10_485_760
    request_timeout_s: float = 45.0
    solver_deadline_margin_s: float = 1.0
    cvar_alpha: float = 0.05
    zero_eps: float = 1e-12
    feasibility_tol: float = 1e-6
    dinkelbach_max_iter: int = 20
    dinkelbach_tol: float = 1e-9
