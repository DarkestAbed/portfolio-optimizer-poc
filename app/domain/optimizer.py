"""CVaR95 LP optimization: builders, HiGHS wrapper, and min/max helpers."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from app.config import EffectiveSettings
from app.domain.cvar import empirical_cvar
from app.errors import (
    InfeasibleMaxWeightError,
    InfeasibleRiskLevelError,
    RequestTimeoutError,
    SolverFailureError,
)

Bounds = Sequence[tuple[float | None, float | None]]


@dataclass(frozen=True)
class LPResult:
    status: int
    x: np.ndarray | None
    message: str


LPsolver = Callable[
    [
        np.ndarray,
        sparse.csc_matrix,
        np.ndarray,
        sparse.csc_matrix,
        np.ndarray,
        Bounds,
        float,
    ],
    LPResult,
]


def build_cvar_lp(returns: np.ndarray, alpha: float) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    r = np.asarray(returns, dtype=float)
    n_obs, n_assets = r.shape
    nvar = n_assets + 1 + n_obs
    rr = np.repeat(np.arange(n_obs), n_assets)
    cc = np.tile(np.arange(n_assets), n_obs)
    vv = -r.ravel()
    r_t = np.arange(n_obs)
    c_t = np.full(n_obs, n_assets)
    v_t = np.full(n_obs, -1.0)
    r_u = np.arange(n_obs)
    c_u = n_assets + 1 + np.arange(n_obs)
    v_u = np.full(n_obs, -1.0)
    rows = np.concatenate([rr, r_t, r_u])
    cols = np.concatenate([cc, c_t, c_u])
    vals = np.concatenate([vv, v_t, v_u])
    a_ub = sparse.coo_matrix((vals, (rows, cols)), shape=(n_obs, nvar)).tocsc()
    a_eq = sparse.coo_matrix(
        (np.ones(n_assets), (np.zeros(n_assets, dtype=int), np.arange(n_assets))),
        shape=(1, nvar),
    ).tocsc()
    return a_ub, a_eq


def add_risk_constraint(a_ub: sparse.csc_matrix, alpha: float, n_obs: int) -> sparse.csc_matrix:
    nvar = a_ub.shape[1]
    n_assets = nvar - 1 - n_obs
    row = np.zeros((1, nvar), dtype=float)
    row[0, n_assets] = 1.0
    row[0, n_assets + 1 :] = 1.0 / (alpha * n_obs)
    return sparse.vstack([a_ub, sparse.csc_matrix(row)], format="csc")


def solve_lp(
    c: np.ndarray,
    a_ub: sparse.csc_matrix,
    b_ub: np.ndarray,
    a_eq: sparse.csc_matrix,
    b_eq: np.ndarray,
    bounds: Bounds,
    time_limit_s: float,
) -> LPResult:
    result = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"presolve": True, "time_limit": float(max(time_limit_s, 0.001))},
    )
    x = np.asarray(result.x, dtype=float) if result.x is not None else None
    return LPResult(status=int(result.status), x=x, message=str(result.message))


def _remaining_time(deadline: float, settings: EffectiveSettings) -> float:
    remaining = deadline - time.monotonic() - settings.solver_deadline_margin_s
    if remaining <= 0:
        raise RequestTimeoutError("Request exceeded the 45-second processing limit")
    return remaining


def _bounds(n_assets: int, n_obs: int, max_weight: float) -> list[tuple[float | None, float | None]]:
    return [(0.0, float(max_weight))] * n_assets + [(None, None)] + [(0.0, None)] * n_obs


def _run_lp(
    c: np.ndarray,
    a_ub: sparse.csc_matrix,
    b_ub: np.ndarray,
    a_eq: sparse.csc_matrix,
    b_eq: np.ndarray,
    bounds: Bounds,
    deadline: float,
    settings: EffectiveSettings,
    solver: LPsolver,
) -> LPResult:
    time_limit = _remaining_time(deadline, settings)
    return solver(c, a_ub, b_ub, a_eq, b_eq, bounds, time_limit)


def solve_min_cvar(
    returns: np.ndarray,
    max_weight: float,
    settings: EffectiveSettings,
    deadline: float,
    *,
    solver: LPsolver = solve_lp,
) -> tuple[np.ndarray, float]:
    r = np.asarray(returns, dtype=float)
    n_obs, n_assets = r.shape
    alpha = settings.cvar_alpha
    a_ub, a_eq = build_cvar_lp(r, alpha)
    nvar = n_assets + 1 + n_obs
    c = np.concatenate(
        [np.zeros(n_assets), [1.0], np.full(n_obs, 1.0 / (alpha * n_obs))]
    )
    b_ub = np.zeros(n_obs)
    b_eq = np.array([1.0])
    bounds = _bounds(n_assets, n_obs, max_weight)
    result = _run_lp(c, a_ub, b_ub, a_eq, b_eq, bounds, deadline, settings, solver)
    if result.status == 1:
        raise RequestTimeoutError("Request exceeded the 45-second processing limit")
    if result.status == 2:
        raise InfeasibleMaxWeightError(
            f"max_weight must be at least 1/N = {1.0 / n_assets:.6f}",
            context={"required_min_max_weight": 1.0 / n_assets},
        )
    if result.status != 0 or result.x is None or result.x.size != nvar:
        raise SolverFailureError(f"Minimum-CVaR LP failed: {result.message}")
    weights = np.clip(result.x[:n_assets], 0.0, None)
    cvar = empirical_cvar(r, weights, alpha)
    return weights, cvar


def solve_max_return(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    settings: EffectiveSettings,
    deadline: float,
    *,
    solver: LPsolver = solve_lp,
) -> tuple[np.ndarray, float]:
    r = np.asarray(returns, dtype=float)
    n_obs, n_assets = r.shape
    alpha = settings.cvar_alpha
    a_ub, a_eq = build_cvar_lp(r, alpha)
    a_ub = add_risk_constraint(a_ub, alpha, n_obs)
    nvar = n_assets + 1 + n_obs
    mu = r.mean(axis=0)
    c = np.concatenate([-mu, [0.0], np.zeros(n_obs)])
    b_ub = np.zeros(n_obs + 1)
    b_ub[n_obs] = float(risk_level)
    b_eq = np.array([1.0])
    bounds = _bounds(n_assets, n_obs, max_weight)
    result = _run_lp(c, a_ub, b_ub, a_eq, b_eq, bounds, deadline, settings, solver)
    if result.status == 1:
        raise RequestTimeoutError("Request exceeded the 45-second processing limit")
    if result.status == 2:
        raise InfeasibleRiskLevelError(
            f"risk_level {risk_level} is infeasible for the weight constraints",
            context={"risk_level": risk_level},
        )
    if result.status != 0 or result.x is None or result.x.size != nvar:
        raise SolverFailureError(f"Maximum-return LP failed: {result.message}")
    weights = np.clip(result.x[:n_assets], 0.0, None)
    cvar = empirical_cvar(r, weights, alpha)
    return weights, cvar
