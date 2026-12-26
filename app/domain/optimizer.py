"""CVaR95 LP optimization: builders, HiGHS wrapper, and min/max helpers."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from app.config import EffectiveSettings
from app.domain.cvar import empirical_cvar, post_check_weights
from app.errors import (
    DegenerateReturnsError,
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



@dataclass(frozen=True)
class FallbackInfo:
    reason: str
    objective: str
    message: str


@dataclass(frozen=True)
class OptimizationOutcome:
    weights: list[float]
    objective: str
    achieved_cvar: float
    min_cvar: float
    iterations: int
    solver_status: int
    fallback: FallbackInfo | None


DEGENERATE_MESSAGE = (
    "CVaR95 ratio is undefined because the minimum achievable CVaR95 is zero or negative. "
    "Returned the maximum expected-return portfolio that satisfies the CVaR95 budget and weight limits."
)
MAX_ITER_MESSAGE = (
    "The CVaR95-ratio optimization reached its iteration limit. "
    "Returned the maximum expected-return portfolio that satisfies the CVaR95 budget and weight limits."
)
SOLVER_ERROR_MESSAGE = (
    "The primary optimization did not complete. "
    "Returned a feasible fallback portfolio that satisfies all constraints."
)
MIN_CVAR_SEED_MESSAGE = (
    "The fallback optimization did not complete. "
    "Returned the minimum-CVaR portfolio, which satisfies all constraints."
)


def _trigger_message(trigger: str) -> str:
    if trigger == "degenerate_cvar_ratio":
        return DEGENERATE_MESSAGE
    if trigger == "max_iterations":
        return MAX_ITER_MESSAGE
    return SOLVER_ERROR_MESSAGE


def _postcheck_or_none(
    returns: np.ndarray,
    weights: np.ndarray,
    risk_level: float,
    max_weight: float,
    settings: EffectiveSettings,
) -> tuple[np.ndarray, float] | None:
    try:
        return post_check_weights(
            returns,
            weights,
            risk_level,
            max_weight,
            alpha=settings.cvar_alpha,
            tol=settings.feasibility_tol,
        )
    except SolverFailureError:
        return None


def optimize_portfolio(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    settings: EffectiveSettings,
    deadline: float,
    *,
    solver: LPsolver = solve_lp,
) -> OptimizationOutcome:
    r = np.asarray(returns, dtype=float)
    n_obs, n_assets = r.shape
    if n_assets * max_weight < 1.0 - settings.feasibility_tol:
        raise InfeasibleMaxWeightError(
            f"max_weight must be at least 1/N = {1.0 / n_assets:.6f}",
            context={"required_min_max_weight": 1.0 / n_assets},
        )

    w_min, min_cvar = solve_min_cvar(r, max_weight, settings, deadline, solver=solver)
    if min_cvar > risk_level + settings.feasibility_tol:
        raise InfeasibleRiskLevelError(
            f"risk_level {risk_level} is below the minimum achievable CVaR95 {min_cvar} "
            f"for max_weight={max_weight}",
            context={"min_cvar": float(min_cvar), "risk_level": float(risk_level)},
        )

    w_max: np.ndarray | None = None
    cvar_max: float | None = None
    try:
        w_max, cvar_max = solve_max_return(
            r, risk_level, max_weight, settings, deadline, solver=solver
        )
    except RequestTimeoutError:
        raise
    except (SolverFailureError, InfeasibleRiskLevelError):
        w_max = None
        cvar_max = None

    if min_cvar <= settings.zero_eps:
        if w_max is not None:
            checked = _postcheck_or_none(r, w_max, risk_level, max_weight, settings)
            if checked is not None:
                weights, cvar = checked
                return OptimizationOutcome(
                    weights=[float(x) for x in weights],
                    objective="max_return_cvar_cap",
                    achieved_cvar=float(cvar),
                    min_cvar=float(min_cvar),
                    iterations=0,
                    solver_status=0,
                    fallback=FallbackInfo(
                        "degenerate_cvar_ratio", "max_return_cvar_cap", DEGENERATE_MESSAGE
                    ),
                )
        checked = _postcheck_or_none(r, w_min, risk_level, max_weight, settings)
        if checked is None:
            raise SolverFailureError("Fallback min-CVaR candidate failed post-check")
        weights, cvar = checked
        return OptimizationOutcome(
            weights=[float(x) for x in weights],
            objective="min_cvar",
            achieved_cvar=float(cvar),
            min_cvar=float(min_cvar),
            iterations=0,
            solver_status=0,
            fallback=FallbackInfo("min_cvar_seed", "min_cvar", MIN_CVAR_SEED_MESSAGE),
        )

    mu = r.mean(axis=0)
    if w_max is not None and cvar_max is not None and cvar_max > settings.zero_eps:
        k = float(mu @ w_max / cvar_max)
    elif min_cvar > settings.zero_eps:
        k = float(mu @ w_min / min_cvar)
    else:
        k = 0.0

    alpha = settings.cvar_alpha
    a_ub_base, a_eq = build_cvar_lp(r, alpha)
    a_ub = add_risk_constraint(a_ub_base, alpha, n_obs)
    nvar = n_assets + 1 + n_obs
    bounds = _bounds(n_assets, n_obs, max_weight)
    b_ub = np.zeros(n_obs + 1)
    b_ub[n_obs] = float(risk_level)
    b_eq = np.array([1.0])

    trigger: str | None = None
    iterations_done = 0
    last_status = 0
    for iteration in range(1, settings.dinkelbach_max_iter + 1):
        c = np.concatenate([-mu, [k], np.full(n_obs, k / (alpha * n_obs))])
        result = _run_lp(c, a_ub, b_ub, a_eq, b_eq, bounds, deadline, settings, solver)
        iterations_done = iteration
        last_status = result.status
        if result.status == 1:
            raise RequestTimeoutError("Request exceeded the 45-second processing limit")
        if result.status != 0 or result.x is None or result.x.size != nvar:
            trigger = "solver_error"
            break
        candidate = np.clip(result.x[:n_assets], 0.0, None)
        cvar_candidate = empirical_cvar(r, candidate, alpha)
        if cvar_candidate <= settings.zero_eps:
            trigger = "solver_error"
            break
        k_new = float(mu @ candidate / cvar_candidate)
        if abs(k_new - k) <= settings.dinkelbach_tol:
            checked = _postcheck_or_none(r, candidate, risk_level, max_weight, settings)
            if checked is not None:
                weights, cvar = checked
                return OptimizationOutcome(
                    weights=[float(x) for x in weights],
                    objective="cvar_ratio",
                    achieved_cvar=float(cvar),
                    min_cvar=float(min_cvar),
                    iterations=iteration,
                    solver_status=0,
                    fallback=None,
                )
            trigger = "solver_error"
            break
        k = k_new
    else:
        trigger = "max_iterations"

    trigger = trigger or "solver_error"
    if w_max is not None:
        checked = _postcheck_or_none(r, w_max, risk_level, max_weight, settings)
        if checked is not None:
            weights, cvar = checked
            return OptimizationOutcome(
                weights=[float(x) for x in weights],
                objective="max_return_cvar_cap",
                achieved_cvar=float(cvar),
                min_cvar=float(min_cvar),
                iterations=iterations_done,
                solver_status=last_status,
                fallback=FallbackInfo(
                    trigger, "max_return_cvar_cap", _trigger_message(trigger)
                ),
            )

    checked = _postcheck_or_none(r, w_min, risk_level, max_weight, settings)
    if checked is None:
        raise SolverFailureError("All fallback candidates failed post-check")
    weights, cvar = checked
    return OptimizationOutcome(
        weights=[float(x) for x in weights],
        objective="min_cvar",
        achieved_cvar=float(cvar),
        min_cvar=float(min_cvar),
        iterations=iterations_done,
        solver_status=last_status,
        fallback=FallbackInfo("min_cvar_seed", "min_cvar", MIN_CVAR_SEED_MESSAGE),
    )
