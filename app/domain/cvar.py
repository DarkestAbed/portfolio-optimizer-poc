"""Reference empirical CVaR95 math and portfolio post-checks."""

from __future__ import annotations

import math

import numpy as np

from app.errors import SolverFailureError

WEIGHT_CLAMP_EPS = 1e-9
FEASIBILITY_TOL = 1e-6


def empirical_cvar(returns: np.ndarray, weights: np.ndarray, alpha: float = 0.05) -> float:
    losses = -(np.asarray(returns, dtype=float) @ np.asarray(weights, dtype=float))
    losses = np.sort(losses)[::-1]
    n_obs = losses.size
    if n_obs == 0:
        raise ValueError("returns must not be empty")
    a_t = alpha * n_obs
    k = int(math.floor(a_t))
    frac = a_t - k
    if k >= n_obs:
        return float(losses.mean())
    if frac <= 1e-12:
        return float(losses[:k].mean())
    return float((losses[:k].sum() + frac * losses[k]) / a_t)


def post_check_weights(
    returns: np.ndarray,
    weights: np.ndarray,
    risk_level: float,
    max_weight: float,
    *,
    alpha: float = 0.05,
    tol: float = FEASIBILITY_TOL,
) -> tuple[np.ndarray, float]:
    w = np.asarray(weights, dtype=float).copy()
    n_assets = returns.shape[1]
    if w.shape != (n_assets,) or not np.all(np.isfinite(w)):
        raise SolverFailureError("Portfolio post-check failed: invalid or non-finite weights")

    w[np.abs(w) < WEIGHT_CLAMP_EPS] = 0.0
    if np.any(w < -tol) or np.any(w > max_weight + tol):
        raise SolverFailureError("Portfolio post-check failed: weight bounds violated")
    w = np.clip(w, 0.0, max_weight)

    total = float(w.sum())
    if abs(total - 1.0) > tol:
        raise SolverFailureError("Portfolio post-check failed: weights do not sum to 1")
    w = w / total
    if np.any(w > max_weight + tol):
        raise SolverFailureError(
            "Portfolio post-check failed: max_weight violated after normalization"
        )

    cvar = empirical_cvar(returns, w, alpha)
    if not math.isfinite(cvar) or cvar > risk_level + tol:
        raise SolverFailureError("Portfolio post-check failed: CVaR budget violated")
    return w, cvar
