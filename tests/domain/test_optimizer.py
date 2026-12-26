import time
from pathlib import Path

import numpy as np
import pytest

from app.config import EffectiveSettings
from app.domain.csv_parser import parse_returns_csv
from app.domain.optimizer import (
    LPResult,
    add_risk_constraint,
    build_cvar_lp,
    solve_max_return,
    solve_min_cvar,
)
from app.errors import (
    InfeasibleMaxWeightError,
    InfeasibleRiskLevelError,
    RequestTimeoutError,
)


def sample_returns():
    raw = (Path(__file__).parents[1] / "fixtures" / "returns.csv").read_bytes()
    return parse_returns_csv(raw, EffectiveSettings()).returns


def test_build_cvar_lp_shapes_and_risk_row():
    returns = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    A_ub, A_eq = build_cvar_lp(returns, alpha=0.05)
    assert A_ub.shape == (3, 6) and A_eq.shape == (1, 6)
    assert A_ub.nnz == 3 * (2 + 2)
    assert A_eq.nnz == 2
    A_risk = add_risk_constraint(A_ub, alpha=0.05, n_obs=3)
    assert A_risk.shape == (4, 6)
    assert A_risk.nnz == A_ub.nnz + 4
    last = A_risk.getrow(3).toarray().ravel()
    np.testing.assert_allclose(last[2], 1.0)
    np.testing.assert_allclose(last[3:], 1 / (0.05 * 3))


def test_solve_min_cvar_sample():
    returns = sample_returns()
    settings = EffectiveSettings()
    w, cvar = solve_min_cvar(returns, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10)
    assert w.shape == (12,)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= -1e-6) and np.all(w <= 0.15 + 1e-6)
    assert cvar == pytest.approx(0.0125567, abs=2e-5)


def test_solve_max_return_sample_binding_caps():
    returns = sample_returns()
    settings = EffectiveSettings()
    w15, c15 = solve_max_return(
        returns, risk_level=0.015, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    assert w15.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w15 >= -1e-6) and np.all(w15 <= 0.15 + 1e-6)
    assert c15 == pytest.approx(0.015, abs=5e-6)
    assert (returns @ w15).mean() * 252 == pytest.approx(0.1672, abs=2e-3)
    _, c20 = solve_max_return(
        returns, risk_level=0.02, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    assert c20 == pytest.approx(0.02, abs=5e-6)


def test_helpers_map_infeasible_and_timeout_statuses():
    returns = sample_returns()
    settings = EffectiveSettings()
    with pytest.raises(InfeasibleMaxWeightError):
        solve_min_cvar(returns, max_weight=0.05, settings=settings, deadline=time.monotonic() + 10)
    with pytest.raises(InfeasibleRiskLevelError) as exc:
        solve_max_return(returns, risk_level=0.0125, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10)
    assert exc.value.code == "infeasible_risk_level"
    with pytest.raises(RequestTimeoutError):
        solve_min_cvar(returns, max_weight=0.15, settings=settings, deadline=time.monotonic() - 1)

    def timeout_solver(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s):
        return LPResult(status=1, x=None, message="Time limit reached")

    with pytest.raises(RequestTimeoutError):
        solve_max_return(
            returns, risk_level=0.015, max_weight=0.15, settings=settings,
            deadline=time.monotonic() + 10, solver=timeout_solver,
        )
