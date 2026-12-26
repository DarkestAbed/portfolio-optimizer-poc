import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app.config import EffectiveSettings
from app.domain.csv_parser import parse_returns_csv
from app.domain.cvar import empirical_cvar
from app.domain.optimizer import (
    LPResult,
    OptimizationOutcome,
    add_risk_constraint,
    build_cvar_lp,
    optimize_portfolio,
    solve_lp,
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
    w, cvar = solve_min_cvar(
        returns, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    assert w.shape == (12,)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= -1e-6) and np.all(w <= 0.15 + 1e-6)
    assert cvar == pytest.approx(0.0125567, abs=2e-5)


def test_solve_max_return_sample_binding_caps():
    returns = sample_returns()
    settings = EffectiveSettings()
    w15, c15 = solve_max_return(
        returns,
        risk_level=0.015,
        max_weight=0.15,
        settings=settings,
        deadline=time.monotonic() + 10,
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
        solve_max_return(
            returns,
            risk_level=0.0125,
            max_weight=0.15,
            settings=settings,
            deadline=time.monotonic() + 10,
        )
    assert exc.value.code == "infeasible_risk_level"
    with pytest.raises(RequestTimeoutError):
        solve_min_cvar(returns, max_weight=0.15, settings=settings, deadline=time.monotonic() - 1)

    def timeout_solver(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s):
        return LPResult(status=1, x=None, message="Time limit reached")

    with pytest.raises(RequestTimeoutError):
        solve_max_return(
            returns,
            risk_level=0.015,
            max_weight=0.15,
            settings=settings,
            deadline=time.monotonic() + 10,
            solver=timeout_solver,
        )


def test_sample_ratio_primary_outcome():
    returns = sample_returns()
    out = optimize_portfolio(
        returns,
        risk_level=1.0,
        max_weight=0.15,
        settings=EffectiveSettings(),
        deadline=time.monotonic() + 10,
    )
    assert isinstance(out, OptimizationOutcome)
    assert out.objective == "cvar_ratio"
    assert out.fallback is None
    assert len(out.weights) == 12
    w = np.asarray(out.weights)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= 0) and np.all(w <= 0.15 + 1e-6)
    assert out.min_cvar == pytest.approx(0.0125567, abs=2e-5)
    assert out.achieved_cvar == pytest.approx(0.01314, abs=2e-4)
    assert out.achieved_cvar == pytest.approx(empirical_cvar(returns, w), abs=1e-9)
    assert out.iterations >= 1 and out.iterations <= 20


def test_cap_binding_ratio_matches_max_return_boundary():
    returns = sample_returns()
    settings = EffectiveSettings()
    deadline = time.monotonic() + 10
    out = optimize_portfolio(
        returns, risk_level=0.013, max_weight=0.15, settings=settings, deadline=deadline
    )
    w_max, cvar_max = solve_max_return(
        returns,
        risk_level=0.013,
        max_weight=0.15,
        settings=settings,
        deadline=time.monotonic() + 10,
    )
    assert out.objective == "cvar_ratio" and out.fallback is None
    assert out.achieved_cvar == pytest.approx(0.013, abs=5e-6)
    np.testing.assert_allclose(out.weights, w_max, atol=1e-4)
    assert out.achieved_cvar == pytest.approx(cvar_max, abs=5e-6)


def test_infeasible_constraints_raise_domain_errors():
    returns = sample_returns()
    settings = EffectiveSettings()
    with pytest.raises(InfeasibleMaxWeightError) as exc:
        optimize_portfolio(returns, 1.0, 0.05, settings, time.monotonic() + 10)
    assert exc.value.code == "infeasible_max_weight"
    with pytest.raises(InfeasibleRiskLevelError) as exc:
        optimize_portfolio(returns, 0.0125, 0.15, settings, time.monotonic() + 10)
    assert exc.value.code == "infeasible_risk_level"
    assert exc.value.context["min_cvar"] == pytest.approx(0.0125567, abs=2e-5)
    assert "0.0125" in exc.value.message


def test_single_asset_feasible_and_infeasible():
    returns = np.array([[0.01], [0.02], [-0.01], [0.03], [-0.02]])
    settings = EffectiveSettings(min_observations=2)
    out = optimize_portfolio(returns, 1.0, 1.0, settings, time.monotonic() + 10)
    assert out.weights == pytest.approx([1.0])
    assert out.objective in {"cvar_ratio", "max_return_cvar_cap", "min_cvar"}
    with pytest.raises(InfeasibleMaxWeightError):
        optimize_portfolio(returns, 1.0, 0.5, settings, time.monotonic() + 10)
    with pytest.raises(InfeasibleRiskLevelError):
        optimize_portfolio(returns, 0.001, 1.0, settings, time.monotonic() + 10)


def test_exact_min_cap_boundary_one_over_n_feasible():
    returns = sample_returns()
    out = optimize_portfolio(
        returns,
        risk_level=1.0,
        max_weight=1 / 12,
        settings=EffectiveSettings(),
        deadline=time.monotonic() + 10,
    )
    np.testing.assert_allclose(out.weights, np.full(12, 1 / 12), atol=1e-6)
    assert out.achieved_cvar <= 1.0 + 1e-6


def test_optimizer_is_deterministic():
    returns = sample_returns()
    settings = EffectiveSettings()
    out1 = optimize_portfolio(returns, 1.0, 0.15, settings, time.monotonic() + 10)
    out2 = optimize_portfolio(returns, 1.0, 0.15, settings, time.monotonic() + 10)
    assert out1.weights == out2.weights
    assert out1.achieved_cvar == out2.achieved_cvar


def test_degenerate_non_negative_returns_fall_back_to_max_return():
    returns = np.tile([0.01, 0.02, 0.005], (60, 1))
    settings = EffectiveSettings()
    out = optimize_portfolio(
        returns,
        risk_level=0.02,
        max_weight=0.4,
        settings=settings,
        deadline=time.monotonic() + 10,
    )
    assert out.fallback is not None
    assert out.fallback.reason == "degenerate_cvar_ratio"
    assert out.fallback.objective == "max_return_cvar_cap"
    assert out.objective == "max_return_cvar_cap"
    assert out.min_cvar <= settings.zero_eps
    w = np.asarray(out.weights)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w <= 0.4 + 1e-6)
    np.testing.assert_allclose(w, [0.4, 0.4, 0.2], atol=1e-6)


def test_max_iterations_falls_back_to_max_return():
    returns = sample_returns()
    settings = replace(EffectiveSettings(), dinkelbach_max_iter=1)
    out = optimize_portfolio(returns, 1.0, 0.15, settings, time.monotonic() + 10)
    assert out.fallback is not None
    assert out.fallback.reason == "max_iterations"
    assert out.fallback.objective == "max_return_cvar_cap"
    assert out.objective == "max_return_cvar_cap"
    assert out.iterations == 1
    w_max, cvar_max = solve_max_return(
        returns,
        risk_level=1.0,
        max_weight=0.15,
        settings=EffectiveSettings(),
        deadline=time.monotonic() + 10,
    )
    np.testing.assert_allclose(out.weights, w_max, atol=1e-5)
    assert out.achieved_cvar == pytest.approx(cvar_max, abs=1e-6)


def test_dinkelbach_solver_error_falls_back_to_max_return():
    returns = sample_returns()
    settings = EffectiveSettings()
    calls = {"n": 0}

    def fail_third(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s):
        calls["n"] += 1
        if calls["n"] == 3:
            return LPResult(status=4, x=None, message="injected solver error")
        return solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s)

    out = optimize_portfolio(returns, 1.0, 0.15, settings, time.monotonic() + 10, solver=fail_third)
    assert out.fallback is not None
    assert out.fallback.reason == "solver_error"
    assert out.fallback.objective == "max_return_cvar_cap"
    assert out.objective == "max_return_cvar_cap"
    w_max, cvar_max = solve_max_return(
        returns,
        risk_level=1.0,
        max_weight=0.15,
        settings=settings,
        deadline=time.monotonic() + 10,
    )
    np.testing.assert_allclose(out.weights, w_max, atol=1e-5)
    assert out.achieved_cvar == pytest.approx(cvar_max, abs=1e-6)


def test_max_return_failure_falls_back_to_min_cvar_seed():
    returns = sample_returns()
    settings = EffectiveSettings()
    calls = {"n": 0}

    def fail_after_min(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s):
        calls["n"] += 1
        if calls["n"] == 1:
            return solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s)
        return LPResult(status=4, x=None, message="injected solver error")

    out = optimize_portfolio(
        returns, 1.0, 0.15, settings, time.monotonic() + 10, solver=fail_after_min
    )
    assert out.fallback is not None
    assert out.fallback.reason == "min_cvar_seed"
    assert out.fallback.objective == "min_cvar"
    assert out.objective == "min_cvar"
    w_min, min_cvar = solve_min_cvar(
        returns, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    np.testing.assert_allclose(out.weights, w_min, atol=1e-6)
    assert out.achieved_cvar == pytest.approx(min_cvar, abs=1e-6)
