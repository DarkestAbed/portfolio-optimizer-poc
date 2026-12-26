import numpy as np
import pytest

from app.domain.cvar import empirical_cvar, post_check_weights
from app.errors import SolverFailureError


def test_empirical_cvar_fractional_and_integer_tail_hand_computed():
    returns = np.array([[0.01], [0.02], [-0.01], [-0.03], [-0.02]])
    weights = np.array([1.0])
    assert empirical_cvar(returns, weights, alpha=0.4) == pytest.approx(0.025)
    assert empirical_cvar(returns, weights, alpha=0.3) == pytest.approx((0.03 + 0.5 * 0.02) / 1.5)
    assert empirical_cvar(returns, weights, alpha=0.05) == pytest.approx(0.03)


def test_empirical_cvar_uses_portfolio_weights():
    returns = np.array([[-0.02, 0.0], [-0.01, 0.0], [0.01, 0.0], [0.02, 0.0], [0.0, 0.0]])
    weights = np.array([0.5, 0.5])
    assert empirical_cvar(returns, weights, alpha=0.4) == pytest.approx(0.0075)


def test_post_check_passes_valid_weights_and_reports_cvar():
    returns = np.array([[-0.02, 0.0], [-0.01, 0.0], [0.01, 0.0], [0.02, 0.0]])
    w, cvar = post_check_weights(
        returns, np.array([0.5, 0.5]), risk_level=0.02, max_weight=0.6, alpha=0.5
    )
    np.testing.assert_allclose(w, [0.5, 0.5])
    assert cvar == pytest.approx(0.0075)


def test_post_check_clamps_tiny_negative_and_renormalizes():
    returns = np.array([[-0.02, 0.0], [0.01, 0.0], [0.02, 0.0]])
    w, _ = post_check_weights(
        returns, np.array([-5e-10, 1.0 + 5e-10]), risk_level=1.0, max_weight=1.0
    )
    assert w[0] == 0.0
    assert w.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad_w",
    [
        [0.5, 0.6],
        [0.5, 0.5 + 2e-5],
        [-1e-4, 1.0 + 1e-4],
        [np.nan, 1.0],
    ],
)
def test_post_check_rejects_invalid_weights(bad_w):
    returns = np.array([[-0.02, 0.0], [0.01, 0.0]])
    with pytest.raises(SolverFailureError):
        post_check_weights(returns, np.array(bad_w), risk_level=1.0, max_weight=0.6)


def test_post_check_rejects_cvar_violation():
    returns = np.array([[-0.05, 0.0], [-0.04, 0.0], [0.01, 0.0], [0.02, 0.0]])
    with pytest.raises(SolverFailureError):
        post_check_weights(returns, np.array([1.0, 0.0]), risk_level=0.03, max_weight=1.0)
