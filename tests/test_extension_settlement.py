import numpy as np
import pytest

from network_momentum.extension_settlement import paired_mark_bounds


def _direct_gap(daily, weights, shock):
    adjusted = daily.copy()
    adjusted[-1] += shock @ weights
    ratios = np.sqrt(252) * adjusted.mean(axis=0) / adjusted.std(axis=0, ddof=1)
    return ratios[0] - ratios[1]


def test_common_shocks_have_attainable_sharpe_and_exact_mean_bounds():
    rng = np.random.default_rng(4576)
    returns = rng.normal(0, 0.005, (120, 2))
    weights = np.array([[0.1, 0.13], [-0.28, -0.1], [0.07, 0], [0, -0.05]])
    bounds, low, high = paired_mark_bounds(returns, weights)
    for shock, key in [(low, "sharpe_min"), (high, "sharpe_max")]:
        assert np.abs(shock).max() <= 0.10 + 1e-15
        assert _direct_gap(returns, weights, shock) == pytest.approx(bounds[key])
    # Enumerate the corners for the linear endpoint, then test interior
    # shocks as well for the nonlinear, two-portfolio Sharpe difference.
    corners = np.array(list(np.ndindex((2,) * len(weights)))) * 0.2 - 0.1
    diff = returns[:, 0] - returns[:, 1]
    means = 252 / len(returns) * (diff.sum() + corners @ (weights[:, 0] - weights[:, 1]))
    assert bounds["mean_min"] == pytest.approx(means.min())
    assert bounds["mean_max"] == pytest.approx(means.max())
    for shock in np.vstack([corners, rng.uniform(-0.1, 0.1, (250, len(weights)))]):
        gap = _direct_gap(returns, weights, shock)
        assert bounds["sharpe_min"] - bounds["sharpe_tolerance"] <= gap
        assert gap <= bounds["sharpe_max"] + bounds["sharpe_tolerance"]


def test_interior_sharpe_extremum_and_opposite_signs():
    # The two marginal extrema occur strictly inside the scenario rectangle.
    series = np.array([0.01, 0.02, -0.01, 0.0])
    returns = np.column_stack([series, -series])
    weights = np.eye(2)
    bounds, _, high = paired_mark_bounds(returns, weights)
    optimum = np.array([0.03, -0.03])
    assert _direct_gap(returns, weights, optimum) == pytest.approx(
        bounds["sharpe_max"], abs=bounds["sharpe_tolerance"]
    )
    np.testing.assert_allclose(high, optimum, atol=2e-4)


def test_no_missing_positions_and_single_common_family():
    returns = np.array([[0.01, 0.01], [-0.01, -0.01], [0.002, 0.002]])
    for weights in (np.empty((0, 2)), np.array([[0.015, 0.015]])):
        bounds, low, high = paired_mark_bounds(returns, weights)
        assert len(low) == len(high) == len(weights)
        assert bounds["mean_min"] == bounds["mean_max"] == 0
        assert bounds["sharpe_min"] == bounds["sharpe_max"] == 0
    with pytest.raises(ValueError, match="Nonconstant"):
        paired_mark_bounds(np.ones((4, 2)), np.empty((0, 2)))
