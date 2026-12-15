"""Checks independent of the licensed market data."""
import numpy as np
import pandas as pd
import pytest

from network_momentum.extension_alternatives import knn_graph, knn_features
from network_momentum.extension_direction_placebo import restricted_permutation
from network_momentum.extension_joint_inference import (
    FAMILY, matched_effects, paired_statistics, simultaneous_bands,
)
from network_momentum.extension_inference import paired_returns
from network_momentum.extension_supplement import aggregate_metrics, return_bridge


def test_knn_symmetric_union_stable_ties_and_no_loops():
    d = np.array([[0, 1, 1], [1, 0, 2], [1, 2, 0]], float)
    np.testing.assert_array_equal(knn_graph(d, 1), [[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(knn_graph(d, 8), 1 - np.eye(3))
    with pytest.raises(ValueError):
        knn_graph(d, 0)


def test_knn_prefix_and_rolling_distances_equal_direct_construction():
    dates = pd.date_range("2020-01-01", periods=9)
    idx = pd.MultiIndex.from_product([dates, list("ABCD")], names=["date", "asset"])
    data = np.random.default_rng(4).normal(size=(9, 4, 2))
    u = pd.DataFrame(data.reshape(-1, 2), index=idx, columns=["a", "b"])
    actual = knn_features(u, idx[12:], (2, 4), 1)
    prefix = knn_features(u.iloc[:-8], idx[12:-8], (2, 4), 1)
    pd.testing.assert_frame_equal(actual.iloc[:-8], prefix)
    for t in range(3, len(data)):
        a = np.zeros((4, 4))
        for w in [2, 4]:
            x = data[t-w+1:t+1].transpose(1, 0, 2).reshape(4, -1)
            d = ((x[:, None] - x[None])**2).sum(axis=2)
            np.fill_diagonal(d, np.inf)
            direct = np.eye(4)[np.argmin(d, axis=1)]
            a += np.maximum(direct, direct.T)
        deg = a.sum(axis=1)
        z = a / np.sqrt(np.outer(deg, deg))
        np.testing.assert_allclose(actual.loc[dates[t]], z @ data[t])


def test_permutation_preserves_sign_counts_and_has_no_future_dependency():
    present = np.array([[1, 1, 1, 0], [1, 0, 1, 1], [0, 0, 0, 1]], dtype=bool)
    p = np.array([1, 2, 3, 0])
    donor = restricted_permutation(p, present)
    np.testing.assert_array_equal(donor, [1, 2, 0, 4, 5, 3, 6])
    np.testing.assert_array_equal(donor[:3], restricted_permutation(p, present[:1]))
    np.testing.assert_array_equal(restricted_permutation(np.arange(4), present), np.arange(7))
    with pytest.raises(ValueError):
        restricted_permutation([0, 0, 1, 3], present)


def test_joint_resampling_reproduces_original_paired_engine_and_costs():
    dates = pd.bdate_range("2023-01-02", periods=151)
    rng = np.random.default_rng(2026)
    books = [pd.DataFrame({"gross_return": rng.normal(size=len(dates)) * .01,
                           "turnover": rng.uniform(size=len(dates))}, index=dates) for _ in range(2)]
    blocks = ["2023-2025"]
    for metric, fee, n, x in paired_statistics(books, blocks, 20, costs=(0, 1, 5)):
        net = [d.gross_return - d.turnover * (1e-4 * fee) for d in books]
        ref = next(row for row in paired_returns(*net, blocks) if row["metric"] == metric)
        delta = x[:, 0] - x[:, 1]
        assert n == len(dates)
        np.testing.assert_allclose([delta[0], *np.quantile(delta[1:], [.025, .975])],
                                   [ref["estimate"], ref["lo95"], ref["hi95"]], atol=1e-11)
    with pytest.raises(ValueError):
        list(paired_statistics([books[0], books[1].iloc[1:]], blocks, 20))


def test_seed_average_is_average_of_paired_effects_and_uses_one_ols():
    keys = [("stochastic", 42), ("ols", 7), ("stochastic", 7), ("stochastic", 2026)]
    stats = np.array([[3., 1., 2., 0.], [10., 4., 8., 6.]])
    x = matched_effects(stats, keys, ("stochastic", "ols"))
    np.testing.assert_allclose(x, [[1., 2., -1.], [4., 6., 2.]])
    with pytest.raises(ValueError):
        matched_effects(stats[:, :-1], keys[:-1], ("stochastic", "ols"))


def test_family_identifies_ten_comparisons_and_shared_critical_value():
    assert len(set(FAMILY)) == 10
    data = np.random.default_rng(42).normal(size=(250, 10))
    bands = simultaneous_bands(data)
    center = data[0]
    scale = data[1:].std(axis=0, ddof=1)
    z = ((data[1:] - center) / scale)
    np.testing.assert_allclose((bands[:, 1] - center) / scale,
                               np.quantile(abs(z).max(axis=1), .95))


def test_return_bridge_accounts_for_cost_only_once():
    common = dict(stage="holdout", inputs="ensemble16", cost_bps=1, cost_type="rebalance")
    rows = pd.DataFrame([
        dict(**common, model="ols", seed=7, net_sharpe=.2, annual_mean=.01, annual_cost_drag=.03),
        dict(**common, model="xgb", seed=7, net_sharpe=.3, annual_mean=.04, annual_cost_drag=.01),
        dict(**common, model="xgb", seed=42, net_sharpe=.6, annual_mean=.06, annual_cost_drag=.01),
    ])
    row = return_bridge(aggregate_metrics(rows)).iloc[0]
    np.testing.assert_allclose([row.delta_net_return, row.cost_saving, row.delta_gross_return,
                                row.delta_sharpe], [.04, .02, .02, .25])
