"""Check the published experiment tables using a clean checkout, without market data."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "report/extension/supplement/tables"
INPUTS = ("ensemble16", "separate48")
SEEDS = (7, 42, 2026)
STAGES = {"history": (312841, 5984), "holdout": (40964, 781), "coverage": (6462, 214)}


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def test_recent_validation_and_frozen_fits():
    trials, runs = table("recent_validation"), table("recent_runs")
    assert len(trials) == 48 and len(runs) == 24
    assert runs.fit_cutoff.eq("2023-01-01").all()
    assert runs.fit_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert runs.forecast_sha256.str.fullmatch("[0-9a-f]{64}").all()
    for model, inputs in product(("rf", "ft"), INPUTS):
        subset = trials[(trials.model == model) & (trials.inputs == inputs)]
        assert sorted(subset.candidate) == list(range(1, 13))
        assert subset.parameters.nunique() == 12 and subset.selected.sum() == 1
        best = subset.loc[subset.validation_mse.idxmin()]
        assert best.selected
        group = runs[(runs.model == model) & (runs.inputs == inputs)]
        assert group.selected_candidate.eq(best.candidate).all()
        assert group.groupby("seed").fit_sha256.nunique().eq(1).all()
        for block, size in (("2023-2025", 42264), ("2026", 6682)):
            f = group[group.block == block]
            assert sorted(f.seed) == list(SEEDS)
            assert f.forecast_rows.eq(size).all()


def test_full_grid_agrees_with_individual_runs_and_talk_snapshot():
    grid, all_seeds = table("model_grid"), table("costs_by_seed")
    raw = all_seeds.query("cost_bps == 1 and cost_type == 'rebalance'")
    keys = ["stage", "model", "inputs"]
    assert not grid.duplicated(keys).any() and not raw.duplicated(keys + ["seed"]).any()
    assert set(grid.stage) == STAGES.keys()
    indexed = grid.set_index(keys)
    metrics = ["n_labels", "mse", "net_sharpe", "max_drawdown", "daily_turnover"]
    for stage, (labels, days) in STAGES.items():
        for model, inputs in product(("ols", "xgb", "rf", "ft"), INPUTS):
            record = indexed.loc[stage, model, inputs]
            detail = raw[(raw.stage == stage) & (raw.model == model) & (raw.inputs == inputs)]
            assert sorted(detail.seed) == ([7] if model == "ols" else list(SEEDS))
            assert detail.n_labels.eq(labels).all() and detail.trading_days.eq(days).all()
            assert record.seeds == len(detail)
            np.testing.assert_allclose(record[metrics].astype(float), detail[metrics].mean())
            np.testing.assert_allclose(
                [record.sr_min, record.sr_max], [detail.net_sharpe.min(), detail.net_sharpe.max()]
            )
    talk = table("talk_model_grid").set_index(keys)
    np.testing.assert_allclose(indexed.loc[talk.index, metrics], talk[metrics], atol=1e-10)


def test_paired_contrasts_reproduce_headline_differences():
    grid = table("model_grid").set_index(["stage", "model", "inputs"])
    intervals = table("paired_intervals")
    selected = intervals[intervals.family_lo95.notna()]
    assert len(selected) == 3 * 3 * 10
    for (stage, metric), group in selected.groupby(["stage", "metric"]):
        assert stage in STAGES and len(group) == 10
        assert group.block_length.eq(20).all()
        assert not group.duplicated(["left", "right"]).any()
        field = metric.removeprefix("delta_")
        for pair in group.itertuples():
            left = grid.loc[(stage, *pair.left.split("/")), field]
            right = grid.loc[(stage, *pair.right.split("/")), field]
            np.testing.assert_allclose(pair.estimate, left - right, atol=1e-10)
            assert pair.family_lo95 <= pair.estimate <= pair.family_hi95


def test_recent_books_match_settlement_stress_baselines():
    raw = table("costs_by_seed").query("cost_bps == 1 and cost_type == 'rebalance'")
    scores = raw.set_index(["stage", "model", "inputs", "seed"])
    exposure = table("daily_settlement_exposure")
    assert len(exposure) == 45 and exposure.ledger_verified.all()
    bounds = table("daily_settlement_bounds")
    for stage, model, features in product(("holdout", "coverage"), ("rf", "ft"), INPUTS):
        subset = bounds[
            (bounds.stage == stage)
            & (bounds.left_model == model)
            & (bounds.left_inputs == features)
            & (bounds.right_model == "ols")
        ]
        assert sorted(subset.left_seed) == sorted(SEEDS * 2)
        assert set(subset.scope) == {"all", "over_30d"}
        for row in subset.itertuples():
            left = scores.loc[(stage, model, features, row.left_seed), "net_sharpe"]
            right = scores.loc[(stage, "ols", features, 7), "net_sharpe"]
            np.testing.assert_allclose(row.sharpe_gap, left - right, atol=1e-10)
            assert row.sharpe_min <= row.sharpe_gap + row.sharpe_tolerance
            assert row.sharpe_max >= row.sharpe_gap - row.sharpe_tolerance
