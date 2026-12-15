"""Reassign XGBoost directions while preserving the daily long/short counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import save_frame
from .extension_evaluation import Candidate, portfolio_summary, price_inputs
from .extension_ledger import evaluate_prepared, prepare_ledger_market
from .extension_supplement import ROOT, TABLES, SEEDS, load_verified, stage_calendar

N_DRAWS = 499
SEED = 4576


def restricted_permutation(permutation, eligible):
    """Delete ineligible nodes from each cycle, retaining bijections each date.

    This decision uses a single random permutation fixed across dates. It
    never uses future eligibility, future forecasts or market outcomes.
    """
    perm = np.asarray(permutation, dtype=int)
    allowed = np.asarray(eligible, dtype=bool)
    if allowed.ndim != 2 or allowed.shape[1] != len(perm):
        raise ValueError("Mismatched permutation and eligibility")
    if not np.array_equal(np.sort(perm), np.arange(len(perm))):
        raise ValueError("Expected a permutation")
    days, columns = np.where(allowed)
    source = perm[columns]
    while True:
        skip = ~allowed[days, source]
        if not skip.any():
            break
        source[skip] = perm[source[skip]]
    # Position in the compact date-major forecast vector.
    ranks = np.cumsum(allowed, axis=1) - 1
    starts = np.cumsum(allowed.sum(axis=1)) - allowed.sum(axis=1)
    return starts[days] + ranks[days, source]


def run_placebo():
    """A descriptive reference distribution, not an exchangeability test."""
    returns, prices, vol = price_inputs()
    market = prepare_ledger_market(returns, vol * np.sqrt(252), prices_wide=prices)
    start, end = stage_calendar("holdout")
    signals = [load_verified("holdout", Candidate("original", "xgb", "ensemble16", s))
               for s in SEEDS]
    support = signals[0].index
    if not all(s.index.equals(support) for s in signals) or not support.is_monotonic_increasing:
        raise ValueError("Expected a common, ordered set of forecasts")
    mask = signals[0].unstack().reindex(columns=sorted(market.assets)).notna().to_numpy()
    values = np.stack([np.sign(s.to_numpy()) for s in signals])
    rows = []
    rng = np.random.default_rng(SEED)
    path = ROOT / "placebo/sign_reassignment.csv"
    for draw in range(N_DRAWS + 1):
        permutation = np.arange(mask.shape[1]) if not draw else rng.permutation(mask.shape[1])
        mapping = restricted_permutation(permutation, mask)
        for seed, v in zip(SEEDS, values):
            reassigned = pd.Series(v[mapping], index=support)
            book = evaluate_prepared(reassigned, market, start=start, end=end,
                                     execution_delay=1, liquidate_at_end=True)
            if draw == 0:
                old = pd.read_parquet(ROOT / "turnover" / f"xgb_seed_{seed}.parquet")
                pd.testing.assert_frame_equal(book, old.loc[:, book.columns], atol=1e-12, rtol=1e-12)
            gross = portfolio_summary(book, 0)
            net = portfolio_summary(book, 1)
            rows.append(dict(draw=draw, seed=seed, change_fraction=(v[mapping] != v).mean(),
                             gross_sharpe=gross["net_sharpe"], gross_mean=gross["annual_mean"],
                             turnover=net["daily_turnover"], net_sharpe=net["net_sharpe"],
                             net_mean=net["annual_mean"]))
        if draw % 50 == 0 or draw == N_DRAWS:
            save_frame(pd.DataFrame(rows), path)
            print(f"Direction reassignment: {draw}/{N_DRAWS}", flush=True)
    draws = pd.DataFrame(rows).groupby("draw").mean().drop(columns="seed")
    summary = []
    for metric, col in draws.items():
        ref = col.iloc[1:]
        summary.append(dict(metric=metric, observed=col.iloc[0], draws=len(ref),
                            reference_mean=ref.mean(), p025=ref.quantile(0.025),
                            median=ref.median(), p975=ref.quantile(0.975),
                            share_at_least_observed=(ref >= col.iloc[0]).mean()))
    save_frame(draws.reset_index(), TABLES / "direction_draws.csv")
    save_frame(pd.DataFrame(summary), TABLES / "direction_placebo.csv")
