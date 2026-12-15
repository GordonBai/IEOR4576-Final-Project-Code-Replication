"""Comparable sign-rule portfolios for the presentation supplement.

Keep the original release read-only. Replay every candidate on the original
market clock and compare archived books where they exist. Save new daily
ledgers locally and publish only portable summaries.
"""

from __future__ import annotations

from itertools import product
import json

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_evaluation import (
    STAGES, Candidate, forecast_summary, portfolio_summary, price_inputs, score_days,
)
from .extension_implementation import active_rolls, roll_ledger
from .extension_ledger import evaluate_prepared, prepare_ledger_market
from .extension_models import _checksum
from .paths import CONFIG_DIR, EXTENSION_DIR, REPORT_DIR

SPEC = json.loads((CONFIG_DIR / "supplement.json").read_text())
ROOT = EXTENSION_DIR / "supplement"
REPORT = REPORT_DIR / "extension/supplement"
TABLES = REPORT / "tables"
SEEDS = tuple(SPEC["seeds"])
CORE = tuple(product(SPEC["base_models"], SPEC["base_inputs"]))
DESIGNS = CORE + tuple((m, x) for m, xs in SPEC["extra_controls"].items() for x in xs)
COSTS = tuple(SPEC["cost_bps"])
LONG = ("long", "eligible")


def candidate_keys():
    for model, features in DESIGNS:
        for seed in SEEDS[:1] if model == "ols" else SEEDS:
            yield Candidate("original", model, features, seed)


def experiment_root(stage, candidate):
    new = (candidate.features == "knn16" or candidate.model == "mlp" or
           (stage != "history" and candidate.model in ("rf", "ft")))
    return ROOT if new else EXTENSION_DIR


def prediction_paths(stage, c):
    folder = experiment_root(stage, c) / "predictions" / c.location
    return [folder / f"{block}.parquet" for block in STAGES[stage]]


def load_verified(stage, c):
    frames = []
    for p in prediction_paths(stage, c):
        # Script 07 saves the deterministic own-only benchmark without a
        # sidecar. Its full daily P&L is checked against the archived ledger.
        if c.features != "own8":
            meta = json.loads(p.with_suffix(".json").read_text())
            if meta.get("forecast_sha256") != _checksum(p):
                raise ValueError(f"Invalid prediction checksum: {p}")
        frames.append(pd.read_parquet(p, columns=["forecast"]).forecast)
    combined = pd.concat(frames).sort_index()
    if not combined.index.is_unique or not np.isfinite(combined.values).all():
        raise ValueError(f"Invalid predictions: {c}")
    return combined


def stage_calendar(stage):
    blocks = STAGES[stage]
    return BLOCKS[blocks[0]][0], BLOCKS[blocks[-1]][1]


def summary_by_seed(stage, c, ledger, forecast=None):
    key = dict(stage=stage, model=c.model, inputs=c.features, seed=c.seed)
    score = {} if forecast is None else forecast_summary(forecast)
    exposures = dict(average_signed_exposure=ledger.signed_exposure.mean(),
                     average_long_exposure=ledger.long_exposure.mean(),
                     average_short_exposure=ledger.short_exposure.mean())
    for cost_type in ("rebalance", "including_rolls"):
        book = ledger if cost_type == "rebalance" else ledger.assign(
            turnover=ledger.turnover + ledger.roll_increment)
        for cost in COSTS:
            yield {**key, "cost_type": cost_type, "cost_bps": cost,
                   **score, **exposures, **portfolio_summary(book, cost)}


def by_year(stage, c, ledger):
    for year, sub in ledger.groupby(ledger.index.year):
        yield dict(stage=stage, model=c.model, inputs=c.features, seed=c.seed, year=year,
                   first_date=sub.index.min().date(), last_date=sub.index.max().date(),
                   **portfolio_summary(sub, 1))


def run_stage(stage, *, partial=False):
    returns, prices, daily = price_inputs()
    start, end = stage_calendar(stage)
    end = min(returns.index.max(), pd.Timestamp(end))
    target = ((returns.loc[:end].shift(-1) / daily.loc[:end])
              .rename_axis(index="date", columns="asset").stack(future_stack=True))
    support = pd.concat([
        pd.read_parquet(EXTENSION_DIR / "mechanism/original" / f"{b}.parquet",
                        columns=["high_divergence"]) for b in STAGES[stage]
    ]).sort_index().high_divergence
    target = target.reindex(support.index)
    market = prepare_ledger_market(returns, daily * np.sqrt(252), prices_wide=prices)
    rolls = active_rolls()
    metrics, years, attribution = [], [], []
    for c in [*candidate_keys(), Candidate("original", *LONG, 7)]:
        is_long = c.model == "long"
        if is_long:
            signal = pd.Series(1.0, index=support.index)
        else:
            if partial and c.features != "own8" and not all(
                p.with_suffix(".json").is_file() for p in prediction_paths(stage, c)
            ):
                continue
            signal = load_verified(stage, c)
        if not signal.index.equals(support.index):
            raise ValueError(f"Sample changed at {stage} {c}")
        scores = None if is_long else score_days(signal, target, support)
        out = ROOT / "evaluation" / stage / c.location
        if scores is not None:
            save_frame(scores, out / "scores.parquet")
        ledger, detail = evaluate_prepared(
            signal, market, start=start, end=end, execution_delay=1, liquidate_at_end=True,
            include_asset_details=True)
        old = EXTENSION_DIR / "evaluation" / stage / c.location / "sign/next_close/ledger.parquet"
        if experiment_root(stage, c) == EXTENSION_DIR and not is_long:
            before = pd.read_parquet(old)
            pd.testing.assert_frame_equal(ledger, before, atol=1e-12, rtol=1e-12)
        signed = detail.weight_at_start
        ledger["signed_exposure"] = signed.groupby(level="date").sum()
        ledger["long_exposure"] = signed.clip(lower=0).groupby(level="date").sum()
        ledger["short_exposure"] = -signed.clip(upper=0).groupby(level="date").sum()
        np.testing.assert_allclose(
            ledger.long_exposure + ledger.short_exposure, ledger.gross_exposure, atol=1e-12)
        ledger["roll_increment"] = roll_ledger(ledger, detail, rolls).roll_increment
        save_frame(ledger, out / "sign/next_close/ledger.parquet")
        metrics.extend(summary_by_seed(stage, c, ledger, scores))
        years.extend(by_year(stage, c, ledger))
        if c.features == "ensemble16" and c.model == "ols":
            at_close = evaluate_prepared(signal, market, start=start, end=end, execution_delay=0,
                                         liquidate_at_end=True)
            for name, frame, fee in [("signal_close", at_close, 0), ("next_close", ledger, 0),
                                     ("next_close", ledger, 1)]:
                attribution.append(dict(stage=stage, execution=name, cost_bps=fee,
                                        **portfolio_summary(frame, fee)))
        print(f"Replayed {stage} {c.location}", flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(years), pd.DataFrame(attribution)


def aggregate_metrics(metrics):
    """Mean of seed-specific statistics, never a pooled investment strategy."""
    keys = ["stage", "model", "inputs", "cost_type", "cost_bps"]
    grouped = metrics.groupby(keys, sort=False)
    mean = grouped.mean(numeric_only=True).drop(columns="seed")
    mean["seeds"] = grouped.seed.nunique()
    mean["sr_min"] = grouped.net_sharpe.min()
    mean["sr_max"] = grouped.net_sharpe.max()
    return mean.reset_index()


def return_bridge(aggregate):
    """Decompose net arithmetic return gaps, without treating Sharpe as additive."""
    index = ["stage", "inputs", "cost_type", "cost_bps"]
    ols = aggregate[aggregate.model == "ols"].set_index(index)
    others = aggregate[aggregate.model.isin(["xgb", "rf", "ft", "mlp"])]
    out = others.merge(ols[["annual_mean", "annual_cost_drag", "net_sharpe"]], on=index,
                       suffixes=("", "_ols"), validate="many_to_one")
    gap = out.annual_mean - out.annual_mean_ols
    fee = out.annual_cost_drag_ols - out.annual_cost_drag
    return out[[*index, "model"]].assign(delta_net_return=gap, delta_gross_return=gap-fee,
                                         cost_saving=fee, delta_sharpe=out.net_sharpe -
                                         out.net_sharpe_ols)


def evaluate_all(*, partial=False):
    destination = ROOT / "preview" if partial else TABLES
    parts = []
    for stage in STAGES:
        parts.append(run_stage(stage, partial=partial))
        scores, years, bridge = [pd.concat(items, ignore_index=True) for items in zip(*parts)]
        mean = aggregate_metrics(scores)
        if partial or stage == list(STAGES)[-1]:
            for name, frame in [("costs_by_seed", scores), ("costs", mean),
                                ("annual_stability", years), ("execution_bridge", bridge),
                                ("attribution", return_bridge(mean))]:
                save_frame(frame, destination / f"{name}.csv")
            headline = mean.loc[(mean.cost_bps == 1) & (mean.cost_type == "rebalance")]
            save_frame(headline, destination / "model_grid.csv")
