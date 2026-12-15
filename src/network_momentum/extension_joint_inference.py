"""Paired inference on average seed-specific performance, conditional on fitted books."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import save_frame
from .extension_evaluation import STAGES, Candidate
from .extension_inference import _folds, block_sums
from .extension_supplement import (
    COSTS, DESIGNS, LONG, ROOT, SEEDS, SPEC, TABLES, candidate_keys,
)

BOOT = SPEC["bootstrap"]
REF = BOOT["reference_length"]
E, S, M = "ensemble16", "separate48", "mean16"
# The 2 x 4 presentation grid supplies 4 representation and 6 predictor comparisons.
FAMILY = [((m, S), (m, E)) for m in SPEC["base_models"]] + [
    ((m, x), ("ols", x)) for m in ("xgb", "rf", "ft") for x in (E, S)
]
AUX = [
    ((model, left), (model, right))
    for model in ("ols", "xgb")
    for left, right in ((S, M), (M, E))
] + [
    (("ols", "knn16"), ("ols", E)),
    (("ols", E), ("ols", "own8")),
    (("mlp", S), ("mlp", E)),
    (("mlp", E), ("ols", E)),
    (("mlp", S), ("ols", S)),
    (("xgb", E), ("xgb", S)),
]
LONG_PAIRS = [((m, x), LONG) for m, x in DESIGNS if x in (E, S)]


def simultaneous_bands(effects):
    """Centered max-|t| bootstrap bands for a finite family of paired contrasts."""
    matrix = np.asarray(effects)
    if matrix.ndim != 2 or len(matrix) < 3 or not np.isfinite(matrix).all():
        raise ValueError("A complete vector of contrasts is required for every draw")
    scale = matrix[1:].std(axis=0, ddof=1)
    if (scale <= 0).any():
        raise ValueError("Degenerate bootstrap contrast")
    radius = np.quantile(np.max(np.abs((matrix[1:] - matrix[0]) / scale), axis=1), .95)
    return np.stack([matrix[0] - radius * scale, matrix[0] + radius * scale], axis=1)


def paired_statistics(frames, blocks, length, *, costs=(1,), scoring=False):
    """Return arrays of shape (draws+1, strategies), including point estimates first."""
    frames = list(frames)
    dates = frames[0].index
    if not dates.is_unique or not dates.is_monotonic_increasing or any(
        not df.index.equals(dates) for df in frames
    ):
        raise ValueError("All portfolio/forecast rows must have the same ordered dates")
    options = dict(strata=_folds(dates, blocks), length=length, draws=BOOT["draws"],
                   seed=BOOT["seed"])
    if scoring:
        if not all(df["count"].equals(frames[0]["count"]) for df in frames):
            raise ValueError("Daily label support differs")
        moments = np.column_stack([frames[0]["count"], *[df.sse for df in frames]])
        res = block_sums(moments, **options)
        yield "delta_mse", np.nan, int(res[0, 0]), res[:, 1:] / res[:, :1]
        return
    gross = np.column_stack([d.gross_return for d in frames])
    fees = 1e-4 * np.column_stack([d.turnover for d in frames])
    n = len(dates)
    moments = np.hstack([gross, fees, gross**2, fees**2, gross * fees])
    g, f, gg, ff, gf = np.split(block_sums(moments, **options), 5, axis=1)
    for cost in costs:
        s = g - cost * f
        ss = gg + cost**2 * ff - 2 * cost * gf
        var = (ss - s**2 / n) / (n - 1)
        if (var <= 0).any():
            raise ArithmeticError("Degenerate daily return distribution")
        yield "delta_net_sharpe", cost, n, np.sqrt(252) * s / n / np.sqrt(var)
        yield "delta_annual_mean", cost, n, 252 * s / n


def matched_effects(statistics, keys, pair):
    """Pair stochastic learners by seed. A deterministic benchmark is reused, not resampled."""
    groups = [{seed: i for i, (name, seed) in enumerate(keys) if name == label} for label in pair]
    count = max(map(len, groups))
    if not count or any(len(g) not in (1, len(SEEDS)) for g in groups):
        raise ValueError(f"Incomplete seed panel for {pair}")
    seeds = SEEDS if count > 1 else SEEDS[:1]
    cols = [[g[s if len(g) > 1 else 7] for s in seeds] for g in groups]
    return statistics[:, cols[0]] - statistics[:, cols[1]]


def _interval(values):
    low, high = np.quantile(values[1:], [.025, .975])
    return dict(estimate=values[0], lo95=low, hi95=high)


def _records(sets, stage, group, pairs, *, scoring=False, scope="rebalance", full_family=False):
    rows = []
    individual = []
    for length in BOOT["block_lengths"]:
        if scope == "including_rolls" and length != REF:
            continue
        costs = COSTS if length == REF and scope == "rebalance" else (1,)
        for metric, cost, n, statistics in paired_statistics(
            sets.values(), STAGES[stage], length, costs=costs, scoring=scoring
        ):
            local, family = [], []
            for pair in pairs:
                effects = matched_effects(statistics, list(sets), pair)
                row = dict(stage=stage, sample=group, left="/".join(pair[0]),
                           right="/".join(pair[1]), metric=metric, cost_bps=cost,
                           cost_type="forecast" if scoring else scope,
                           n=n, block_length=length, seed_count=effects.shape[1])
                average = effects.mean(axis=1)
                local.append({**row, **_interval(average)})
                if full_family and pair in FAMILY:
                    family.append(average)
                if length == REF and (scoring or cost == 1) and scope == "rebalance":
                    for seed, effect in zip(SEEDS, effects.T):
                        individual.append(dict(**row, seed=seed, **_interval(effect)))
            if full_family and length == REF and (scoring or cost == 1) and scope == "rebalance":
                if list(pairs[:len(FAMILY)]) != FAMILY or len(family) != 10:
                    raise ValueError("Incomplete ten-comparison family")
                for row, (lo, hi) in zip(local[:len(FAMILY)], simultaneous_bands(np.stack(family, axis=1))):
                    row.update(family_lo95=lo, family_hi95=hi)
            rows.extend(local)
    return rows, individual


def _grid(stage):
    forecasts, ledgers, rolls = {}, {}, {}
    for c in [*candidate_keys(), Candidate("original", *LONG, 7)]:
        path = ROOT / "evaluation" / stage / c.location
        key = ((c.model, c.features), c.seed)
        if c.model != "long":
            forecasts[key] = pd.read_parquet(path / "scores.parquet", columns=["count", "sse"])
        ledger = pd.read_parquet(path / "sign/next_close/ledger.parquet")
        ledgers[key] = ledger
        rolls[key] = ledger.assign(turnover=ledger.turnover + ledger.roll_increment)
    yield _records(forecasts, stage, "grid", FAMILY + AUX, scoring=True, full_family=True)
    yield _records(ledgers, stage, "grid", FAMILY + AUX + LONG_PAIRS, full_family=True)
    yield _records(rolls, stage, "grid", FAMILY + AUX + LONG_PAIRS, scope="including_rolls")


def turnover_inference():
    """Contrast the same XGBoost seeds with the pre-calibrated and descriptive rules."""
    for sample, xgb_path, comparators in [
        ("full_holdout", "xgb_seed_{}", ["ols_original", "ols_prospective",
                                         "ols_diagnostic_seed_{}", "long_only"]),
        ("after_126_dates", "xgb_split_seed_{}", ["ols_raw_split", "ols_split",
                                                   "long_only_split"]),
    ]:
        sets, pairs = {}, []
        for name in [xgb_path, *comparators]:
            key = ("xgb", E) if name == xgb_path else ("control", name.split("_seed_")[0])
            for s in SEEDS if "{}" in name else SEEDS[:1]:
                sets[key, s] = pd.read_parquet(ROOT / "turnover" / f"{name.format(s)}.parquet")
            if name != xgb_path:
                pairs.append((("xgb", E), key))
        if sample == "after_126_dates":
            pairs.append((("control", "ols_split"), ("control", "ols_raw_split")))
        yield _records(sets, "holdout", sample, pairs)


def run_inference(*, only_turnover=False):
    full, by_seed = [], []
    for rows, seeds in turnover_inference():
        full.extend(rows)
        by_seed.extend(seeds)
    for name, data in (("turnover_intervals", full), ("turnover_by_seed", by_seed)):
        save_frame(pd.DataFrame(data), TABLES / f"{name}.csv")
    if only_turnover:
        return
    full, by_seed = [], []
    for stage in STAGES:
        for rows, seeds in _grid(stage):
            full.extend(rows)
            by_seed.extend(seeds)
        print(f"Paired date-block inference: {stage}", flush=True)
    save_frame(pd.DataFrame(full), TABLES / "paired_intervals.csv")
    save_frame(pd.DataFrame(by_seed), TABLES / "paired_by_seed.csv")
