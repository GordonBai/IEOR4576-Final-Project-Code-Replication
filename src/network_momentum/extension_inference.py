"""Paired moving-block uncertainty for the predeclared OOS contrasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_evaluation import Candidate, STAGES
from .extension_ledger import net_returns
from .paths import EXTENSION_DIR


def block_sums(values, strata, length=20, draws=2000, seed=4576):
    """Resample whole consecutive dates jointly, keeping each fold's length."""
    rng = np.random.default_rng(seed)
    matrix = np.asarray(values, dtype=float)
    strata = np.asarray(strata)
    if matrix.ndim != 2 or len(matrix) != len(strata) or not np.isfinite(matrix).all():
        raise ValueError("Bootstrap inputs must be finite daily columns with one fold per date")
    totals = np.zeros((draws, matrix.shape[1]))
    for fold in pd.unique(strata):
        group = matrix[strata == fold]
        n = len(group)
        k = min(length, n)
        prefix = np.vstack((np.zeros(matrix.shape[1]), np.cumsum(group, axis=0)))
        for block_len, count in ((k, n // k), (n % k, int(n % k != 0))):
            if count == 0:
                continue
            draw = rng.integers(0, n - block_len + 1, size=(draws, count))
            for j in range(count):
                start = draw[:, j]
                totals += prefix[start + block_len] - prefix[start]
    return np.vstack([matrix.sum(axis=0), totals])


def _interval(metric, distribution, observations):
    lo, hi = np.nanquantile(distribution[1:], [0.025, 0.975])
    return dict(metric=metric, estimate=distribution[0], lo95=lo, hi95=hi, n=observations)


def _folds(dates, blocks):
    result = np.full(len(dates), "", dtype=object)
    for b in blocks:
        start, end = BLOCKS[b]
        result[(dates >= start) & (dates <= end)] = b
    if (result == "").any():
        raise ValueError("Date outside predeclared fold")
    return result


def paired_score(left, right, blocks, length=20):
    if not left.index.equals(right.index) or not left["count"].equals(right["count"]):
        raise ValueError("Forecast comparison requires identical dates and label counts")
    required = ["sse", "count", "high_sse", "high_count"]
    if not left["high_count"].equals(right["high_count"]):
        raise ValueError("Paired subgroup comparison requires common date/asset strata")
    daily = left[required].copy()
    daily["sse"] -= right.sse
    daily["high_sse"] -= right.high_sse
    ds, n, hs, hn = block_sums(daily, _folds(daily.index, blocks), length=length).T
    result = [_interval("delta_mse", ds / n, int(n[0]))]
    if (hn > 0).all() and (n > hn).all():
        high, low = hs / hn, (ds - hs) / (n - hn)
        result.extend(
            [
                _interval("delta_mse_high", high, int(hn[0])),
                _interval("delta_mse_low", low, int(n[0] - hn[0])),
                _interval("high_minus_low_delta_mse", high - low, int(n[0])),
            ]
        )
    return result


def paired_returns(left, right, blocks, length=20):
    if not left.index.equals(right.index):
        raise ValueError("Portfolio comparison requires identical settlement dates")
    dates = left.index
    x, y = left.to_numpy(), right.to_numpy()
    vals = np.column_stack((x, x * x, y, y * y, np.ones(len(x))))
    sx, sxx, sy, syy, n = block_sums(vals, _folds(dates, blocks), length=length).T

    def sharpe(s, ss):
        sd = np.sqrt(np.maximum(ss - s * s / n, 0) / (n - 1))
        return np.sqrt(252) * s / n / sd

    return [
        _interval("delta_net_sharpe", sharpe(sx, sxx) - sharpe(sy, syy), len(x)),
        _interval("delta_annual_mean", 252 * (sx - sy) / n, len(x)),
    ]


def run_inference(stage, variants=("original",), models=("ols", "xgb", "rf", "ft")):
    location = EXTENSION_DIR / "evaluation" / stage
    rows = []
    blocks = STAGES[stage]

    def compare(
        variant, a, b, name, inference="both", lag="next_close", apply_gate=("sign", "sign")
    ):
        left = location / Candidate(variant, *a, 7).location
        right = location / Candidate(variant, *b, 7).location
        if not ((left / "scores.parquet").exists() and (right / "scores.parquet").exists()):
            return
        descriptor = dict(stage=stage, variant=variant, comparison=name, seed=7)
        if inference in ("both", "scores"):
            for item in paired_score(
                pd.read_parquet(left / "scores.parquet"),
                pd.read_parquet(right / "scores.parquet"),
                blocks,
            ):
                rows.append(dict(**descriptor, execution="", cost_bps=np.nan, **item))
        if inference in ("both", "returns"):
            file_l = left / apply_gate[0] / lag / "ledger.parquet"
            file_r = right / apply_gate[1] / lag / "ledger.parquet"
            if file_l.exists() and file_r.exists():
                dl, dr = pd.read_parquet(file_l), pd.read_parquet(file_r)
                for c in (0, 1, 2):
                    for item in paired_returns(net_returns(dl, c), net_returns(dr, c), blocks):
                        rows.append(dict(**descriptor, execution=lag, cost_bps=c, **item))

    for variant in variants:
        for model in models:
            for a, b in (
                ("separate48", "mean16"),
                ("mean16", "ensemble16"),
                ("separate48", "ensemble16"),
            ):
                compare(variant, (model, a), (model, b), f"{model} {a} - {b}")
            if model != "ols":
                for x in ("ensemble16", "mean16", "separate48"):
                    compare(variant, (model, x), ("ols", x), f"{x} {model} - ols")
        for inputs in ("own8", "gmom8", "ensemble16", "mean16", "separate48", "peer16"):
            source = location / Candidate(variant, "ols", inputs, 7).location / "sign"
            lfile, rfile = (
                source / "next_close" / "ledger.parquet",
                source / "close" / "ledger.parquet",
            )
            if lfile.exists() and rfile.exists():
                delayed, immediate = pd.read_parquet(lfile), pd.read_parquet(rfile)
                for cost in (0, 1, 2):
                    for stat in paired_returns(
                        net_returns(delayed, cost), net_returns(immediate, cost), blocks
                    ):
                        rows.append(
                            dict(
                                stage=stage,
                                variant=variant,
                                comparison=f"ols {inputs} next_close - close",
                                seed=7,
                                execution="clock contrast",
                                cost_bps=cost,
                                **stat,
                            )
                        )
        for a, b in (("peer16", "own8"), ("mean16", "peer16"), ("mean16", "own8")):
            compare(variant, ("ols", a), ("ols", b), f"ols {a} - {b}")
        for gate in ("amplitude", "sign"):
            compare(
                variant,
                ("ols", "mean16"),
                ("ols", "mean16"),
                f"vote - {gate}",
                inference="returns",
                apply_gate=("vote", gate),
            )
    if rows:
        save_frame(pd.DataFrame(rows), EXTENSION_DIR / "tables" / f"{stage}_paired.csv")
