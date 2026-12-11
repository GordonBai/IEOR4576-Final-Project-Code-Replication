"""Execution-horizon and underlying-family attribution on a matched OOS sample."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_evaluation import Candidate, STAGES, price_inputs, read_forecasts
from .extension_inference import _folds, _interval, block_sums, paired_returns, paired_score
from .extension_ledger import evaluate_prepared, net_returns, prepare_ledger_market
from .paths import EXTENSION_DIR


def paired_sharpe_contrast(series, weights, blocks, length=20):
    returns = pd.concat(series, axis=1, join="inner")
    if len(returns) != len(series[0]) or any(not x.index.equals(returns.index) for x in series):
        raise ValueError("A paired Sharpe contrast requires the same realized days")
    v = returns.to_numpy()
    nobs = len(v)
    sums = block_sums(
        np.column_stack([v, v * v, np.ones(nobs)]), _folds(returns.index, blocks), length=length
    )
    n = sums[:, -1:]
    k = len(series)
    daily_mean = sums[:, :k] / n
    var = (sums[:, k : 2 * k] - n * daily_mean**2) / (n - 1)
    sharpes = np.sqrt(252) * daily_mean / np.sqrt(var)
    return _interval("delta_net_sharpe", sharpes @ np.asarray(weights), nobs)


def latency_contrasts(stage, variants):
    rows = []
    blocks = STAGES[stage]
    for variant in variants:
        root = EXTENSION_DIR / "latency" / stage / variant
        if not (root / "mean16/h5/fill/cohorts5/ledger.parquet").exists():
            continue
        for h in (1, 5):
            hf = f"h{h}"
            for name in ("own8", "mean16", "peer16", "separate48"):
                a, b = root / name / hf / "fill", root / name / hf / "signal"
                if not (a / "scores.parquet").exists() or not (b / "scores.parquet").exists():
                    continue
                desc = dict(variant=variant, inputs=name, horizon=h, comparison="fill - signal")
                for stat in paired_score(
                    pd.read_parquet(a / "scores.parquet"),
                    pd.read_parquet(b / "scores.parquet"),
                    blocks,
                ):
                    rows.append(dict(**desc, policy="", cost_bps=np.nan, **stat))
                for policy in ("single", "cohorts5", "rolling5"):
                    if (
                        not (a / policy / "ledger.parquet").exists()
                        or not (b / policy / "ledger.parquet").exists()
                    ):
                        continue
                    dl, dr = (pd.read_parquet(f / policy / "ledger.parquet") for f in (a, b))
                    for c in (0, 1, 2):
                        for stat in paired_returns(net_returns(dl, c), net_returns(dr, c), blocks):
                            rows.append(dict(**desc, policy=policy, cost_bps=c, **stat))
            for policy in ("single", "cohorts5", "rolling5"):
                paths = [
                    root / name / hf / target / policy / "ledger.parquet"
                    for name in ("mean16", "own8")
                    for target in ("fill", "signal")
                ]
                if all(p.exists() for p in paths):
                    for c in (1,):
                        ret = [net_returns(pd.read_parquet(p), c) for p in paths]
                        stat = paired_sharpe_contrast(ret, [1, -1, -1, 1], blocks)
                        rows.append(
                            dict(
                                variant=variant,
                                inputs="mean16 vs own8",
                                horizon=h,
                                comparison="difference in fill-alignment effect",
                                policy=policy,
                                cost_bps=c,
                                **stat,
                            )
                        )
            # Hold the forecast fixed when measuring change in sizing / external order netting.
            for a, b in (("cohorts5", "single"), ("cohorts5", "rolling5")):
                for target in ("signal", "fill"):
                    folder = root / "mean16" / hf / target
                    if (
                        not (folder / a / "ledger.parquet").exists()
                        or not (folder / b / "ledger.parquet").exists()
                    ):
                        continue
                    dl, dr = (pd.read_parquet(folder / p / "ledger.parquet") for p in (a, b))
                    for stat in paired_returns(net_returns(dl, 1), net_returns(dr, 1), blocks):
                        rows.append(
                            dict(
                                variant=variant,
                                inputs="mean16",
                                horizon=h,
                                comparison=f"{a} - {b}",
                                policy=target,
                                cost_bps=1,
                                **stat,
                            )
                        )
    if rows:
        save_frame(pd.DataFrame(rows), EXTENSION_DIR / "tables" / f"{stage}_latency_paired.csv")


def family_contrasts(stage):
    """Compare the dedup/input difference-in-differences on identical eligible names."""
    variants = ("original_control", "dedup")
    blocks = STAGES[stage]
    all_preds = {}
    for v in variants:
        for f in ("ensemble16", "mean16", "separate48"):
            all_preds[(v, f)] = read_forecasts(Candidate(v, "ols", f, 7), blocks)
    common = all_preds[(variants[0], "mean16")].index.intersection(
        all_preds[(variants[1], "mean16")].index
    )
    if any(not common.isin(x.index).all() for x in all_preds.values()):
        raise ValueError("Forecast supports differ within variant")
    r, p, vol = price_inputs()
    market = prepare_ledger_market(r, vol * np.sqrt(252), prices_wide=p)
    end_date = min(pd.Timestamp(BLOCKS[blocks[-1]][1]), r.index[-1])
    target = (
        (r.loc[:end_date].shift(-1) / vol.loc[:end_date]).stack(future_stack=True).reindex(common)
    )
    valid = target.notna()
    y = target[valid]
    se = {k: (v.reindex(y.index) - y) ** 2 for k, v in all_preds.items()}
    by_date = pd.DataFrame(se).groupby(level="date").sum()
    daily_count = y.groupby(level="date").size().reindex(by_date.index)
    rows = []
    root = EXTENSION_DIR / "attribution" / stage
    start, end = BLOCKS[blocks[0]][0], min(pd.Timestamp(BLOCKS[blocks[-1]][1]), r.index[-1])
    net = {}
    for key, forecast in all_preds.items():
        ledger = evaluate_prepared(
            forecast.reindex(common),
            market,
            start=start,
            end=end,
            execution_delay=1,
            liquidate_at_end=True,
        )
        save_frame(ledger, root / f"{key[0]}_{key[1]}_matched_daily.parquet")
        net[key] = net_returns(ledger, 1)
    weights_list = [
        (
            "dedup - full (ensemble16)",
            [(variants[1], "ensemble16"), (variants[0], "ensemble16")],
            [1, -1],
        ),
        ("dedup - full (mean16)", [(variants[1], "mean16"), (variants[0], "mean16")], [1, -1]),
        (
            "dedup - full (separate48)",
            [(variants[1], "separate48"), (variants[0], "separate48")],
            [1, -1],
        ),
        (
            "dedup - full change in nested increment",
            [
                (variants[1], "separate48"),
                (variants[1], "mean16"),
                (variants[0], "separate48"),
                (variants[0], "mean16"),
            ],
            [1, -1, -1, 1],
        ),
    ]
    for contrast, keys, coeff in weights_list:
        daily = by_date[keys].to_numpy() @ coeff
        sums = block_sums(np.column_stack([daily, daily_count]), _folds(by_date.index, blocks))
        mse_stat = _interval("delta_mse", sums[:, 0] / sums[:, 1], len(y))
        sr_stat = paired_sharpe_contrast([net[k] for k in keys], coeff, blocks)
        for stat in (mse_stat, sr_stat):
            rows.append(dict(comparison=contrast, matched_signal_rows=len(common), **stat))
    save_frame(pd.DataFrame(rows), EXTENSION_DIR / "tables" / f"{stage}_matched_family.csv")
