"""Roll-aware execution accounting and simple same-universe trend benchmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_cohorts import evaluate_cohorts
from .extension_evaluation import STAGES, Candidate, price_inputs, portfolio_summary, read_forecasts
from .extension_ledger import evaluate_prepared, prepare_ledger_market
from .paths import ARTIFACTS_DIR, EXTENSION_DIR, PROCESSED_DATA_DIR


def active_rolls():
    df = pd.read_parquet(
        PROCESSED_DATA_DIR / "paper64_model_data_v3.parquet",
        columns=["date_", "paper_ticker", "active_futcode"],
    )
    df = df.sort_values(["paper_ticker", "date_"])
    prev = df.groupby("paper_ticker").active_futcode.shift()
    flags = prev.notna() & df.active_futcode.notna() & prev.ne(df.active_futcode)
    return pd.Series(
        flags.to_numpy(),
        index=pd.MultiIndex.from_arrays([df.date_, df.paper_ticker], names=["date", "asset"]),
    ).sort_index()


def roll_increment(before, after):
    """Incremental traded notional for closing old and opening new contracts."""
    return (np.abs(before) + np.abs(after) - np.abs(after - before)).clip(lower=0)


def roll_ledger(daily, assets, flags):
    switched = flags.reindex(assets.index, fill_value=False)
    held = assets.loc[switched]
    extra = roll_increment(held.weight_before_trade, held.weight_after_trade)
    # Weights above are fractions of post-mark gross NAV. Match the daily
    # ledger's beginning-of-day NAV convention for every fee.
    turnover = extra.groupby(level="date").sum().reindex(daily.index, fill_value=0) * (
        1 + daily.gross_return
    )
    result = daily.copy()
    result["rebalance_turnover"] = result.turnover
    result["roll_increment"] = turnover
    result["turnover"] += turnover
    return result


def practical_controls(variant, stage):
    blocks = STAGES[stage]
    start, end = BLOCKS[blocks[0]][0], BLOCKS[blocks[-1]][1]
    returns, prices, vol = price_inputs()
    end = min(pd.Timestamp(end), returns.index[-1])
    market = prepare_ledger_market(returns, vol * np.sqrt(252), prices_wide=prices)
    base = read_forecasts(Candidate(variant, "ols", "mean16", 7), blocks)
    own = pd.read_parquet(ARTIFACTS_DIR / "features" / "U_winsorized.parquet").reindex(base.index)
    # Positive-scale normalization/winsorization can clip a signal past zero.
    # Use actual past compounded returns to implement the usual trend direction.
    by_horizon = {}
    for h in (21, 63, 252):
        trailing = pd.DataFrame(
            {
                a: np.log1p(returns[a].dropna()).rolling(h, min_periods=h).sum()
                for a in own.index.get_level_values("asset").unique()
            }
        )
        by_horizon[h] = np.sign(trailing.stack(future_stack=True).reindex(base.index))
    if any(s.isna().any() for s in by_horizon.values()):
        raise ValueError("Unavailable benchmark signal on common graph sample")
    combo = pd.concat(by_horizon, axis=1).mean(axis=1)
    candidates = [
        ("tsmom252", by_horizon[252], "position", 1),
        ("tsmom_21_63_252", combo, "position", 1),
        ("panel_mean16", base, "sign", 1),
    ]
    for name, h, t in (
        ("mean16", 1, "fill"),
        ("mean16", 5, "fill"),
        ("mean16", 5, "signal"),
        ("own8", 5, "fill"),
    ):
        path = EXTENSION_DIR / "latency" / stage / variant / name / f"h{h}" / t / "predictions"
        preds = pd.concat([pd.read_parquet(path / f"{b}.parquet").forecast for b in blocks])
        candidates.extend(
            [
                (f"{name}_h{h}_{t}_single", preds, "sign", 1),
                (f"{name}_h{h}_{t}_cohorts5", preds, "sign", 5),
            ]
        )
    flags = active_rolls()
    rows = []
    for name, f, mode, h in candidates:
        opts = dict(
            start=start,
            end=end,
            execution_delay=1,
            include_asset_details=True,
            liquidate_at_end=True,
        )
        if h == 1:
            daily, detail = evaluate_prepared(f, market, direction_mode=mode, **opts)
        else:
            daily, detail = evaluate_cohorts(
                f, market, holding_period=h, direction_mode=mode, **opts
            )
        book = roll_ledger(daily, detail, flags)
        root = EXTENSION_DIR / "implementation" / stage / variant
        save_frame(book, root / f"{name}.parquet")
        for cost in (0, 0.5, 1, 2, 5):
            for roll, d in [(False, daily), (True, book)]:
                rows.append(
                    dict(
                        variant=variant,
                        strategy=name,
                        cost_bps=cost,
                        charged_rolls=roll,
                        mean_roll_turnover=book.roll_increment.mean(),
                        terminal_10pct_shock=0.1 * d.gross_exposure_after_trade.iloc[-1],
                        **portfolio_summary(d, cost),
                    )
                )
    save_frame(pd.DataFrame(rows), root / "implementation_summary.csv")
