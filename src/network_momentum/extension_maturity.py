"""Exploratory contract-life guard using scheduled metadata at signal formation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_cohorts import evaluate_cohorts
from .extension_evaluation import STAGES, portfolio_summary, price_inputs
from .extension_implementation import active_rolls, roll_ledger
from .extension_ledger import prepare_ledger_market
from .extension_settlement import settlement_scenarios
from .paths import EXTENSION_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR


def scheduled_last_trade():
    active = pd.read_parquet(
        PROCESSED_DATA_DIR / "paper64_model_data_v3.parquet",
        columns=["paper_ticker", "date_", "active_futcode"],
    )
    meta = pd.read_parquet(
        INTERIM_DATA_DIR / "contract_metadata_clean.parquet", columns=["futcode", "lasttrddate"]
    )
    if not meta.futcode.is_unique:
        raise ValueError("Ambiguous scheduled last-trading date")
    last = pd.to_datetime(active.active_futcode.map(meta.set_index("futcode").lasttrddate))
    return pd.Series(
        last.to_numpy(),
        index=pd.MultiIndex.from_arrays(
            [active.date_, active.paper_ticker], names=["date", "asset"]
        ),
    ).sort_index()


def permitted_entry(last_trade, horizon, buffer=2):
    signal_date = last_trade.index.get_level_values("date")
    min_life = signal_date + pd.offsets.BDay(1 + horizon + buffer)
    return last_trade.notna() & (last_trade > min_life)


def run_maturity(variant, stage):
    r, prices, vol = price_inputs()
    market = prepare_ledger_market(r, vol * np.sqrt(252), prices_wide=prices)
    last_trade = scheduled_last_trade()
    flags = active_rolls()
    blocks = STAGES[stage]
    start, end = BLOCKS[blocks[0]][0], min(pd.Timestamp(BLOCKS[blocks[-1]][1]), r.index[-1])
    dates = prices.index.to_series()
    last_seen = pd.DataFrame({a: dates.where(prices[a].notna()).ffill() for a in prices})
    # This diagnostic is backward looking; it has no role in trade construction.
    age = (
        last_seen.apply(lambda x: (dates - x).dt.days)
        .rename_axis(index="date", columns="asset")
        .stack(future_stack=True)
    )
    root = EXTENSION_DIR / "maturity" / stage / variant
    rows = []
    terminals = []
    for h in (1, 5):
        for name in ("own8", "mean16", "separate48"):
            for offset in ("signal", "fill"):
                source = (
                    EXTENSION_DIR
                    / "latency"
                    / stage
                    / variant
                    / name
                    / f"h{h}"
                    / offset
                    / "predictions"
                )
                f = pd.concat([pd.read_parquet(source / f"{b}.parquet").forecast for b in blocks])
                ltd = last_trade.reindex(f.index)
                allowed = permitted_entry(ltd, h)
                for guard in (False, True):
                    # Keep the decision slot and invest it in cash so other
                    # same-date positions do not expand when a contract is blocked.
                    signal = f.where(allowed, 0.0) if guard else f
                    d, a = evaluate_cohorts(
                        signal,
                        market,
                        holding_period=h,
                        execution_delay=1,
                        start=start,
                        end=end,
                        liquidate_at_end=True,
                        include_asset_details=True,
                    )
                    book = roll_ledger(d, a, flags)
                    old = age.reindex(a.index) > 30
                    stale = a.weight_after_trade.abs().where(old, 0).groupby(level="date").sum()
                    book["stale_over_30d_exposure"] = stale
                    folder = root / name / f"h{h}" / offset / ("guard" if guard else "ordinary")
                    save_frame(book, folder / "ledger.parquet")
                    ident = dict(
                        stage=stage,
                        variant=variant,
                        inputs=name,
                        horizon=h,
                        target=offset,
                        guard=guard,
                    )
                    close = a.xs(d.index[-1], level="date").weight_after_trade
                    for asset, w in close[close.abs() > 1e-12].items():
                        terminals.append(
                            dict(
                                **ident,
                                asset=asset,
                                end_weight=w,
                                last_quote_age_days=age.get((d.index[-1], asset)),
                            )
                        )
                    for cost in (0, 1, 2, 5):
                        rows.append(
                            dict(
                                **ident,
                                cost_bps=cost,
                                signals=len(f),
                                blocked_decisions=int((~allowed).sum()) if guard else 0,
                                unknown_ltd=int(ltd.isna().sum()),
                                terminal_abs_fn=abs(close.get("FN", 0)),
                                terminal_stale_over_30d=stale.iloc[-1],
                                average_stale_over_30d=stale.mean(),
                                **portfolio_summary(book, cost),
                            )
                        )
    save_frame(pd.DataFrame(rows), root / "summary.csv")
    columns = [
        "stage",
        "variant",
        "inputs",
        "horizon",
        "target",
        "guard",
        "asset",
        "end_weight",
        "last_quote_age_days",
    ]
    save_frame(pd.DataFrame(terminals, columns=columns), root / "terminal_positions.csv")
    settlement_scenarios(root, stage, variant)
