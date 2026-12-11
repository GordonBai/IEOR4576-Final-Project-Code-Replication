"""Score common predictions and evaluate portfolios on their settlement calendar."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_ledger import (
    evaluate_prepared,
    load_execution_calendar,
    net_returns,
    prepare_ledger_market,
)
from .paths import ARTIFACTS_DIR, EXTENSION_DIR, PROCESSED_DATA_DIR

COSTS = (0, 0.5, 1, 2, 5)
STAGES = {"history": list(BLOCKS)[:5], "holdout": ["2023-2025"], "coverage": ["2026"]}
CONVENTIONS = {
    "close": (0, None, False),
    "next_close": (1, None, False),
    "scaled": (0, 0.15, False),
    "volume_next_close": (1, None, True),
}


@dataclass(frozen=True)
class Candidate:
    variant: str
    model: str
    features: str
    seed: int

    @property
    def location(self) -> Path:
        return Path(self.variant, self.model, self.features, f"seed_{self.seed}")


def price_inputs():
    returns = pd.read_parquet(PROCESSED_DATA_DIR / "paper64_returns_v3.parquet")
    prices = pd.read_parquet(PROCESSED_DATA_DIR / "paper64_prices_v3.parquet")
    daily_vol = pd.read_parquet(ARTIFACTS_DIR / "features" / "daily_volatility.parquet")
    return returns, prices, daily_vol


def read_forecasts(candidate: Candidate, blocks: list[str]):
    folder = EXTENSION_DIR / "predictions" / candidate.location
    parts = [
        pd.read_parquet(folder / f"{b}.parquet", columns=["forecast"])["forecast"] for b in blocks
    ]
    combined = pd.concat(parts).sort_index()
    if not combined.index.is_unique or not np.isfinite(combined.values).all():
        raise ValueError(f"Invalid OOS predictions in {folder}")
    return combined


def score_days(forecast, label, high):
    frame = pd.concat(
        [forecast.rename("p"), label.rename("y"), high.rename("high")], axis=1, join="inner"
    )
    if frame.high.isna().any() or len(frame) != len(forecast):
        raise ValueError("Mechanism or target index does not cover predictions")
    frame = frame.dropna(subset=["y"])
    err = np.square(frame.p - frame.y)
    sums = (
        pd.DataFrame(
            {
                "sse": err,
                "count": 1,
                "high_sse": err.where(frame.high, 0),
                "high_count": frame.high.astype(int),
                "se_y0": frame.y**2,
                "sum_y": frame.y,
                "sum_p": frame.p,
                "sum_p2": frame.p**2,
                "sum_py": frame.p * frame.y,
                "correct": (np.sign(frame.p) == np.sign(frame.y)).astype(int),
            }
        )
        .groupby(level="date")
        .sum()
    )
    cov = sums.sum_py - sums.sum_p * sums.sum_y / sums["count"]
    var_p = (sums.sum_p2 - sums.sum_p**2 / sums["count"]).clip(lower=0)
    var_y = (sums.se_y0 - sums.sum_y**2 / sums["count"]).clip(lower=0)
    denom = np.sqrt(var_y * var_p)
    sums["ic"] = (cov / denom.where(denom > 1e-14)).where(sums["count"] >= 5)
    sums["n_forecasts"] = forecast.groupby(level="date").size().reindex(sums.index)
    return sums


def forecast_summary(d):
    count = d["count"].sum()
    high_n = d["high_count"].sum()
    low_n = count - high_n
    ic = d.ic.dropna()
    return {
        "n_labels": int(count),
        "mse": d.sse.sum() / count,
        "r2_vs_zero": 1 - d.sse.sum() / d.se_y0.sum(),
        "high_divergence_mse": d.high_sse.sum() / high_n if high_n else np.nan,
        "low_divergence_mse": (d.sse.sum() - d.high_sse.sum()) / low_n if low_n else np.nan,
        "hit_rate": d.correct.sum() / count,
        "ic": ic.mean(),
        "icir": ic.mean() / ic.std() if len(ic) > 1 and ic.std() > 0 else np.nan,
    }


def portfolio_summary(d, cost_bps):
    net = net_returns(d, cost_bps)
    equity = (1 + net).cumprod()
    peak = equity.cummax().clip(lower=1)
    annual_vol = np.sqrt(252) * net.std()
    fee = np.mean(d.turnover) * 252 * cost_bps * 1e-4
    return {
        "trading_days": len(net),
        "net_sharpe": 252 * net.mean() / annual_vol if annual_vol > 0 else np.nan,
        "annual_mean": 252 * net.mean(),
        "annual_vol": annual_vol,
        "max_drawdown": (1 - equity / peak).max(),
        "daily_turnover": d.turnover.mean(),
        "annual_cost_drag": fee,
        "average_held_assets": d.n_held_assets.mean(),
        "average_gross_exposure": d.gross_exposure.mean(),
        "mean_mark_coverage": d.mark_coverage.mean(),
        "ending_unmarked_exposure": (
            d.unmarked_exposure_after_trade.iloc[-1]
            if "unmarked_exposure_after_trade" in d
            else np.nan
        ),
        "ending_gross_exposure": d.gross_exposure_after_trade.iloc[-1],
    }


def sections(daily, blocks):
    yield "pooled", daily
    if len(blocks) > 1:
        for block in blocks:
            part = daily.loc[slice(*BLOCKS[block])]
            if not part.empty:
                yield block, part


def evaluate_stage(stage: str, candidates: list[Candidate], conventions=tuple(CONVENTIONS)):
    returns, prices, daily_vol = price_inputs()
    blocks = STAGES[stage]
    start, end = BLOCKS[blocks[0]][0], BLOCKS[blocks[-1]][1]
    # Use independent starting capital for each stage, carry holdings across historical folds.
    end = min(pd.Timestamp(end), returns.index.max())
    target = (
        (returns.loc[:end].shift(-1) / daily_vol.loc[:end])
        .rename_axis(index="date", columns="asset")
        .stack(future_stack=True)
    )
    normal = prepare_ledger_market(returns, daily_vol * np.sqrt(252), prices_wide=prices)
    strict = None
    if any(CONVENTIONS[c][2] for c in conventions):
        calendar = load_execution_calendar(returns)
        strict = prepare_ledger_market(
            returns,
            daily_vol * np.sqrt(252),
            prices_wide=prices,
            tradable_wide=calendar.tradable,
            markable_wide=calendar.markable,
        )
    mechanism = {}
    for c in candidates:
        if c.variant not in mechanism:
            parts = [
                pd.read_parquet(EXTENSION_DIR / "mechanism" / c.variant / f"{b}.parquet")
                for b in blocks
            ]
            mechanism[c.variant] = pd.concat(parts).sort_index()
        diag = mechanism[c.variant]
        forecast = read_forecasts(c, blocks)
        if not forecast.index.equals(diag.index):
            raise ValueError(f"Mixed signal supports: {c} {len(forecast)}/{len(diag)} rows")
        output = EXTENSION_DIR / "evaluation" / stage / c.location
        scores = score_days(forecast, target.reindex(forecast.index), diag.high_divergence)
        save_frame(scores, output / "scores.parquet")
        save_frame(
            pd.DataFrame(
                [dict(block=b, **forecast_summary(frame)) for b, frame in sections(scores, blocks)]
            ),
            output / "forecast_summary.csv",
        )
        gates = {"sign": None}
        if c.model == "ols" and c.features == "mean16":
            np.testing.assert_allclose(forecast, diag.mean16_forecast, atol=1e-9)
            gates.update(vote=diag.vote_gate, amplitude=diag.amplitude_gate)
        for rule, gate in gates.items():
            for convention in conventions:
                delay, overlay, volume = CONVENTIONS[convention]
                ledger = evaluate_prepared(
                    forecast,
                    strict if volume else normal,
                    gate=gate,
                    start=start,
                    end=end,
                    execution_delay=delay,
                    portfolio_vol_target=overlay,
                    liquidate_at_end=True,
                )
                folder = output / rule / convention
                save_frame(ledger, folder / "ledger.parquet")
                rows = [
                    dict(block=b, cost_bps=cost, **portfolio_summary(frame, cost))
                    for b, frame in sections(ledger, blocks)
                    for cost in COSTS
                ]
                save_frame(pd.DataFrame(rows), folder / "trading_summary.csv")
        print(f"Saved {stage}/{c.location}", flush=True)


def gather_tables(stage: str):
    directory = EXTENSION_DIR / "evaluation" / stage
    for outfile, file in (
        ("forecasts", "forecast_summary.csv"),
        ("portfolios", "trading_summary.csv"),
    ):
        parts = []
        for p in sorted(directory.rglob(file)):
            levels = p.relative_to(directory).parts
            identity = dict(
                variant=levels[0], model=levels[1], inputs=levels[2], seed=int(levels[3][5:])
            )
            if outfile == "portfolios":
                identity.update(rule=levels[4], execution=levels[5])
            parts.append(pd.read_csv(p).assign(**identity))
        if parts:
            save_frame(
                pd.concat(parts, ignore_index=True),
                EXTENSION_DIR / "tables" / f"{stage}_{outfile}.csv",
            )
