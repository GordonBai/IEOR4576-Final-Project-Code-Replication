"""Turnover-only controls for the original ensemble16 OOS forecasts."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_evaluation import (
    Candidate,
    portfolio_summary,
    price_inputs,
    read_forecasts,
)
from .extension_ledger import evaluate_prepared, net_returns, prepare_ledger_market
from .extension_models import FINAL_SEEDS
from .paths import EXTENSION_DIR

DEVELOPMENT = "2020-2022"
HOLDOUT = "2023-2025"
COST_BPS = 1
SPANS = (1, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
REPORT_TABLES = (
    EXTENSION_DIR.parents[1] / "report" / "extension" / "supplement" / "tables"
)


def smooth_signal(wide, span):
    """Smooth using only current and earlier observed forecasts for each asset."""
    smoothed = wide.ewm(span=span, adjust=False, ignore_na=True).mean()
    # Keep only observed asset-dates under both pandas 2 and 3.
    return smoothed.where(wide.notna()).stack(future_stack=True).dropna()


def execution(forecast, market, block, *, dates=None, include_asset_details=False):
    start, end = BLOCKS[block] if dates is None else dates
    return evaluate_prepared(
        forecast,
        market,
        start=start,
        end=end,
        execution_delay=1,
        liquidate_at_end=True,
        include_asset_details=include_asset_details,
    )


@dataclass
class SmoothLedger:
    """Retain candidate ledgers so matching and reporting use identical values."""

    wide: pd.DataFrame
    market: object
    block: str
    dates: tuple | None = None
    runs: dict = field(default_factory=dict)

    def evaluate(self, span):
        if span not in self.runs:
            self.runs[span] = execution(
                smooth_signal(self.wide, span),
                self.market,
                self.block,
                dates=self.dates,
            )
        return self.runs[span]

    def turnover(self, span):
        return self.evaluate(span).turnover.mean()


def nearest_span(turnovers, target):
    """Rank only by absolute turnover difference, breaking ties by lower span."""
    return min(turnovers, key=lambda span: (abs(turnovers[span] - target), span))


def diagnostic_span(simulator, target, spans=SPANS):
    """Refine each coarse-grid bracket using turnover only."""
    turnovers = {span: simulator.turnover(span) for span in spans}
    for lower, upper in zip(spans[:-1], spans[1:]):
        lower_error = turnovers[lower] - target
        if lower_error * (turnovers[upper] - target) >= 0:
            continue
        for _ in range(14):
            middle = (lower + upper) / 2
            turnovers[middle] = simulator.turnover(middle)
            error = turnovers[middle] - target
            if lower_error * error > 0:
                lower, lower_error = middle, error
            else:
                upper = middle
    return nearest_span(turnovers, target)


def describe(ledger):
    net = net_returns(ledger, COST_BPS)
    gross_vol = ledger.gross_return.std() * np.sqrt(252)
    return {
        **portfolio_summary(ledger, COST_BPS),
        "average_signed_exposure": ledger.signed_exposure.mean(),
        "average_long_exposure": ledger.long_exposure.mean(),
        "average_short_exposure": ledger.short_exposure.mean(),
        "annual_gross_mean": ledger.gross_return.mean() * 252,
        "annual_gross_vol": gross_vol,
        "gross_sharpe": ledger.gross_return.mean() * 252 / gross_vol,
        "cumulative_gross_return": (1 + ledger.gross_return).prod() - 1,
        "cumulative_net_return": (1 + net).prod() - 1,
    }


def run_turnover_match():
    returns, prices, vol = price_inputs()
    market = prepare_ledger_market(returns, vol * np.sqrt(252), prices_wide=prices)
    results = EXTENSION_DIR / "supplement" / "turnover"

    def load(model, seed, block):
        return read_forecasts(Candidate("original", model, "ensemble16", seed), [block])

    def cohort(block):
        ols = load("ols", 7, block)
        xgb = {seed: load("xgb", seed, block) for seed in FINAL_SEEDS}
        if any(not forecast.index.equals(ols.index) for forecast in xgb.values()):
            raise ValueError(f"Mixed forecast supports in {block}")
        return ols, {
            seed: execution(forecast, market, block) for seed, forecast in xgb.items()
        }

    dev_ols, dev_xgb = cohort(DEVELOPMENT)
    development = SmoothLedger(dev_ols.unstack(), market, DEVELOPMENT)
    dev_target = np.mean([ledger.turnover.mean() for ledger in dev_xgb.values()])
    dev_turnovers = {span: development.turnover(span) for span in SPANS}
    prospective = nearest_span(dev_turnovers, dev_target)
    print(
        f"Development XGB mean turnover {dev_target:.8f}; selected EMA span {prospective}",
        flush=True,
    )

    holdout_ols, holdout_xgb = cohort(HOLDOUT)
    holdout = SmoothLedger(holdout_ols.unstack(), market, HOLDOUT)
    reference = execution(holdout_ols, market, HOLDOUT)
    pd.testing.assert_frame_equal(reference, holdout.evaluate(1))
    xgb_turnovers = {
        seed: ledger.turnover.mean() for seed, ledger in holdout_xgb.items()
    }
    pooled_target = np.mean(list(xgb_turnovers.values()))
    records = []

    def report(name, ledger, forecast, method, span, target, *, dates=None):
        expected = (
            reference.index if dates is None else reference.loc[slice(*dates)].index
        )
        if not ledger.index.equals(expected):
            raise ValueError(f"Date mismatch for {name}")
        repeated, assets = execution(
            forecast, market, HOLDOUT, dates=dates, include_asset_details=True
        )
        pd.testing.assert_frame_equal(repeated, ledger)
        weight = assets.weight_at_start
        ledger = ledger.assign(
            signed_exposure=weight.groupby(level="date").sum(),
            long_exposure=weight.clip(lower=0).groupby(level="date").sum(),
            short_exposure=-weight.clip(upper=0).groupby(level="date").sum(),
        )
        np.testing.assert_allclose(
            ledger.long_exposure + ledger.short_exposure, ledger.gross_exposure
        )
        stats = describe(ledger)
        records.append(
            dict(
                strategy=name,
                method=method,
                span=span,
                cost_bps=COST_BPS,
                target_turnover=target,
                turnover_gap=stats["daily_turnover"] - target,
                **stats,
            )
        )
        save_frame(
            ledger.assign(net_return=net_returns(ledger, COST_BPS)),
            results / f"{name}.parquet",
        )

    report("ols_original", reference, holdout_ols, "baseline", 1, pooled_target)
    report(
        "ols_prospective",
        holdout.evaluate(prospective),
        smooth_signal(holdout.wide, prospective),
        "development_only",
        prospective,
        pooled_target,
    )
    for seed, ledger in holdout_xgb.items():
        target = xgb_turnovers[seed]
        report(
            f"xgb_seed_{seed}",
            ledger,
            load("xgb", seed, HOLDOUT),
            "baseline",
            np.nan,
            target,
        )
        span = diagnostic_span(holdout, target)
        report(
            f"ols_diagnostic_seed_{seed}",
            holdout.evaluate(span),
            smooth_signal(holdout.wide, span),
            "holdout_turnover_only",
            span,
            target,
        )
        gap = holdout.turnover(span) - target
        print(
            f"Seed {seed}: diagnostic span {span:.8f}; turnover gap {gap:+.8f}",
            flush=True,
        )

    long_only = pd.Series(1.0, index=holdout_ols.index, name="forecast")
    report(
        "long_only",
        execution(long_only, market, HOLDOUT),
        long_only,
        "constant_long",
        np.nan,
        pooled_target,
    )
    save_frame(pd.DataFrame(records), REPORT_TABLES / "turnover_holdout.csv")
    calibration = pd.DataFrame(
        [
            dict(
                span=span,
                daily_turnover=turnover,
                target_turnover=dev_target,
                turnover_gap=turnover - dev_target,
                selected=span == prospective,
            )
            for span, turnover in dev_turnovers.items()
        ]
    )
    save_frame(calibration, REPORT_TABLES / "turnover_calibration.csv")

    # Use the first 126 union-market dates of the holdout as a dedicated
    # calibration segment, then reset positions and orders for evaluation.
    calibration_dates = reference.index[0], reference.index[125]
    test_dates = reference.index[126], reference.index[-1]
    split_wide = holdout.wide.loc[: calibration_dates[1]]
    split_calibration = SmoothLedger(
        split_wide, market, HOLDOUT, dates=calibration_dates
    )
    xgb_forecasts = {seed: load("xgb", seed, HOLDOUT) for seed in FINAL_SEEDS}
    split_target = np.mean(
        [
            execution(
                forecast.loc[: calibration_dates[1]],
                market,
                HOLDOUT,
                dates=calibration_dates,
            ).turnover.mean()
            for forecast in xgb_forecasts.values()
        ]
    )
    split_span = diagnostic_span(
        split_calibration, split_target, (*SPANS, 96, 128, 192, 256)
    )
    split_xgb = {
        seed: execution(forecast, market, HOLDOUT, dates=test_dates)
        for seed, forecast in xgb_forecasts.items()
    }
    realized_target = np.mean([ledger.turnover.mean() for ledger in split_xgb.values()])
    split_signal = smooth_signal(holdout.wide, split_span)
    records.clear()
    report(
        "ols_raw_split",
        execution(holdout_ols, market, HOLDOUT, dates=test_dates),
        holdout_ols,
        "split_baseline",
        1,
        realized_target,
        dates=test_dates,
    )
    report(
        "ols_split",
        execution(split_signal, market, HOLDOUT, dates=test_dates),
        split_signal,
        "split_calibrated",
        split_span,
        realized_target,
        dates=test_dates,
    )
    for seed, ledger in split_xgb.items():
        report(
            f"xgb_split_seed_{seed}",
            ledger,
            xgb_forecasts[seed],
            "split_baseline",
            np.nan,
            ledger.turnover.mean(),
            dates=test_dates,
        )
    report(
        "long_only_split",
        execution(long_only, market, HOLDOUT, dates=test_dates),
        long_only,
        "constant_long",
        np.nan,
        realized_target,
        dates=test_dates,
    )
    save_frame(pd.DataFrame(records), REPORT_TABLES / "turnover_split.csv")
    save_frame(
        pd.DataFrame(
            [
                dict(
                    calibration_start=calibration_dates[0],
                    calibration_end=calibration_dates[1],
                    calibration_days=126,
                    evaluation_start=test_dates[0],
                    evaluation_end=test_dates[1],
                    evaluation_days=len(reference) - 126,
                    selected_span=split_span,
                    xgb_calibration_target=split_target,
                    ols_calibration_turnover=split_calibration.turnover(split_span),
                )
            ]
        ),
        REPORT_TABLES / "turnover_split_calibration.csv",
    )
    print(
        f"Split: calibration target {split_target:.8f}; selected EMA span {split_span:.8f}",
        flush=True,
    )
