"""Audit the extension ledger against the recorded historical GMOM decisions."""

import json

import numpy as np
import pandas as pd

from network_momentum.config import DEFAULT_CONFIG
from network_momentum.data_utils import load_model_inputs
from network_momentum.extension_ledger import (
    evaluate_prepared,
    load_execution_calendar,
    net_returns,
    prepare_ledger_market,
)
from network_momentum.metrics import performance_summary
from network_momentum.paths import EXTENSION_DIR


def _asset_coverage(detail: pd.DataFrame, variant: str) -> pd.DataFrame:
    was_held = detail["weight_at_start"].ne(0.0)
    stays_held = detail["weight_after_trade"].ne(0.0)
    covered = pd.DataFrame(
        {
            "held_days": was_held,
            "held_without_mark_days": was_held & ~detail["markable"],
            "held_without_fill_days": was_held & ~detail["tradable"],
            "held_without_forecast_after_trade_days": stays_held & ~detail["forecast_present"],
            "daily_asset_one_way_turnover": detail["turnover"],
        },
        index=detail.index,
    )
    totals = covered.groupby(level="asset").sum()
    last = detail.xs(detail.index.get_level_values("date").max(), level="date")
    totals["end_weight"] = last["weight_after_trade"]
    totals["variant"] = variant
    return totals.reset_index()


def main() -> None:
    output = EXTENSION_DIR / "qa"
    output.mkdir(parents=True, exist_ok=True)
    inputs = load_model_inputs(DEFAULT_CONFIG.paths)
    artifacts = DEFAULT_CONFIG.paths.output_dir
    vol = pd.read_parquet(artifacts / "features" / "annualized_volatility.parquet")
    legacy = pd.read_parquet(
        artifacts / "signals" / "full_fixed_asset_signals.parquet",
        filters=[("strategy", "=", "GMOM")],
    ).sort_index()
    position = legacy["position"]
    recorded = pd.read_parquet(artifacts / "results" / "full_fixed_raw_returns.parquet")["GMOM"]
    rederived = legacy["asset_strategy_return"].groupby(level="date").mean().dropna()
    np.testing.assert_allclose(recorded.dropna().reindex(rederived.index), rederived, atol=1e-14)
    next_return = inputs.returns.shift(-1).stack(future_stack=True).reindex(legacy.index)
    np.testing.assert_allclose(next_return, legacy["next_return"], equal_nan=True, atol=1e-14)
    calendar = load_execution_calendar(inputs.returns)
    last_signal = position.index.get_level_values("date").max()
    first_signal = position.index.get_level_values("date").min()
    scope = slice(first_signal, last_signal)
    quotes = inputs.prices.loc[scope].notna()
    observed = inputs.returns.loc[scope].notna()
    volume = calendar.active_volume.loc[scope]
    strict_fills = calendar.tradable.loc[scope]
    stale_marks = observed & ~calendar.markable.loc[scope]
    by_asset = pd.DataFrame(
        {
            "historical_quote_days": quotes.sum(),
            "historical_missing_return_with_quote_days": (quotes & ~observed).sum(),
            "historical_positive_volume_days": strict_fills.sum(),
            "historical_zero_volume_quote_days": (quotes & volume.eq(0)).sum(),
            "historical_unknown_volume_quote_days": (quotes & volume.isna()).sum(),
            "historical_stale_mark_days": stale_marks.sum(),
            "last_quote_in_full_lock": inputs.prices.apply(pd.Series.last_valid_index),
            "last_mark_in_full_lock": inputs.returns.apply(pd.Series.last_valid_index),
            "last_positive_volume_in_full_lock": calendar.active_volume.where(
                calendar.tradable
            ).apply(pd.Series.last_valid_index),
        }
    )
    by_asset.to_csv(output / "ledger_calendar_by_asset.csv")

    normal = prepare_ledger_market(inputs.returns, vol, prices_wide=inputs.prices)
    strict = prepare_ledger_market(
        inputs.returns,
        vol,
        prices_wide=inputs.prices,
        tradable_wide=calendar.tradable,
        markable_wide=calendar.markable,
    )
    metrics = [
        {
            "variant": "recorded_reproduction",
            "date_role": "decision date label",
            "overlay": "raw",
            "cost_bps": 0,
            **performance_summary(rederived),
        }
    ]
    exposures = []
    terminal = []
    for mode, market in (("quote", normal), ("positive_volume", strict)):
        for delay in (0, 1):
            for overlay, target in (("raw", None), ("15pct", 0.15)):
                variant = f"{mode}_delay{delay}_{overlay}"
                settings = {
                    "execution_delay": delay,
                    "portfolio_vol_target": target,
                    "direction_mode": "position",
                }
                daily, detail = evaluate_prepared(
                    position, market, end=last_signal, include_asset_details=True, **settings
                )
                np.testing.assert_array_equal(detail.loc[~detail["tradable"], "signed_trade"], 0.0)
                sums = detail.groupby(level="date")[["gross_return", "turnover"]].sum()
                np.testing.assert_allclose(sums, daily[sums.columns], atol=1e-13)
                for cost in (0, 0.5, 1, 2, 5):
                    metrics.append(
                        {
                            "variant": variant,
                            "date_role": "realization date",
                            "overlay": overlay,
                            "cost_bps": cost,
                            "mean_daily_turnover": daily["turnover"].mean(),
                            "mean_mark_coverage": daily["mark_coverage"].mean(),
                            "max_overlay_multiplier": daily["leverage"].max(),
                            **performance_summary(net_returns(daily, cost)),
                        }
                    )
                exposures.append(_asset_coverage(detail, variant))

                # A preannounced terminal close removes accessible positions. A
                # second run lets outstanding positions seek their first quote
                # after the historical forecast stream stops.
                ended, end_detail = evaluate_prepared(
                    position,
                    market,
                    end=last_signal,
                    liquidate_at_end=True,
                    include_asset_details=True,
                    **settings,
                )
                sought_exit, exit_detail = evaluate_prepared(
                    position,
                    market,
                    end="2023-01-31",
                    include_asset_details=True,
                    **settings,
                )
                for policy, frame, asset_frame in (
                    ("announced_end", ended, end_detail),
                    ("first_available_exit", sought_exit, exit_detail),
                ):
                    last = asset_frame.xs(frame.index[-1], level="date")
                    outstanding = last.loc[last["weight_after_trade"].ne(0.0)].reset_index()
                    outstanding["variant"] = variant
                    outstanding["policy"] = policy
                    outstanding["as_of"] = frame.index[-1]
                    terminal.append(outstanding)
    pd.DataFrame(metrics).to_csv(output / "ledger_legacy_comparison.csv", index=False)
    pd.concat(exposures).to_csv(output / "ledger_legacy_asset_coverage.csv", index=False)
    pd.concat(terminal).to_csv(output / "ledger_legacy_outstanding_positions.csv", index=False)

    cutoff = pd.Timestamp("2019-12-31")
    prefix = evaluate_prepared(
        position.loc[(slice(None, cutoff), slice(None))],
        normal,
        end=cutoff,
        execution_delay=1,
        portfolio_vol_target=0.15,
    )
    full = evaluate_prepared(
        position, normal, end=last_signal, execution_delay=1, portfolio_vol_target=0.15
    )
    pd.testing.assert_frame_equal(full.loc[:cutoff], prefix)
    checks = {
        "status": "PASS",
        "strategy": "Recorded GMOM positions used as causal decision signals",
        "forecast_start": first_signal.date().isoformat(),
        "forecast_end": last_signal.date().isoformat(),
        "recorded_dates": int(len(rederived)),
        "forecast_rows_with_missing_next_union_return": int(
            (legacy["position"].notna() & legacy["next_return"].isna()).sum()
        ),
        "historical_quote_rows_with_missing_current_return": int((quotes & ~observed).sum().sum()),
        "historical_stale_zero_return_rows": int(stale_marks.sum().sum()),
        "nontradable_fills": 0,
        "full_vs_prefix_cutoff": cutoff.date().isoformat(),
        "assumptions": {
            "primary": "A finite locked settlement is taken as local fill evidence.",
            "strict": "Positive active-contract volume is required as local fill evidence.",
            "stale": (
                "Unchanged settlements with no positive volume are flagged as unmarked "
                "in the strict variant. Changed settlements remain marked."
            ),
            "censoring": "Unmarked retained exposure can have undisclosed P&L.",
            "cost": "One basis point per absolute unit of one-way notional traded.",
        },
    }
    (output / "ledger_legacy_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
