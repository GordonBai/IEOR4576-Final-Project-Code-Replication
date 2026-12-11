"""Point-in-time execution, daily futures marks, and one-way traded notional."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .paths import INTERIM_DATA_DIR, PROCESSED_DATA_DIR


@dataclass(frozen=True)
class ExecutionCalendar:
    """Settle and volume evidence for the named active contract."""

    tradable: pd.DataFrame
    markable: pd.DataFrame
    active_volume: pd.DataFrame


@dataclass(frozen=True)
class LedgerMarket:
    """Aligned, reusable market arrays for evaluating a collection of strategies."""

    dates: pd.DatetimeIndex
    assets: pd.Index
    returns: np.ndarray
    markable: np.ndarray
    tradable: np.ndarray
    growth: np.ndarray
    inverse_vol: np.ndarray


def load_execution_calendar(
    returns_wide: pd.DataFrame,
    model_data_path: Path = PROCESSED_DATA_DIR / "paper64_model_data_v3.parquet",
    contract_data_path: Path = INTERIM_DATA_DIR / "futures_daily_clean.parquet",
) -> ExecutionCalendar:
    """Build the stricter fill calendar from positive active-contract volume.

    Preserve price changes on non-fillable days for marking held positions.
    Flag unchanged settlements with no positive volume as stale marks.
    """
    keys = pd.read_parquet(
        model_data_path, columns=["date_", "active_futcode", "paper_ticker"]
    )
    observations = pd.read_parquet(
        contract_data_path, columns=["date_", "futcode", "volume"]
    )
    observations = observations.loc[observations["futcode"].isin(keys["active_futcode"])]
    joined = keys.merge(
        observations,
        left_on=["date_", "active_futcode"],
        right_on=["date_", "futcode"],
        how="left",
        validate="many_to_one",
    )
    if joined["futcode"].isna().any():
        raise ValueError("The active-contract quote panel has missing contract/date matches.")
    active_volume = (
        joined.pivot(index="date_", columns="paper_ticker", values="volume")
        .reindex(index=returns_wide.index, columns=returns_wide.columns)
        .astype(float)
    )
    tradable = active_volume.gt(0.0)
    markable = returns_wide.notna() & (tradable | returns_wide.ne(0.0))
    return ExecutionCalendar(tradable, markable, active_volume)


def prepare_ledger_market(
    returns_wide: pd.DataFrame,
    annual_vol_wide: pd.DataFrame,
    *,
    prices_wide: pd.DataFrame | None = None,
    tradable_wide: pd.DataFrame | None = None,
    markable_wide: pd.DataFrame | None = None,
) -> LedgerMarket:
    """Align date-close simple returns, volatility known by the close, and fill masks.

    A valid price is the default evidence of a local session. If no price panel is
    supplied, use the presence of a return. An explicit fill mask can impose a
    stricter evidence requirement. Mark only locked returns, including reopening
    gaps that the locked series bridges. Never reconstruct a missing return.
    """
    dates, assets = returns_wide.index, returns_wide.columns
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError("returns_wide must use a DatetimeIndex.")
    if not dates.is_monotonic_increasing or not dates.is_unique or not assets.is_unique:
        raise ValueError("The market calendar must be sorted with unique dates and assets.")
    if returns_wide.empty:
        raise ValueError("The market calendar is empty.")

    def align(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.reindex(index=dates, columns=assets)

    raw_return = returns_wide.to_numpy(dtype=float, na_value=np.nan)
    vol = align(annual_vol_wide).to_numpy(dtype=float, na_value=np.nan)
    observed = np.isfinite(raw_return)
    if prices_wide is None:
        quote = observed
    else:
        quote = np.isfinite(align(prices_wide).to_numpy(dtype=float, na_value=np.nan))
    if tradable_wide is not None:
        quote = quote & align(tradable_wide).to_numpy(dtype=bool, na_value=False)
    markable = observed
    if markable_wide is not None:
        markable = observed & align(markable_wide).to_numpy(dtype=bool, na_value=False)
    mark_return = np.where(markable, raw_return, 0.0)
    gross_price_return = 1.0 + mark_return
    if (gross_price_return <= 0.0).any():
        raise ValueError("Nonpositive price relatives are unsupported by this notional ledger.")
    inverse_vol = np.divide(
        1.0, vol, out=np.zeros_like(vol), where=np.isfinite(vol) & (vol > 0.0)
    )
    return LedgerMarket(dates, assets, mark_return, markable, quote, gross_price_return, inverse_vol)


_DAILY_FIELDS = (
    "gross_return",
    "turnover",
    "n_target_assets",
    "n_held_assets",
    "n_marked_assets",
    "n_tradable_assets",
    "n_traded_assets",
    "n_held_after_trade",
    "n_unmarked_held_assets",
    "n_closed_held_assets",
    "n_held_without_forecast_after_trade",
    "gross_exposure",
    "gross_exposure_after_trade",
    "marked_exposure",
    "unmarked_exposure",
    "closed_exposure",
    "unmarked_exposure_after_trade",
    "closed_exposure_after_trade",
    "mark_coverage",
    "leverage",
)

_ASSET_FIELDS = (
    "weight_at_start",
    "weight_before_trade",
    "weight_after_trade",
    "signed_trade",
    "turnover",
    "gross_return",
)


def _simulate(
    market: LedgerMarket,
    rows: slice,
    signal: np.ndarray,
    gate: np.ndarray | None,
    leverage: np.ndarray,
    annual_asset_vol_target: float,
    execution_delay: int,
    no_trade_threshold: float,
    direction_mode: Literal["sign", "position"],
    liquidate_at_end: bool,
    include_asset_details: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    dates = market.dates[rows]
    asset_count = len(market.assets)
    day_count = len(dates)
    tradable = market.tradable[rows]
    markable = market.markable[rows]
    returns = market.returns[rows]
    growth = market.growth[rows]
    unit_weight = annual_asset_vol_target * market.inverse_vol[rows]
    forecast_present = np.isfinite(signal)
    candidate_direction = (
        np.sign(signal) if direction_mode == "sign" else signal
    )
    has_sizing_input = forecast_present & (unit_weight > 0.0)
    can_change = forecast_present.copy() if gate is None else gate.copy()
    if no_trade_threshold > 0.0:
        can_change &= np.abs(signal) > no_trade_threshold

    weights = np.zeros(asset_count)
    direction = np.zeros(asset_count)
    pending_weights = np.zeros(asset_count)
    pending_direction = np.zeros(asset_count)
    # A delayed command specifies exposure at its decision close. Rebase its
    # notional at fill using the change in portfolio equity since that decision.
    pending_nav = np.ones(asset_count)
    nav = 1.0
    values = np.empty((day_count, len(_DAILY_FIELDS)))
    if include_asset_details:
        asset_values = np.empty((day_count, asset_count, len(_ASSET_FIELDS)))

    for i in range(day_count):
        open_now = tradable[i]
        mark_now = markable[i]
        held = weights != 0.0
        abs_weights = np.abs(weights)
        gross_return = float(weights @ returns[i])
        nav_growth = 1.0 + gross_return
        if nav_growth <= 0.0 or not np.isfinite(nav_growth):
            raise ValueError(f"Portfolio equity became nonpositive on {dates[i].date()}.")
        nav *= nav_growth
        pretrade = weights * growth[i] / nav_growth
        end_weights = pretrade.copy()
        final_liquidation = liquidate_at_end and i == day_count - 1

        if execution_delay and not final_liquidation:
            end_weights[open_now] = (pending_weights[open_now] * pending_nav[open_now]) / nav
            direction[open_now] = pending_direction[open_now]

        current_targets = open_now & has_sizing_input[i]
        committed = (~open_now) & ((end_weights != 0.0) | (pending_weights != 0.0))
        target_count = np.count_nonzero(current_targets | committed)
        next_direction = np.where(can_change[i], candidate_direction[i], direction)
        next_direction = np.where(current_targets, next_direction, 0.0)
        target_weights = (
            next_direction * unit_weight[i] * (leverage[i] / max(target_count, 1))
        )

        if final_liquidation:
            end_weights[open_now] = 0.0
        elif execution_delay:
            pending_weights[open_now] = target_weights[open_now]
            pending_direction[open_now] = next_direction[open_now]
            pending_nav[open_now] = nav
        else:
            end_weights[open_now] = target_weights[open_now]
            direction[open_now] = next_direction[open_now]

        trades = (end_weights - pretrade) * nav_growth
        gross_exposure = abs_weights.sum()
        marked_exposure = abs_weights[mark_now].sum()
        end_held = end_weights != 0.0
        abs_end_weights = np.abs(end_weights)
        values[i] = (
            gross_return,
            np.abs(trades).sum(),
            target_count,
            np.count_nonzero(held),
            np.count_nonzero(held & mark_now),
            np.count_nonzero(open_now),
            np.count_nonzero(trades),
            np.count_nonzero(end_held),
            np.count_nonzero(held & ~mark_now),
            np.count_nonzero(held & ~open_now),
            np.count_nonzero(end_held & ~forecast_present[i]),
            gross_exposure,
            abs_end_weights.sum(),
            marked_exposure,
            abs_weights[~mark_now].sum(),
            abs_weights[~open_now].sum(),
            abs_end_weights[~mark_now].sum(),
            abs_end_weights[~open_now].sum(),
            marked_exposure / gross_exposure if gross_exposure else np.nan,
            leverage[i],
        )
        if include_asset_details:
            asset_values[i, :, 0] = weights
            asset_values[i, :, 1] = pretrade
            asset_values[i, :, 2] = end_weights
            asset_values[i, :, 3] = trades
            asset_values[i, :, 4] = np.abs(trades)
            asset_values[i, :, 5] = weights * returns[i]
        weights = end_weights

    daily = pd.DataFrame(values, index=dates.rename("date"), columns=_DAILY_FIELDS)
    for name in _DAILY_FIELDS:
        if name.startswith("n_"):
            daily[name] = daily[name].astype(int)
    details = None
    if include_asset_details:
        index = pd.MultiIndex.from_product([dates, market.assets], names=["date", "asset"])
        details = pd.DataFrame(
            asset_values.reshape(-1, len(_ASSET_FIELDS)), index=index, columns=_ASSET_FIELDS
        )
        details["tradable"] = tradable.ravel()
        details["markable"] = markable.ravel()
        details["forecast_present"] = forecast_present.ravel()
    return daily, details


def evaluate_prepared(
    forecast: pd.Series,
    market: LedgerMarket,
    *,
    gate: pd.Series | None = None,
    annual_asset_vol_target: float = 0.15,
    execution_delay: Literal[0, 1] = 0,
    no_trade_threshold: float = 0.0,
    direction_mode: Literal["sign", "position"] = "sign",
    portfolio_vol_target: float | None = None,
    portfolio_vol_span: int = 60,
    portfolio_vol_min_periods: int = 20,
    portfolio_vol_adjust: bool = False,
    leverage_cap: float | None = None,
    trading_days: int = 252,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    liquidate_at_end: bool = False,
    include_asset_details: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate signals known at the decision close on the requested realized dates.

    Mark positions carried from the prior close before trading. Immediate orders
    fill at the decision close. Delayed orders fill at the next eligible local
    close and leave the first post-signal local close-to-close return to the
    previous book. No quote or a blocked fill preserves an existing position.
    Missing sizing inputs request a flat position at a locally eligible close.

    The target denominator counts assets with a forecast, positive volatility,
    and an eligible current close, plus positions or pending orders committed in
    inaccessible markets. A gate or a deadband preserves the executed direction
    while regular sizing continues. The 15% portfolio-level overlay is optional.
    It uses lagged raw portfolio volatility and starts with unit leverage.
    """
    if execution_delay not in (0, 1):
        raise ValueError("execution_delay must be 0 or 1 local sessions.")
    if direction_mode not in ("sign", "position"):
        raise ValueError("direction_mode must be 'sign' or 'position'.")
    if not np.isfinite(no_trade_threshold) or no_trade_threshold < 0.0:
        raise ValueError("no_trade_threshold must be finite and nonnegative.")
    for target in (annual_asset_vol_target, portfolio_vol_target, leverage_cap):
        if target is not None and (not np.isfinite(target) or target <= 0.0):
            raise ValueError("Volatility targets and the leverage cap must be positive.")
    if trading_days <= 0 or portfolio_vol_span < 2 or portfolio_vol_min_periods < 2:
        raise ValueError("Invalid portfolio volatility or annualization parameters.")

    def panel(series: pd.Series) -> pd.DataFrame:
        if list(series.index.names) != ["date", "asset"] or not series.index.is_unique:
            raise ValueError("Forecasts and gates need a unique (date, asset) index.")
        return series.unstack("asset")

    wide_signal = panel(forecast)
    if start is None and wide_signal.empty:
        raise ValueError("Provide start when the forecast is empty.")
    if start is None:
        start = wide_signal.index.min()
    left = market.dates.searchsorted(pd.Timestamp(start), side="left")
    right = len(market.dates) if end is None else market.dates.searchsorted(
        pd.Timestamp(end), side="right"
    )
    if right <= left:
        raise ValueError("The requested horizon has no market dates.")
    rows = slice(left, right)
    dates = market.dates[rows]
    signal = wide_signal.reindex(index=dates, columns=market.assets).to_numpy(
        dtype=float, na_value=np.nan
    )
    gate_values = None
    if gate is not None:
        gate_values = panel(gate).reindex(index=dates, columns=market.assets).eq(True)
        gate_values = gate_values.to_numpy(dtype=bool, na_value=False)
    leverage = np.ones(len(dates))
    simulation_args = (
        annual_asset_vol_target,
        execution_delay,
        no_trade_threshold,
        direction_mode,
        liquidate_at_end,
    )
    if portfolio_vol_target is not None:
        base, _ = _simulate(market, rows, signal, gate_values, leverage, *simulation_args, False)
        lagged_vol = (
            base["gross_return"]
            .ewm(
                span=portfolio_vol_span,
                min_periods=portfolio_vol_min_periods,
                adjust=portfolio_vol_adjust,
            )
            .std(bias=False)
            .shift(1)
            .to_numpy()
            * np.sqrt(trading_days)
        )
        np.divide(
            portfolio_vol_target,
            lagged_vol,
            out=leverage,
            where=np.isfinite(lagged_vol) & (lagged_vol > 0.0),
        )
        if leverage_cap is not None:
            leverage = np.minimum(leverage, leverage_cap)

    daily, details = _simulate(
        market, rows, signal, gate_values, leverage, *simulation_args, include_asset_details
    )
    if details is not None:
        return daily, details
    return daily


def evaluate_forecast(
    forecast: pd.Series,
    returns_wide: pd.DataFrame,
    annual_vol_wide: pd.DataFrame,
    *,
    prices_wide: pd.DataFrame | None = None,
    tradable_wide: pd.DataFrame | None = None,
    markable_wide: pd.DataFrame | None = None,
    **evaluation_options,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a forecast directly; reuse a prepared market for repeated calls."""
    market = prepare_ledger_market(
        returns_wide,
        annual_vol_wide,
        prices_wide=prices_wide,
        tradable_wide=tradable_wide,
        markable_wide=markable_wide,
    )
    return evaluate_prepared(forecast, market, **evaluation_options)


def net_returns(daily: pd.DataFrame, cost_bps: float) -> pd.Series:
    """Charge a one-way cost per unit traded, in beginning-of-day gross NAV units."""
    if not np.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError("Transaction cost must be finite and nonnegative.")
    return (daily["gross_return"] - daily["turnover"] * cost_bps * 1e-4).rename("net_return")
