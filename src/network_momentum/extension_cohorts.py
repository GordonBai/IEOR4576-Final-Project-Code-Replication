"""Fixed-quantity signal cohorts with exits after a set number of local sessions."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from .extension_ledger import LedgerMarket, _ASSET_FIELDS, _DAILY_FIELDS


def evaluate_cohorts(
    forecast: pd.Series,
    market: LedgerMarket,
    *,
    holding_period: int = 5,
    execution_delay: Literal[0, 1] = 1,
    annual_asset_vol_target: float = 0.15,
    direction_mode: Literal["sign", "position"] = "sign",
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    liquidate_at_end: bool = False,
    include_asset_details: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Open one sleeve per signal date using one holding-period share of capital.

    With delay one, a signal sizes its proposed dollar notional at the decision
    close and enters at the next eligible local close. The sleeve carries price
    risk through the following holding_period local close-to-close intervals
    before exiting. A closed market neither ages nor fills sleeves. The existing
    sleeves' quantities remain fixed between the entry and expiry, and the
    actual trade for a market is the net of all same-close entries and exits.
    """
    if not isinstance(holding_period, (int, np.integer)) or holding_period < 1:
        raise ValueError("holding_period must be a positive integer.")
    if execution_delay not in (0, 1):
        raise ValueError("execution_delay must be 0 or 1 local sessions.")
    if direction_mode not in ("sign", "position"):
        raise ValueError("direction_mode must be 'sign' or 'position'.")
    if not np.isfinite(annual_asset_vol_target) or annual_asset_vol_target <= 0.0:
        raise ValueError("annual_asset_vol_target must be finite and positive.")
    if list(forecast.index.names) != ["date", "asset"] or not forecast.index.is_unique:
        raise ValueError("Forecasts need a unique (date, asset) index.")
    wide = forecast.unstack("asset")
    if start is None and wide.empty:
        raise ValueError("Provide start when the forecast is empty.")
    if start is None:
        start = wide.index.min()
    left = market.dates.searchsorted(pd.Timestamp(start), side="left")
    right = len(market.dates) if end is None else market.dates.searchsorted(
        pd.Timestamp(end), side="right"
    )
    if right <= left:
        raise ValueError("The requested horizon has no market dates.")
    dates = market.dates[left:right]
    rows = slice(left, right)
    signals = wide.reindex(index=dates, columns=market.assets).to_numpy(
        dtype=float, na_value=np.nan
    )
    present = np.isfinite(signals)
    directions = np.where(present, np.sign(signals) if direction_mode == "sign" else signals, 0.0)
    tradable = market.tradable[rows]
    markable = market.markable[rows]
    returns = market.returns[rows]
    growth = market.growth[rows]
    unit_weights = market.inverse_vol[rows] * (annual_asset_vol_target / holding_period)
    eligible = tradable & present & (unit_weights > 0)
    n_assets = len(market.assets)
    sleeves = np.zeros((holding_period, n_assets))
    next_slots = np.zeros(n_assets, dtype=int)
    pending = np.zeros(n_assets)
    nav = 1.0
    weights = np.zeros(n_assets)
    values = np.empty((len(dates), len(_DAILY_FIELDS)))
    sleeve_stats = np.empty((len(dates), 3))
    if include_asset_details:
        asset_values = np.empty((len(dates), n_assets, len(_ASSET_FIELDS)))
        open_sleeves = np.empty((len(dates), n_assets), dtype=int)

    for i, date in enumerate(dates):
        can_fill = tradable[i]
        can_mark = markable[i]
        fill_assets = np.flatnonzero(can_fill)
        fill_slots = next_slots[fill_assets]
        gross_return = float(weights @ returns[i])
        nav_growth = 1.0 + gross_return
        if nav_growth <= 0.0 or not np.isfinite(nav_growth):
            raise ValueError(f"Portfolio equity became nonpositive on {date.date()}.")
        nav *= nav_growth
        sleeves *= growth[i] / nav_growth
        pretrade = sleeves.sum(axis=0)
        closed_commitment = ~can_fill & ((sleeves != 0.0).any(axis=0) | (pending != 0.0))
        target_count = np.count_nonzero(eligible[i] | closed_commitment)
        target = np.where(
            eligible[i], directions[i] * unit_weights[i] / max(1, target_count), 0.0
        )

        if liquidate_at_end and i == len(dates) - 1:
            sleeves[:, fill_assets] = 0.0
            pending.fill(0.0)
        elif execution_delay:
            sleeves[fill_slots, fill_assets] = pending[fill_assets] / nav
            pending[fill_assets] = target[fill_assets] * nav
        else:
            sleeves[fill_slots, fill_assets] = target[fill_assets]
        next_slots[fill_assets] = (fill_slots + 1) % holding_period

        end_weights = sleeves.sum(axis=0)
        trades = (end_weights - pretrade) * nav_growth
        absolute_start = np.abs(weights)
        absolute_end = np.abs(end_weights)
        gross_exposure = absolute_start.sum()
        marked_exposure = absolute_start[can_mark].sum()
        held = weights != 0.0
        held_after_trade = end_weights != 0.0
        values[i] = (
            gross_return,
            np.abs(trades).sum(),
            target_count,
            np.count_nonzero(held),
            np.count_nonzero(held & can_mark),
            len(fill_assets),
            np.count_nonzero(trades),
            np.count_nonzero(held_after_trade),
            np.count_nonzero(held & ~can_mark),
            np.count_nonzero(held & ~can_fill),
            np.count_nonzero(held_after_trade & ~present[i]),
            gross_exposure,
            absolute_end.sum(),
            marked_exposure,
            absolute_start[~can_mark].sum(),
            absolute_start[~can_fill].sum(),
            absolute_end[~can_mark].sum(),
            absolute_end[~can_fill].sum(),
            marked_exposure / gross_exposure if gross_exposure else np.nan,
            1.0,
        )
        sleeve_stats[i, 0] = np.count_nonzero(sleeves)
        sleeve_stats[i, 1] = np.count_nonzero(pending)
        sleeve_stats[i, 2] = np.abs(sleeves).sum()
        if include_asset_details:
            asset_values[i, :, 0] = weights
            asset_values[i, :, 1] = pretrade
            asset_values[i, :, 2] = end_weights
            asset_values[i, :, 3] = trades
            asset_values[i, :, 4] = np.abs(trades)
            asset_values[i, :, 5] = weights * returns[i]
            open_sleeves[i] = np.count_nonzero(sleeves, axis=0)
        weights = end_weights

    daily = pd.DataFrame(values, index=dates.rename("date"), columns=_DAILY_FIELDS)
    daily["n_active_sleeves"] = sleeve_stats[:, 0]
    daily["n_pending_entries"] = sleeve_stats[:, 1]
    daily["sleeve_gross_exposure_after_trade"] = sleeve_stats[:, 2]
    for name in daily.columns:
        if name.startswith("n_"):
            daily[name] = daily[name].astype(int)
    if not include_asset_details:
        return daily
    index = pd.MultiIndex.from_product([dates, market.assets], names=["date", "asset"])
    details = pd.DataFrame(
        asset_values.reshape(-1, len(_ASSET_FIELDS)), index=index, columns=_ASSET_FIELDS
    )
    details["tradable"] = tradable.ravel()
    details["markable"] = markable.ravel()
    details["forecast_present"] = present.ravel()
    details["n_active_sleeves"] = open_sleeves.ravel()
    return daily, details
