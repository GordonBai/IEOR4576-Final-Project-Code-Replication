import numpy as np
import pandas as pd
import pytest

from network_momentum.extension_ledger import (
    evaluate_forecast,
    evaluate_prepared,
    load_execution_calendar,
    net_returns,
    prepare_ledger_market,
)


def observations(returns, forecasts, quotes=None):
    dates = pd.date_range("2024-01-01", periods=len(next(iter(returns.values()))), name="date")
    market = pd.DataFrame(returns, index=dates).rename_axis(columns="asset")
    signals = pd.DataFrame(forecasts, index=dates, columns=market.columns)
    vol = pd.DataFrame(0.15, index=dates, columns=market.columns)
    prices = None
    if quotes is not None:
        prices = pd.DataFrame(quotes, index=dates, columns=market.columns)
    return market, vol, signals.stack(future_stack=True), prices


def test_entry_closure_reopening_and_exit_follow_date_close_accounting():
    returns, vol, forecast, prices = observations(
        {"A": [0.0, np.nan, 0.20, 0.0], "B": [0.0, 0.0, 0.0, 0.0]},
        {"A": [1.0, np.nan, -1.0, np.nan], "B": [1.0, 1.0, 1.0, np.nan]},
    )
    dates = returns.index
    daily, detail = evaluate_forecast(forecast, returns, vol, include_asset_details=True)
    np.testing.assert_allclose(daily["gross_return"], [0.0, 0.0, 0.10, 0.0])
    assert daily.iloc[0]["turnover"] == pytest.approx(1.0)
    assert daily.iloc[1]["mark_coverage"] == pytest.approx(0.5)
    assert daily.iloc[1]["n_target_assets"] == 2
    assert detail.loc[(dates[1], "A"), "weight_after_trade"] == pytest.approx(0.5)
    assert detail.loc[(dates[1], "A"), "signed_trade"] == 0.0
    assert detail.loc[(dates[2], "A"), "weight_before_trade"] == pytest.approx(0.6 / 1.1)
    # Trade from +0.60 notional to -0.55 notional, a two-sided reversal.
    assert detail.loc[(dates[2], "A"), "signed_trade"] == pytest.approx(-1.15)
    # B also rebalances because the reopening mark changed total portfolio NAV.
    assert daily.iloc[2]["turnover"] == pytest.approx(1.20)
    assert daily.iloc[3]["turnover"] == pytest.approx(1.0)
    assert daily.iloc[3]["gross_exposure_after_trade"] == 0.0
    expected_net = [0.0 - 0.0001, 0.0, 0.10 - 1.20 * 0.0001, 0.0 - 0.0001]
    np.testing.assert_allclose(net_returns(daily, 1.0), expected_net)


def test_one_session_delay_carries_order_through_local_holiday_and_marks_first():
    returns, vol, forecast, _ = observations(
        {"A": [0.0, np.nan, 0.20, -0.10, 0.10]},
        {"A": [1.0, np.nan, -1.0, -1.0, -1.0]},
    )
    dates = returns.index
    daily, detail = evaluate_forecast(
        forecast, returns, vol, execution_delay=1, include_asset_details=True
    )
    assert daily.iloc[1]["turnover"] == 0.0
    assert daily.iloc[2]["gross_return"] == 0.0
    assert detail.loc[(dates[2], "A"), "weight_after_trade"] == pytest.approx(1.0)
    assert daily.iloc[3]["gross_return"] == pytest.approx(-0.10)
    # The sell command is sized at the second close, then filled at the third close.
    assert detail.loc[(dates[3], "A"), "weight_after_trade"] == pytest.approx(-1 / 0.90)
    assert daily.iloc[4]["gross_return"] == pytest.approx(-1 / 9)


def test_missing_return_is_not_an_exit_or_a_future_denominator_input():
    returns, vol, forecast, prices = observations(
        {"A": [0.0, np.nan, 0.10], "B": [0.0, 0.10, 0.10]},
        {"A": [1.0, np.nan, np.nan], "B": [1.0, 1.0, 1.0]},
        {"A": [100.0, np.nan, 110.0], "B": [100.0, 110.0, 121.0]},
    )
    daily, detail = evaluate_forecast(
        forecast, returns, vol, prices_wide=prices, include_asset_details=True
    )
    assert detail.iloc[0]["weight_after_trade"] == pytest.approx(0.5)
    assert daily.iloc[1]["gross_return"] == pytest.approx(0.05)
    assert daily.iloc[1]["gross_exposure_after_trade"] == pytest.approx(0.5 + 0.5 / 1.05)
    assert daily.iloc[2]["gross_return"] == pytest.approx(0.10 * (0.5 + 0.5 / 1.05))
    assert detail.loc[(returns.index[2], "A"), "weight_after_trade"] == 0.0


def test_disconnected_price_observation_allows_exit_without_reconstructing_return():
    returns, vol, forecast, prices = observations(
        {"A": [0.0, np.nan, np.nan, 0.1]},
        {"A": [1.0, np.nan, np.nan, np.nan]},
        {"A": [100.0, np.nan, 50.0, 55.0]},
    )
    daily = evaluate_forecast(forecast, returns, vol, prices_wide=prices)
    assert daily.iloc[1]["n_unmarked_held_assets"] == 1
    assert daily.iloc[2]["n_unmarked_held_assets"] == 1
    assert daily.iloc[2]["n_tradable_assets"] == 1
    assert daily.iloc[2]["gross_return"] == 0.0
    assert daily.iloc[2]["turnover"] == pytest.approx(1.0)
    assert daily.iloc[3]["n_held_assets"] == 0


def test_gate_and_deadband_keep_executed_direction_with_regular_sizing():
    returns, vol, forecast, _ = observations(
        {"A": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        {"A": [1.0, 0.2, 0.8, -0.1, -0.8, -0.8]},
    )
    gate = pd.Series([False, True, True, True, False, True], index=forecast.index)
    vol.iloc[3] = 0.30
    _, detail = evaluate_forecast(
        forecast, returns, vol, gate=gate, no_trade_threshold=0.20, include_asset_details=True
    )
    np.testing.assert_allclose(detail["weight_after_trade"], [0, 0, 1, 0.5, 1, -1])


def test_execution_calendar_separates_stale_marks_and_fills(tmp_path):
    returns, vol, forecast, prices = observations(
        {"A": [0.0, 0.0, 0.30, 0.0]},
        {"A": [1.0, -1.0, -1.0, -1.0]},
        {"A": [10.0, 10.0, 13.0, 13.0]},
    )
    model_keys_path = tmp_path / "model_data.parquet"
    volume_path = tmp_path / "contract_data.parquet"
    pd.DataFrame({"date_": returns.index, "active_futcode": 6, "paper_ticker": "A"}).to_parquet(
        model_keys_path
    )
    pd.DataFrame(
        {"date_": returns.index, "futcode": 6, "volume": [500.0, 0.0, 0.0, 5.0]}
    ).to_parquet(volume_path)
    calendar = load_execution_calendar(returns, model_keys_path, volume_path)
    assert calendar.tradable["A"].tolist() == [True, False, False, True]
    assert calendar.markable["A"].tolist() == [True, False, True, True]
    daily = evaluate_forecast(
        forecast,
        returns,
        vol,
        prices_wide=prices,
        tradable_wide=calendar.tradable,
        markable_wide=calendar.markable,
    )
    assert daily.iloc[1]["turnover"] == 0.0
    assert daily.iloc[1]["mark_coverage"] == 0.0
    assert daily.iloc[2]["gross_return"] == pytest.approx(0.30)
    assert daily.iloc[2]["turnover"] == 0.0
    assert daily.iloc[2]["mark_coverage"] == 1.0
    assert daily.iloc[3]["turnover"] == pytest.approx(2.0)


@pytest.mark.parametrize("delay", [0, 1])
def test_lagged_overlay_and_positions_survive_future_truncation(delay):
    returns, vol, forecast, _ = observations(
        {"A": [0.0, -0.10, 0.12, 0.08, -0.20, -0.05, 0.17, 0.06]},
        {"A": [1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0]},
    )
    options = {
        "execution_delay": delay,
        "portfolio_vol_target": 0.15,
        "portfolio_vol_min_periods": 2,
        "leverage_cap": 3.0,
    }
    market = prepare_ledger_market(returns, vol)
    raw = evaluate_prepared(forecast, market, execution_delay=delay)
    scaled = evaluate_prepared(forecast, market, **options)
    lagged_vol = raw["gross_return"].ewm(
        span=60, adjust=False, min_periods=2
    ).std().shift() * np.sqrt(252)
    expected = (0.15 / lagged_vol.where(lagged_vol > 0)).clip(upper=3).fillna(1.0)
    np.testing.assert_allclose(scaled["leverage"], expected)
    cutoff = returns.index[-3]
    subset = forecast.loc[(slice(None, cutoff), slice(None))]
    prefix = evaluate_forecast(subset, returns.loc[:cutoff], vol.loc[:cutoff], **options)
    pd.testing.assert_frame_equal(scaled.loc[:cutoff], prefix)


def test_announced_final_liquidation_only_exits_accessible_markets():
    returns, vol, forecast, _ = observations(
        {"A": [0.0, np.nan], "B": [0.0, 0.0]},
        {"A": [1.0, np.nan], "B": [1.0, 1.0]},
    )
    daily, detail = evaluate_forecast(
        forecast, returns, vol, liquidate_at_end=True, include_asset_details=True
    )
    assert daily.iloc[-1]["turnover"] == pytest.approx(0.5)
    assert daily.iloc[-1]["gross_exposure_after_trade"] == pytest.approx(0.5)
    assert daily.iloc[-1]["unmarked_exposure_after_trade"] == pytest.approx(0.5)
    assert daily.iloc[-1]["closed_exposure_after_trade"] == pytest.approx(0.5)
    assert daily.iloc[-1]["n_held_without_forecast_after_trade"] == 1
    assert detail.iloc[-2]["weight_after_trade"] == pytest.approx(0.5)
    assert detail.iloc[-1]["weight_after_trade"] == 0.0
