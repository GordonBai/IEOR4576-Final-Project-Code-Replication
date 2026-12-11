import numpy as np
import pandas as pd
import pytest

from network_momentum.extension_cohorts import evaluate_cohorts
from network_momentum.extension_ledger import evaluate_prepared, prepare_ledger_market


def market_and_signals(returns, forecasts):
    dates = pd.date_range("2025-01-01", periods=len(next(iter(returns.values()))), name="date")
    returns = pd.DataFrame(returns, index=dates).rename_axis(columns="asset")
    vol = pd.DataFrame(0.15, index=dates, columns=returns.columns)
    forecast = pd.DataFrame(forecasts, index=dates, columns=returns.columns)
    return prepare_ledger_market(returns, vol), forecast.stack(future_stack=True)


@pytest.mark.parametrize("delay", [0, 1])
def test_one_sleeve_has_same_positions_and_turnover_as_primary_ledger(delay):
    market, forecast = market_and_signals(
        {"A": [0.0, 0.2, -0.1, 0.0, 0.3], "B": [0.0, -0.02, 0.1, 0.06, 0.01]},
        {"A": [1.0, -0.4, 0.7, 0.1, np.nan], "B": [0.2, 0.8, -0.1, np.nan, 0.7]},
    )
    options = {"execution_delay": delay, "direction_mode": "position"}
    reference = evaluate_prepared(forecast, market, **options)
    cohort = evaluate_cohorts(forecast, market, holding_period=1, **options)
    pd.testing.assert_frame_equal(reference, cohort[reference.columns], check_exact=False)


def test_offsetting_entries_and_expiries_net_before_costs():
    market, forecast = market_and_signals(
        {"A": [0.0, 0.0, 0.0, 0.0, 0.0]},
        {"A": [1.0, -1.0, 1.0, -1.0, 1.0]},
    )
    cohort = evaluate_cohorts(forecast, market, holding_period=2, execution_delay=1)
    np.testing.assert_allclose(cohort["turnover"], [0.0, 0.5, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(cohort["gross_exposure_after_trade"], [0.0, 0.5, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(cohort["sleeve_gross_exposure_after_trade"], [0, 0.5, 1, 1, 1])
    assert cohort["n_active_sleeves"].tolist() == [0, 1, 2, 2, 2]


def test_fixed_quantity_carries_across_a_holiday_and_ends_after_two_local_sessions():
    market, forecast = market_and_signals(
        {"A": [0.0, 0.0, np.nan, 0.20, -0.10, 0.10]},
        {"A": [1.0, np.nan, np.nan, np.nan, np.nan, np.nan]},
    )
    cohort, details = evaluate_cohorts(
        forecast, market, holding_period=2, execution_delay=1, include_asset_details=True
    )
    assert details.iloc[1]["weight_after_trade"] == pytest.approx(0.5)
    assert details.iloc[2]["turnover"] == 0.0
    assert not details.iloc[2]["tradable"]
    assert details.iloc[3]["gross_return"] == pytest.approx(0.10)
    assert details.iloc[3]["weight_after_trade"] == pytest.approx(0.6 / 1.1)
    assert details.iloc[4]["gross_return"] == pytest.approx(-0.06 / 1.1)
    assert details.iloc[4]["turnover"] == pytest.approx(0.54 / 1.1)
    assert details.iloc[4]["weight_after_trade"] == 0.0
    assert cohort.iloc[5]["gross_return"] == 0.0


def test_end_liquidation_drops_pending_orders_and_preserves_unavailable_positions():
    market, forecast = market_and_signals(
        {"A": [0.0, 0.0, np.nan], "B": [0.0, 0.10, 0.07]},
        {"A": [1.0, -1.0, np.nan], "B": [1.0, 1.0, 1.0]},
    )
    cohort, details = evaluate_cohorts(
        forecast,
        market,
        holding_period=5,
        execution_delay=1,
        liquidate_at_end=True,
        include_asset_details=True,
    )
    assert cohort.iloc[-1]["n_pending_entries"] == 0
    assert cohort.iloc[-1]["n_active_sleeves"] == 1
    assert details.iloc[-1]["weight_after_trade"] == 0.0
    assert details.iloc[-2]["weight_after_trade"] > 0.0
    assert cohort.iloc[-1]["closed_exposure_after_trade"] == pytest.approx(
        cohort.iloc[-1]["gross_exposure_after_trade"]
    )
