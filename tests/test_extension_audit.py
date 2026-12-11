"""Independent checks of execution clocks, paired inference, and signal sources."""

import numpy as np
import pandas as pd
import pytest

from network_momentum import extension_latency as latency
from network_momentum.extension_cohorts import evaluate_cohorts
from network_momentum.extension_implementation import roll_ledger
from network_momentum.extension_inference import paired_score
from network_momentum.extension_ledger import net_returns, prepare_ledger_market


@pytest.mark.parametrize("stage", ["history", "holdout", "coverage"])
def test_latency_original_panel_source_for_each_stage(monkeypatch, stage):
    """Stop after resolving the graph path, before loading any outcome data."""

    class SourceSelected(Exception):
        pass

    captured = []

    def capture(variant, graph_dir=None):
        captured.append((variant, graph_dir))
        raise SourceSelected

    monkeypatch.setattr(latency, "price_inputs", lambda: (None, None, None))
    monkeypatch.setattr(latency, "load_extension_panel", capture)
    with pytest.raises(SourceSelected):
        latency.run_latency("original", stage)
    expected = None if stage == "history" else latency.EXTENSION_DIR / "graphs" / "original"
    assert captured == [("original", expected)]


def test_fill_label_equals_return_of_one_fixed_quantity_vintage_between_local_closes():
    dates = pd.bdate_range("2000-01-03", periods=6, name="date")
    returns = pd.DataFrame({"A": [0.0, 0.12, np.nan, 0.20, -0.25, 0.10]}, index=dates)
    prices = pd.DataFrame({"A": [100, 112, np.nan, 134.4, 100.8, 110.88]}, index=dates)
    annual_vol = pd.DataFrame(0.15, index=dates, columns=returns.columns)
    market = prepare_ledger_market(returns, annual_vol, prices_wide=prices)
    index = pd.MultiIndex.from_tuples([(dates[0], "A")], names=["date", "asset"])
    forecast = pd.Series(1.0, index=index)

    book = evaluate_cohorts(forecast, market, holding_period=2, execution_delay=1)
    label = latency.local_targets(returns, prices, annual_vol / np.sqrt(252), 2).loc[index[0]]
    realized = (1.0 + book.gross_return).prod() - 1.0
    raw_label = label["fill"] * (0.15 / np.sqrt(252)) * np.sqrt(2)

    assert label.label_end == dates[4]
    assert raw_label == pytest.approx(100.8 / 112 - 1)
    assert realized == pytest.approx(0.5 * raw_label)
    assert book.loc[dates[2], "turnover"] == 0
    assert book.loc[dates[4], "gross_exposure_after_trade"] == 0


def test_roll_charges_old_and_new_contract_legs_once_in_starting_nav_units():
    date = pd.Timestamp("2002-03-05")
    assets = ["increase", "unchanged", "reverse", "ordinary"]
    index = pd.MultiIndex.from_product([[date], assets], names=["date", "asset"])
    before = np.array([0.1, -0.2, -0.3, 0.4])
    after = np.array([0.2, -0.2, 0.1, 0.3])
    detail = pd.DataFrame({"weight_before_trade": before, "weight_after_trade": after}, index=index)
    flags = pd.Series([True, True, True, False], index=index)
    gross = 0.08
    rebalanced = np.abs(after - before).sum() * (1 + gross)
    ledger = pd.DataFrame({"turnover": [rebalanced], "gross_return": [gross]}, index=[date])
    charged = roll_ledger(ledger, detail, flags)

    # Three rolled assets use both legs. The ordinary asset uses the change.
    expected = ((0.1 + 0.2) + (0.2 + 0.2) + (0.3 + 0.1) + 0.1) * (1.0 + gross)
    assert charged.turnover.iloc[0] == pytest.approx(expected)
    assert charged.roll_increment.iloc[0] == pytest.approx(expected - rebalanced)
    assert net_returns(charged, 1).iloc[0] == pytest.approx(gross - 0.0001 * expected)


def test_paired_mse_interval_jointly_resamples_daily_loss_and_asset_counts():
    dates = pd.bdate_range("2003-03-03", periods=4)
    left = pd.DataFrame(
        {
            "sse": [1, 3, 7, 40],
            "count": [1, 3, 2, 10],
            "high_sse": [0, 0, 0, 0],
            "high_count": [0, 0, 0, 0],
        },
        index=dates,
    )
    right = left.assign(sse=[0, 3, 11, 10])
    (stat,) = paired_score(left, right, ["2000-2004"], length=2)

    # Enumerate the nine pairs of two-date blocks independently of production code.
    loss = np.array([1, 0, -4, 30])
    counts = np.array([1, 3, 2, 10])
    ratios = []
    for first in range(3):
        for second in range(3):
            sampled = [first, first + 1, second, second + 1]
            ratios.append(loss[sampled].sum() / counts[sampled].sum())
    assert stat["estimate"] == pytest.approx(loss.sum() / counts.sum())
    assert stat["n"] == counts.sum()
    # Both extremes have mass 1/9, above the 2.5% tails for the frozen RNG seed.
    assert stat["lo95"] == pytest.approx(min(ratios))
    assert stat["hi95"] == pytest.approx(max(ratios))
