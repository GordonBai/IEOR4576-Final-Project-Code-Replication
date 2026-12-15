import numpy as np
import pandas as pd
import pytest

from network_momentum.extension_daily_settlement import settle_pair, terminal_positions


def test_terminal_exposure_preserves_age_and_starting_nav_units():
    dates = pd.to_datetime(["2025-01-01", "2025-03-01"])
    ledger = pd.DataFrame(
        {"gross_return": [0.01, 0.05], "gross_exposure_after_trade": [0.4, 0.3],
         "unmarked_exposure_after_trade": [0, 0.3]}, index=dates
    )
    asset = pd.DataFrame(
        {"weight_after_trade": [0.3, 0.0], "tradable": [False, True], "markable": [False, True]},
        index=pd.MultiIndex.from_product([dates[-1:], ["A", "B"]], names=["date", "asset"]),
    )
    positions = terminal_positions(
        ledger, asset, pd.DataFrame({"A": [100.0, np.nan], "B": [50, 55]}, index=dates),
        pd.Series({"A": "family_1"}),
    ).set_index("asset")
    assert positions.index.tolist() == ["A"]
    assert positions.at["A", "family"] == "family_1"
    assert positions.at["A", "last_quote_age_days"] == 59
    assert positions.at["A", "shock_weight"] == pytest.approx(0.315)


def test_pair_groups_aliases_and_limits_stale_scope():
    left = pd.DataFrame({"gross_return": [0.02, -0.01, 0.01], "turnover": [1, 0, 0]})
    right = pd.DataFrame({"gross_return": [0.02, -0.01, 0.01], "turnover": [0, 0, 0]})
    lp = pd.DataFrame({
        "family": ["shared", "shared", "fresh"], "shock_weight": [0.5, -0.3, 0.4],
        "last_quote_age_days": [31, 31, 30],
    })
    rp = pd.DataFrame({
        "family": ["shared"], "shock_weight": [0.1], "last_quote_age_days": [31],
    })
    outcomes = {scope: (bounds, witness) for scope, bounds, witness in settle_pair(left, right, lp, rp)}
    for scope, width in (("all", 0.5), ("over_30d", 0.1)):
        bounds, witness = outcomes[scope]
        assert bounds["mean_gap"] == pytest.approx(-252 / 3 * 0.0001)
        assert bounds["mean_max"] - bounds["mean_gap"] == pytest.approx(252 / 3 * 0.1 * width)
        assert bounds["mean_ranking"] == "reversible"
        assert (witness.shock_at_mean_max.abs() <= 0.10).all()
    assert outcomes["over_30d"][1].family.tolist() == ["shared"]
