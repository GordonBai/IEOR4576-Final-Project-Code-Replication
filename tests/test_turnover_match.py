import numpy as np
import pandas as pd

from network_momentum.extension_turnover_match import (
    diagnostic_span,
    nearest_span,
    smooth_signal,
)


def test_smoothing_is_causal_and_preserves_missing_forecasts():
    index = pd.date_range("2020-01-01", periods=5, name="date")
    panel = pd.DataFrame({"a": [1.0, np.nan, -1.0, -2.0, 4.0]}, index=index)
    panel.columns.name = "asset"
    full = smooth_signal(panel, 3)
    pd.testing.assert_series_equal(
        full.loc[: index[2]], smooth_signal(panel.iloc[:3], 3)
    )
    assert (index[1], "a") not in full.index
    assert full.loc[(index[2], "a")] == 0
    pd.testing.assert_series_equal(smooth_signal(panel, 1), panel.stack().dropna())


def test_turnover_matching_uses_only_turnover_and_refines_brackets():
    class Simulator:
        def turnover(self, span):
            return 1 / span

    target = 1 / 4.3
    selected = diagnostic_span(Simulator(), target)
    assert abs(Simulator().turnover(selected) - target) < 1e-5
    assert nearest_span({2: 0.75, 1: 0.25}, 0.5) == 1
