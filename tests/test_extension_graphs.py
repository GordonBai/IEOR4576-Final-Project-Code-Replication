from dataclasses import replace

import numpy as np
import pandas as pd

from network_momentum.config import DEFAULT_CONFIG
from network_momentum.extension_graphs import _build_graph_year, shared_family_decisions


def test_shared_proxy_representative_uses_only_coverage_before_first_test():
    dates = pd.to_datetime(["1999-12-30", "1999-12-31", "2000-01-03", "2000-01-04"])
    returns = pd.DataFrame(
        {
            "A": [0.02, np.nan, np.nan, np.nan],
            "B": [0.02, np.nan, 0.08, 0.09],
            "C": [0.03, 0.02, 0.05, np.nan],
        },
        index=dates,
    )
    mapping = pd.DataFrame(
        {
            "paper_ticker": ["A", "B", "C"],
            "lseg_contrcode": [10, 10, 20],
            "mapping_type": ["shared_family_proxy", "shared_family_proxy", "single"],
        }
    )
    decisions = shared_family_decisions(mapping, returns)
    assert decisions["retained_ticker"].tolist() == ["A"]
    assert decisions["dropped_ticker"].tolist() == ["B"]
    assert decisions["exact_return_overlap_count"].tolist() == [1]


def test_annual_graph_is_causal_and_retains_each_requested_normalized_panel(tmp_path):
    dates = pd.date_range("2022-12-20", "2024-01-02", freq="2D")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "asset"])
    feature = np.arange(1.0, len(index) + 1).reshape(len(index), 1)
    u = pd.DataFrame(feature, index=index, columns=["momentum"])
    config = replace(DEFAULT_CONFIG, graph=replace(DEFAULT_CONFIG.graph, lookbacks=(2, 3)))
    u.to_parquet(tmp_path / "U_winsorized.parquet")
    _, _, _, reused = _build_graph_year(tmp_path, 2023, {"input": "initial"}, config)
    assert not reused
    _, _, _, reused = _build_graph_year(tmp_path, 2023, {"input": "initial"}, config)
    assert reused

    shard = tmp_path / "annual" / "2023"
    graph = pd.read_parquet(shard / "ensemble_panel.parquet")
    # Two nodes with a positive edge normalize to unit off-diagonal weights.
    expected = u.loc[graph.index].to_numpy().reshape(-1, 2)[:, ::-1].reshape(-1, 1)
    np.testing.assert_allclose(graph.to_numpy(), expected, rtol=1e-12)
    assert graph.index.get_level_values("date").year.unique().tolist() == [2023]
    for horizon in config.graph.lookbacks:
        panel = pd.read_parquet(shard / f"lookback_{horizon}.parquet")
        pd.testing.assert_frame_equal(panel, graph, check_exact=False, rtol=1e-12)

    u.loc["2024"] = -1e6
    u.to_parquet(tmp_path / "U_winsorized.parquet")
    _, _, _, reused = _build_graph_year(tmp_path, 2023, {"input": "changed"}, config)
    assert not reused
    pd.testing.assert_frame_equal(graph, pd.read_parquet(shard / "ensemble_panel.parquet"))
