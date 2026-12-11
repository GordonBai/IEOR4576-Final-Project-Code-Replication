"""Regression tests for the extension panel and split boundaries."""

import json

import numpy as np
import pandas as pd

from network_momentum import extension_models as ext


def _panel(dates: pd.DatetimeIndex) -> ext.ExtensionPanel:
    assets = ["A", "B"]
    index = pd.MultiIndex.from_product((dates, assets), names=("date", "asset"))
    own = pd.DataFrame(
        np.arange(len(index) * 8, dtype=float).reshape(-1, 8),
        index=index,
        columns=[f"feature_{number}" for number in range(8)],
    )
    returns = pd.DataFrame(0.1, index=dates, columns=assets)
    returns.loc[dates[3], "A"] = np.nan
    volatility = pd.DataFrame(0.5, index=dates, columns=assets)
    return ext.build_extension_panel(
        own,
        own + 99,
        {days: own + i for i, days in enumerate(ext.LOOKBACKS)},
        returns,
        volatility,
    )


def test_aligns_all_features_and_keeps_forecast_rows_with_unknown_target() -> None:
    dates = pd.bdate_range("1999-12-10", "2000-01-10")
    panel = _panel(dates)
    assert [frame.shape[1] for frame in panel.inputs.values()] == [8, 16, 16, 48]
    assert all(frame.index.equals(panel.target.index) for frame in panel.inputs.values())
    valid_now = (dates[2], "A")
    absent_now = (dates[3], "A")
    assert valid_now in panel.target.index
    assert np.isnan(panel.target.loc[valid_now])
    assert absent_now not in panel.target.index
    row = panel.target.index.get_loc(valid_now)
    assert panel.realization[row] == dates[3]
    own = panel.inputs["mean16"].loc[valid_now].to_numpy()[:8]
    mean = panel.inputs["mean16"].loc[valid_now].to_numpy()[8:]
    ensemble = panel.inputs["ensemble16"].loc[valid_now].to_numpy()[8:]
    np.testing.assert_allclose(mean, own + 2)
    np.testing.assert_allclose(ensemble, own + 99)


def test_uses_label_dates_for_both_expanding_and_validation_purges() -> None:
    dates = pd.bdate_range("1999-11-01", "2000-01-14")
    panel = _panel(dates)
    split = ext.chronological_split(panel, "2000-01-01")
    last_development_date = pd.Timestamp("1999-12-30")
    ignored_signal_date = pd.Timestamp("1999-12-31")
    assert panel.dates[split.development].max() == last_development_date
    assert panel.realization[split.development].max() == ignored_signal_date
    assert panel.realization[split.training].max() < split.validation_start
    assert panel.dates[split.validation].min() == split.validation_start
    purge_date = dates[dates.get_loc(split.validation_start) - 1]
    assert any(panel.dates[split.development] == purge_date)
    assert not any(panel.dates[split.training] == purge_date)
    for mask in (split.training, split.validation, split.development):
        assert not panel.target[mask].isna().any()


def test_audited_historical_boundary_removes_labels_realized_next_year() -> None:
    dates = pd.bdate_range("2022-12-22", "2023-01-03")
    panel = _panel(dates)
    block = ext.BLOCKS["2020-2022"]
    rows = ext.test_rows(panel, block)
    assert panel.dates[rows].max() == pd.Timestamp("2022-12-29")
    assert panel.realization[rows].max() == pd.Timestamp("2022-12-30")
    assert panel.target.iloc[rows].isna().any()


def test_two_recent_blocks_share_one_frozen_fit(tmp_path) -> None:
    early = pd.bdate_range("2022-11-01", "2023-01-06")
    late = pd.bdate_range("2025-12-29", "2026-01-07")
    panel = _panel(early.append(late))
    ext.run_model_comparison(
        panel,
        variant="original",
        models=("ols",),
        inputs=("mean16",),
        blocks=("2023-2025", "2026"),
        root=tmp_path,
    )
    output = tmp_path / "predictions/original/ols/mean16/seed_7"
    first = json.loads((output / "2023-2025.json").read_text())
    second = json.loads((output / "2026.json").read_text())
    assert first["fit_signature"] == second["fit_signature"]
    assert first["final_development"]["last_realization"] == "2022-12-30"
    prediction = pd.read_parquet(output / "2026.parquet")
    assert prediction.index.names == ["date", "asset"]
    assert prediction.columns.tolist() == ["forecast"]
    assert prediction.index.get_level_values("date").max() == late[-1]
    assert second["forecast_rows_without_label"] == 2

    # A complete sidecar must not let a truncated forecast pass the resume check.
    damaged = output / "2026.parquet"
    damaged.write_bytes(b"interrupted prediction")
    ext.run_model_comparison(
        panel,
        variant="original",
        models=("ols",),
        inputs=("mean16",),
        blocks=("2026",),
        root=tmp_path,
    )
    pd.testing.assert_frame_equal(prediction, pd.read_parquet(damaged))
    repaired_metadata = json.loads((output / "2026.json").read_text())
    assert repaired_metadata["forecast_sha256"] == second["forecast_sha256"]
