"""Regression tests for the extension panel and split boundaries."""

import json

import numpy as np
import pandas as pd
import pytest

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


def _run_versioned_ols(tmp_path) -> None:
    dates = pd.bdate_range("2022-11-01", "2023-01-10")
    ext.run_model_comparison(
        _panel(dates),
        variant="original",
        models=("ols",),
        inputs=("mean16",),
        blocks=("2023-2025",),
        root=tmp_path,
    )


def test_backend_change_cannot_reuse_or_relabel_a_complete_fit(tmp_path, monkeypatch) -> None:
    _run_versioned_ols(tmp_path)
    path = tmp_path / "predictions/original/ols/mean16/seed_7/2023-2025.json"
    recorded = path.read_bytes()
    installed_version = ext.version

    def changed_version(package):
        return "different" if package == "scikit-learn" else installed_version(package)

    monkeypatch.setattr(ext, "version", changed_version)
    with pytest.raises(RuntimeError, match="Learned-model backend changed"):
        _run_versioned_ols(tmp_path)
    assert path.read_bytes() == recorded


def test_unmarked_partial_cache_is_left_untouched(tmp_path) -> None:
    fit = tmp_path / "fits/original/ols/mean16/2023-01-01"
    fit.mkdir(parents=True)
    candidate = fit / "candidate_01.json"
    candidate.write_text('{"signature":"legacy"}')
    with pytest.raises(RuntimeError, match="Unversioned fit cache"):
        _run_versioned_ols(tmp_path)
    assert candidate.read_text() == '{"signature":"legacy"}'
    assert not (fit / "runtime.json").exists()


def test_auto_and_explicit_same_ft_device_reuse_one_prediction_signature(tmp_path, monkeypatch):
    panel = _panel(pd.bdate_range("2022-11-01", "2023-01-06"))
    runtime = {"backend": {"ft_device": "cpu"}, "backend_fingerprint": "test-cpu"}
    monkeypatch.setattr(ext, "_runtime", lambda model, settings: runtime)
    signatures = []

    def ready(path, signature, backend):
        signatures.append(signature)
        return True

    monkeypatch.setattr(ext, "_prediction_ready", ready)
    for device in ("cpu", "auto"):
        ext.run_model_comparison(
            panel,
            variant="original",
            models=("ft",),
            inputs=("ensemble16",),
            blocks=("2023-2025",),
            seeds=(7,),
            settings=ext.FitSettings(ft_device=device),
            root=tmp_path,
        )
    assert len(signatures) == 2 and signatures[0] == signatures[1]


def test_verified_legacy_backend_still_rejects_conflicting_artifact_versions(tmp_path) -> None:
    _run_versioned_ols(tmp_path)
    fit = tmp_path / "fits/original/ols/mean16/2023-01-01"
    forecasts = tmp_path / "predictions/original/ols/mean16"
    path = forecasts / "seed_7/2023-2025.json"
    record = json.loads(path.read_text())
    del record["backend_fingerprint"]
    (fit / "runtime.json").unlink()
    ext._ensure_fit_runtime(
        fit,
        forecasts,
        [ext.BLOCKS["2023-2025"]],
        ext._runtime("ols", ext.FitSettings()),
        legacy_provenance={"source": "known synthetic test run"},
    )
    path.write_text(json.dumps(record))
    _run_versioned_ols(tmp_path)
    record["runtime"]["versions"]["scikit-learn"] = "different"
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="lacks matching learned-model backend provenance"):
        _run_versioned_ols(tmp_path)
