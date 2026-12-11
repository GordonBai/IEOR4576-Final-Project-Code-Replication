"""Interpretable controls for the multiscale network experiment."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .paths import ARTIFACTS_DIR, EXTENSION_DIR, PROCESSED_DATA_DIR
from .robustness import paper_asset_classes
from .extension_models import (
    BLOCKS as MODEL_BLOCKS,
    chronological_split,
    load_extension_panel,
    test_rows,
)

WINDOWS = (252, 504, 756, 1008, 1260)
BLOCKS = {name: (block.signal_start, block.signal_end) for name, block in MODEL_BLOCKS.items()}


def save_frame(frame: pd.DataFrame, path: Path) -> None:
    """Keep previous complete data visible until a replacement is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}-{uuid.uuid4().hex}{path.suffix}")
    try:
        if path.suffix == ".csv":
            frame.to_csv(temp, index=False)
        elif path.suffix == ".parquet":
            frame.to_parquet(temp)
        else:
            raise ValueError(path.suffix)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def graph_folder(variant: str, recent: bool) -> Path:
    if variant == "original" and not recent:
        return ARTIFACTS_DIR / "robustness_checkpoint"
    return EXTENSION_DIR / "graphs" / variant


def class_peer_features(own: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Mean of other eligible families in the paper class, one vote per family.

    On a date with no other family in that class, use other eligible families
    across classes. A market never votes in its own predictor.
    """
    dates = own.index.get_level_values("date")
    assets = own.index.get_level_values("asset")
    shared = mapping.loc[mapping.mapping_type.eq("shared_family_proxy")]
    ids = shared.set_index("paper_ticker")["lseg_contrcode"].astype(str)
    family = assets.map(lambda a: ids.get(a, a))
    classes = assets.map(paper_asset_classes(assets.unique()))
    keys = pd.DataFrame({"date": dates, "group": classes, "family": family})
    values = own.reset_index(drop=True)
    family_values = values.groupby([keys.date, keys.group, keys.family], sort=False).mean()
    class_sum = family_values.groupby(level=["date", "group"]).transform("sum")
    class_count = family_values.groupby(level=["date", "group"]).transform("count")
    global_sum = family_values.groupby(level="date").transform("sum")
    global_count = family_values.groupby(level="date").transform("count")
    other_class = (class_sum - family_values) / (class_count - 1).replace(0, np.nan)
    other_all = (global_sum - family_values) / (global_count - 1).replace(0, np.nan)
    peers = other_class.fillna(other_all).reindex(pd.MultiIndex.from_frame(keys))
    peers.index = own.index
    return peers


def _fit(x: np.ndarray, y: np.ndarray, mask: np.ndarray):
    return make_pipeline(StandardScaler(), LinearRegression()).fit(x[mask], y[mask])


def run_controls(variant: str, recent: bool = False) -> None:
    cache = graph_folder(variant, recent)
    panel = load_extension_panel(variant, cache if (cache / "returns.parquet").exists() else None)
    idx = panel.target.index
    dates = panel.dates
    realized = panel.realization
    y = panel.target.to_numpy()
    own = panel.inputs["separate48"].iloc[:, :8]
    peers = class_peer_features(
        own, pd.read_csv(PROCESSED_DATA_DIR / "paper64_family_mapping_v3.csv")
    )
    x_own = own.to_numpy()
    x_peer = np.column_stack((x_own, peers.to_numpy()))
    z = np.split(panel.inputs["separate48"].iloc[:, 8:].to_numpy(), len(WINDOWS), axis=1)
    x_mean = panel.inputs["mean16"].to_numpy()
    difference = z[0] - z[-1]
    if not np.isfinite(x_peer).all():
        raise ValueError("Nonfinite peer features on graph-eligible rows")
    targets = ["2023-2025", "2026"] if recent else list(BLOCKS)[:5]
    for block in targets:
        split = chronological_split(panel, MODEL_BLOCKS[block].fit_cutoff)
        dev, inner, validation = split.development, split.training, split.validation
        val_start = split.validation_start
        unique_dev = dates[dev].unique()
        test = test_rows(panel, MODEL_BLOCKS[block])
        if not len(test):
            raise ValueError(f"No rows for {block}")
        full_mean = _fit(x_mean, y, dev).predict(x_mean[test])
        val_mean = _fit(x_mean, y, inner).predict(x_mean[validation])
        vote_count = np.zeros(len(full_mean), dtype=int)
        val_count = np.zeros(len(val_mean), dtype=int)
        for window in z:
            x = np.column_stack((x_own, window))
            vote_count += np.sign(_fit(x, y, dev).predict(x[test])) == np.sign(full_mean)
            val_count += np.sign(_fit(x, y, inner).predict(x[validation])) == np.sign(val_mean)
        approval = (val_count >= 4).mean()
        amplitude_threshold = np.quantile(np.abs(val_mean), 1.0 - approval)
        feature_scale = difference[dev].std(axis=0)
        feature_scale[feature_scale == 0] = 1
        divergence = np.sqrt(np.mean(np.square(difference / feature_scale), axis=1))
        cutoff = np.quantile(divergence[dev], 0.75)
        diagnostics = pd.DataFrame(
            {
                "mean16_forecast": full_mean,
                "window_votes": vote_count,
                "vote_gate": vote_count >= 4,
                "amplitude_gate": np.abs(full_mean) >= amplitude_threshold,
                "divergence": divergence[test],
                "high_divergence": divergence[test] >= cutoff,
            },
            index=idx[test],
        )
        out = EXTENSION_DIR / "mechanism" / variant
        save_frame(diagnostics, out / f"{block}.parquet")
        save_frame(
            pd.DataFrame(
                [
                    {
                        "block": block,
                        "development_dates": len(unique_dev),
                        "development_rows": dev.sum(),
                        "validation_start": val_start,
                        "last_train_realization": realized[inner].max(),
                        "last_development_realization": realized[dev].max(),
                        "validation_rows": validation.sum(),
                        "validation_vote_fraction": approval,
                        "amplitude_threshold": amplitude_threshold,
                        "disagreement_cutoff": cutoff,
                        "first_signal": dates[test].min(),
                        "last_signal": dates[test].max(),
                    }
                ]
            ),
            out / f"{block}_calibration.csv",
        )
        for name, design in (("peer16", x_peer), ("own8", x_own)):
            forecast = _fit(design, y, dev).predict(design[test])
            output = EXTENSION_DIR / "predictions" / variant / "ols" / name / "seed_7"
            save_frame(
                pd.DataFrame({"forecast": forecast}, index=idx[test]), output / f"{block}.parquet"
            )
        print(f"{variant} {block}: {len(test):,} forecasts and two directional gates", flush=True)
