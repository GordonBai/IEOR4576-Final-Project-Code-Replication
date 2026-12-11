"""Publish PDF-grid training progress and individual completed OOS scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from network_momentum.extension_controls import save_frame
from network_momentum.extension_evaluation import price_inputs
from network_momentum.extension_models import BLOCKS, HISTORICAL_BLOCKS
from network_momentum.paths import EXTENSION_DIR


def atomic_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read_latest(checksums=False):
    r, _, v = price_inputs()
    y = (r.loc[:"2022"].shift(-1) / v.loc[:"2022"]).stack(future_stack=True)
    rows = []
    cells = []
    base = EXTENSION_DIR / "predictions" / "original"
    for model in ("ols", "xgb", "rf", "ft"):
        seeds = [7] if model == "ols" else [7, 42, 2026]
        for name in ("ensemble16", "separate48"):
            for block in HISTORICAL_BLOCKS:
                fit_folder = (
                    EXTENSION_DIR / "fits" / "original" / model / name / BLOCKS[block].fit_cutoff
                )
                completed = 0
                for seed in seeds:
                    file = base / model / name / f"seed_{seed}" / f"{block}.parquet"
                    info = file.with_suffix(".json")
                    if not (file.is_file() and info.is_file()):
                        continue
                    meta = json.loads(info.read_text())
                    f = pd.read_parquet(file, columns=["forecast"]).forecast
                    if not f.index.is_unique or not np.isfinite(f).all():
                        raise ValueError(f"Invalid forecast file {file}")
                    if checksums:
                        checksum = hashlib.sha256(file.read_bytes()).hexdigest()
                        stored = meta.get("forecast_sha256")
                        if checksum != stored:
                            raise ValueError(f"Unverified checksum for {file}")
                    labels = y.reindex(f.index)
                    loss = (labels - f) ** 2
                    rows.append(
                        dict(
                            model=model,
                            inputs=name,
                            block=block,
                            seed=seed,
                            n_forecast=len(f),
                            n_labelled=int(loss.notna().sum()),
                            mse=loss.mean(),
                        )
                    )
                    completed += 1
                candidates = len(list(fit_folder.glob("candidate_*.json")))
                cells.append(
                    dict(
                        model=model,
                        inputs=name,
                        block=block,
                        candidates_done=candidates,
                        candidates_required=1 if model == "ols" else 12,
                        seed_files=completed,
                        required_files=len(seeds),
                    )
                )
    root = EXTENSION_DIR / "live"
    root.mkdir(exist_ok=True, parents=True)
    save_frame(pd.DataFrame(rows), root / "completed_test_scores.csv")
    save_frame(pd.DataFrame(cells), root / "cells.csv")
    state = dict(
        as_of=datetime.now(timezone.utc).isoformat(),
        completed_seed_files=len(rows),
        required_seed_files=sum(c["required_files"] for c in cells),
        stochastic_candidates_done=sum(c["candidates_done"] for c in cells if c["model"] != "ols"),
        stochastic_candidates_required=360,
    )
    atomic_json(root / "progress.json", state)
    print(
        f'{state["as_of"]}: {len(rows)}/{state["required_seed_files"]} final OOS predictions, '
        f'{state["stochastic_candidates_done"]}/360 stochastic validation fits',
        flush=True,
    )
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--watch",
        action="store_true",
        help="Refresh local summary files until all grid cells finish",
    )
    p.add_argument("--interval", type=float, default=60)
    p.add_argument("--checksums", action="store_true")
    a = p.parse_args()
    if not a.watch:
        read_latest(a.checksums)
    else:
        while True:
            s = read_latest(a.checksums)
            if (
                s["completed_seed_files"] == s["required_seed_files"]
                and s["stochastic_candidates_done"] == 360
            ):
                break
            time.sleep(max(1, a.interval))
