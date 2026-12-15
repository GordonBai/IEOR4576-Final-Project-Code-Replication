"""Verify the recent RF and FT fits, then import missing predictions without retraining.

The default reads locally completed runs. With --cluster-output, RF16 is local and
the other three runs come from an independently staged copy of the remote output.
Local Mac fit checkpoints stay separate from Linux fits. Only the verified forecasts
and metadata are needed for the common portfolio replay in script 26.
"""

import json
import shutil
from argparse import ArgumentParser
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from network_momentum.extension_models import (
    BLOCKS,
    FINAL_SEEDS,
    SEARCH_SEED,
    _checksum,
    _rows_signature,
    candidate_grid,
    chronological_split,
    load_extension_panel,
    test_rows,
)
from network_momentum.extension_supplement import ROOT, TABLES
from network_momentum.paths import EXTENSION_DIR

RECENT = ("2023-2025", "2026")
CUTOFF = "2023-01-01"


def read(path):
    return json.loads(path.read_text())


def verify(panel, model, inputs, cluster):
    remote = cluster is not None and (model, inputs) != ("rf", "ensemble16")
    base = cluster if remote else ROOT
    key = model + inputs[-2:]
    location = Path("original", model, inputs)
    fit = base / "fits" / location / CUTOFF
    book = read(fit / "selection.json")
    backend = read(fit / "runtime.json")
    receipt = read(base / f"{key}.verified.json") if remote else {}
    if remote:
        assert receipt["key"] == key and len(receipt["predictions"]) == 6
        assert receipt["selected"] == book["selected"]
    grid = candidate_grid(model)
    assert len(grid) == 12 and book["search_seed"] == SEARCH_SEED
    assert [r["parameters"] for r in book["candidates"]] == grid
    assert book["selected"] == min(book["candidates"], key=lambda r: r["validation_mse"])
    backend_id = backend["backend_fingerprint"]
    assert backend_id == book["backend_fingerprint"]
    split = chronological_split(panel, CUTOFF)
    frame = panel.inputs[inputs]
    x = frame.to_numpy(dtype=np.float32)
    dev = split.development
    extra = np.column_stack(
        (panel.target.to_numpy()[dev], split.training[dev], split.validation[dev])
    )
    candidates = []
    for i, trial in enumerate(book["candidates"], 1):
        assert trial == read(fit / f"candidate_{i:02d}.json")
        assert trial["candidate"] == i and np.isfinite(trial["validation_mse"])
        assert trial["signature"] == book["signature"]
        assert trial["backend_fingerprint"] == backend_id
        candidates.append(
            {
                "model": model,
                "inputs": inputs,
                "candidate": i,
                "selected": trial == book["selected"],
                "validation_mse": trial["validation_mse"],
                "epochs": trial["selected_duration"],
                "parameters": json.dumps(trial["parameters"], sort_keys=True),
            }
        )
    rows, files = [], []
    for seed in FINAL_SEEDS:
        seed_info = read(fit / f"seed_{seed}.json")
        assert seed_info["signature"] == f"{book['signature']}.{seed}"
        assert seed_info["backend_fingerprint"] == backend_id
        checkpoint_hash = _checksum(fit / f"seed_{seed}.joblib")
        for name in RECENT:
            block = BLOCKS[name]
            ix = test_rows(panel, block)
            sub = Path("predictions") / location / f"seed_{seed}" / f"{name}.parquet"
            path = base / sub
            meta = read(path.with_suffix(".json"))
            ctx = meta["fit_context"]
            assert ctx["model"] == model and ctx["input"] == inputs
            assert ctx["cutoff"] == CUTOFF and ctx["variant"] == "original"
            assert ctx["grid"] == grid and ctx["features"] == list(frame.columns)
            assert ctx["profile"] == "full" and meta["block"] == asdict(block)
            assert ctx["validation_start"] == str(split.validation_start.date())
            assert meta["selection"] == book["selected"] and meta["seed"] == seed
            assert meta["backend_fingerprint"] == backend_id
            assert meta["fit_signature"] == seed_info["signature"]
            assert meta["final_development"]["last_realization"] < CUTOFF
            if not rows:
                assert _rows_signature(x, frame.index, dev, ctx, extra) == book["signature"]
            signature = _rows_signature(
                x,
                frame.index,
                ix,
                {
                    "fit": book["signature"],
                    "block": asdict(block),
                    "seed": seed,
                },
            )
            assert signature == meta["signature"]
            digest = _checksum(path)
            assert digest == meta["forecast_sha256"]
            if remote:
                assert digest == receipt["predictions"][f"output/{sub.as_posix()}"]
                assert meta["forecast_rows_without_label"] == len(ix)
            pred = pd.read_parquet(path)
            assert len(pred) == meta["forecast_rows"] == len(ix)
            assert pred.index.equals(frame.index[ix])
            assert np.isfinite(pred.forecast).all()
            rows.append(
                {
                    "model": model,
                    "inputs": inputs,
                    "seed": seed,
                    "block": name,
                    "forecast_rows": len(ix),
                    "fit_cutoff": CUTOFF,
                    "selected_candidate": book["selected"]["candidate"],
                    "system": backend["backend"]["system"],
                    "device": ctx["ft_device"] or "cpu",
                    "python": backend["backend"]["python"],
                    "library_version": backend["backend"]["versions"][
                        "torch" if model == "ft" else "scikit-learn"
                    ],
                    "slurm_job": receipt.get("job", ""),
                    "fit_sha256": checkpoint_hash,
                    "forecast_sha256": digest,
                }
            )
            if remote:
                files.extend((sub, sub.with_suffix(".json")))
    print(key, "verified", len(candidates), "candidates and", len(rows), "prediction files")
    return candidates, rows, files


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-output", type=Path, help="Staged output with *.verified.json")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    panel = load_extension_panel("original", EXTENSION_DIR / "graphs/original")
    trials, runs, copies = [], [], []
    for model, inputs in product(("rf", "ft"), ("ensemble16", "separate48")):
        a, b, c = verify(panel, model, inputs, args.cluster_output)
        trials.extend(a)
        runs.extend(b)
        copies.extend(c)
    if args.check_only:
        return
    for sub in copies:
        if (ROOT / sub).exists() and _checksum(ROOT / sub) != _checksum(args.cluster_output / sub):
            raise FileExistsError(f"Conflicting local forecast or metadata: {sub}")
    for sub in copies:
        dest = ROOT / sub
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (args.cluster_output / sub).open("rb") as stream, dest.open("xb") as output:
                shutil.copyfileobj(stream, output)
        assert _checksum(dest) == _checksum(args.cluster_output / sub)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trials).to_csv(TABLES / "recent_validation.csv", index=False)
    pd.DataFrame(runs).to_csv(TABLES / "recent_runs.csv", index=False)


if __name__ == "__main__":
    main()
