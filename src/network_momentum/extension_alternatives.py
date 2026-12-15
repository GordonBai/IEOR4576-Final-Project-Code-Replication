"""Exploratory topology and prediction controls, using the original graph sample."""

from __future__ import annotations

import json
from itertools import groupby, product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from .extension_controls import save_frame
from .extension_models import (
    BLOCKS, LOOKBACKS, FINAL_SEEDS, SEARCH_SEED, _atomic_write, _checksum,
    _write_json, chronological_split, load_extension_panel, test_rows,
)
from .graph_learning import normalize_graph, prepare_graph_feature_history
from .paths import CONFIG_DIR, EXTENSION_DIR

ROOT = EXTENSION_DIR / "supplement"
CFG = json.loads((CONFIG_DIR / "supplement.json").read_text())
MLP = CFG["supplementary_mlp"]


def knn_graph(distances, k):
    """Symmetric union of directed nearest-neighbor edges. Index order resolves ties."""
    d = np.array(distances, dtype=float, copy=True)
    n = len(d)
    if d.shape != (n, n) or n < 2 or k < 1 or not np.isfinite(d).all():
        raise ValueError("The kNN graph needs a finite distance matrix and at least two nodes")
    np.fill_diagonal(d, np.inf)
    indices = np.argsort(d, axis=1, kind="stable")[:, :min(k, n - 1)]
    edges = np.zeros_like(d)
    edges[np.arange(n)[:, None], indices] = 1
    return np.maximum(edges, edges.T)


def knn_features(u, support, windows=LOOKBACKS, k=5):
    """Stream squared distances, with the replication's five-date forward-fill rule."""
    raw, filled = prepare_graph_feature_history(u, ffill_limit=5)
    frame = raw[u.columns[0]]
    assets = frame.columns
    dates = frame.index
    if not dates.is_monotonic_increasing or not support.is_unique:
        raise ValueError("Unsorted dates or duplicate prediction rows")
    current = np.stack([f.to_numpy(float) for f in raw.values()], axis=-1)
    hist = np.stack([f.to_numpy(float) for f in filled.values()], axis=-1)
    valid = np.isfinite(hist).all(axis=2)
    counts = np.vstack([np.zeros(len(assets), dtype=int), np.cumsum(valid, axis=0)])
    longest = max(windows)
    distance = np.empty((longest, len(assets), len(assets)))
    sums = {w: np.zeros((len(assets), len(assets))) for w in windows}
    selected = pd.Series(np.arange(len(support)), index=support).groupby(level="date").indices
    out = np.full((len(support), len(u.columns)), np.nan)
    for t, date in enumerate(dates):
        z = np.where(valid[t, :, None], hist[t], 0.0)
        norm = np.einsum("ij,ij->i", z, z)
        pair = np.maximum(norm[:, None] + norm - 2 * (z @ z.T), 0)
        for w, total in sums.items():
            if t >= w:
                total -= distance[(t - w) % longest]
            total += pair
        distance[t % longest] = pair
        if date not in selected:
            continue
        if t + 1 < longest:
            raise ValueError("Too little history for the reference support")
        rows = selected[date]
        ix = assets.get_indexer(support.get_level_values("asset")[rows])
        if (ix < 0).any() or not (counts[t + 1, ix] - counts[t + 1 - longest, ix] == longest).all():
            raise ValueError(f"Incomplete graph history on {date}")
        if not np.isfinite(current[t, ix]).all():
            raise ValueError(f"Missing current features on {date}")
        adj = np.mean([knn_graph(s[np.ix_(ix, ix)], k) for s in sums.values()], axis=0)
        out[rows] = normalize_graph(adj) @ current[t, ix]
    if not np.isfinite(out).all():
        raise ValueError("kNN support is incomplete")
    return pd.DataFrame(out, index=support, columns=["knn_" + c for c in u.columns])


def fit_mlp(x, y, parameters, seed, *, validation=None, duration=None):
    """Train a CPU MLP. Refits use the previously selected number of epochs."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    train_x = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    train_y = torch.as_tensor(y, dtype=torch.float32)
    h1, h2 = MLP["hidden"]
    net = nn.Sequential(nn.Linear(x.shape[1], h1), nn.ReLU(), nn.Linear(h1, h2),
                        nn.ReLU(), nn.Linear(h2, 1))
    opt = torch.optim.AdamW(net.parameters(), **parameters)
    if validation is not None:
        valid_x = torch.as_tensor(validation[0], dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed)
    best = (np.inf, 0)
    for epoch in range(1, (duration or MLP["epochs"]) + 1):
        net.train()
        for idx in torch.randperm(len(y), generator=rng).split(MLP["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(net(train_x[idx]).flatten(), train_y[idx])
            loss.backward()
            opt.step()
        net.eval()
        if validation is not None:
            with torch.inference_mode():
                pred = net(valid_x).flatten().numpy()
            mse = np.mean(np.square(pred - validation[1], dtype=float))
            if not np.isfinite(mse):
                raise ArithmeticError("MLP validation diverged")
            if mse < best[0]:
                best = (float(mse), epoch)
            if epoch - best[1] >= MLP["patience"]:
                break
    return net, best


def _select_mlp(x, y, split, folder):
    scaler = StandardScaler().fit(x[split.training])
    inner = scaler.transform(x[split.training])
    valid = scaler.transform(x[split.validation]), y[split.validation]
    candidates = []
    for lr, decay in product(MLP["learning_rates"], MLP["weight_decay"]):
        parameters = {"lr": lr, "weight_decay": decay}
        _, (loss, epochs) = fit_mlp(inner, y[split.training], parameters, SEARCH_SEED,
                                    validation=valid)
        candidates.append(dict(parameters=parameters, validation_mse=loss, epochs=epochs))
        _write_json(folder / "search.json", {"candidates": candidates})
    return min(candidates, key=lambda row: row["validation_mse"])


def _fit_blocks(panel, model, inputs, frame, cutoff, blocks):
    import joblib
    import torch

    split = chronological_split(panel, cutoff)
    folder = ROOT / "fits" / "original" / model / inputs / cutoff
    x = frame.to_numpy(dtype=np.float32 if model == "mlp" else float)
    y = panel.target.to_numpy()
    scaler = StandardScaler().fit(x[split.development])
    train = scaler.transform(x[split.development])
    selected = _select_mlp(x, y, split, folder) if model == "mlp" else {}
    info = dict(model=model, inputs=inputs, cutoff=cutoff, selected=selected,
                last_train_label=str(panel.realization[split.training].max().date()),
                validation_start=str(split.validation_start.date()),
                last_development_label=str(panel.realization[split.development].max().date()),
                train_rows=int(split.training.sum()), validation_rows=int(split.validation.sum()),
                development_rows=int(split.development.sum()), torch=torch.__version__)
    _write_json(folder / "selection.json", info)
    for seed in FINAL_SEEDS if model == "mlp" else (SEARCH_SEED,):
        if model == "mlp":
            net, _ = fit_mlp(train, y[split.development], selected["parameters"], seed,
                             duration=selected["epochs"])
            state = net.state_dict()
        else:
            state = LinearRegression().fit(train, y[split.development])
        dest = folder / f"seed_{seed}.joblib"
        _atomic_write(dest, lambda p: joblib.dump((state, scaler), p))
        fit_hash = _checksum(dest)
        for block in blocks:
            rows = test_rows(panel, block)
            batch = scaler.transform(x[rows])
            if model == "mlp":
                with torch.inference_mode():
                    pred = net(torch.as_tensor(batch)).flatten().numpy()
            else:
                pred = state.predict(batch)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite control prediction")
            result = pd.DataFrame({"forecast": pred}, index=frame.index[rows])
            path = (ROOT / "predictions" / "original" / model / inputs /
                    f"seed_{seed}" / f"{block.name}.parquet")
            save_frame(result, path)
            _write_json(path.with_suffix(".json"), dict(
                **info, block=block.name, seed=seed, model_sha256=fit_hash,
                forecast_rows=len(result), forecast_sha256=_checksum(path)))
            print(f"Saved {model}/{inputs} seed={seed} {block.name} n={len(result)}", flush=True)


def run_alternatives(models=("knn", "mlp")):
    import torch

    torch.set_num_threads(1)
    folder = EXTENSION_DIR / "graphs" / "original"
    panel = load_extension_panel("original", folder)
    designs = []
    if "knn" in models:
        propagated = knn_features(pd.read_parquet(folder / "U_winsorized.parquet"),
                                  panel.target.index, k=CFG["supplementary_graph"]["neighbors"])
        own = panel.inputs["ensemble16"].iloc[:, :8]
        designs.append(("ols", "knn16", pd.concat([own, propagated], axis=1)))
    if "mlp" in models:
        designs.extend(("mlp", x, panel.inputs[x]) for x in CFG["base_inputs"])
    for model, inputs, frame in designs:
        for cutoff, group in groupby(BLOCKS.values(), key=lambda b: b.fit_cutoff):
            print(f"Fitting {model}/{inputs} before {cutoff}", flush=True)
            _fit_blocks(panel, model, inputs, frame, cutoff, list(group))
