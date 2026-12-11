"""Point-in-time panel construction and expanding-window extension models."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_CONFIG
from .paths import ARTIFACTS_DIR, EXTENSION_DIR
from .regression import build_next_day_scaled_target

LOOKBACKS = (252, 504, 756, 1008, 1260)
VARIANTS = ("original", "dedup", "original_control")
INPUTS = ("gmom8", "ensemble16", "mean16", "separate48")
MODELS = ("ols", "xgb", "rf", "ft")
SEARCH_SEED = 7
FINAL_SEEDS = (7, 42, 2026)
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class TestBlock:
    name: str
    signal_start: str
    signal_end: str
    fit_cutoff: str
    label_end: str | None = None


BLOCKS = {
    block.name: block
    for block in (
        TestBlock("2000-2004", "2000-01-01", "2004-12-31", "2000-01-01"),
        TestBlock("2005-2009", "2005-01-01", "2009-12-31", "2005-01-01"),
        TestBlock("2010-2014", "2010-01-01", "2014-12-31", "2010-01-01"),
        TestBlock("2015-2019", "2015-01-01", "2019-12-31", "2015-01-01"),
        TestBlock("2020-2022", "2020-01-01", "2022-12-31", "2020-01-01", "2022-12-31"),
        TestBlock("2023-2025", "2023-01-01", "2025-12-31", "2023-01-01", "2025-12-31"),
        TestBlock("2026", "2026-01-01", "2026-12-31", "2023-01-01"),
    )
}
HISTORICAL_BLOCKS = ("2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2022")


@dataclass(frozen=True)
class ExtensionPanel:
    inputs: dict[str, pd.DataFrame]
    target: pd.Series
    realization: pd.DatetimeIndex

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.target.index.get_level_values("date")


@dataclass(frozen=True)
class ChronologicalSplit:
    development: np.ndarray
    training: np.ndarray
    validation: np.ndarray
    validation_start: pd.Timestamp


def _validate_feature_panel(frame: pd.DataFrame, name: str, columns: pd.Index) -> None:
    if frame.index.names != ["date", "asset"] or not frame.index.is_unique:
        raise ValueError(f"{name} requires unique MultiIndex(date, asset) rows")
    if not frame.columns.equals(columns):
        raise ValueError(f"{name} feature columns differ from the eight own momentum features")


def build_extension_panel(
    own: pd.DataFrame,
    ensemble: pd.DataFrame,
    lookbacks: dict[int, pd.DataFrame],
    returns: pd.DataFrame,
    volatility: pd.DataFrame,
    *,
    availability: pd.DataFrame | None = None,
) -> ExtensionPanel:
    """Align all four inputs on common point-in-time valid rows, independently of labels."""
    columns = own.columns
    _validate_feature_panel(own, "own", columns)
    if len(columns) != 8 or not columns.is_unique:
        raise ValueError("exactly eight distinct own features are required")
    if set(lookbacks) != set(LOOKBACKS):
        raise ValueError(f"lookback panels must match {LOOKBACKS}")
    network = [ensemble, *(lookbacks[days] for days in LOOKBACKS)]
    for name, frame in zip(("ensemble", *map(str, LOOKBACKS)), network):
        _validate_feature_panel(frame, name, columns)
    if not returns.index.is_monotonic_increasing or not returns.index.is_unique:
        raise ValueError("returns must be indexed by sorted, unique panel dates")
    if not isinstance(returns.index, pd.DatetimeIndex) or not returns.columns.is_unique:
        raise ValueError("returns require datetime index and unique asset columns")
    if not (returns.index.equals(volatility.index) and returns.columns.equals(volatility.columns)):
        raise ValueError("returns and volatility axes must match")
    # The panel calendar includes dates of incomplete and missing cross sections.
    # Shifting the stacked observations would jump over those dates for some assets.
    axis_names = {"index": "date", "columns": "asset"}
    returns = returns.rename_axis(**axis_names)
    volatility = volatility.rename_axis(**axis_names)
    current_ok = np.isfinite(returns) & np.isfinite(volatility) & volatility.gt(0)
    if availability is not None:
        if not (
            returns.index.equals(availability.index)
            and returns.columns.equals(availability.columns)
        ):
            raise ValueError("returns and availability axes must match")
        current_ok &= availability.rename_axis(**axis_names).fillna(False).astype(bool)
    common = own.index.intersection(current_ok.stack(future_stack=True).loc[lambda x: x].index)
    for frame in network:
        common = common.intersection(frame.index)
    common = common.sort_values()
    aligned = [frame.loc[common] for frame in [own, *network]]
    finite = np.logical_and.reduce([np.isfinite(frame.to_numpy()).all(axis=1) for frame in aligned])
    common = common[finite]
    if common.empty:
        raise ValueError("no common valid asset-date rows for extension prediction")
    own_values, ensemble_values, *separate = [frame.loc[common].to_numpy() for frame in aligned]
    mean = np.mean(separate, axis=0)
    names = [str(column) for column in columns]
    own_columns = [f"own_{name}" for name in names]
    ensemble_columns = [f"ensemble_{name}" for name in names]
    matrices = {
        "gmom8": (ensemble_values, ensemble_columns),
        "ensemble16": (
            np.column_stack((own_values, ensemble_values)),
            own_columns + ensemble_columns,
        ),
        "mean16": (
            np.column_stack((own_values, mean)),
            own_columns + [f"mean_{name}" for name in names],
        ),
        "separate48": (
            np.column_stack((own_values, *separate)),
            own_columns + [f"lookback_{days}_{name}" for days in LOOKBACKS for name in names],
        ),
    }
    target = (
        build_next_day_scaled_target(returns, volatility)
        .stack(future_stack=True)
        .reindex(common)
        .rename("target")
    )
    panel_next_date = pd.Series(returns.index, index=returns.index).shift(-1)
    realization = pd.DatetimeIndex(panel_next_date.reindex(common.get_level_values("date")))
    return ExtensionPanel(
        inputs={
            key: pd.DataFrame(values, index=common, columns=feature_names)
            for key, (values, feature_names) in matrices.items()
        },
        target=target,
        realization=realization,
    )


def load_extension_panel(variant: str, graph_dir: Path | None = None) -> ExtensionPanel:
    """Read the replication feature cache or a materialized extension universe."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown graph universe {variant!r}")
    derived = graph_dir or EXTENSION_DIR / "graphs" / variant
    if graph_dir is not None or variant != "original":
        graph_source = derived
        feature_source = derived
        return_path = derived / "returns.parquet"
        eligibility_path = derived / "availability.parquet"
    else:
        graph_source = ARTIFACTS_DIR / "robustness_checkpoint"
        feature_source = ARTIFACTS_DIR / "features"
        return_path = DEFAULT_CONFIG.paths.returns_path
        eligibility_path = DEFAULT_CONFIG.paths.availability_path
    return build_extension_panel(
        pd.read_parquet(feature_source / "U_winsorized.parquet"),
        pd.read_parquet(graph_source / "ensemble_panel.parquet"),
        {days: pd.read_parquet(graph_source / f"lookback_{days}.parquet") for days in LOOKBACKS},
        pd.read_parquet(return_path),
        pd.read_parquet(feature_source / "daily_volatility.parquet"),
        availability=pd.read_parquet(eligibility_path),
    )


def chronological_split(panel: ExtensionPanel, cutoff: str) -> ChronologicalSplit:
    """Use the last 10% of eligible development signal dates for validation."""
    test_start = pd.Timestamp(cutoff)
    development = (
        (panel.dates < test_start)
        & (panel.realization < test_start)
        & np.isfinite(panel.target.to_numpy())
    )
    days = panel.dates[development].unique()
    boundary = int(np.floor(0.9 * len(days)))
    if boundary < 1 or boundary == len(days):
        raise ValueError(f"insufficient eligible development dates before {cutoff}")
    validation_start = days[boundary]
    training = (
        development & (panel.dates < validation_start) & (panel.realization < validation_start)
    )
    validation = development & (panel.dates >= validation_start)
    if not training.any() or not validation.any():
        raise ValueError(f"empty train or validation partition after the purge before {cutoff}")
    return ChronologicalSplit(development, training, validation, validation_start)


def test_rows(panel: ExtensionPanel, block: TestBlock) -> np.ndarray:
    """Use signal dates and the declared block boundary, keeping missing asset labels."""
    during_block = (panel.dates >= block.signal_start) & (panel.dates <= block.signal_end)
    if block.label_end is not None:
        during_block &= panel.realization <= pd.Timestamp(block.label_end)
    return np.flatnonzero(during_block)


def candidate_grid(model: str) -> list[dict[str, Any]]:
    if model == "ols":
        return [{}]
    variants = {
        "rf": {
            "max_depth": (3, 5, 8),
            "min_samples_leaf": (50, 200),
            "max_features": (0.5, 1.0),
        },
        "xgb": {
            "max_depth": (2, 3, 5),
            "learning_rate": (0.01, 0.05),
            "reg_lambda": (1, 10),
        },
        "ft": {
            "learning_rate": (0.0001, 0.0003, 0.001),
            "dropout": (0.1, 0.2),
            "weight_decay": (0.00001, 0.001),
        },
    }[model]
    return [dict(zip(variants, values)) for values in product(*variants.values())]


@dataclass(frozen=True)
class FitSettings:
    workers: int = 4
    ft_device: str = "auto"
    profile: str = "full"

    @property
    def rounds(self) -> int:
        return 2000 if self.profile == "full" else 100

    @property
    def xgb_patience(self) -> int:
        return 50 if self.profile == "full" else 10

    @property
    def trees(self) -> int:
        return 500 if self.profile == "full" else 10

    @property
    def epochs(self) -> int:
        return 100 if self.profile == "full" else 2

    @property
    def ft_patience(self) -> int:
        return 10 if self.profile == "full" else 1


@dataclass
class FittedPredictor:
    estimator: Any
    scaler: StandardScaler | None
    model: str
    duration: int | None

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = self.scaler.transform(values) if self.scaler is not None else values
        if self.model == "ft":
            from .extension_transformer import predict_transformer

            return predict_transformer(self.estimator, values)
        return self.estimator.predict(values)


def fit_predictor(
    model: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    parameters: dict[str, Any],
    seed: int,
    settings: FitSettings,
    *,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    selected_duration: int | None = None,
) -> FittedPredictor:
    """Train with partition-local preprocessing and optional early stopping."""
    scaler = StandardScaler().fit(train_x) if model in {"ols", "ft"} else None
    if scaler is not None:
        train_x = scaler.transform(train_x)
        if validation is not None:
            validation = scaler.transform(validation[0]), validation[1]
    duration = None
    if model == "ols":
        estimator = LinearRegression().fit(train_x, train_y)
    elif model == "rf":
        from sklearn.ensemble import RandomForestRegressor

        estimator = RandomForestRegressor(
            **parameters,
            n_estimators=settings.trees,
            criterion="squared_error",
            bootstrap=True,
            n_jobs=settings.workers,
            random_state=seed,
        ).fit(train_x, train_y)
    elif model == "xgb":
        from xgboost import XGBRegressor

        rounds = selected_duration or settings.rounds
        estimator = XGBRegressor(
            **parameters,
            n_estimators=rounds,
            objective="reg:squarederror",
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=settings.workers,
            random_state=seed,
            eval_metric="rmse",
            early_stopping_rounds=settings.xgb_patience if validation is not None else None,
        ).fit(
            train_x,
            train_y,
            eval_set=[validation] if validation is not None else None,
            verbose=False,
        )
        duration = estimator.best_iteration + 1 if validation is not None else rounds
    elif model == "ft":
        from .extension_transformer import fit_transformer

        estimator, duration = fit_transformer(
            train_x,
            train_y,
            parameters,
            seed,
            settings,
            validation,
            selected_duration,
        )
    else:
        raise ValueError(f"unknown model {model!r}")
    return FittedPredictor(estimator, scaler, model, duration)


def _mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    mse = float(np.mean(np.square(actual - predicted, dtype=np.float64)))
    if not np.isfinite(mse):
        raise ValueError("non-finite validation MSE")
    return mse


def _atomic_write(path: Path, writer: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        writer(temporary)
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict[str, Any], *, exclusive: bool = False) -> None:
    _atomic_write(
        path,
        lambda temp: temp.write_text(json.dumps(payload, indent=2) + "\n"),
        exclusive=exclusive,
    )


def _checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_matching(
    path: Path,
    signature: str,
    backend: dict[str, Any],
) -> dict[str, Any] | None:
    if path.exists():
        payload = json.loads(path.read_text())
        _assert_artifact_runtime(path, payload, backend)
        if payload.get("signature") == signature:
            return payload
    return None


def _prediction_ready(path: Path, signature: str, backend: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    metadata = _read_matching(path.with_suffix(".json"), signature, backend)
    if metadata is None:
        return False
    if "forecast_sha256" in metadata:
        return _checksum(path) == metadata["forecast_sha256"]
    # Older checkpoints predate checksums. Verify they still have a readable footer.
    from pyarrow.parquet import read_metadata

    try:
        if read_metadata(path).num_rows != metadata["forecast_rows"]:
            return False
    except (OSError, ValueError):
        return False
    metadata["forecast_sha256"] = _checksum(path)
    _write_json(path.with_suffix(".json"), metadata)
    return True


def _runtime(model: str, settings: FitSettings) -> dict[str, Any]:
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]
    if model == "xgb":
        packages.append("xgboost")
    device = None
    if model == "ft":
        from .extension_transformer import _device

        packages.append("torch")
        device = str(_device(settings.ft_device))
    backend = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "ft_device": device,
        "versions": {package: version(package) for package in packages},
    }
    return {
        "backend": backend,
        "backend_fingerprint": sha256(json.dumps(backend, sort_keys=True).encode()).hexdigest(),
        "versions": {**backend["versions"], "pyarrow": version("pyarrow")},
        "settings": asdict(settings),
    }


def _ensure_fit_runtime(
    fit_root: Path,
    forecast_root: Path,
    blocks: list[TestBlock],
    runtime: dict[str, Any],
    *,
    legacy_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pin the learned-model backend before checking or publishing resumable artifacts."""
    marker = fit_root / "runtime.json"
    if not marker.exists():
        existing_fit = any(fit_root.glob("candidate_*.json")) or any(fit_root.glob("seed_*.*"))
        existing_fit = existing_fit or (fit_root / "selection.json").exists()
        existing_forecasts = any(
            next(forecast_root.glob(f"seed_*/{block.name}.*"), None) is not None for block in blocks
        )
        if (existing_fit or existing_forecasts) and legacy_provenance is None:
            raise RuntimeError(
                f"Unversioned fit cache at {fit_root}. Supply verified legacy provenance "
                "or use a fresh --root to avoid adopting a cache from an unknown backend."
            )
        try:
            _write_json(
                marker,
                {
                    "backend": runtime["backend"],
                    "backend_fingerprint": runtime["backend_fingerprint"],
                    "legacy_provenance": legacy_provenance,
                },
                exclusive=True,
            )
        except FileExistsError:
            pass  # A concurrent job registered this scope first.
    saved = json.loads(marker.read_text())
    if (
        saved["backend_fingerprint"] != runtime["backend_fingerprint"]
        or saved["backend"] != runtime["backend"]
    ):
        raise RuntimeError(
            f"Learned-model backend changed for {fit_root}. "
            f"Recorded {saved['backend']}; current {runtime['backend']}. "
            "Use a fresh --root to fit with the current versions."
        )
    return saved


def _assert_artifact_runtime(
    path: Path,
    payload: dict[str, Any],
    backend: dict[str, Any],
) -> None:
    actual = payload.get("backend_fingerprint")
    if actual == backend["backend_fingerprint"]:
        return
    if actual is None and backend.get("legacy_provenance") is not None:
        # Some verified legacy sidecars already contain partial package provenance.
        versions = payload.get("runtime", {}).get("versions", {})
        expected = backend["backend"]["versions"]
        if all(versions[name] == expected[name] for name in versions.keys() & expected.keys()):
            return
    raise RuntimeError(
        f"Cached artifact at {path} lacks matching learned-model backend provenance. "
        "Use a fresh --root to keep the two fit environments separate."
    )


def _array_digest(digest: Any, values: np.ndarray) -> None:
    digest.update(np.ascontiguousarray(values).view(np.uint8))


def _rows_signature(
    values: np.ndarray,
    index: pd.MultiIndex,
    rows: np.ndarray,
    context: dict[str, Any],
    extra: np.ndarray | None = None,
) -> str:
    digest = sha256(json.dumps(context, sort_keys=True).encode())
    _array_digest(digest, values[rows])
    _array_digest(digest, pd.util.hash_pandas_object(index[rows]).to_numpy())
    if extra is not None:
        _array_digest(digest, extra)
    return digest.hexdigest()


def _stats(mask: np.ndarray, panel: ExtensionPanel) -> dict[str, Any]:
    dates = panel.dates[mask]
    return {
        "rows": len(dates),
        "dates": dates.nunique(),
        "first_signal": str(dates[0].date()),
        "last_signal": str(dates[-1].date()),
        "last_realization": str(panel.realization[mask].max().date()),
    }


def _select_parameters(
    model: str,
    features: np.ndarray,
    targets: np.ndarray,
    split: ChronologicalSplit,
    settings: FitSettings,
    cache: Path,
    signature: str,
    backend: dict[str, Any],
) -> dict[str, Any]:
    grid = candidate_grid(model)
    if settings.profile == "smoke":
        grid = grid[:1]
    train_x, train_y = features[split.training], targets[split.training]
    valid_x, valid_y = features[split.validation], targets[split.validation]
    scores = []
    for number, parameters in enumerate(grid, 1):
        key = cache / f"candidate_{number:02d}.json"
        result = _read_matching(key, signature, backend)
        if result is None:
            started = monotonic()
            fitted = fit_predictor(
                model,
                train_x,
                train_y,
                parameters,
                SEARCH_SEED,
                settings,
                validation=(valid_x, valid_y),
            )
            result = {
                "signature": signature,
                "backend_fingerprint": backend["backend_fingerprint"],
                "candidate": number,
                "parameters": parameters,
                "validation_mse": _mse(valid_y, fitted.predict(valid_x)),
                "selected_duration": fitted.duration,
                "seconds": round(monotonic() - started, 3),
            }
            _write_json(key, result)
            print(
                f"  candidate {number:02}/{len(grid):02} mse={result['validation_mse']:.8f} "
                f"duration={result['selected_duration']} seconds={result['seconds']}",
                flush=True,
            )
        scores.append(result)
    selected = min(scores, key=lambda row: row["validation_mse"])
    _write_json(
        cache / "selection.json",
        {
            "signature": signature,
            "backend_fingerprint": backend["backend_fingerprint"],
            "search_seed": SEARCH_SEED,
            "selected": selected,
            "candidates": scores,
        },
    )
    return selected


def _final_predictor(
    artifact: Path,
    signature: str,
    model: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    selected: dict[str, Any],
    seed: int,
    settings: FitSettings,
    backend: dict[str, Any],
) -> tuple[FittedPredictor, float]:
    from joblib import dump, load

    metadata = artifact.with_suffix(".json")
    cached = _read_matching(metadata, signature, backend)
    if cached is not None and artifact.exists():
        estimator, scaler, duration = load(artifact)
        if model == "ft":
            from .extension_transformer import restore_transformer

            estimator = restore_transformer(
                estimator,
                train_x.shape[1],
                selected["parameters"]["dropout"],
                settings.ft_device,
            )
        return FittedPredictor(estimator, scaler, model, duration), cached["fit_seconds"]
    started = monotonic()
    fitted = fit_predictor(
        model,
        train_x,
        train_y,
        selected["parameters"],
        seed,
        settings,
        selected_duration=selected["selected_duration"],
    )
    elapsed = round(monotonic() - started, 3)
    estimator = fitted.estimator
    if model == "ft":
        estimator = {name: value.detach().cpu() for name, value in estimator.state_dict().items()}
    _atomic_write(artifact, lambda temp: dump((estimator, fitted.scaler, fitted.duration), temp))
    _write_json(
        metadata,
        {
            "signature": signature,
            "backend_fingerprint": backend["backend_fingerprint"],
            "fit_seconds": elapsed,
            "seed": seed,
        },
    )
    return fitted, elapsed


def run_model_comparison(
    panel: ExtensionPanel,
    *,
    variant: str,
    models: tuple[str, ...],
    inputs: tuple[str, ...],
    blocks: tuple[str, ...],
    seeds: tuple[int, ...] = FINAL_SEEDS,
    root: Path = EXTENSION_DIR,
    settings: FitSettings = FitSettings(),
) -> None:
    """Incrementally publish frozen block predictions and their fit diagnostics."""
    if settings.profile not in {"smoke", "full"}:
        raise ValueError(f"unknown fit profile {settings.profile!r}")
    if settings.profile == "smoke":
        root = root / "smoke"
    groups: dict[str, list[TestBlock]] = {}
    for name in blocks:
        block = BLOCKS[name]
        groups.setdefault(block.fit_cutoff, []).append(block)
    targets = panel.target.to_numpy()
    for cutoff, test_blocks in groups.items():
        split = chronological_split(panel, cutoff)
        for model in models:
            for input_name in inputs:
                if input_name == "gmom8" and model != "ols":
                    continue
                frame = panel.inputs[input_name]
                dtype = np.float64 if model == "ols" else np.float32
                features = frame.to_numpy(dtype=dtype)
                fit_context = {
                    "protocol_version": PROTOCOL_VERSION,
                    "profile": settings.profile,
                    "variant": variant,
                    "model": model,
                    "input": input_name,
                    "cutoff": cutoff,
                    "ft_device": settings.ft_device if model == "ft" else None,
                    "features": list(frame.columns),
                    "grid": candidate_grid(model),
                    "validation_start": str(split.validation_start.date()),
                }
                fit_signature = _rows_signature(
                    features,
                    frame.index,
                    split.development,
                    fit_context,
                    np.column_stack(
                        (
                            targets[split.development],
                            split.training[split.development],
                            split.validation[split.development],
                        )
                    ),
                )
                fit_root = root / "fits" / variant / model / input_name / cutoff
                forecast_root = root / "predictions" / variant / model / input_name
                runtime = _runtime(model, settings)
                siblings = [block for block in BLOCKS.values() if block.fit_cutoff == cutoff]
                backend = _ensure_fit_runtime(fit_root, forecast_root, siblings, runtime)
                print(f"{variant} {cutoff} {model} {input_name} ({settings.profile})", flush=True)
                selected = None
                for seed in (SEARCH_SEED,) if model == "ols" else seeds:
                    pending = []
                    for block in test_blocks:
                        rows = test_rows(panel, block)
                        if rows.size == 0:
                            raise ValueError(f"no common features for {variant} block {block.name}")
                        destination = forecast_root / f"seed_{seed}" / f"{block.name}.parquet"
                        signature = _rows_signature(
                            features,
                            frame.index,
                            rows,
                            {"fit": fit_signature, "block": asdict(block), "seed": seed},
                        )
                        if _prediction_ready(destination, signature, backend):
                            continue
                        pending.append((block, rows, destination, signature))
                    if not pending:
                        print(f"  seed {seed} already complete", flush=True)
                        continue
                    if selected is None:
                        selected = _select_parameters(
                            model,
                            features,
                            targets,
                            split,
                            settings,
                            fit_root,
                            fit_signature,
                            backend,
                        )
                    final_signature = f"{fit_signature}.{seed}"
                    fitted, elapsed = _final_predictor(
                        fit_root / f"seed_{seed}.joblib",
                        final_signature,
                        model,
                        features[split.development],
                        targets[split.development],
                        selected,
                        seed,
                        settings,
                        backend,
                    )
                    for block, rows, destination, signature in pending:
                        forecasts = fitted.predict(features[rows])
                        if not np.isfinite(forecasts).all():
                            raise ValueError(
                                f"non-finite forecasts for {variant} {model} {block.name}"
                            )
                        prediction = pd.DataFrame({"forecast": forecasts}, index=frame.index[rows])
                        _atomic_write(destination, partial(prediction.to_parquet, engine="pyarrow"))
                        _write_json(
                            destination.with_suffix(".json"),
                            {
                                "signature": signature,
                                "fit_signature": final_signature,
                                "backend_fingerprint": backend["backend_fingerprint"],
                                "fit_context": fit_context,
                                "block": asdict(block),
                                "seed": seed,
                                "runtime": runtime,
                                "forecast_sha256": _checksum(destination),
                                "selection": selected,
                                "fit_seconds": elapsed,
                                "training": _stats(split.training, panel),
                                "validation": _stats(split.validation, panel),
                                "final_development": _stats(split.development, panel),
                                "forecast_rows": len(rows),
                                "forecast_rows_without_label": int(
                                    (~np.isfinite(targets[rows])).sum()
                                ),
                                "first_forecast_date": str(prediction.index[0][0].date()),
                                "last_forecast_date": str(prediction.index[-1][0].date()),
                            },
                        )
                        print(
                            f"  seed {seed} {block.name} rows={len(rows):,} fit_seconds={elapsed}",
                            flush=True,
                        )
