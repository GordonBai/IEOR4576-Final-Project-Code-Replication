"""Build causal daily graph features for the original and de-duplicated universes."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, GraphConfig, ReplicationConfig
from .data_utils import load_model_inputs, validate_model_inputs
from .features import build_stage_a_features
from .network_features import build_dynamic_network_features_rolling
from .paths import EXTENSION_DIR

GRAPH_OUTPUT_DIR = EXTENSION_DIR / "graphs"
FIRST_GRAPH_REQUEST = "1994-01-01"
FIRST_TEST = "2000-01-01"
FRESH_START = "2023-01-01"
GRAPH_CACHE_VERSION = 1
INPUT_NAMES = ("U_winsorized", "daily_volatility", "returns", "availability")
VARIANTS = ("original", "dedup", "original_control")


def graph_panel_names(lookbacks: tuple[int, ...]) -> list[str]:
    return ["ensemble_panel", *(f"lookback_{lookback}" for lookback in lookbacks)]


def shared_family_decisions(mapping: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Retain one explicitly mapped single-family proxy using pre-2000 coverage."""
    chain_sizes = mapping.groupby("paper_ticker").size()
    counts = returns.loc[returns.index < FIRST_TEST].notna().sum()
    shared = mapping.loc[mapping["mapping_type"].eq("shared_family_proxy")].copy()
    if not shared["paper_ticker"].map(chain_sizes).eq(1).all():
        raise ValueError("The proxy rule requires an explicit single-family mapping")
    rows = []
    for family, group in shared.groupby("lseg_contrcode"):
        tickers = sorted(group["paper_ticker"], key=lambda ticker: (-counts[ticker], ticker))
        if len(tickers) < 2:
            raise ValueError(f"Shared LSEG family {family} has fewer than two aliases")
        retained, *dropped = tickers
        for ticker in dropped:
            overlap = returns[[retained, ticker]].dropna()
            if overlap.empty or not overlap[retained].eq(overlap[ticker]).all():
                raise ValueError(f"Returns disagree for shared LSEG family {family}")
            rows.append(
                {
                    "lseg_contrcode": int(family),
                    "retained_ticker": retained,
                    "dropped_ticker": ticker,
                    "retained_pre_2000_returns": int(counts[retained]),
                    "dropped_pre_2000_returns": int(counts[ticker]),
                    "exact_return_overlap_count": len(overlap),
                }
            )
    return pd.DataFrame(rows)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    frame.to_parquet(temporary)
    temporary.replace(path)


def _write_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_parquet(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    copyfile(source, temporary)
    temporary.replace(destination)


def prepare_extension_inputs(
    output_dir: Path = GRAPH_OUTPUT_DIR,
    config: ReplicationConfig = DEFAULT_CONFIG,
) -> None:
    """Verify the existing stage-A cache against causal features rebuilt from locked inputs."""
    stage_a = config.paths.output_dir / "features"
    mapping_path = config.paths.data_dir / "paper64_family_mapping_v3.csv"
    source_paths = (
        config.paths.returns_path,
        config.paths.prices_path,
        config.paths.availability_path,
        mapping_path,
        stage_a / "U_winsorized.parquet",
        stage_a / "daily_volatility.parquet",
    )
    signature = {
        "input_sha256": {str(path.name): _fingerprint(path) for path in source_paths},
        "features": config.to_dict()["features"],
        "pandas_version": pd.__version__,
    }
    audit_path = output_dir / "input_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("signature") == signature and all(
            (output_dir / variant / f"{name}.parquet").exists()
            for variant in ("original", "dedup")
            for name in INPUT_NAMES
        ):
            return

    inputs = load_model_inputs(config.paths)
    validate_model_inputs(inputs, config.data)
    mapping = pd.read_csv(mapping_path)
    decisions = shared_family_decisions(mapping, inputs.returns)
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(output_dir / "shared_family_decisions.csv", index=False)
    dropped = decisions["dropped_ticker"].tolist()

    historical = inputs.returns.index < FRESH_START
    rebuilt = build_stage_a_features(
        inputs.returns,
        inputs.prices,
        inputs.availability,
        config.features,
    )
    prefix = build_stage_a_features(
        inputs.returns.loc[historical],
        inputs.prices.loc[historical],
        inputs.availability.loc[historical],
        config.features,
    )
    comparisons = {
        "U_winsorized": (rebuilt.u_winsorized, prefix.u_winsorized),
        "daily_volatility": (rebuilt.daily_volatility, prefix.daily_volatility),
    }
    for name, (full, truncated) in comparisons.items():
        cached = pd.read_parquet(stage_a / f"{name}.parquet")
        try:
            pd.testing.assert_frame_equal(full, cached, check_exact=False, atol=1e-11, rtol=1e-10)
        except AssertionError as error:
            raise ValueError(
                f"Rebuilt {name} differs from the replication cache. "
                "Use pandas 2.2.3, the version recorded by the replication parquet files."
            ) from error
        pd.testing.assert_frame_equal(
            full.loc[full.index.get_level_values("date") < FRESH_START],
            truncated,
            check_exact=False,
            atol=1e-11,
            rtol=1e-10,
        )

    for variant, excluded in (("original", []), ("dedup", dropped)):
        folder = output_dir / variant
        folder.mkdir(exist_ok=True)
        frames = {
            "U_winsorized": rebuilt.u_winsorized.drop(excluded, level="asset"),
            "daily_volatility": rebuilt.daily_volatility.drop(columns=excluded),
            "returns": inputs.returns.drop(columns=excluded),
            "availability": inputs.availability.drop(columns=excluded),
        }
        for filename, frame in frames.items():
            _write_parquet(frame, folder / f"{filename}.parquet")

    _write_json(
        {
            "status": "PASS",
            "input_start": inputs.returns.index.min().date().isoformat(),
            "input_end": inputs.returns.index.max().date().isoformat(),
            "causal_prefix_cutoff": FRESH_START,
            "comparison_atol": 1e-11,
            "comparison_rtol": 1e-10,
            "original_assets": inputs.returns.shape[1],
            "deduplicated_assets": inputs.returns.shape[1] - len(dropped),
            "dedup_rule": "most observed daily returns before 2000 within explicit single-family aliases; alphabetical tie",
            "excluded_tickers": dropped,
            "signature": signature,
        },
        audit_path,
    )


def export_historical_original(
    output_dir: Path = GRAPH_OUTPUT_DIR,
    config: ReplicationConfig = DEFAULT_CONFIG,
) -> None:
    """Expose the original replication panels before fresh daily graphs finish."""
    source = config.paths.output_dir / "robustness_checkpoint"
    manifest = json.loads((source / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        raise ValueError("The original graph checkpoint is incomplete")
    folder = output_dir / "original"
    folder.mkdir(parents=True, exist_ok=True)
    for name in [*graph_panel_names(config.graph.lookbacks), "diagnostics"]:
        destination = folder / f"{name}.parquet"
        if destination.exists():
            continue
        _copy_parquet(source / destination.name, destination)


def _build_graph_year(
    folder: Path,
    year: int,
    expected: dict[str, Any],
    config: ReplicationConfig,
) -> tuple[str, int, float, bool]:
    started = monotonic()
    shard = folder / "annual" / str(year)
    shard.mkdir(parents=True, exist_ok=True)
    manifest_path = shard / "manifest.json"
    names = [*graph_panel_names(config.graph.lookbacks), "diagnostics"]
    existing = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    if existing == expected and all((shard / f"{name}.parquet").exists() for name in names):
        return folder.name, year, monotonic() - started, True

    u_panel = pd.read_parquet(folder / "U_winsorized.parquet")
    source_dates = u_panel.index.get_level_values("date").unique()
    dates = source_dates[(source_dates.year == year) & (source_dates >= FIRST_GRAPH_REQUEST)]
    dynamic = build_dynamic_network_features_rolling(
        u_panel,
        dates,
        config.graph,
        reference_interval=config.graph.production_reference_interval,
        retain_lookback_features=True,
    )
    if dynamic.lookback_panels is None:
        raise AssertionError("The rolling graph builder did not return lookback panels")
    _write_parquet(dynamic.panel, shard / "ensemble_panel.parquet")
    _write_parquet(dynamic.diagnostics, shard / "diagnostics.parquet")
    for lookback, panel in dynamic.lookback_panels.items():
        pd.testing.assert_index_equal(dynamic.panel.index, panel.index)
        _write_parquet(panel, shard / f"lookback_{lookback}.parquet")
    _write_json(expected, manifest_path)
    return folder.name, year, monotonic() - started, False


def export_fresh_data_coverage(
    output_dir: Path = GRAPH_OUTPUT_DIR,
    config: ReplicationConfig = DEFAULT_CONFIG,
) -> None:
    """Report last usable signal, label, settlement return and fill evidence."""
    from .extension_ledger import load_execution_calendar
    from .regression import build_next_day_scaled_target

    source = output_dir / "original"
    returns = pd.read_parquet(source / "returns.parquet")
    daily_vol = pd.read_parquet(source / "daily_volatility.parquet")
    panels = pd.read_parquet(source / "ensemble_panel.parquet")
    graph = panels.iloc[:, 0].unstack().reindex_like(returns).notna()
    labels = graph & build_next_day_scaled_target(returns, daily_vol).notna()
    execution = load_execution_calendar(
        returns,
        config.paths.model_data_path,
        config.paths.data_dir.parent / "interim" / "futures_daily_clean.parquet",
    )
    data = {
        "return": returns.notna(),
        "graph": graph,
        "graph_label": labels,
        "positive_volume": execution.tradable,
        "mark": execution.markable,
    }
    counts = pd.DataFrame({f"{name}_assets": mask.sum(axis=1) for name, mask in data.items()})
    counts.loc[FRESH_START:].to_csv(output_dir / "fresh_daily_coverage.csv")
    last_observations = pd.DataFrame(
        {
            f"last_{name}_date": mask.where(mask).apply(pd.Series.last_valid_index)
            for name, mask in data.items()
        }
    )
    for name, mask in [("graph", graph), ("graph_label", labels)]:
        last_observations[f"{name}_on_last_positive_volume_date"] = [
            pd.notna(day) and bool(mask.at[day, asset])
            for asset, day in last_observations["last_positive_volume_date"].items()
        ]
    last_observations.to_csv(output_dir / "fresh_asset_coverage.csv")


def _feature_agreement(reference: pd.DataFrame, comparison: pd.DataFrame) -> dict[str, float]:
    pd.testing.assert_index_equal(reference.index, comparison.index)
    left = reference.to_numpy()
    right = comparison.to_numpy()
    difference = left - right
    return {
        "reference_rms": np.sqrt(np.mean(left**2)),
        "rmse": np.sqrt(np.mean(difference**2)),
        "p99_abs_difference": np.quantile(np.abs(difference), 0.99),
        "max_abs_difference": np.abs(difference).max(),
        "pooled_correlation": np.corrcoef(left.ravel(), right.ravel())[0, 1],
    }


def export_shared_family_effect(
    output_dir: Path = GRAPH_OUTPUT_DIR,
    config: ReplicationConfig = DEFAULT_CONFIG,
) -> None:
    """Compare each graph panel on matched rows under the same annual solver schedule."""
    decisions = pd.read_csv(output_dir / "shared_family_decisions.csv")
    dropped = decisions["dropped_ticker"].tolist()
    rows = []
    for name in graph_panel_names(config.graph.lookbacks):
        source = output_dir / "original_control" / f"{name}.parquet"
        control = pd.read_parquet(source).drop(dropped, level="asset")
        dedup = pd.read_parquet(output_dir / "dedup" / f"{name}.parquet")
        pd.testing.assert_index_equal(control.index, dedup.index)
        dates = control.index.get_level_values("date")
        periods = {
            "historical": (dates >= FIRST_TEST) & (dates < FRESH_START),
            "2023-2025": (dates >= FRESH_START) & (dates < "2026-01-01"),
            "2026": dates >= "2026-01-01",
        }
        for period, mask in periods.items():
            if mask.any():
                rows.append(
                    {
                        "panel": name,
                        "period": period,
                        "common_asset_days": int(mask.sum()),
                        **_feature_agreement(control.loc[mask], dedup.loc[mask]),
                    }
                )
    pd.DataFrame(rows).to_csv(output_dir / "shared_family_feature_effect.csv", index=False)


def _merge_variant(
    output_dir: Path,
    variant: str,
    years: list[int],
    config: ReplicationConfig,
) -> None:
    folder = output_dir / variant
    source = config.paths.output_dir / "robustness_checkpoint"
    reference_index = None
    stats: dict[str, Any] = {}
    file_hashes = {
        f"{name}.parquet": _fingerprint(folder / f"{name}.parquet") for name in INPUT_NAMES
    }
    reference_stats = []
    for name in [*graph_panel_names(config.graph.lookbacks), "diagnostics"]:
        sources = [folder / "annual" / str(year) / f"{name}.parquet" for year in years]
        if variant == "original":
            sources.insert(0, source / f"{name}.parquet")
        frames = [pd.read_parquet(path) for path in sources]
        if variant == "original_control":
            original = pd.read_parquet(output_dir / "original" / f"{name}.parquet")
            original_dates = original.index.get_level_values("date")
            if name != "diagnostics":
                historical = pd.concat(frames, verify_integrity=True).sort_index()
                reference = original.loc[original_dates < FRESH_START]
                reference_stats.append(
                    {
                        "panel": name,
                        "historical_asset_days": len(reference),
                        "historical_dates": len(reference.index.get_level_values("date").unique()),
                        **_feature_agreement(reference, historical),
                    }
                )
            frames.append(original.loc[original_dates >= FRESH_START])
        panel = pd.concat(frames, verify_integrity=True)
        panel = panel.sort_index()
        if name == "ensemble_panel":
            reference_index = panel.index
            dates = panel.index.get_level_values("date")
            stats.update(
                observation_count=len(panel),
                trading_dates=len(dates.unique()),
                start=dates.min().date().isoformat(),
                end=dates.max().date().isoformat(),
                fresh_observation_count=int((dates >= FRESH_START).sum()),
                fresh_trading_dates=len(dates[dates >= FRESH_START].unique()),
                fresh_start=dates[dates >= FRESH_START].min().date().isoformat(),
            )
        if name != "diagnostics":
            pd.testing.assert_index_equal(panel.index, reference_index)
            if not np.isfinite(panel.to_numpy()).all():
                raise AssertionError(f"Non-finite values in {variant} {name}")
        destination = folder / f"{name}.parquet"
        _write_parquet(panel, destination)
        file_hashes[destination.name] = _fingerprint(destination)
    if reference_stats:
        pd.DataFrame(reference_stats).to_csv(
            folder / "historical_checkpoint_agreement.csv", index=False
        )
    _write_json(
        {
            "status": "PASS",
            "variant": variant,
            **stats,
            "rebuilt_years": years,
            "original_historical_checkpoint_reused": variant == "original",
            "shares_fresh_graphs_with_original": variant == "original_control",
            "solver": "replication rolling warm-start L-BFGS-B with periodic CVXPY reference",
            "lookbacks": list(config.graph.lookbacks),
            "alpha": config.graph.prototype_alpha,
            "beta": config.graph.prototype_beta,
            "file_sha256": file_hashes,
            "input_audit_sha256": _fingerprint(output_dir / "input_audit.json"),
            "solver_versions": {
                package: version(package)
                for package in ("numpy", "scipy", "cvxpy", "clarabel", "scs")
            },
            "network_output": "symmetric degree normalization per lookback; normalize the arithmetic mean of raw adjacencies for the ensemble",
        },
        folder / "manifest.json",
    )
    if variant == "original":
        export_fresh_data_coverage(output_dir, config)


def run_extension_graphs(
    output_dir: Path = GRAPH_OUTPUT_DIR,
    config: ReplicationConfig = DEFAULT_CONFIG,
    *,
    variants: tuple[str, ...] = ("original", "dedup"),
    workers: int = 1,
    prepare_only: bool = False,
) -> None:
    """Populate final panels from independent per-year checkpoints."""
    if workers < 1 or set(variants) - set(VARIANTS) or not variants:
        raise ValueError(f"workers must be positive and variants selected from {VARIANTS}")
    baseline = GraphConfig()
    graph_settings = (
        "lookbacks",
        "calendar_policy",
        "feature_ffill_limit",
        "require_current_unfilled_features",
        "prototype_alpha",
        "prototype_beta",
        "prototype_solver",
        "production_reference_interval",
    )
    if any(getattr(config.graph, name) != getattr(baseline, name) for name in graph_settings):
        raise ValueError(
            "The extension graph comparison requires the locked replication graph settings"
        )
    prepare_extension_inputs(output_dir, config)
    export_historical_original(output_dir, config)
    if prepare_only:
        return

    reference = pd.read_parquet(
        config.paths.output_dir / "robustness_checkpoint/ensemble_panel.parquet"
    )
    first_graph_year = reference.index.get_level_values("date").min().year
    config_values = config.to_dict()["graph"]
    years_by_variant = {}
    jobs = []
    for variant in variants:
        folder = output_dir / variant
        if variant == "original_control":
            folder.mkdir(exist_ok=True)
            for name in INPUT_NAMES:
                source = output_dir / "original" / f"{name}.parquet"
                _copy_parquet(source, folder / source.name)
            if (
                "original" not in variants
                and not (output_dir / "original" / "manifest.json").exists()
            ):
                raise ValueError(
                    "Complete the original fresh graphs before merging the original control"
                )
        u_path = folder / "U_winsorized.parquet"
        last_year = pd.read_parquet(folder / "returns.parquet").index.max().year
        if variant == "original_control":
            last_year = pd.Timestamp(FRESH_START).year - 1
        first_year = pd.Timestamp(FRESH_START).year if variant == "original" else first_graph_year
        years = list(range(first_year, last_year + 1))
        years_by_variant[variant] = years
        expected = {
            "cache_version": GRAPH_CACHE_VERSION,
            "individual_feature_sha256": _fingerprint(u_path),
            "graph_config": config_values,
        }
        jobs.extend((folder, year, expected, config) for year in years)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(_build_graph_year, *job) for job in jobs]
        pending = {variant: len(years) for variant, years in years_by_variant.items()}
        for task in as_completed(tasks):
            variant, year, elapsed, reused = task.result()
            status = "reused" if reused else "built"
            print(f"{variant} {year} {status} in {elapsed:.1f}s", flush=True)
            pending[variant] -= 1
            ready = pending[variant] == 0
            if ready and (variant != "original_control" or pending.get("original", 0) == 0):
                _merge_variant(output_dir, variant, years_by_variant[variant], config)
                print(f"{variant} graph panels ready", flush=True)
            if ready and variant == "original" and pending.get("original_control") == 0:
                _merge_variant(
                    output_dir, "original_control", years_by_variant["original_control"], config
                )
                print("original_control graph panels ready", flush=True)
    if all(
        (output_dir / variant / "manifest.json").exists()
        for variant in ("original_control", "dedup")
    ):
        export_shared_family_effect(output_dir, config)
