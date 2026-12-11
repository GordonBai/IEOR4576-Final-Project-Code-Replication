"""Verify the delivered full-grid fits, OOS evidence, controls and report files."""

from __future__ import annotations

import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd

from network_momentum.extension_evaluation import STAGES
from network_momentum.extension_models import BLOCKS, HISTORICAL_BLOCKS, candidate_grid
from network_momentum.paths import EXTENSION_DIR, REPORT_DIR

ROOT = EXTENSION_DIR
REPORT = REPORT_DIR / "extension"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, note):
    if not condition:
        raise ValueError(note)


def verify_grid():
    files = 0
    finals = 0
    selections = 0
    universe = {}
    for model, inputs, block in product(
        ("ols", "xgb", "rf", "ft"), ("ensemble16", "separate48"), HISTORICAL_BLOCKS
    ):
        cfg = BLOCKS[block]
        folder = ROOT / "fits" / "original" / model / inputs / cfg.fit_cutoff
        ranked = json.loads((folder / "selection.json").read_text())
        expected = candidate_grid(model)
        candidates = [
            json.loads((folder / f"candidate_{i:02}.json").read_text())
            for i in range(1, len(expected) + 1)
        ]
        check([c["parameters"] for c in candidates] == expected, f"Wrong candidate grid {folder}")
        losses = [c["validation_mse"] for c in candidates]
        check(
            np.isfinite(losses).all() and ranked["selected"]["validation_mse"] == min(losses),
            f"Wrong validation winner {folder}",
        )
        if model != "ols":
            selections += len(candidates)
        for seed in [7] if model == "ols" else [7, 42, 2026]:
            p = (
                ROOT
                / "predictions"
                / "original"
                / model
                / inputs
                / f"seed_{seed}"
                / f"{block}.parquet"
            )
            meta = json.loads(p.with_suffix(".json").read_text())
            trained = json.loads((folder / f"seed_{seed}.json").read_text())
            check(
                trained["signature"] == meta["fit_signature"]
                and trained["seed"] == seed
                and (folder / f"seed_{seed}.joblib").stat().st_size > 0
                and (folder / "runtime.json").is_file(),
                f"Model checkpoint {p}",
            )
            check(meta["forecast_sha256"] == digest(p), f"Prediction checksum {p}")
            check(
                meta["training"]["last_realization"] < meta["validation"]["first_signal"],
                f"Inner label purge {p}",
            )
            check(
                meta["final_development"]["last_realization"] < cfg.fit_cutoff,
                f"Outer label purge {p}",
            )
            check(
                meta["selection"]["parameters"] == ranked["selected"]["parameters"],
                f"Fit parameters {p}",
            )
            frame = pd.read_parquet(p)
            check(
                frame.index.is_unique
                and frame.forecast.notna().all()
                and np.isfinite(frame.forecast).all(),
                f"Malformed forecasts {p}",
            )
            check(
                frame.index.equals(universe.setdefault(block, frame.index)),
                f"Noncommon forecast support {p}",
            )
            check(meta["forecast_rows"] == len(frame), f"Forecast metadata count {p}")
            files += 1
            finals += model != "ols"
    check(
        (files, finals, selections) == (100, 90, 360),
        "Full 2-input x 4-model factorial did not finish",
    )
    return dict(
        core_historical_prediction_files=files,
        stochastic_final_fits=finals,
        stochastic_validation_fits=selections,
    )


def verify_recent():
    pairs = 0
    for variant in ("original", "dedup", "original_control"):
        for model in ("ols",) if variant == "original_control" else ("ols", "xgb"):
            for inp in (
                ["gmom8", "ensemble16", "mean16", "separate48"]
                if model == "ols"
                else ["ensemble16", "mean16", "separate48"]
            ):
                for seed in [7] if model == "ols" else [7, 42, 2026]:
                    d = ROOT / "predictions" / variant / model / inp / f"seed_{seed}"
                    meta = [
                        json.loads((d / f"{b}.json").read_text()) for b in ("2023-2025", "2026")
                    ]
                    check(meta[0]["fit_signature"] == meta[1]["fit_signature"], f"Recent refit {d}")
                    for b, m in zip(("2023-2025", "2026"), meta):
                        check(
                            m["final_development"]["last_realization"] < "2023-01-01",
                            f"Recent training overlap {d}",
                        )
                        check(
                            digest(d / f"{b}.parquet") == m["forecast_sha256"],
                            f"Recent checksum {d}",
                        )
                    pairs += 1
    return pairs


def verify_graphs():
    counts = {}
    for v in ("original", "dedup", "original_control"):
        folder = ROOT / "graphs" / v
        m = json.loads((folder / "manifest.json").read_text())
        check(m["status"] == "PASS" and m["end"] == "2026-10-28", f"Graph horizon {v}")
        for key, value in m["file_sha256"].items():
            check(digest(folder / key) == value, f"Graph hash {v}/{key}")
        counts[v] = m["observation_count"]
    return counts


def verify_settlements():
    bounds = pd.read_csv(REPORT / "tables" / "settlement_bounds.csv")
    details = pd.read_csv(REPORT / "tables" / "settlement_witnesses.csv")
    ids = ["stage", "variant", "comparison", "guard", "scope"]
    check(len(bounds) == 48 and not bounds.duplicated(ids).any(), "Settlement coverage")
    check(not details.duplicated([*ids, "family"]).any(), "Duplicate settlement shock")
    endpoints = 0
    for row in bounds.itertuples():
        key = [getattr(row, k) for k in ids]
        w = details.loc[details[ids].eq(key, axis="columns").all(axis=1)]
        check(len(w) == row.families, f"Missing settlement family {key}")
        root = ROOT / "maturity" / row.stage / row.variant
        books = []
        for label in row.comparison.split(" - "):
            name, target = label.split("_")
            folder = root / name / "h5" / target / ("guard" if row.guard else "ordinary")
            ledger = pd.read_parquet(folder / "ledger.parquet")
            books.append(ledger.gross_return - ledger.turnover * 1e-4)
        daily = pd.concat(books, axis=1).to_numpy()
        check(np.isfinite(daily).all(), f"Unpaired ledger dates {key}")
        for side in ("min", "max"):
            shock = w[f"shock_at_{side}"].to_numpy()
            check((np.abs(shock) <= row.shock_limit + 1e-12).all(), f"Infeasible shock {key}")
            adjusted = daily.copy()
            adjusted[-1] += shock @ w[["left", "right"]].to_numpy()
            sr = np.sqrt(252) * adjusted.mean(axis=0) / adjusted.std(axis=0, ddof=1)
            np.testing.assert_allclose(
                sr[0] - sr[1], getattr(row, f"sharpe_{side}"), rtol=0, atol=1e-10
            )
            endpoints += 1
    return endpoints


def verify_tables():
    checks = 0
    for stage in STAGES:
        table = ROOT / "tables"
        f = pd.read_csv(table / f"{stage}_forecasts.csv")
        pnl = pd.read_csv(table / f"{stage}_portfolios.csv")
        primary = pd.read_csv(table / f"{stage}_paired.csv")
        lat = pd.read_csv(table / f"{stage}_latency_paired.csv")
        estimated = (
            primary.query(
                'variant=="original" and comparison=="ols separate48 - mean16" and metric=="delta_mse"'
            )
            .iloc[0]
            .estimate
        )
        base = f.query('variant=="original" and model=="ols" and block=="pooled"').set_index(
            "inputs"
        )
        np.testing.assert_allclose(
            estimated, base.loc["separate48", "mse"] - base.loc["mean16", "mse"], rtol=0, atol=1e-12
        )
        h5 = lat.query(
            'variant=="original" and inputs=="mean16" and horizon==5 and comparison=="fill - signal" and policy=="cohorts5" and cost_bps==1 and metric=="delta_net_sharpe"'
        ).iloc[0]
        p = (
            pd.read_csv(table / f"{stage}_latency_portfolios.csv")
            .query(
                'variant=="original" and inputs=="mean16" and horizon==5 and block=="pooled" and policy=="cohorts5" and cost_bps==1'
            )
            .set_index("target")
        )
        np.testing.assert_allclose(
            h5.estimate,
            p.loc["fill", "net_sharpe"] - p.loc["signal", "net_sharpe"],
            rtol=0,
            atol=1e-11,
        )
        for v in ("original", "dedup", "original_control"):
            check(
                set(pnl[pnl.variant == v].execution)
                == {"next_close", "close", "scaled", "volume_next_close"},
                f"Execution conventions {v}/{stage}",
            )
        check(
            pd.read_csv(table / f"{stage}_matched_family.csv").matched_signal_rows.min() > 0,
            "No common graph rows",
        )
        risk = pd.read_csv(ROOT / "maturity" / stage / "original" / "cash_matched_placebo.csv")
        check(len(risk) == 21 and risk.blocked.nunique() == 1, "Unmatched rejection comparisons")
        check((REPORT / "tables" / "model_scores.csv").is_file(), "Missing portable scores")
        checks += 1
    return checks


if __name__ == "__main__":
    checks = verify_grid()
    checks["frozen_recent_fit_pairs"] = verify_recent()
    checks["graph_asset_days"] = verify_graphs()
    checks["verified_evaluation_segments"] = verify_tables()
    checks["replayed_common_mark_endpoints"] = verify_settlements()
    for file in (
        "dashboard.html",
        "RESULTS.zh.md",
        "figures/extension_evidence.png",
        "ITERATIONS.md",
        "FINAL_RESEARCH_REVIEW.md",
        "CODE_AUDIT.md",
    ):
        check((REPORT / file).is_file(), f"Missing report {file}")
    checks["status"] = "PASS"
    path = REPORT / "tables" / "completion_audit.json"
    path.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
