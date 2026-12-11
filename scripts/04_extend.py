"""Reproduce the extension from the locked inputs and replication checkpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DEFAULT_VARIANTS = ("original", "dedup", "original_control")
RECENT_BLOCKS = ("2023-2025", "2026")


def launch(name, *args, python=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    command = [str(python or sys.executable), str(SCRIPTS / name), *map(str, args)]
    print("Running", name, *args, flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["full", "linear", "prototype"],
        default="full",
        help="linear reproduces the OLS, horizon, cost, and attribution studies",
    )
    parser.add_argument("--stage", choices=["all", "history", "recent"], default="all")
    parser.add_argument(
        "--graph-python", default=None, help="interpreter with the graph solver environment"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ft-device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument(
        "--refresh-graphs",
        action="store_true",
        help="revalidate and reload or reconstruct missing yearly graph shards",
    )
    args = parser.parse_args()
    if args.mode == "prototype":
        from network_momentum.backtest import run_stage_b_prototype, run_stage_cd_prototype

        run_stage_b_prototype(save=True)
        run_stage_cd_prototype(save=True)
        return
    graph_root = ROOT / "results" / "extension" / "graphs"
    if args.refresh_graphs or any(
        not (graph_root / v / "manifest.json").exists() for v in DEFAULT_VARIANTS
    ):
        launch(
            "06_extension_graphs.py",
            "--variant",
            "both",
            "--workers",
            args.workers,
            python=args.graph_python,
        )
        launch(
            "06_extension_graphs.py",
            "--variant",
            "original_control",
            "--workers",
            args.workers,
            python=args.graph_python,
        )
    stages = (["history"] if args.stage != "recent" else []) + (
        ["holdout", "coverage"] if args.stage != "history" else []
    )
    for v in DEFAULT_VARIANTS:
        for recent in (False, True):
            if recent and "holdout" not in stages or not recent and "history" not in stages:
                continue
            part_args = ["--variant", v]
            blocks = (
                ["--blocks", *RECENT_BLOCKS, "--graph-dir", str(graph_root / v)] if recent else []
            )
            opts = [*part_args, *blocks, "--workers", args.workers]
            launch("05_extension_models.py", *opts, "--models", "ols", "--seeds", 7)
            launch("07_extension_controls.py", *part_args, *(["--recent"] if recent else []))
            if args.mode == "full" and v != "original_control":
                launch(
                    "05_extension_models.py",
                    *opts,
                    "--models",
                    "xgb",
                    "--inputs",
                    "ensemble16",
                    "mean16",
                    "separate48",
                )
            if args.mode == "full" and not recent and v == "original":
                launch(
                    "05_extension_models.py",
                    *opts,
                    "--models",
                    "rf",
                    "ft",
                    "--inputs",
                    "ensemble16",
                    "separate48",
                    "--ft-device",
                    args.ft_device,
                )
            if v != "original_control":
                launch("11_extension_shrinkage.py", *part_args, *blocks)
        for stage in stages:
            launch("08_extension_evaluate.py", "--stage", stage, "--variants", v, "--models", "ols")
            if args.mode == "full" and v != "original_control":
                launch(
                    "08_extension_evaluate.py",
                    "--stage",
                    stage,
                    "--variants",
                    v,
                    "--models",
                    "xgb",
                    "--inputs",
                    "ensemble16",
                    "mean16",
                    "separate48",
                    "--seeds",
                    7,
                    42,
                    2026,
                )
            if args.mode == "full" and stage == "history" and v == "original":
                launch(
                    "08_extension_evaluate.py",
                    "--stage",
                    stage,
                    "--variants",
                    v,
                    "--models",
                    "rf",
                    "ft",
                    "--inputs",
                    "ensemble16",
                    "separate48",
                    "--seeds",
                    7,
                    42,
                    2026,
                )
            launch("10_extension_latency.py", "--stage", stage, "--variant", v)
            launch("13_extension_implementation.py", "--stage", stage, "--variant", v)
            if v != "original_control":
                launch("17_extension_maturity.py", "--stage", stage, "--variant", v)
                if v == "original":
                    launch("18_extension_placebo.py", "--stage", stage, "--variant", v)
                launch("14_extension_alignment.py", "--stage", stage, "--variant", v)
    for stage in stages:
        launch("09_extension_inference.py", "--stage", stage)
        launch("12_extension_attribution.py", "--stage", stage, "--family")
    launch("qa_extension_ledger.py")
    launch("16_extension_progress.py")
    dashboard = SCRIPTS / "15_extension_dashboard.py"
    if dashboard.exists():
        launch(dashboard.name)
    if args.stage == "all":
        launch("19_extension_report.py", *(["--final"] if args.mode == "full" else []))
        if args.mode == "full":
            launch("20_verify_extension.py")


if __name__ == "__main__":
    main()
