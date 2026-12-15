"""Run or resume the full pre-2023 RF and FT-Transformer grid."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
EXTENSION = REPO / "results" / "extension"


def run_model(
    model: str, root: Path, graph_dir: Path, workers: int, ft_device: str
) -> int:
    command = [
        sys.executable, "-u", "scripts/05_extension_models.py",
        "--variant", "original",
        "--models", model,
        "--inputs", "ensemble16", "separate48",
        "--blocks", "2023-2025", "2026",
        "--graph-dir", str(graph_dir),
        "--root", str(root),
        "--workers", str(workers),
        "--ft-device", ft_device,
        "--profile", "full",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO / "src"), env.get("PYTHONPATH")])
    )
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    log_path = root / "logs" / f"{model}_recent.log"
    print(f"{model}: {log_path}", flush=True)
    with log_path.open("a") as log:
        return subprocess.run(
            command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        ).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=EXTENSION / "supplement")
    parser.add_argument("--graph-dir", type=Path, default=EXTENSION / "graphs" / "original")
    parser.add_argument("--models", nargs="+", choices=("rf", "ft"), default=("rf", "ft"))
    parser.add_argument("--workers", type=int, default=10, help="RF workers")
    parser.add_argument("--ft-workers", type=int, default=2, help="FT-Transformer CPU threads")
    parser.add_argument("--ft-device", choices=("auto", "cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    if min(args.workers, args.ft_workers) < 1:
        parser.error("worker counts must be positive")
    root = args.root.resolve()
    graph_dir = args.graph_dir.resolve()
    if root == EXTENSION:
        parser.error("select a supplement output root")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    models = tuple(dict.fromkeys(args.models))
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        jobs = {
            model: pool.submit(
                run_model, model, root, graph_dir,
                args.workers if model == "rf" else args.ft_workers,
                args.ft_device if model == "ft" else "auto",
            )
            for model in models
        }
        for model, job in jobs.items():
            code = job.result()
            print(f"{model}: exit status {code}", flush=True)
    return int(any(job.result() for job in jobs.values()))


if __name__ == "__main__":
    raise SystemExit(main())
