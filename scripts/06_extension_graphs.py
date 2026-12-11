"""Build historical and 2023–2026 graph panels using pandas 2.2.3 and PyArrow 19.0.0."""

import argparse
import os
import sys
from pathlib import Path

# Each independent annual worker uses one BLAS thread.
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(variable, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from network_momentum.extension_graphs import GRAPH_OUTPUT_DIR, VARIANTS, run_extension_graphs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=GRAPH_OUTPUT_DIR)
    parser.add_argument("--variant", choices=(*VARIANTS, "both", "all"), default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run_extension_graphs(
        args.output,
        variants={
            "both": ("original", "dedup"),
            "all": VARIANTS,
        }.get(args.variant, (args.variant,)),
        workers=args.workers,
        prepare_only=args.prepare_only,
    )
