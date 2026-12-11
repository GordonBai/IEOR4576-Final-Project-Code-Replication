"""Compare label timing and holding rules with matched information and samples."""

from argparse import ArgumentParser
from network_momentum.extension_evaluation import STAGES
from network_momentum.extension_latency import gather_latency, run_latency

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument(
        "--variant", choices=["original", "dedup", "original_control"], default="original"
    )
    p.add_argument("--inputs", nargs="+", default=["own8", "peer16", "mean16", "separate48"])
    p.add_argument("--scores-only", action="store_true")
    args = p.parse_args()
    run_latency(args.variant, args.stage, args.inputs, args.scores_only)
    gather_latency(args.stage)
