from argparse import ArgumentParser

from network_momentum.extension_attribution import family_contrasts, latency_contrasts
from network_momentum.extension_evaluation import STAGES

if __name__ == "__main__":
    p = ArgumentParser(
        description="Test fill alignment and family deduplication with identical supports"
    )
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument("--variants", nargs="+", default=["original", "dedup", "original_control"])
    p.add_argument("--family", action="store_true")
    args = p.parse_args()
    latency_contrasts(args.stage, args.variants)
    if args.family:
        family_contrasts(args.stage)
