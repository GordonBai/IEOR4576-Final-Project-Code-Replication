from argparse import ArgumentParser
from network_momentum.extension_evaluation import STAGES
from network_momentum.extension_maturity import run_maturity

if __name__ == "__main__":
    p = ArgumentParser(description="Evaluate the post-release scheduled-maturity guard")
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument(
        "--variant", choices=["original", "dedup", "original_control"], default="original"
    )
    args = p.parse_args()
    run_maturity(args.variant, args.stage)
