from argparse import ArgumentParser
from network_momentum.extension_evaluation import STAGES
from network_momentum.extension_implementation import practical_controls

if __name__ == "__main__":
    p = ArgumentParser(description="Roll-adjusted costs and same-universe trend controls")
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument(
        "--variant", default="original", choices=["original", "dedup", "original_control"]
    )
    args = p.parse_args()
    practical_controls(args.variant, args.stage)
