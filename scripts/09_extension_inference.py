from argparse import ArgumentParser
from network_momentum.extension_evaluation import STAGES
from network_momentum.extension_inference import run_inference

if __name__ == "__main__":
    p = ArgumentParser(
        description="Paired date-block confidence intervals on completed experiments"
    )
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument("--variants", nargs="+", default=["original", "dedup", "original_control"])
    args = p.parse_args()
    run_inference(args.stage, args.variants)
