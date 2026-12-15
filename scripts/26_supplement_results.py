"""Replay the common panel, then summarize costs, return attribution and inference."""
from argparse import ArgumentParser

from network_momentum.extension_supplement import evaluate_all
from network_momentum.extension_joint_inference import run_inference

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Local incomplete grid; no inference")
    mode.add_argument("--turnover-only", action="store_true")
    mode.add_argument("--inference-only", action="store_true")
    args = parser.parse_args()
    if not (args.turnover_only or args.inference_only):
        evaluate_all(partial=args.preview)
    if not args.preview:
        run_inference(only_turnover=args.turnover_only)
