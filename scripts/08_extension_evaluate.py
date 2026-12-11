"""Evaluate completed forecast runs and publish results after each candidate."""

from argparse import ArgumentParser
from itertools import product
from network_momentum.extension_evaluation import (
    Candidate,
    CONVENTIONS,
    STAGES,
    evaluate_stage,
    gather_tables,
)

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument("--variants", nargs="+", default=["original"])
    p.add_argument("--models", nargs="+", default=["ols"])
    p.add_argument(
        "--inputs",
        nargs="+",
        default=["own8", "peer16", "gmom8", "ensemble16", "mean16", "separate48"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[7])
    p.add_argument("--conventions", choices=CONVENTIONS, nargs="+", default=list(CONVENTIONS))
    args = p.parse_args()
    candidates = [
        Candidate(*v) for v in product(args.variants, args.models, args.inputs, args.seeds)
    ]
    evaluate_stage(args.stage, candidates, args.conventions)
    gather_tables(args.stage)
