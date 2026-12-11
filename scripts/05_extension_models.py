"""Train the extension models and save frozen asset-date predictions."""

from argparse import ArgumentParser
from pathlib import Path

from network_momentum.extension_models import (
    BLOCKS,
    FINAL_SEEDS,
    HISTORICAL_BLOCKS,
    INPUTS,
    MODELS,
    VARIANTS,
    FitSettings,
    load_extension_panel,
    run_model_comparison,
)
from network_momentum.paths import EXTENSION_DIR


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--inputs", nargs="+", choices=INPUTS, default=INPUTS)
    parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=HISTORICAL_BLOCKS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=FINAL_SEEDS, default=FINAL_SEEDS)
    parser.add_argument(
        "--graph-dir", type=Path, help="explicitly select a materialized graph cache"
    )
    parser.add_argument("--root", type=Path, default=EXTENSION_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ft-device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument(
        "--profile",
        choices=("full", "smoke"),
        default="full",
        help="smoke uses one short candidate per fit and writes under ROOT/smoke",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    if any(block not in HISTORICAL_BLOCKS for block in args.blocks) and args.graph_dir is None:
        parser.error("recent-sample execution requires an explicit --graph-dir")
    panel = load_extension_panel(args.variant, args.graph_dir)
    print(
        f"{args.variant}: {len(panel.target):,} common feature rows, "
        f"{panel.dates.min().date()} through {panel.dates.max().date()}",
        flush=True,
    )
    run_model_comparison(
        panel,
        variant=args.variant,
        models=tuple(args.models),
        inputs=tuple(args.inputs),
        blocks=tuple(args.blocks),
        seeds=tuple(args.seeds),
        root=args.root,
        settings=FitSettings(workers=args.workers, ft_device=args.ft_device, profile=args.profile),
    )


if __name__ == "__main__":
    main()
