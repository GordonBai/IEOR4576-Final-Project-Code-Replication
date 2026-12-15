"""Stress unresolved positions in the original daily next-close sign books."""

from argparse import ArgumentParser

from network_momentum.extension_daily_settlement import run_daily_settlement


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=("holdout", "coverage"),
                        default=["holdout", "coverage"])
    parser.add_argument("--models", nargs="+", choices=("xgb", "rf", "ft"), default=["xgb"])
    parser.add_argument("--include-turnover-match", action="store_true",
                        help="Use the completed holdout turnover control tables and ledgers")
    args = parser.parse_args()
    run_daily_settlement(args.stages, args.models, args.include_turnover_match)
