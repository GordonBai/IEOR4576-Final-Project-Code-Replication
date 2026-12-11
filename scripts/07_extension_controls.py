"""Fit family-aware peer controls and calculate predeclared decision gates."""

import argparse
from network_momentum.extension_controls import run_controls

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=["original", "dedup", "original_control"], default="original"
    )
    parser.add_argument(
        "--recent", action="store_true", help="Apply frozen pre-2023 fits to the later sample"
    )
    args = parser.parse_args()
    run_controls(args.variant, recent=args.recent)
