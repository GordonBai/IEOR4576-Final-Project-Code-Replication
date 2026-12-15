"""Run exploratory alternative graph and neural network controls."""
from argparse import ArgumentParser
from network_momentum.extension_alternatives import run_alternatives

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=["knn", "mlp"], nargs="+", default=["knn", "mlp"])
    args = parser.parse_args()
    run_alternatives(tuple(args.models))
