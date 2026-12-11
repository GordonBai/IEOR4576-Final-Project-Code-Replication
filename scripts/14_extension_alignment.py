"""Estimate uncertainty in forecast variance and residual alignment on actual OOS dates."""

from argparse import ArgumentParser

import pandas as pd
from network_momentum.extension_controls import BLOCKS, save_frame
from network_momentum.extension_evaluation import Candidate, STAGES, price_inputs, read_forecasts
from network_momentum.extension_inference import _folds, _interval, block_sums
from network_momentum.paths import EXTENSION_DIR


def run(stage, variant):
    blocks = STAGES[stage]
    means, large = [
        read_forecasts(Candidate(variant, "ols", f, 7), blocks) for f in ("mean16", "separate48")
    ]
    shrunk = pd.concat(
        [
            pd.read_parquet(
                EXTENSION_DIR
                / "diagnostics"
                / "shrinkage"
                / f"{variant}_{b}_shrunk_forecast.parquet"
            ).forecast
            for b in blocks
        ]
    )
    if not means.index.equals(large.index) or not means.index.equals(shrunk.index):
        raise ValueError("Non-matching forecast support")
    r, _, v = price_inputs()
    end = BLOCKS[blocks[-1]][1]
    y = (r.loc[:end].shift(-1) / v.loc[:end]).stack(future_stack=True).reindex(means.index)
    delta = large - means
    residual = y - means
    df = pd.DataFrame(
        {
            "increment_second_moment": delta**2,
            "residual_product": residual * delta,
            "excess_mse": (large - y) ** 2 - residual**2,
            "shrunken_excess_mse": (shrunk - y) ** 2 - residual**2,
            "n": 1,
        }
    ).loc[y.notna()]
    sums = df.groupby(level="date").sum()
    boot = block_sums(sums, _folds(sums.index, blocks))
    stats = [
        _interval(name, boot[:, j] / boot[:, -1], len(df)) for j, name in enumerate(df.columns[:-1])
    ]
    save_frame(pd.DataFrame(stats), EXTENSION_DIR / "tables" / f"{stage}_{variant}_shrinkage.csv")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument("--variant", default="original")
    a = p.parse_args()
    run(a.stage, a.variant)
