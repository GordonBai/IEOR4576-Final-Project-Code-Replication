"""Compare maturity filtering with a class/date cash-budget-matched placebo."""

from argparse import ArgumentParser
import numpy as np
import pandas as pd

from network_momentum.extension_controls import BLOCKS, save_frame
from network_momentum.extension_cohorts import evaluate_cohorts
from network_momentum.extension_evaluation import STAGES, portfolio_summary, price_inputs
from network_momentum.extension_ledger import prepare_ledger_market
from network_momentum.extension_implementation import active_rolls, roll_ledger
from network_momentum.extension_maturity import permitted_entry, scheduled_last_trade
from network_momentum.paths import EXTENSION_DIR
from network_momentum.robustness import paper_asset_classes


def permute_rules(allowed, seed):
    rng = np.random.default_rng(seed)
    names = allowed.index.get_level_values("asset").unique().sort_values()
    priority = dict(zip(names, rng.permutation(len(names))))
    assets = allowed.index.get_level_values("asset")
    order = pd.DataFrame(
        {
            "date": allowed.index.get_level_values("date"),
            "bucket": assets.map(paper_asset_classes(names)),
            "rank": assets.map(priority),
            "permit": allowed.to_numpy(),
            "i": np.arange(len(allowed)),
        }
    )
    order = order.sort_values(["date", "bucket", "rank"])
    grp = order.groupby(["date", "bucket"], sort=False)
    # Cyclically shift the flags. Stable relative ranks keep nearby dates coupled;
    # no hypothetical simultaneous-position correlation is assumed.
    shifted = grp.permit.shift(1).astype("boolean").fillna(grp.permit.transform("last"))
    permitted = pd.Series(shifted.to_numpy(dtype=bool), index=order.i).sort_index()
    return pd.Series(permitted.to_numpy(), index=allowed.index)


def run(stage, variant):
    r, p, v = price_inputs()
    market = prepare_ledger_market(r, v * np.sqrt(252), prices_wide=p)
    blocks = STAGES[stage]
    start, end = BLOCKS[blocks[0]][0], min(pd.Timestamp(BLOCKS[blocks[-1]][1]), r.index[-1])
    root = EXTENSION_DIR / "latency" / stage / variant / "mean16" / "h5" / "fill" / "predictions"
    f = pd.concat([pd.read_parquet(root / f"{b}.parquet").forecast for b in blocks])
    allowed = permitted_entry(scheduled_last_trade().reindex(f.index), 5)
    flags = active_rolls()
    dates = p.index.to_series()
    age = pd.DataFrame(
        {asset: (dates - dates.where(p[asset].notna()).ffill()).dt.days for asset in p}
    )
    stale = age.rename_axis(index="date", columns="asset").stack(future_stack=True).gt(30)
    rows = []
    for seed in [-1, *range(20)]:
        mask = allowed if seed < 0 else permute_rules(allowed, seed)
        d, a = evaluate_cohorts(
            f.where(mask, 0),
            market,
            holding_period=5,
            execution_delay=1,
            start=start,
            end=end,
            liquidate_at_end=True,
            include_asset_details=True,
        )
        book = roll_ledger(d, a, flags)
        w = a.weight_after_trade.abs().where(stale.reindex(a.index), 0).groupby(level="date").sum()
        rows.append(
            dict(
                seed=seed,
                rule="maturity" if seed < 0 else "remapped",
                blocked=(~mask).sum(),
                terminal_stale_30d=w.iloc[-1],
                average_stale_30d=w.mean(),
                **portfolio_summary(book, 1),
            )
        )
        save_frame(
            pd.DataFrame(rows),
            EXTENSION_DIR / "maturity" / stage / variant / "cash_matched_placebo.csv",
        )
    print(f"{stage}/{variant}: one actual and 20 matched rejection assignments", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, default="history")
    p.add_argument("--variant", default="original")
    args = p.parse_args()
    run(args.stage, args.variant)
