"""Forecast the returns that occur after a delayed local execution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, _fit, class_peer_features, save_frame
from .extension_evaluation import (
    STAGES,
    forecast_summary,
    portfolio_summary,
    price_inputs,
    score_days,
    sections,
)
from .extension_models import BLOCKS as MODEL_BLOCKS, load_extension_panel, test_rows
from .extension_ledger import evaluate_prepared, prepare_ledger_market
from .paths import EXTENSION_DIR, PROCESSED_DATA_DIR


def local_targets(returns, prices, volatility, horizon):
    """Both outcomes and the later realization date on the same local quote grid.

    A quoted day with no valid return breaks the product. A day with no quote
    contributes no extra holding session. A local close before a future gap
    can produce a forecast even when its eventual target cannot be scored.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    parts = []
    for asset in returns:
        dates = prices.index[prices[asset].notna()]
        observed = returns[asset].reindex(dates)
        # O(1) rolling product via log sums; a block-boundary missing return
        # invalidates the whole affected window. No price ratios across gaps.
        if (observed.dropna() <= -1).any():
            raise ValueError(f"Nonpositive price relative for {asset}")
        log_total = np.log1p(observed).rolling(horizon, min_periods=horizon).sum()
        norm = volatility[asset].reindex(dates) * np.sqrt(horizon)
        values = pd.DataFrame(
            {
                "signal": np.expm1(log_total.shift(-horizon)) / norm,
                "fill": np.expm1(log_total.shift(-horizon - 1)) / norm,
                "label_end": pd.Series(dates, index=dates).shift(-horizon - 1),
            },
            index=dates,
        )
        values["asset"] = asset
        values.index.name = "date"
        parts.append(values.set_index("asset", append=True))
    return pd.concat(parts).sort_index()


def blended_directions(forecast, prices, horizon=5):
    """Daily rebalanced average of the last h quote-session signal sleeves."""
    x = forecast.unstack("asset")
    result = {}
    for asset in x.columns:
        dates = prices.index[prices[asset].notna()]
        f = x[asset].reindex(dates)
        # A missing new decision allocates that particular sleeve to cash.
        sums = np.sign(f.fillna(0)).rolling(horizon, min_periods=1).sum() / horizon
        result[asset] = sums.where(f.notna().rolling(horizon, min_periods=1).sum() > 0)
    return (
        pd.DataFrame(result).rename_axis(index="date", columns="asset").stack().rename("forecast")
    )


def run_latency(
    variant, stage, inputs=("own8", "peer16", "mean16", "separate48"), scores_only=False
):
    from .extension_cohorts import evaluate_cohorts

    returns, prices, vol = price_inputs()
    graph_dir = EXTENSION_DIR / "graphs" / variant if stage != "history" else None
    panel = load_extension_panel(variant, graph_dir)
    idx = panel.target.index
    dates = panel.dates
    base = {name: panel.inputs[name].to_numpy() for name in inputs if name in panel.inputs}
    own = panel.inputs["mean16"].iloc[:, :8]
    if "own8" in inputs:
        base["own8"] = own.to_numpy()
    if "peer16" in inputs:
        peers = class_peer_features(
            own, pd.read_csv(PROCESSED_DATA_DIR / "paper64_family_mapping_v3.csv")
        )
        base["peer16"] = np.column_stack((own.to_numpy(), peers.to_numpy()))
    market = prepare_ledger_market(returns, vol * np.sqrt(252), prices_wide=prices)
    blocks = STAGES[stage]
    start, end = BLOCKS[blocks[0]][0], min(pd.Timestamp(BLOCKS[blocks[-1]][1]), returns.index[-1])
    root = EXTENSION_DIR / "latency" / stage / variant
    for horizon in (1, 5):
        targets = local_targets(returns, prices, vol, horizon).reindex(idx)
        complete = np.isfinite(targets.signal) & np.isfinite(targets.fill)
        # Each block's predictions stand on its causal signal universe. Score
        # only outcomes with endpoints inside the declared evaluation segment.
        for name in inputs:
            design = base[name]
            for target in ("signal", "fill"):
                parts, training = [], []
                folder = root / name / f"h{horizon}" / target
                for block in blocks:
                    spec = MODEL_BLOCKS[block]
                    dev = (complete & (targets.label_end < spec.fit_cutoff)).to_numpy()
                    test = test_rows(panel, spec)
                    if not np.isfinite(design[dev]).all():
                        raise ValueError("Nonfinite development design")
                    forecast = _fit(design, targets[target].to_numpy(), dev).predict(design[test])
                    part = pd.Series(forecast, index=idx[test], name="forecast")
                    parts.append(part)
                    save_frame(part.to_frame(), folder / "predictions" / f"{block}.parquet")
                    training.append(
                        dict(
                            block=block,
                            rows=int(dev.sum()),
                            first_signal=dates[dev].min(),
                            last_realization=targets.label_end[dev].max(),
                            fit_cutoff=spec.fit_cutoff,
                        )
                    )
                predictions = pd.concat(parts)
                save_frame(pd.DataFrame(training), folder / "training.csv")
                y = targets.fill.where(targets.label_end <= end).reindex(predictions.index)
                sc = score_days(predictions, y, pd.Series(False, index=predictions.index))
                save_frame(sc, folder / "scores.parquet")
                qc = [dict(block=b, **forecast_summary(frame)) for b, frame in sections(sc, blocks)]
                save_frame(pd.DataFrame(qc), folder / "forecast_summary.csv")
                if scores_only:
                    continue
                for policy in ("single", "rolling5", "cohorts5"):
                    opts = dict(start=start, end=end, liquidate_at_end=True, execution_delay=1)
                    if policy == "single":
                        daily = evaluate_prepared(predictions, market, **opts)
                    elif policy == "rolling5":
                        limited_prices = prices.loc[start:end]
                        blended = blended_directions(predictions, limited_prices)
                        daily = evaluate_prepared(
                            blended, market, direction_mode="position", **opts
                        )
                    else:
                        daily = evaluate_cohorts(predictions, market, holding_period=5, **opts)
                    save_frame(daily, folder / policy / "ledger.parquet")
                    rows = [
                        dict(block=b, cost_bps=c, **portfolio_summary(frame, c))
                        for b, frame in sections(daily, blocks)
                        for c in (0, 0.5, 1, 2, 5)
                    ]
                    save_frame(pd.DataFrame(rows), folder / policy / "trading_summary.csv")
                print(f"Saved {stage}/{variant}/{name}/h{horizon}/{target}", flush=True)


def gather_latency(stage):
    base = EXTENSION_DIR / "latency" / stage
    for tag, pattern in (
        ("forecasts", "forecast_summary.csv"),
        ("portfolios", "trading_summary.csv"),
    ):
        rows = []
        for p in sorted(base.glob(f"**/{pattern}")):
            levels = p.relative_to(base).parts
            identity = dict(
                variant=levels[0], inputs=levels[1], horizon=int(levels[2][1:]), target=levels[3]
            )
            if tag == "portfolios":
                identity["policy"] = levels[4]
            rows.append(pd.read_csv(p).assign(**identity))
        if rows:
            save_frame(
                pd.concat(rows, ignore_index=True),
                EXTENSION_DIR / "tables" / f"{stage}_latency_{tag}.csv",
            )
