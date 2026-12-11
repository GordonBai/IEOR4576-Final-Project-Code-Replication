"""Build the offline extension dashboard from published evaluation artifacts."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "history": ("2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2022"),
    "holdout": ("2023-2025",),
    "coverage": ("2026",),
}
COSTS = (0, 0.5, 1, 2, 5)
SAMPLE_SCALE = 100_000
PORTFOLIO_FIELDS = (
    "trading_days",
    "net_sharpe",
    "annual_mean",
    "annual_vol",
    "max_drawdown",
    "daily_turnover",
    "annual_cost_drag",
    "average_held_assets",
    "average_gross_exposure",
    "mean_mark_coverage",
    "ending_unmarked_exposure",
    "ending_gross_exposure",
    "mean_roll_turnover",
    "terminal_10pct_shock",
)
FORECAST_FIELDS = ("n_labels", "mse", "r2_vs_zero", "hit_rate", "ic")
EXPOSURE_FIELDS = ("gross_exposure_after_trade", "unmarked_exposure_after_trade")


def plain(value):
    if pd.isna(value):
        return None
    if isinstance(value, (float, np.floating)):
        return round(float(value), 10)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def records(frame):
    return [{key: plain(value) for key, value in row.items()} for row in frame.to_dict("records")]


def metrics(frame, fields):
    return [[plain(row.get(field)) for field in fields] for _, row in frame.iterrows()]


class DateCatalog:
    def __init__(self):
        self.keys = {}
        self.values = []

    def add(self, dates):
        key = tuple(dates.strftime("%Y-%m-%d"))
        if key not in self.keys:
            self.keys[key] = len(self.values)
            self.values.append(key)
        return self.keys[key]


def sample_rows(dates, frequency):
    if len(dates) <= 2:
        return np.arange(len(dates))
    months = dates.to_period("M")
    ends = months[1:-1] != months[2:]
    if frequency == "weekly":
        weeks = dates.to_period("W-FRI")
        ends |= weeks[1:-1] != weeks[2:]
    return np.flatnonzero(np.r_[True, ends, True])


def plotted_book(path, frequency, dates, charged_rolls=None):
    names = pq.read_schema(path).names
    has_censored = EXPOSURE_FIELDS[1] in names
    fields = ["gross_return", "turnover", EXPOSURE_FIELDS[0]]
    if has_censored:
        fields.append(EXPOSURE_FIELDS[1])
    if charged_rolls is False:
        fields.append("rebalance_turnover")
    frame = pd.read_parquet(path, columns=fields)
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Invalid daily settlement index in {path}")
    gross = frame["gross_return"].to_numpy()
    turnover = frame["rebalance_turnover" if charged_rolls is False else "turnover"].to_numpy()
    holdings = frame.reindex(columns=EXPOSURE_FIELDS, fill_value=0).to_numpy()
    if frequency == "daily":
        values = np.column_stack([gross, turnover, holdings])
        points = frame.index
    else:
        # Sampled wealth and drawdown are sampled from the daily compounded path.
        picks = sample_rows(frame.index, frequency)
        returns = gross[:, None] - 1e-4 * turnover[:, None] * np.asarray(COSTS)
        equity = np.cumprod(1 + returns, axis=0)
        high_water = np.maximum(1, np.maximum.accumulate(equity, axis=0))
        values = np.column_stack([holdings[picks], equity[picks], (equity / high_water - 1)[picks]])
        points = frame.index[picks]
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite portfolio data in {path}")
    if frequency == "daily":
        binary = values.astype("<f4")
    else:
        # At sampled dates, keep 0.00001 units of precision and store within-column changes.
        rounded = np.rint(values * SAMPLE_SCALE).astype(np.int64)
        deltas = np.diff(rounded, axis=0, prepend=np.zeros((1, rounded.shape[1]), dtype=np.int64))
        limits = np.iinfo(np.int32)
        if deltas.min() < limits.min or deltas.max() > limits.max:
            raise ValueError(f"Sampled portfolio path overflows the encoding in {path}")
        binary = deltas.astype("<i4")
    packed = base64.b64encode(binary.tobytes()).decode("ascii")
    return {
        "dates": dates.add(points),
        "frequency": frequency,
        "hasCensored": has_censored,
        "values": packed,
    }


def curve_frequency(row):
    """Keep core strategy comparisons chartable in a bounded standalone snapshot."""
    history = row["stage"] == "history"
    primary = row["variant"] == "original"
    strategy, kind = row["strategy"], row["kind"]
    frequency = "monthly" if history else "daily"
    if kind == "base":
        if row["seed"] != 7 or row["model"] != "ols":
            return None
        if strategy in {"mean16", "separate48"} and row["rule"] == "sign":
            if row["mode"] == "next_close":
                return "daily" if primary else frequency
            if primary:
                return "weekly" if history and row["mode"] == "close" else frequency
        if primary and row["mode"] == "next_close":
            return frequency
    elif kind == "latency":
        if strategy == "mean16" and (primary or row["rule"] == "cohorts5"):
            if primary and row["horizon"] == 5 and row["rule"] == "cohorts5":
                return "daily"
            if primary and history and row["horizon"] == 5 and row["rule"] == "single":
                return "weekly"
            return frequency
        if strategy == "own8" and row["horizon"] == 5 and row["rule"] == "cohorts5":
            return "weekly" if primary and history else frequency
    elif strategy in {
        "tsmom252",
        "tsmom_21_63_252",
        "panel_mean16",
        "mean16_h5_fill_cohorts5",
        "mean16_h5_signal_cohorts5",
        "own8_h5_fill_cohorts5",
    }:
        if not history or (
            primary
            and strategy
            in {"tsmom_21_63_252", "mean16_h5_fill_cohorts5", "mean16_h5_signal_cohorts5"}
        ):
            return frequency
    return None


def enrich(row, summary, ledger, dates, charged_rolls=None):
    summary = summary.set_index("cost_bps").reindex(COSTS)
    row["stats"] = metrics(summary, PORTFOLIO_FIELDS)
    frequency = curve_frequency(row)
    if frequency and ledger.exists():
        row["book"] = plotted_book(ledger, frequency, dates, charged_rolls)
    return row


def published_portfolios(root, dates):
    for stage in STAGES:
        base = root / "evaluation" / stage
        for summary in sorted(base.glob("*/*/*/seed_*/*/*/trading_summary.csv")):
            variant, model, strategy, seed, rule, mode, _ = summary.relative_to(base).parts
            row = dict(
                stage=stage,
                kind="base",
                variant=variant,
                model=model,
                strategy=strategy,
                seed=int(seed[5:]),
                rule=rule,
                mode=mode,
            )
            frame = pd.read_csv(summary)
            yield enrich(
                row, frame[frame.block == "pooled"], summary.with_name("ledger.parquet"), dates
            )
        base = root / "latency" / stage
        for summary in sorted(base.glob("*/*/h*/*/*/trading_summary.csv")):
            variant, strategy, horizon, target, rule, _ = summary.relative_to(base).parts
            row = dict(
                stage=stage,
                kind="latency",
                variant=variant,
                model="ols",
                strategy=strategy,
                horizon=int(horizon[1:]),
                target=target,
                rule=rule,
            )
            frame = pd.read_csv(summary)
            yield enrich(
                row, frame[frame.block == "pooled"], summary.with_name("ledger.parquet"), dates
            )
        for summary in sorted(
            (root / "implementation" / stage).glob("*/implementation_summary.csv")
        ):
            for (variant, strategy, roll), frame in pd.read_csv(summary).groupby(
                ["variant", "strategy", "charged_rolls"]
            ):
                row = dict(
                    stage=stage,
                    kind="implementation",
                    variant=variant,
                    strategy=strategy,
                    roll=bool(roll),
                )
                yield enrich(
                    row, frame, summary.with_name(f"{strategy}.parquet"), dates, bool(roll)
                )


def published_forecasts(root):
    for stage in STAGES:
        base = root / "evaluation" / stage
        for summary in sorted(base.glob("*/*/*/seed_*/forecast_summary.csv")):
            variant, model, strategy, seed, _ = summary.relative_to(base).parts
            frame = pd.read_csv(summary)
            yield dict(
                stage=stage,
                kind="base",
                variant=variant,
                model=model,
                strategy=strategy,
                seed=int(seed[5:]),
                stats=metrics(frame[frame.block == "pooled"], FORECAST_FIELDS)[0],
            )
        base = root / "latency" / stage
        for summary in sorted(base.glob("*/*/h*/*/forecast_summary.csv")):
            variant, strategy, horizon, target, _ = summary.relative_to(base).parts
            frame = pd.read_csv(summary)
            yield dict(
                stage=stage,
                kind="latency",
                variant=variant,
                model="ols",
                strategy=strategy,
                horizon=int(horizon[1:]),
                target=target,
                stats=metrics(frame[frame.block == "pooled"], FORECAST_FIELDS)[0],
            )


def paired_intervals(root):
    for stage in STAGES:
        for kind, name in (("base", "paired"), ("latency", "latency_paired")):
            path = root / "tables" / f"{stage}_{name}.csv"
            if path.exists():
                for row in records(pd.read_csv(path)):
                    yield dict(row, stage=stage, kind=kind)


def settlement_bounds(root):
    for stage in STAGES:
        path = root / "maturity" / stage / "original" / "settlement_bounds.csv"
        if path.exists():
            frame = pd.read_csv(path).drop(columns=["mean_tie_radius", "variant"])
            for row in records(frame):
                yield dict(row, stage=stage, guard=bool(row["guard"]))


def model_coverage(root):
    for run in sorted((root / "predictions").glob("*/*/*/seed_*")):
        variant, model, strategy, seed = run.parts[-4:]
        blocks = [file.stem for file in run.glob("*.parquet")]
        yield dict(
            variant=variant,
            model=model,
            strategy=strategy,
            seed=int(seed[5:]),
            blocks=sorted(blocks),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "extension")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "report" / "extension" / "dashboard.html"
    )
    args = parser.parse_args()
    dates = DateCatalog()
    portfolios = list(published_portfolios(args.results, dates))
    if not portfolios:
        parser.error(f"No published portfolio summaries in {args.results}")
    data = dict(
        portfolios=portfolios,
        forecasts=list(published_forecasts(args.results)),
        intervals=list(paired_intervals(args.results)),
        settlement=list(settlement_bounds(args.results)),
        runs=list(model_coverage(args.results)),
        dates=dates.values,
        stages=STAGES,
        costs=COSTS,
        sampleScale=SAMPLE_SCALE,
    )
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")
    blob = base64.b64encode(gzip.compress(payload, compresslevel=7, mtime=0)).decode("ascii")
    template = (ROOT / "scripts" / "templates" / "extension_dashboard.html").read_text(
        encoding="utf-8"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=args.output.parent,
        prefix=".extension-dashboard-",
        delete=False,
    ) as temp_file:
        temp = Path(temp_file.name)
        try:
            temp_file.write(template.replace("__DASHBOARD_DATA__", blob))
            temp_file.close()
            temp.replace(args.output)
        finally:
            temp.unlink(missing_ok=True)
    print(
        f"{args.output} · {len(portfolios)} portfolio specifications · {args.output.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    main()
