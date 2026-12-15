"""Export checked slide evidence from the archived analyses without refitting."""

from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "output/pdf"
TABLES = ROOT / "report/extension/supplement/tables"
MODELS = ("ols", "xgb", "rf", "ft")
INPUTS = ("ensemble16", "separate48")
SCORES = ["n_labels", "mse", "net_sharpe", "daily_turnover", "max_drawdown"]


def replication():
    source = (PDF / "network_momentum.tex").read_text()
    rendered = subprocess.check_output(["pdftotext", "-layout", str(PDF / "network_momentum.pdf"), "-"], text=True)
    raw = pd.read_csv(ROOT / "results/replication/tables/table_1_portfolio_performance.csv")
    raw = raw.set_index(["strategy", "panel"])
    rows = []
    for name, label in {"LinReg": "Own-market regression", "GMOM": "Network only (GMOM)", "RegCombo": "Joint regression"}.items():
        pattern = re.escape(label) + r"(?:\s*&\s*(\d+\.\d+))" * 6
        printed = re.search(pattern, source).groups()
        pdf_row = re.search(re.escape(label) + r"(?:\s+(\d+\.\d+))" * 6, rendered).groups()
        assert printed == pdf_row, (label, printed, pdf_row)
        paper_raw, rep_raw, paper_scaled, rep_scaled, paper_mean, rep_mean = map(float, printed)
        values = [
            ("raw_sharpe", paper_raw, rep_raw, raw.loc[(name, "raw"), "sharpe"], 3),
            ("scaled_sharpe", paper_scaled, rep_scaled, raw.loc[(name, "scaled_15pct"), "sharpe"], 3),
            ("scaled_mean_pct_pa", paper_mean, rep_mean,
             100 * raw.loc[(name, "scaled_15pct"), "annualized_mean_return"], 2),
        ]
        for metric, paper, displayed, calculated, digits in values:
            assert round(calculated, digits) == displayed
            rows.append(dict(strategy=name, metric=metric, paper=paper, replication=displayed,
                             gap_replication_minus_paper=displayed - paper))
    table = pd.DataFrame(rows)
    spread = table.pivot(index="metric", columns="strategy", values=["paper", "replication"])
    for strategy in ("GMOM", "RegCombo"):
        for metric in spread.index:
            paper = spread.at[metric, ("paper", strategy)] - spread.at[metric, ("paper", "LinReg")]
            rep = spread.at[metric, ("replication", strategy)] - spread.at[metric, ("replication", "LinReg")]
            rows.append(dict(strategy=f"{strategy} minus LinReg", metric=metric, paper=paper,
                             replication=rep, gap_replication_minus_paper=rep-paper))
    return pd.DataFrame(rows)


def execution_bridge():
    ext = ROOT / "results/extension"
    table = pd.read_csv(ext / "tables/history_portfolios.csv")
    rows = []
    for execution, cost in (("close", 0), ("next_close", 0), ("next_close", 1)):
        p = table.query("block == 'pooled' and variant == 'original' and model == 'ols' "
                        "and inputs == 'ensemble16' and seed == 7 and rule == 'sign' "
                        "and execution == @execution and cost_bps == @cost")
        assert len(p) == 1
        ledger = pd.read_parquet(ext / "evaluation/history/original/ols/ensemble16/seed_7/sign"
                                 / execution / "ledger.parquet")
        net = ledger.gross_return - cost * 1e-4 * ledger.turnover
        check = dict(trading_days=len(net), net_sharpe=np.sqrt(252)*net.mean()/net.std(),
                     annual_mean=252*net.mean(), daily_turnover=ledger.turnover.mean())
        np.testing.assert_allclose(p.iloc[0][list(check)].astype(float), list(check.values()))
        rows.append(dict(stage="history", model="ols", inputs="ensemble16", overlay="none",
                         execution=execution, cost_bps=cost, **check))
    return pd.DataFrame(rows)


def model_grid():
    report = pd.read_csv(ROOT / "report/extension/tables/model_scores.csv")
    ext = ROOT / "results/extension/tables"
    combined = []
    for stage, models in (("history", MODELS), ("holdout", ("ols", "xgb"))):
        keys = ["model", "inputs", "seed"]
        forecast = pd.read_csv(ext / f"{stage}_forecasts.csv").query(
            "block == 'pooled' and variant == 'original' and model in @models and inputs in @INPUTS")
        trading = pd.read_csv(ext / f"{stage}_portfolios.csv").query(
            "block == 'pooled' and variant == 'original' and model in @models and inputs in @INPUTS "
            "and execution == 'next_close' and rule == 'sign' and cost_bps == 1")
        joined = forecast[keys+SCORES[:2]].merge(trading[keys+SCORES[2:]], on=keys, validate="one_to_one")
        check = report.query("stage == @stage and model in @models and inputs in @INPUTS")
        assert len(joined) == len(check)
        pd.testing.assert_frame_equal(joined.set_index(keys).sort_index(),
                                      check.set_index(keys)[SCORES].sort_index())
        grouped = joined.groupby(keys[:2])
        for (model, _), group in grouped:
            assert set(group.seed) == ({7} if model == "ols" else {7, 42, 2026})
        assert joined.n_labels.nunique() == 1
        combined.append(grouped[SCORES].mean().assign(
            seeds=grouped.size(), stage=stage,
            sharpe_min=grouped.net_sharpe.min(), sharpe_max=grouped.net_sharpe.max()
        ).reset_index())
    grid = pd.concat(combined, ignore_index=True)
    base = grid.query("model == 'ols'").set_index(["stage", "inputs"])
    lifts = grid.query("model != 'ols'").join(base[SCORES[1:]], on=["stage", "inputs"], rsuffix="_ols")
    for metric in SCORES[1:]:
        lifts[f"delta_{metric}"] = lifts[metric] - lifts[f"{metric}_ols"]
    return grid, lifts[["stage", "model", "inputs", "seeds", *[f"delta_{m}" for m in SCORES[1:]]]]


def turnover():
    table = pd.read_csv(TABLES / "turnover_holdout.csv")
    subsets = {"ols": table.query("strategy == 'ols_original'"),
               "xgb": table[table.strategy.isin([f"xgb_seed_{seed}" for seed in (7, 42, 2026)])],
               "long": table.query("strategy == 'long_only'")}
    rows = []
    metrics = ["daily_turnover", "annual_gross_mean", "annual_cost_drag", "annual_mean",
               "gross_sharpe", "net_sharpe"]
    for name, frame in subsets.items():
        assert len(frame) == (3 if name == "xgb" else 1)
        assert frame.cost_bps.eq(1).all()
        for row in frame.itertuples():
            book = pd.read_parquet(ROOT / "results/extension/supplement/turnover" / f"{row.strategy}.parquet")
            net = book.gross_return - book.turnover * 1e-4
            np.testing.assert_allclose(
                [row.daily_turnover, row.annual_gross_mean, row.annual_cost_drag, row.annual_mean, row.net_sharpe],
                [book.turnover.mean(), book.gross_return.mean()*252, book.turnover.mean()*0.0252,
                 net.mean()*252, np.sqrt(252)*net.mean()/net.std()])
        rows.append(dict(model=name, seeds=len(frame), **frame[metrics].mean()))
    book = pd.DataFrame(rows).set_index("model")
    intervals = pd.read_csv(TABLES / "turnover_intervals.csv").query(
        "sample == 'full_holdout' and block_length == 20 and cost_bps == 1 "
        "and right in ['control/ols_original', 'control/long_only']")
    assert len(intervals) == 4
    deltas = []
    for model, comparator in (("ols", "control/ols_original"), ("long", "control/long_only")):
        net = book.at["xgb", "annual_mean"] - book.at[model, "annual_mean"]
        gross = book.at["xgb", "annual_gross_mean"] - book.at[model, "annual_gross_mean"]
        fees = book.at[model, "annual_cost_drag"] - book.at["xgb", "annual_cost_drag"]
        sharpe = book.at["xgb", "net_sharpe"] - book.at[model, "net_sharpe"]
        ci = intervals[intervals.right.eq(comparator)].set_index("metric")
        np.testing.assert_allclose([net, sharpe], ci.loc[["delta_annual_mean", "delta_net_sharpe"], "estimate"])
        assert np.isclose(net, gross + fees)
        deltas.append(dict(left="xgb", right=model, delta_net_return=net, delta_gross_return=gross,
                           fee_saving=fees, fee_fraction_of_gap=fees/net if model == "ols" else np.nan,
                           delta_sharpe=sharpe, sharpe_lo95=ci.at["delta_net_sharpe", "lo95"],
                           sharpe_hi95=ci.at["delta_net_sharpe", "hi95"],
                           net_return_lo95=ci.at["delta_annual_mean", "lo95"],
                           net_return_hi95=ci.at["delta_annual_mean", "hi95"]))
    return book.reset_index(), pd.DataFrame(deltas)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    grid, lifts = model_grid()
    controls, bridge = turnover()
    for name, table in (
        ("replication", replication()), ("execution_bridge", execution_bridge()),
        ("model_grid", grid), ("model_lifts", lifts),
        ("turnover", controls), ("return_bridge", bridge),
    ):
        path = TABLES / f"talk_{name}.csv"
        table.to_csv(path, index=False)
        print(path.relative_to(ROOT))
