"""Check the committed PowerPoint against portable tables without licensed data."""

from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd


REPORT = Path(__file__).resolve().parents[1] / "report"
DECK = REPORT / "Network_Momentum_Presentation.pptx"
TABLES = REPORT / "extension/supplement/tables"


def talk(name):
    return pd.read_csv(TABLES / f"talk_{name}.csv")


def fmt(x, places=3):
    return f"{x:.{places}f}".replace("-", "−")


def test_matched_grid_and_return_attribution():
    scores = pd.read_csv(REPORT / "extension/tables/model_scores.csv")
    grid = talk("model_grid")
    inputs = {"ensemble16", "separate48"}
    for stage, models in (("history", {"ols", "rf", "xgb", "ft"}), ("holdout", {"ols", "xgb"})):
        part = grid[grid.stage == stage]
        assert set(zip(part.model, part.inputs)) == {(m, x) for m in models for x in inputs}
        assert len(part) == len(models) * len(inputs)
    for row in grid.itertuples():
        group = scores[(scores.stage == row.stage) & (scores.inputs == row.inputs)
                       & (scores.model == row.model)]
        assert len(group) == row.seeds
        assert set(group.seed) == ({7} if row.model == "ols" else {7, 42, 2026})
        for key in ("n_labels", "mse", "net_sharpe", "daily_turnover", "max_drawdown"):
            np.testing.assert_allclose(group[key].mean(), getattr(row, key))
        np.testing.assert_allclose([group.net_sharpe.min(), group.net_sharpe.max()],
                                   [row.sharpe_min, row.sharpe_max])
    books = talk("turnover").set_index("model")
    for pair in talk("return_bridge").itertuples():
        gap = books.loc[pair.left] - books.loc[pair.right]
        np.testing.assert_allclose(pair.delta_net_return, pair.delta_gross_return + pair.fee_saving)
        np.testing.assert_allclose([gap.annual_mean, gap.net_sharpe, -gap.annual_cost_drag],
                                   [pair.delta_net_return, pair.delta_sharpe, pair.fee_saving])


def test_presented_numbers_and_sources():
    with ZipFile(DECK) as archive:
        def text(part):
            root = ET.fromstring(archive.read(f"ppt/{part}.xml"))
            return " ".join(node.text or "" for node in root.findall(".//{*}t"))

        slides = {i: text(f"slides/slide{i}") for i in range(1, 11)}
        assert "ppt/slides/slide11.xml" not in archive.namelist()
        for i in slides:
            notes = text(f"notesSlides/notesSlide{i}")
            assert "Notes" in notes and "Sources" in notes
        charts = [p for p in archive.namelist() if "/charts/chart" in p and p.endswith(".xml")]
        assert len(charts) == 1
        chart = ET.fromstring(archive.read(charts[0]))
        plotted = [float(v.text) for v in chart.findall(".//{*}val//{*}pt/{*}v")]
        np.testing.assert_allclose(plotted, talk("execution_bridge").net_sharpe.round(3))
    for row in talk("replication").query("metric == 'scaled_sharpe'").itertuples():
        if row.strategy != "RegCombo minus LinReg":
            assert fmt(row.paper) in slides[3] and fmt(row.replication) in slides[3]
    contrasts = pd.read_csv(REPORT / "extension/tables/primary_contrasts.csv")
    for row in contrasts.query("endpoint == 'nested_mse' and stage != 'coverage'").itertuples():
        assert all(fmt(x, 6) in slides[6] for x in (row.estimate, row.lo95, row.hi95))
    for row in talk("model_grid").itertuples():
        slide = slides[7 if row.stage == "history" else 8]
        assert fmt(row.mse, 6) in slide and fmt(row.net_sharpe) in slide
        if row.stage == "holdout":
            assert fmt(row.max_drawdown * 100, 1) + "%" in slide
            assert fmt(row.sharpe_min) in slide and fmt(row.sharpe_max) in slide
    for row in talk("turnover").itertuples():
        assert fmt(row.net_sharpe) in slides[9]
        for value in (row.daily_turnover, row.annual_cost_drag):
            assert fmt(value * 100, 2) + "%" in slides[9]
    ols, long = (talk("return_bridge").set_index("right").loc[k] for k in ("ols", "long"))
    assert fmt(ols.delta_sharpe) in slides[8]
    assert all(fmt(x * 100, 2) in slides[9] for x in (ols.delta_net_return, ols.fee_saving))
    assert all(fmt(x) in slides[9] for x in (long.delta_sharpe, long.sharpe_lo95, long.sharpe_hi95))
