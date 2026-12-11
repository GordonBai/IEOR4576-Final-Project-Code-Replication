"""Export portable evidence and figures for the completed research report."""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from network_momentum.extension_controls import save_frame
from network_momentum.paths import EXTENSION_DIR, REPORT_DIR

OUT = REPORT_DIR / "extension"
DATA = OUT / "tables"
STAGES = ("history", "holdout", "coverage")
DISPLAY = {"history": "2000–2022", "holdout": "2023–2025", "coverage": "2026 YTD"}


def export_evidence():
    source = EXTENSION_DIR / "tables"
    tables = {}
    for kind in ("forecasts", "portfolios", "paired", "latency_paired", "matched_family"):
        data = pd.concat(
            [pd.read_csv(source / f"{s}_{kind}.csv").assign(stage=s) for s in STAGES],
            ignore_index=True,
        )
        tables[kind] = data
    rows = []
    for stage in STAGES:
        f = tables["forecasts"].query('stage==@stage and variant=="original" and block=="pooled"')
        g = tables["portfolios"].query(
            'stage==@stage and variant=="original" and block=="pooled" and cost_bps==1 and execution=="next_close" and rule=="sign"'
        )
        merged = f.merge(
            g[["model", "inputs", "seed", "net_sharpe", "daily_turnover", "max_drawdown"]],
            on=["model", "inputs", "seed"],
            validate="one_to_one",
        )
        rows.append(
            merged[
                [
                    "stage",
                    "model",
                    "inputs",
                    "seed",
                    "n_labels",
                    "mse",
                    "r2_vs_zero",
                    "ic",
                    "icir",
                    "net_sharpe",
                    "daily_turnover",
                    "max_drawdown",
                ]
            ]
        )
    scores = pd.concat(rows, ignore_index=True)
    save_frame(scores, DATA / "model_scores.csv")
    contrasts = tables["paired"].query(
        'variant == "original" and (metric == "delta_mse" or (metric == "delta_net_sharpe" and cost_bps == 1))'
    )
    save_frame(contrasts, DATA / "model_contrasts.csv")
    reference = tables["portfolios"].query(
        'variant == "original" and model == "ols" and inputs == "gmom8" '
        'and rule == "sign" and block == "pooled"'
    )
    save_frame(reference, DATA / "gmom_clock.csv")
    base = tables["paired"].query(
        'variant=="original" and comparison=="ols separate48 - mean16" and metric=="delta_mse"'
    )
    econ = tables["latency_paired"].query(
        'variant=="original" and inputs=="mean16" and policy=="cohorts5" and cost_bps==1 and comparison=="fill - signal" and metric=="delta_net_sharpe"'
    )
    combined = pd.concat(
        [
            base.assign(endpoint="nested_mse"),
            econ.assign(
                endpoint=econ.horizon.map({1: "one_session_secondary", 5: "five_session_primary"})
            ),
        ]
    )
    save_frame(
        combined[["stage", "endpoint", "estimate", "lo95", "hi95", "n"]],
        DATA / "primary_contrasts.csv",
    )
    save_frame(tables["matched_family"], DATA / "matched_family.csv")
    guard = pd.concat(
        [pd.read_csv(EXTENSION_DIR / "maturity" / s / "original" / "summary.csv") for s in STAGES]
    )
    guard = guard.query('inputs=="mean16" and target=="fill" and horizon==5 and cost_bps==1')
    save_frame(guard, DATA / "maturity_guard.csv")
    cash = pd.concat(
        [
            pd.read_csv(
                EXTENSION_DIR / "maturity" / s / "original" / "cash_matched_placebo.csv"
            ).assign(stage=s)
            for s in STAGES
        ]
    )
    save_frame(cash, DATA / "cash_matched_placebo.csv")
    bench = pd.concat(
        [
            pd.read_csv(
                EXTENSION_DIR / "implementation" / s / "original" / "implementation_summary.csv"
            ).assign(stage=s)
            for s in STAGES
        ]
    )
    save_frame(bench, DATA / "implementation.csv")
    status = json.loads((EXTENSION_DIR / "live/progress.json").read_text())
    return scores, combined, guard, cash, status


def export_settlement():
    sources = [EXTENSION_DIR / "maturity" / s / v for s in STAGES for v in ("original", "dedup")]

    def combine(name):
        return pd.concat([pd.read_csv(folder / name) for folder in sources], ignore_index=True)

    bounds = combine("settlement_bounds.csv")
    save_frame(bounds, DATA / "settlement_bounds.csv")
    save_frame(combine("settlement_witnesses.csv"), DATA / "settlement_witnesses.csv")
    return bounds


def research_figure(primary, guard, placebo):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.05), layout="constrained")
    labels = list(DISPLAY.values())
    colors = ["#17705e", "#224e8c", "#85776c"]
    for ax, endpoint, factor, title, xtext in (
        (
            axes[0],
            "nested_mse",
            1e4,
            "Window-specific coefficients",
            "48 minus mean-16 MSE  (×10⁻⁴)",
        ),
        (
            axes[1],
            "five_session_primary",
            1,
            "Training on post-fill returns",
            "Fill minus signal net Sharpe",
        ),
    ):
        ax.axvline(0, color="#868686", lw=1, ls="--")
        selected = primary[primary.endpoint == endpoint].set_index("stage")
        for i, s in enumerate(STAGES):
            row = selected.loc[s]
            ax.plot(factor * np.array([row.lo95, row.hi95]), [i, i], color=colors[i], lw=2)
            ax.scatter([factor * row.estimate], [i], color=colors[i], s=32, zorder=2)
        ax.set_yticks(range(3), labels)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel(xtext, fontsize=9)
    ax = axes[2]
    y = np.arange(3)
    for j, s in enumerate(STAGES):
        pair = guard[guard.stage == s].set_index("guard")
        ax.plot(
            100
            * np.array(
                [
                    pair.loc[True, "terminal_stale_over_30d"],
                    pair.loc[False, "terminal_stale_over_30d"],
                ]
            ),
            [j, j],
            color="#acb4bd",
            lw=2,
        )
        ax.scatter(
            pair.loc[False, "terminal_stale_over_30d"] * 100,
            j,
            marker="o",
            s=38,
            facecolor="white",
            edgecolor="#244772",
            label="Ordinary" if j == 0 else None,
            zorder=3,
        )
        ax.scatter(
            pair.loc[True, "terminal_stale_over_30d"] * 100,
            j,
            marker="D",
            s=29,
            color="#17705e",
            label="Maturity guard" if j == 0 else None,
            zorder=4,
        )
        bench = placebo.query('stage==@s and rule=="remapped"').terminal_stale_30d.median() * 100
        ax.scatter(
            bench,
            j + 0.07,
            marker="|",
            s=70,
            color="#a85d26",
            label="Remapped median" if j == 0 else None,
        )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("Unpriced terminal exposure", fontsize=11, loc="left", fontweight="bold")
    ax.set_xlabel("Unquoted for >30 days  (% NAV)", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, frameon=False, ncol=2)
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(axis="y", alpha=0.14)
        ax.margins(y=0.35)
    fig.suptitle(
        "Network momentum across forecast windows, execution times and contract lifetimes",
        fontsize=15,
        fontweight="bold",
    )
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / "extension_evidence.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def export_summary(scores, primary, status, bounds, final):
    mid = scores.query('stage=="history" and inputs in ["ensemble16","separate48"]')
    available = (
        mid.groupby(["model", "inputs"])
        .agg(
            mse=("mse", "mean"),
            seed_n=("seed", "size"),
            sr=("net_sharpe", "mean"),
        )
        .reset_index()
    )
    expected = {"ols": 1, "rf": 3, "xgb": 3, "ft": 3}
    recent = scores.query('stage == "holdout" and model == "xgb"')
    complete = (
        status["completed_seed_files"] == 100
        and status["stochastic_candidates_done"] == 360
        and len(available) == 8
        and all(t.seed_n == expected[t.model] for t in available.itertuples())
        and recent.groupby("inputs").seed.nunique().to_dict()
        == {"ensemble16": 3, "mean16": 3, "separate48": 3}
    )
    if final and not complete:
        raise RuntimeError(
            "Complete PDF comparison and portfolio ledgers before exporting the final report"
        )
    settlement_rows = []
    for stage, comparison, label in (
        ("holdout", "mean16_fill - mean16_signal", "2023–2025，成交后目标减信号日目标"),
        ("holdout", "mean16_fill - own8_fill", "2023–2025，网络加自身减仅用自身"),
        ("coverage", "mean16_fill - mean16_signal", "2026 覆盖压力，成交后目标减信号日目标"),
    ):
        pair = bounds.query(
            'variant == "original" and stage == @stage and scope == "all" and comparison == @comparison'
        ).set_index("guard")
        values = [label]
        for guard in (False, True):
            v = pair.loc[guard]
            values.append(f"{v.sharpe_gap:+.3f} [{v.sharpe_min:+.3f}, {v.sharpe_max:+.3f}]")
        settlement_rows.append("| " + " | ".join(values) + " |")
    model_lines = []
    for model in ("ols", "rf", "xgb", "ft"):
        part = available.loc[available.model == model].set_index("inputs")
        if len(part) != 2:
            continue
        a, b = part.loc["ensemble16"], part.loc["separate48"]
        model_lines.append(
            f"| {model.upper()} | {int(a.seed_n)} | {a.mse:.6f} | {b.mse:.6f} | {a.sr:.3f} | {b.sr:.3f} |"
        )
    evidence = primary.set_index(["stage", "endpoint"])
    lines = []
    for key, desc in [
        ("nested_mse", "48 维减逐图均值 16 维的预测 MSE"),
        ("five_session_primary", "五日训练目标对齐的净 Sharpe 差"),
        ("one_session_secondary", "一日训练目标对齐的净 Sharpe 差（次要）"),
    ]:
        cells = []
        for s in ("history", "holdout"):
            v = evidence.loc[(s, key)]
            digits = 6 if key == "nested_mse" else 3
            cells.append(f"{v.estimate:+.{digits}f} [{v.lo95:.{digits}f}, {v.hi95:.{digits}f}]")
        lines.append("| " + " | ".join([desc, *cells]) + " |")
    ready = "完整" if complete else "运行中"
    if complete:
        paired = mid.pivot(index=["model", "seed"], columns="inputs", values=["mse", "net_sharpe"])
        lower = paired.mse.separate48 < paired.mse.ensemble16
        higher = paired.net_sharpe.separate48 > paired.net_sharpe.ensemble16
        ft = paired.net_sharpe.loc["ft", "separate48"]
        recent_sr = recent.groupby("inputs").net_sharpe.mean()
        progress_text = (
            f"相同模型、相同种子配对后，48 维的 MSE 在 {len(paired)} 组中有 {lower.sum()} 组更低，"
            f"净 Sharpe 有 {higher.sum()} 组更高。所有配对共享同一段市场历史。"
            f"FT-Transformer 的 48 维净 Sharpe 在三个种子下从 {ft.min():.3f} 到 {ft.max():.3f}，"
            "对初始化很敏感。主种子下，三种非线性模型的宽度差异在 MSE 和净 Sharpe 上的配对区间都包含零。"
            "\n\n"
            f"2023–2025 年的一日 XGBoost 复核也显示对照选择会改变结论。原始集成 16 维、48 维、逐图均值 16 维"
            f"的三种子平均净 Sharpe 分别为 {recent_sr.ensemble16:.3f}、{recent_sr.separate48:.3f}、"
            f"{recent_sr.mean16:.3f}。三个种子的次序一致。仅凭 48 维超过逐图均值的结果，无法确认保留每个窗口一定更好。"
            "\n\n"
            "提案历史网格共生成 100 份分段预测，三类随机模型完成了 360 次候选拟合和 90 次最终拟合。"
        )
    else:
        progress_text = "当前表格仅汇总已完成并核对的全时段实验。[查看实时拟合进度](../../results/extension/live/progress.json) · [已完成的分段结果](../../results/extension/live/completed_test_scores.csv)"
    review = f"""# 跨资产网络动量：窗口信息、成交时点与到期风险

**允许五个图窗口分别估计系数后，历史预测误差略有增加，2023–2025 年也未观察到稳定的误差下降。** 将训练目标移到成交后的五个交易日，验证期净 Sharpe 从 0.439 升至 0.601，差值的置信区间跨过零。仅用自身动量也能受益。进一步检查发现，少数停报合约足以改变策略排名。预留到期缓冲后，原始样本中的长期无报价敞口显著下降。

[交互结果面板](dashboard.html) · [逐轮决策记录](ITERATIONS.md) · [打开验证期前的冻结记录](HOLDOUT_FREEZE.json) · [独立方法复核](FINAL_RESEARCH_REVIEW.md)

## 从原论文到延迟成交

Pu 等人在 2000–2022 年报告的 GMOM 年化 Sharpe 为 1.511，项目原复现值为 1.499，均按约 15% 年化波动率缩放。扩展账本使用相同的八个网络特征重新估计，在信号收盘成交、成本为零且使用组合波动率调整时得到 1.514。原始数据供应商、日历和求解器存在差异。[原论文表 1](https://arxiv.org/pdf/2308.11294#page=13) · [原复现记录](../REPLICATION_STATUS.md)

在扩展账本中固定同一批预测，去掉组合层的波动率调整，可以单独比较成交时点和费用。延迟到下一次当地收盘后，零成本 Sharpe 从 1.437 降至 0.646。每交易一单位名义金额再收取 1 bp，延迟成交的净 Sharpe 降至 −0.293。同样费用下，延迟成交减信号收盘成交的差值为 −0.759，95% 区间为 [−1.125, −0.419]。这促使我们把训练目标移到能实际持有的收益区间。[GMOM 费用与成交对照](tables/gmom_clock.csv) · [时间差的配对区间](tables/model_contrasts.csv)

## 冻结的两个主要检验

| 成对差值 | 2000–2022 历史期 | 2023–2025 冻结验证期 |
|---|---:|---:|
{chr(10).join(lines)}

区间是按整日截面成组、连续 20 个日期为块、2,000 次重抽样的 95% 区间。历史五段分别抽样。预测 MSE 对所有有效资产日等权，负差表示 48 维误差更小。交易比较在实际收益实现日配对。五日和一日交易行均使用五个交错、固定数量的批次，在下一个当地收盘成交，成本按调仓交易额计。加收移仓费的口径见下文。2026 年截至 10 月 28 日，数据覆盖显著下降，独立列为压力测试。[数值与样本量](tables/primary_contrasts.csv)

![两项配对检验与期末估值风险](figures/extension_evidence.png)

**窗口效应。** 原集成先平均邻接矩阵，再归一化。新增的 16 维对照先对每张图归一化、传播，再平均。后者等价于在 48 维线性模型中要求五个窗口共享各特征的斜率。在冻结期，放开约束增加 MSE 0.000063；只用验证集选择的增量权重为零。在同一套求解器重启方式且相同资产日上，删除两组完全重复代理之后的嵌套增量变化也接近零。这里排除的是明确的重复映射。不同合约仍可能有高度相近的经济标的。同类对照沿用复现代码的类别，其中加拿大十年国债 CB、欧洲美元利率期货 FN 和日经指数 NK 均被归在 FX，因此该对照只能按该项目的类别口径解释。[成对合约族对照](tables/matched_family.csv)

**交易信号的归因。** 同样将五日标签移到成交之后，只用自身动量的模型从 0.393 升至 0.628。网络模型相对它的额外改善为 −0.073，配对区间为 [−0.235, +0.111]。一日标签对应的额外改善为 +0.290，区间为 [+0.054, +0.573]。一日结果属于次要检验，区间没有针对多项比较做校正。[独立复核](FINAL_RESEARCH_REVIEW.md)

## 提案模型对比 · {ready}

2000–2022 年各模型采用同一批资产日、一日预测目标、下一个当地收盘成交和 1 bp 调仓成本。下表对随机模型的三个最终种子取平均。原始集成 16 维与 48 维的差异包含归一化顺序的变化。上表的逐图均值对照单独检验窗口系数的作用。

| 预测器 | 种子数 | 原集成 16 维 MSE | 48 维 MSE | 原集成 16 维净 Sharpe | 48 维净 Sharpe |
|---|---:|---:|---:|---:|---:|
{chr(10).join(model_lines)}

{progress_text}

每段先按日期训练和验证，标准化只使用训练资产日，剔除跨界标签。模型和预处理在测试段冻结，波动率与网络特征继续使用截至信号日的信息更新。2023–2025 年和 2026 年使用同一套 2023 年前拟合的 OLS、XGBoost 做复核。[分种子模型明细](tables/model_scores.csv) · [主种子 7 的成对区间](tables/model_contrasts.csv)

## 从预测到可估值的期货持仓

- **成交时钟。** 历史 mean16 在信号收盘与下一次本地收盘成交时，1 bp 净 Sharpe 分别为 0.564 和 −0.414，日换手均约为 1.52 倍 NAV。由此检验把标签从信号后的区间移动到可成交后的持有区间。五日目标移动一天后仍共享四个收益，主要检验的差异小于一日目标。每个对照都使用相同的信息截止、训练行、估值日和交易规则。
- **简单基准。** 2023–2025 年，含双腿移仓及调仓成本时，五日网络模型净 Sharpe 为 0.549，自身特征版本为 0.578。同样数据与成交约定下，252 日趋势为 −0.090，21/63/252 日等权方向组合为 −0.634。实现按日波动调整仓位，故这里是可配对的研究基准。固定 bps 费用属于敏感性参数，缺少盘口、成交量参与率、资金规模及抵押品收益模型。[相同数据上的成本基准](tables/implementation.csv)
- **估值缺口。** 2025 年末，五日网络模型仍持有相当于 NAV 49.32% 的无法平仓敞口。FN 对应的欧洲美元期货系列在 2023 年 6 月停止报价。对该仓位施加相同 +10% 的假设性终值变动，足以使含移仓成本的两组 Sharpe 排序逆转。这个变动为情景参数；实际未观测收益未知。日内也存在有价格记录但没有可接续收益的情形。[独立账本核对](CODE_AUDIT.md)
- **到期约束。** 在已查看验证结果后增加的探索性规则，要求信号日的具名合约有足够合同剩余期限覆盖延迟成交、持有期和两个工作日缓冲。禁止开仓的份额留作现金。2023–2025 年过滤了 3,454/42,264 个决策，五日 fill 模型期末超过 30 天无报价的敞口从 NAV 的 30.11% 降到 0.85%；按日期、资产类别保持相同禁入数量的 20 组对照中位数为 30.47%。2026 年同一规则仍留下 59.73% 长期无报价敞口。供应商文件没有逐日元数据快照，实验假设合约最后交易日当时已知，并用工作日近似当地假期。遇到大范围行情中断，仍需其他报价或结算来源。[到期约束](tables/maturity_guard.csv) · [等现金预算对照](tables/cash_matched_placebo.csv)

## 缺失的期末结算价能否改变排名

这项探索性检验把每个未平仓合约族的最后一笔报价分别上调或下调，幅度限制在 ±10% 内。两个组合对同一标的使用同一个变动比例。保留此前的持仓和收费，所有变动都计入最后一个估值日。五日策略按照下一次当地收盘成交，调仓和移仓均按单边 1 bp 收费。下表给出原始样本的净 Sharpe 差，方括号是所有允许情景下的数值范围，统计抽样区间见第一张表。

| 配对比较 | 常规开仓 | 加入到期过滤 |
|---|---:|---:|
{chr(10).join(settlement_rows)}

原始验证样本经过到期过滤后，目标对齐的优势能经受规定范围内的共同终值变化。把短暂停报也计入后，过滤后的期末未平仓总敞口仍为 NAV 的 21.10%。网络相对自身动量的差值仍可正可负。删除重复代理后，常规开仓的对齐差值范围已经为 [+0.059, +0.322]。这说明排名敏感性还依赖于合约构成。2026 年出现大范围停报，过滤后依然可能反转。上述情景假设不提供真实的成交概率或缺失期间的收益路径。数值容差为 0.00005。各行极值可能对应不同的价格组合。[计算原理](LEDGER.md) · [所有情景范围](tables/settlement_bounds.csv) · [可复算的逐合约冲击](tables/settlement_witnesses.csv)

## 与学术和业界结果的关系

Pu 等人报告的是四类期货的网络动量及单窗口稳健性。Li 和 Ferreira 已经使用延迟成交、多窗口图和按市场价差估计的成本。本项目增加的是同一面板上的嵌套窗口检验、合约别名对照及预测标签和持仓时钟的配对归因。Man AHL 对趋势速度及交易成本的研究基于其市场和资金规模。这里的结算价情景不能直接与机构实盘 Sharpe 排名。2026 年 Kurth 等人的研究把短周期趋势衰减与标准化最小报价单位联系起来；本项目未观测盘口队列及历史 tick 流动性，不能识别该机制。[Pu 等](https://arxiv.org/abs/2308.11294) · [Li 和 Ferreira](https://arxiv.org/html/2501.07135v1) · [Man AHL](https://www.man.com/insights/need-for-speed-trend-following) · [Kurth 等的预印本](https://arxiv.org/abs/2607.01550)

已有研究讨论估值平滑对 Sharpe 的影响，以及在参数不确定时如何选择组合。本研究固定已经形成的两套期货持仓，计算共同缺失结算价对排名的影响，再通过等现金占用对照检验到期过滤的作用。这让数据缺口对论文结论的影响可以量化。[Getmansky 等](https://www.nber.org/system/files/working_papers/w9571/w9571.pdf#page=2) · [Goldfarb 与 Iyengar](https://pubsonline.informs.org/doi/10.1287/moor.28.1.1.14260)

## 重跑与证据

正式入口是 `make extend`；`--mode linear` 重跑线性研究，`--mode full` 包含提案非线性网格。大体积日级结果、候选选择、训练范围、校验摘要、模型及预测都保存在本地 `results/extension/`。此目录中的汇总表可独立随代码保留。研究已区分历史发现、冻结验证和发布后的探索性到期实验。[项目入口](../../README.md) · [图与数据构建](GRAPH_DATA_METHOD.md) · [成本和持仓口径](LEDGER.md)
"""
    DATA.mkdir(parents=True, exist_ok=True)
    (OUT / "RESULTS.zh.md").write_text(review, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", action="store_true", help="Require the entire committed model grid")
    a = p.parse_args()
    scores, primary, guard, cash, status = export_evidence()
    research_figure(primary, guard, cash)
    export_summary(scores, primary, status, export_settlement(), a.final)
