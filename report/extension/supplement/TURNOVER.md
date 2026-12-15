# Matched-turnover control

The comparison uses the saved original-universe ensemble16 one-session forecasts for OLS and XGBoost seeds 7, 42 and 2026. Each model has identical forecast keys within a block. The portfolios use the existing sign rule, inverse-volatility sizing, next eligible local quoted-close execution, and terminal liquidation wherever a quote permits. The ledger marks carried weights before trading and charges 1 bp per unit of one-way turnover. The holdout starts flat, matching the primary next-close evaluation.

The OLS control substitutes the sign of a causal exponential moving average of raw OLS forecasts for the current forecast's sign. Each asset updates its average on its own observed forecast dates. An absent forecast stays absent in the sizing inputs, and the smoothing state starts afresh in each block. A span of one reproduces the original OLS portfolio.

The prospective specification selected a span from the fixed grid in the code by the smallest absolute difference from the mean turnover of the three XGBoost seeds in 2020–22 OOS. Selection uses turnover alone. The XGBoost target was 184.073% of NAV daily, while OLS at span one turned over 138.926% and every smoothing alternative in the grid was further from the target. The selected span was one. The prospective specification consequently provided no matched comparison for the 2023–25 reversal, when the mean XGBoost turnover fell to 10.766% and OLS turned over 118.272%.

The descriptive specification uses 2023–25 turnover alone to choose one OLS smoothing span per XGBoost seed. It starts from the same fixed grid and refines each bracket with opposite-signed turnover gaps using 14 midpoint evaluations. Sign changes can make turnover discontinuous. Selection minimizes absolute turnover difference across the evaluated spans, with ties resolved toward the lower span. The final matches differ by at most 0.094 percentage points of daily turnover. These spans depend on the full holdout turnover path. The comparison describes realized returns at similar turnover and remains sensitive to changes in OLS signal timing and exposure introduced by smoothing.

Both specifications select on turnover measured by the execution ledger, so returns enter mechanically through position drift and equity rebasing. The selection code uses no return, Sharpe, or P&L performance objective. Reported annual means and volatilities use 252 sessions. The summary also includes compounded gross and net returns and average start-of-day gross, signed, long and short exposure over the same 781 dates; short exposure is given in absolute units.

Run from the project root with `PYTHONPATH=src python scripts/22_turnover_match.py`. The summary and calibration tables are in `tables/turnover_holdout.csv` and `tables/turnover_calibration.csv`. Daily Parquet ledgers and the run log are in `results/extension/supplement/turnover/`.

## Within-holdout temporal split

A second temporal exercise uses the first 126 union-market dates of the 2023–25 block as calibration. It minimizes the gap to the mean XGBoost calibration turnover using the same grid and bracket refinements, then freezes the OLS span. The remaining 655 dates are evaluated with new flat books and no pending orders for OLS and all XGBoost seeds. Only the OLS EMA state carries past forecasts into this segment. The calibration and evaluation each use terminal liquidation. The 2023–25 model predictions are already fitted before the original holdout and remain fixed throughout. This split is an additional post hoc specification within the same holdout block.

The holdout results also show a persistent directional difference. XGBoost averaged roughly +222% signed exposure and raw OLS +106%, while EMA-matched OLS averaged about +142%. XGBoost's short exposure averaged less than 2% of NAV despite gross exposure near 225%. The turnover match therefore leaves a large difference in market direction exposure.

The split-only grid extended through span 256 after the smallest calibration gap occurred at the original upper boundary of 64. The selected span of 78 produced 11.788% daily calibration turnover against a target of 11.331%. On the remaining dates, OLS turned over 7.479% daily versus 11.167–11.822% for XGBoost. This realized gap limits interpretation as a turnover-matched comparison.

The calibration dates, selected span and turnover are in `tables/turnover_split_calibration.csv`. The split comparisons are in `tables/turnover_split.csv`.

The always-long control submits a +1 signal wherever the canonical forecast exists. It uses the same sizing, fill and marking conventions. Its full-block and temporal-split portfolios provide a directional benchmark for the nearly always-long XGBoost forecasts.
