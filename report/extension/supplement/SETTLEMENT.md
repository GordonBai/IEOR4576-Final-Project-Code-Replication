# Terminal marks in the original daily sign strategy

The 2023–2025 holdout uses 781 portfolio days through December 31, 2025. The 2026 coverage check uses 214 portfolio days through October 28, 2026 and a changing market universe. Each book starts flat by stage, executes at the next eligible close, charges 1 bp per unit of one-way traded notional, retains the original asset-level sizing, and runs without a portfolio-volatility overlay. The daily ledgers include attempted final liquidation at the last available portfolio date, with trades executed only where a price is available. These results apply to the daily sign strategy. The five-cohort maturity experiments use their own execution and turnover rules.

The base return carries unresolved positions at their last available marks and imputes zero price movement on unmarked days. Open positions at the cutoff are valued at the locked panel's last quote, which can be older than the contract's economically relevant exit. The terminal exposure and relative performance are conditional on those recorded prices. The exercise estimates the effect of a terminal revaluation of the remaining holdings. Actual contract settlement, intermediate stale marks, expiry-related execution, and any fees or liquidity costs of an eventual close require separate data.

For each pair of models, the same proportional price change is applied to both portfolios for every unresolved family, with independent choices across families in the interval [−10%, +10%]. Documented aliases of the same LSEG family share a single shock. A second calculation restricts shocks to families whose last quote predates the cutoff by more than 30 calendar days. The signed terminal position is converted from end-of-day gross NAV to start-of-day gross NAV so its scenario P&L enters that day's existing net return. Observed turnover and costs are carried through from the daily ledger. Annualized arithmetic mean uses 252 days and has exact scenario bounds. Net Sharpe uses the sample standard deviation and reports attainable endpoints within 0.00005 Sharpe units of the extrema. These are pairwise deterministic stresses. An attained endpoint that crosses zero establishes a reversal under at least one allowed revaluation.

## OLS and XGBoost

All 16 replayed OLS and XGBoost ledgers exactly match the stored daily ledgers. OLS is deterministic and uses its published seed 7 book for each comparison. Cross-input comparisons for XGBoost use the same seed on both sides.

| Comparison | Holdout, all / stale only | 2026 coverage, all / stale only |
| --- | --- | --- |
| XGBoost vs. OLS, ensemble16 | XGBoost leads in all 3 seeds / all 3 | Reversible in all 3 / XGBoost leads in all 3 |
| XGBoost vs. OLS, separate48 | Reversible in all 3 / all 3 | Reversible in all 3 / 2 of 3 |
| XGBoost ensemble16 vs. separate48 | ensemble16 leads in all 3 / all 3 | ensemble16 leads in all 3 / all 3 |
| OLS separate48 vs. ensemble16 | Reversible / reversible | Reversible / separate48 leads |

Annualized mean and Sharpe produce the same ranking classifications in this table. In the holdout, the all-unresolved Sharpe difference for ensemble16 XGBoost minus OLS remains at least 0.576 across seeds. For separate48, the worst attainable differences across individual seeds range from −0.254 to −0.072. In 2026 coverage, the all-unresolved ensemble16 Sharpe minima range from −0.319 to −0.279, and the stale-only minima range from +0.393 to +0.449. The two stale-only 2026 separate48 reversals occur at seeds 7 and 42.

Unmarked gross terminal exposure ranges from 79.49% to 81.10% of ending gross NAV in the holdout and from 128.92% to 129.87% in 2026 coverage for the OLS and XGBoost books. The stale subsets account for 50.11%–51.78% and 83.49%–84.44% of NAV, respectively. The holdout books retain 11 unresolved families, four stale, including FN, whose last quote was June 20, 2023. In coverage, 51 tickers correspond to 49 unresolved families. The 208-day-old April 3, 2026 quotes contribute to the stale subset. These exposures express futures notional and can exceed NAV.

## Constant-long and turnover controls

The constant-long strategy sets every eligible forecast to +1 on the same support as the ensemble16 XGBoost forecasts. The holdout replay exactly matches the independently saved constant-long ledger. It has 79.89% unmarked terminal exposure in the holdout and 128.69% in 2026 coverage, all long. The >30-day amounts are 50.49% and 83.26% of ending gross NAV, respectively.

- **Holdout, XGBoost ensemble16 vs. constant-long.** The annualized mean ranking survives both scopes for all seeds. XGBoost trails for seeds 7 and 2026 and leads for seed 42. The Sharpe ranking also survives the stale-only scope, with XGBoost ahead for seeds 42 and 2026 and behind for seed 7. With shocks to all unresolved families, seed 2026 can reverse, with a Sharpe gap of −0.002 to +0.013. The other two seed rankings survive.
- **Coverage, XGBoost ensemble16 vs. constant-long.** Constant-long leads all three XGBoost seeds on mean and Sharpe under both scopes. With shocks to all unresolved families, the best attainable XGBoost-minus-constant-long Sharpe gaps still range from −0.071 to −0.058 across seeds.
- **Holdout, XGBoost ensemble16 vs. ex-post turnover-matched OLS.** The replays exactly match the three saved diagnostic ledgers. XGBoost's annualized mean lead survives both scopes for every seed. Its Sharpe lead survives the stale-only scope in all three seeds and can reverse in all three if shocks also include recently quoted unresolved families. The attainable all-unresolved Sharpe minima range from −0.068 to −0.008. The matching spans use realized holdout turnover, so the comparison is a retrospective control.

## Random forest and FT-Transformer

All 24 additional daily ledgers match the stored reference books across both periods, input sizes and three seeds. Under the holdout stress that allows a ±10% shock to each unresolved family, the 16-input random forest trails its matched OLS benchmark for all three seeds throughout the shock range. With 48 inputs the ranking can reverse for every seed. For FT-Transformer, the ranking against matched OLS can reverse for two of the three seeds at each input size.

Per-seed estimates are in [bounds](tables/daily_settlement_bounds.csv), with [witness shocks](tables/daily_settlement_witnesses.csv), [positions](tables/daily_settlement_positions.csv), and [book-level exposure](tables/daily_settlement_exposure.csv). After building the turnover controls and running script 26, reproduce all 45 books with `PYTHONPATH=src python scripts/23_daily_settlement.py --models xgb rf ft --include-turnover-match`.
