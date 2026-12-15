# Network momentum across four models and two input sets

**XGBoost with 16 inputs has the highest mean net Sharpe in 2023–2025.** Its estimate of 0.743 is only 0.006 above the always-long benchmark. The paired 95% interval for that difference is [−0.198, 0.194]. The data leave substantial uncertainty about whether the forecasts add value beyond long exposure.

We added random forest and FT-Transformer after examining the original holdout. Both use only pre-2023 outcomes for training and validation. The new comparisons are exploratory because the research team had already seen results for this period. The [presentation](../../Network_Momentum_Presentation.pptx) retains the earlier snapshot.

## Results for 2023–2025

The 16-input specification averages the network graphs before propagation. The 48-input specification keeps the graph-specific signals separate. All eight specifications share 42,264 forecast rows, 40,964 observed targets for forecast scoring and 781 portfolio days. The daily sign strategy uses the next eligible closing price, inverse-volatility sizing and a cost of 1 bp per unit of one-way turnover. It applies no portfolio volatility overlay. The always-long control uses the same eligible asset-dates and sizing rule.

| Model and inputs | Forecast MSE | Net Sharpe | Seed range | Daily turnover | Max drawdown |
|---|---:|---:|---:|---:|---:|
| OLS, 16 | 1.038987 | -0.141 | Fixed | 118.27% | 8.91% |
| OLS, 48 | 1.039059 | -0.118 | Fixed | 113.47% | 7.74% |
| XGBoost, 16 | 1.039063 | 0.743 | 0.706 to 0.775 | 10.77% | 4.91% |
| XGBoost, 48 | 1.039071 | 0.513 | 0.383 to 0.596 | 42.29% | 6.18% |
| Random forest, 16 | 1.039056 | -0.766 | -0.806 to -0.706 | 141.12% | 13.94% |
| Random forest, 48 | 1.039119 | -0.549 | -0.596 to -0.513 | 125.75% | 12.39% |
| FT-Transformer, 16 | 1.039811 | -0.320 | -0.861 to 0.762 | 88.06% | 10.99% |
| FT-Transformer, 48 | 1.039944 | -0.194 | -0.597 to 0.572 | 73.30% | 10.17% |
| Always long | – | 0.737 | Fixed | 4.32% | 5.37% |

Each stochastic model reports the arithmetic mean of the separate metrics for seeds 7, 42 and 2026. The range gives the lowest and highest net Sharpe across those seeds. Maximum drawdown is shown as a positive loss magnitude. See the [full table](tables/model_grid.csv) and [individual runs](tables/costs_by_seed.csv).

## What changes with the additional runs?

- **Input choice.** Keeping the signals separate raises mean forecast MSE slightly for all four models. The net Sharpe change is +0.023 for OLS, −0.229 for XGBoost, +0.217 for random forest and +0.127 for FT-Transformer. All four paired 95% intervals include zero.
- **Model choice.** With 16 inputs, XGBoost exceeds OLS by 0.883 in net Sharpe. The individual 95% interval is [0.071, 1.751]. The simultaneous interval widens to [−0.338, 2.105]. All ten simultaneous net Sharpe intervals include zero.
- **Seed sensitivity.** Random forest trails OLS at both input sizes for every seed. FT-Transformer produces positive and negative Sharpe estimates at each input size. Reporting only the best seed would change the apparent ranking.

The [paired intervals](tables/paired_intervals.csv) use 2,000 bootstrap draws of 20-date blocks, conditional on the fitted models. The simultaneous bands cover four input comparisons and six comparisons against matched OLS, separately for each period and metric. The always-long comparison is an additional diagnostic. [Turnover matching](TURNOVER.md) and [terminal settlement](SETTLEMENT.md) assess how trading costs and unresolved positions affect the rankings.

## Training and coverage

Each new model and input combination used 12 candidates, ranked by validation MSE. Both selected transformer configurations trained for two epochs. The 16-input forest finished locally. Insomnia ran the 48-input forest on CPU and both transformer configurations on an H100. The [validation records](tables/recent_validation.csv) cover all 48 trials. The [run manifest](tables/recent_runs.csv) identifies the 12 final fits and their 24 forecast files by SHA-256. [Reproduction instructions](README.md#reproduce-the-extended-comparison) explain the split run.

We reused the same fitted models through October 28, 2026. This separate coverage check contains 6,682 forecast rows, 6,462 observed targets and 214 portfolio days. The 16-input XGBoost net Sharpe is 0.471 versus 0.754 for always long. The incomplete year and changing universe limit comparisons with 2023–2025.
