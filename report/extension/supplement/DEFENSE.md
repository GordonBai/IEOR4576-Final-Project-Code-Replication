# Team rehearsal and defense

[Open the 10-slide presentation](../../Network_Momentum_Presentation.pptx). The planned talk uses 7 minutes 15 seconds of the 8-minute limit. The 45 seconds left cover handoffs, pauses and overruns. Each speaker should practice answering all nine questions below.

| Speaker | Slides | Clock | Handoff |
| --- | --- | --- | --- |
| A | 1–4 | 0:00–2:30 | How can we improve the joint model after allowing for the delay and costs? |
| B | 5–7 | 2:30–4:55 | XGBoost had the best historical net Sharpe. Does that carry over to the recent period? |
| C | 8–10 | 4:55–7:15 | End on the findings and the next test. Keep slide 10 visible for questions. |

If time runs short, omit the seed ranges and bootstrap mechanics from the spoken explanation. Keep the own-market gap, the test of separate windows, the long benchmark and the closing answer.

## Rehearsal script

### 1. Research question (0:00–0:15)

If related futures move together, can their trends help us trade tomorrow? We replicated the original result and tested two ways to improve it after costs.

### 2. Paper and mechanism (0:15–0:55)

Imagine two futures with similar past trends. A network gives the second market more weight when forecasting the first. The authors fit a pooled linear regression and size positions inversely to volatility. Their network-only strategy is called GMOM. To assess how much it adds, we need to reproduce the own-market benchmark too.

### 3. Replication gap (0:55–1:45)

The ranking carries over. Combining both signals ranks first, and our network-only Sharpe is very close to the paper. Look at the first row to see why the incremental benefit shrinks. The benchmark is much stronger in our data. We use WRDS and LSEG settlements with different trading calendars. Our solver and some scaling choices also differ. The comparison cannot identify any one cause.

### 4. Execution and fees (1:45–2:30)

The previous slide reproduces the paper. Here we start a separate comparison without the portfolio volatility target, so the first bar has a different starting value. The 16-input model needs closing prices to compute its signal. Waiting for the next eligible close leaves much less gross performance. Daily turnover is about one and a half times equity, so even a small fee matters. We keep that delay and fee for every trading comparison that follows.

### 5. Two extensions (2:30–3:20)

A short window could adapt faster to changing relationships. A long window could filter noise. Our first extension lets the model decide how much each window matters. The second changes the forecasting model while keeping the inputs fixed. For each historical block, we use only earlier observations. We tune on the last ten percent of development dates, remove labels that cross a split, and refit before testing. We keep 2023 through 2025 separate from model selection.

### 6. Forecast test (3:20–4:10)

Averaging network links before scaling them differs from averaging the signals they produce. We therefore add a control. Both models compute the same five sets of signals, but the control forces equal slopes across windows. Subtracting its forecast error from the 48-input error isolates the effect of freeing 32 coefficients. Positive values mean worse forecasts. The historical penalty is small, and the holdout is compatible with either a small gain or a small loss. We resample dates together across markets.

### 7. Historical model comparison (4:10–4:55)

Here the comparison returns to the original 16-input model that averages network links first. Read across each row. Keeping all five windows separate raised average forecast error for every model. Only the transformer had a better historical trading result with 48 inputs. Reading down the table, XGBoost achieved the highest net Sharpe with 16 inputs. This is a relative improvement over OLS, but all eight strategies had negative average returns after costs.

### 8. Recent holdout (4:55–5:45)

We froze these models using pre-2023 data. This holdout comparison covers OLS and XGBoost only. The full four-model test covers the earlier five blocks. Both input designs favor XGBoost on net Sharpe, and the 16-input version leads in all three runs. Yet its forecast error slightly exceeds the linear model’s. If the forecasts are no more accurate on average, why does the trading result look so much better? We examine turnover and how often the model stays long.

### 9. Long benchmark (5:45–6:35)

OLS traded more than the value of the portfolio every day. XGBoost traded about eleven percent and spent most of the period long. Lower costs account for about two thirds of the annual return difference versus OLS. The always-long comparison asks how much of the result required a forecast at all. The two Sharpe ratios are very close. This exploratory comparison uses the same dates and cannot establish that either strategy is superior.

### 10. Conclusion and next test (6:35–7:15)

Our answer is that neither extension delivers a consistent advantage. We reproduced the network strategy closely, but its edge over the benchmark was smaller. Separate windows added complexity without a reliable forecast gain. XGBoost traded less and beat OLS in the holdout, yet an always-long strategy came very close. A fresh test with matched exposure, matched turnover and observed costs would tell us whether these forecasts add value beyond those effects.

## Spoken Q&A

**1. What did you reproduce?**
“In 2000–22 we recovered the ranking of the three strategies shown under its volatility-scaled convention. Published then replicated Sharpe was 1.128 and 1.442 for own-market regression, 1.511 and 1.499 for GMOM, and 1.536 and 1.583 for RegCombo. The close GMOM result and similar ranking coexist with a meaningful own-market gap. Our data source, calendar, and solver differ.” [Replication status](../../REPLICATION_STATUS.md) · [Paper source, replication table](../../../output/pdf/network_momentum.tex)

**2. What are the 16 inputs, and how does mean16 differ from 48?**
“We have eight own-market trend features. Ensemble16 adds eight network features by averaging the adjacency matrices before normalization and propagation. Mean16 adds eight network features by normalizing and propagating separately in each window, then averaging those signals. Separate48 retains all five blocks of eight network features alongside the same eight own-market features. In OLS, mean16 imposes equal slopes across graph windows up to the averaging factor. That is the clean comparison for testing window-specific coefficients.” [Graph construction](../GRAPH_DATA_METHOD.md) · [Feature implementation](../../../src/network_momentum/extension_models.py)

**3. How did you keep the chronology clean?**
“We used five expanding historical test blocks from 2000 through 2022, fitted each model before its test block, and locked the recent specifications before evaluating 2023–25. Three seeds check training sensitivity on the same dates. We treat 2026 as a coverage stress period. The later turnover and direction controls use the already opened holdout. The turnover split freezes its smoother before its evaluation dates and remains a post hoc exercise within the same block.” [Chronology](../ITERATIONS.md) · [Freeze](../HOLDOUT_FREEZE.json) · [Turnover design](TURNOVER.md)

**4. What happened across the four historical models?**
“At next-local-close execution and 1 bp, Ensemble16 versus separate48 net Sharpe was −0.429 versus −0.497 for OLS, −0.785 versus −0.835 for random forest, −0.297 versus −0.385 for XGBoost, and −0.720 versus −0.567 for FT-Transformer. Stochastic rows average three seeds. The 48-input design had higher pooled forecast MSE for every matched estimator and seed. The FT trading exception shows why we report both forecast and portfolio metrics.” [Historical model scores](../tables/model_scores.csv) · [Model contrasts](../tables/model_contrasts.csv)

**5. Why did the Ensemble16 OLS Sharpe fall from 1.505 to −0.429?**
“We held the forecasts fixed in the historical unscaled ledger. Gross Sharpe was 1.505 at the signal close and 0.516 at the next eligible local close. Charging 1 bp per unit of one-way traded notional reduced the delayed Sharpe to −0.429. The first drop is a timing change, and the second is cost drag. Daily turnover was about 151.5% of NAV in each timing convention.” [Three ledger summaries](tables/talk_execution_bridge.csv)

**6. What happened in the 2023–25 holdout?**
“At 1 bp with next-local-close execution, OLS net Sharpe was −0.141 for Ensemble16, −0.085 for mean16, and −0.118 for separate48. Across three XGBoost seeds the ranking was Ensemble16 at 0.706–0.775, separate48 at 0.383–0.596, and mean16 at 0.115–0.360. The comparison depends on the 16-input construction. The approved four-model grid covers five historical blocks through 2022. The recent test on this slide covers OLS and XGBoost only.” [Model scores](../tables/model_scores.csv) · [Holdout review](../FINAL_RESEARCH_REVIEW.md)

**7. Does positive XGBoost Sharpe show incremental network alpha?**
“XGBoost’s positions averaged about +222% signed NAV exposure on about 225% gross exposure. Always-long on the same forecast support and ledger earned 0.737 net Sharpe with 4.32% daily turnover, versus XGBoost at 0.706–0.775 and 10.53–11.11% turnover. A strategy that was long whenever the data allowed already captured similar performance. The estimated Sharpe difference is +0.006, with a paired 95% interval of [−0.198, +0.194]. Lower fees explain 2.71 of the 4.04 percentage points in annual return gained over OLS. That is a decomposition of returns, not of Sharpe.” [Holdout turnover and exposure](tables/turnover_holdout.csv) · [Paired differences](tables/talk_return_bridge.csv)

**8. Why did you match turnover, and what did that establish?**
“Turnover alone could explain some of the OLS–XGBoost performance gap. The 2020–22 calibration failed to match the new regime. A turnover-only descriptive match within 2023–25 got within 0.094 percentage points per day, and OLS Sharpe rose to about 0.43–0.44. The matched OLS still carried far less net-long exposure. The partial improvement shows the importance of turnover, with direction and signal timing still in play.” [Turnover methods](TURNOVER.md) · [Holdout figures](tables/turnover_holdout.csv)

**9. What is the strongest conclusion and the main limitation?**
“The replication recovers the published ranking, while the re-evaluation shows how sensitive economic value is to the fill clock, realized turnover and market direction. Letting five graph windows choose separate coefficients did not consistently help in the holdout. Our cost is a scenario and some contracts stop supplying marks, so a live-trading claim would require observed settlement histories, execution costs and a fresh test.” [Paired results](../tables/primary_contrasts.csv) · [Ledger audit](../CODE_AUDIT.md)
