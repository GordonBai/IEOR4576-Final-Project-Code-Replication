# Presentation evidence

[PowerPoint](../../Network_Momentum_Presentation.pptx) · [Speaking script and nine questions](DEFENSE.md) · [Research paper](../../../output/pdf/network_momentum.pdf)

The presentation gives the replication and the two approved extensions priority. Its ten slides use 7 minutes 15 seconds of planned speaking time. The final slide answers both extension questions and identifies the next test. Keep the long benchmark in the talk because it changes how we interpret XGBoost.

## What to present

| Slides | Question | Evidence |
| --- | --- | --- |
| 1–3 | How closely did we replicate the paper? | [Published and replicated Sharpe ratios](tables/talk_replication.csv), [implementation differences](../../REPLICATION_STATUS.md) |
| 4 | What changes when we wait for an executable close and charge 1 bp? | [Same joint OLS forecasts, no portfolio overlay](tables/talk_execution_bridge.csv) |
| 5–6 | Do separate window coefficients improve predictions? | [Feature construction](../GRAPH_DATA_METHOD.md), [paired forecast errors](../tables/primary_contrasts.csv), rows marked `nested_mse` |
| 7 | Do any of four models improve on 16-input OLS in the five historical test blocks? | [Four models with each input set](tables/talk_model_grid.csv), [differences from same-input OLS](tables/talk_model_lifts.csv) |
| 8 | Does XGBoost improve on OLS in the 2023–2025 holdout? | [Seed-level results](../tables/model_scores.csv), [freeze record](../HOLDOUT_FREEZE.json) |
| 9–10 | How much can turnover and a long position explain? | [Common trading rule](tables/talk_turnover.csv), [return differences and paired intervals](tables/talk_return_bridge.csv) |

Slide 3 uses the published 15% portfolio volatility target. Slide 4 begins a separate diagnostic with a common unscaled portfolio rule. Compare the three values within slide 4 to measure timing and cost effects. On slide 6, the control averages propagated signals so only the window coefficients change. Slides 7–8 return to the original baseline that averages graphs before propagation. The historical evaluation covers all eight approved model and feature combinations. The recent comparison covers OLS and XGBoost. The later random forest and transformer runs had no role in preparing this snapshot.

The long benchmark and fee decomposition are exploratory checks on an already observed period. The paired intervals condition on the fitted models and use 20-date blocks. The fee savings apply to annual arithmetic returns. The 0.006 Sharpe difference versus the long benchmark has an interval spanning zero. This evidence cannot distinguish forecasting skill from persistent exposure with confidence.

## Check the slides

The following check uses only the committed deck and tables. Run from the project root with the project environment active.

```sh
PYTHONPATH=src python -m pytest tests/test_presentation_evidence.py
```

To rebuild the six `talk_*.csv` tables, use the local replication results, extension forecasts and ledgers, the manuscript PDF and TeX, and Poppler's `pdftotext`. The first two commands rebuild the supplementary control ledgers and intervals. Skip them if those outputs already exist. The last command cross-checks the reported values and writes the six tables. It does not retrain a model or change the slides.

```sh
export PYTHONPATH=src
python scripts/22_turnover_match.py
python scripts/26_supplement_results.py --turnover-only
python scripts/27_presentation_evidence.py
```

## Reserve for questions

[Turnover matching](TURNOVER.md) and [settlement sensitivity](SETTLEMENT.md) document two limitations. The k-nearest-neighbor graph, MLP, direction permutations and incomplete 2026 period are exploratory. They are outside the two approved comparisons. The 2026 data are a coverage check only.

With the local data and model checkpoints, scripts 23–25 reproduce the optional settlement, architecture and direction checks. Script 21 resumes the recent RF and FT-Transformer fits when needed. Avoid starting it while those fits are running. Script 26 without flags evaluates the extended grid after scripts 21, 22 and 24 finish. Its `--preview` flag keeps incomplete results under the ignored local results directory.

```sh
export PYTHONPATH=src
python scripts/23_daily_settlement.py --models xgb --include-turnover-match
python scripts/24_alternative_controls.py
python scripts/25_direction_placebo.py
python scripts/21_recent_grid.py --ft-device auto
python scripts/26_supplement_results.py
```
