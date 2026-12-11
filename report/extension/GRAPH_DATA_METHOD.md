# Graph and data construction

The extension uses the locked WRDS/LSEG simple returns, availability masks, and back-adjusted prices from `data/processed`. The source panel spans January 2, 1990, through October 28, 2026. The eight individual momentum features and daily volatility were rebuilt with the replication settings. Both match the stored Stage-A outputs at absolute tolerance `1e-11` and relative tolerance `1e-10`. Rebuilding from the prefix ending in 2022 produces the same Stage-A features through that cutoff. This verifies as-of feature construction within a single vendor data snapshot.

For each signal date, all five graphs use the same eligible markets. A market must have complete feature history over the longest 1,260-row window and observed features at the current close. Graph inputs carry the last known feature across at most five union-calendar rows. Current propagated features use the observed, unfilled values. The graph lookbacks are 252, 504, 756, 1,008, and 1,260 union-calendar rows. Both graph penalties are fixed at 0.1. Each graph is symmetrically degree-normalized before multiplying by the current individual features. The replication ensemble averages the five raw adjacency matrices, then normalizes that average once.

| Panel | Historical graph generation | Fresh graph generation | Graph asset-days |
| --- | --- | --- | ---: |
| Original | Existing replication checkpoint | Rebuilt in calendar-year shards | 412,079 |
| Rebuilt original | Rebuilt in calendar-year shards | Shares the original fresh graphs | 412,079 |
| De-duplicated | Rebuilt in calendar-year shards | Rebuilt in calendar-year shards | 397,419 |

All variants have 7,996 graph dates from January 29, 1996, through October 28, 2026. Of these, 994 are in the fresh period. The original and de-duplicated variants have 48,994 and 47,360 fresh graph asset-days, respectively. Each annual rebuild uses the replication's rolling pairwise distances and warm-start L-BFGS-B solves with periodic CVXPY/CLARABEL reference solves and SCS fallback. The annual schedule is identical for the rebuilt original and de-duplicated controls.

## Shared LSEG contract families

The mapping identifies `CL` and `ZU` as aliases for LSEG family 1986 and `NR` and `ZN` as aliases for family 2060. The rule chooses the ticker with the most observed returns through 1999, with alphabetical ties. It retains `CL` over `ZU` with 2,514 observations each and `NR` over `ZN` with 2,450 versus 2,008. The aliases' returns agree exactly over their respective 9,109 and 8,603 overlapping dates. The de-duplicated variant excludes `ZU` and `ZN` before graph estimation, then rebuilds every adjacency matrix and normalized network feature.

The rebuilt original matches the historical checkpoint on all 363,085 asset-days across 7,002 dates. Its ensemble feature difference has RMSE 0.03265 against an original feature RMS of 1.20178. The 99th-percentile absolute difference is 0.03470. The five individual-window RMSEs range from 0.01439 to 0.05282. Occasional larger differences are consistent with approximate graph solutions under annual restarts and numerical dependencies. For the de-duplication comparison use the rebuilt original, which shares the de-duplicated solver schedule. The de-duplicated index exactly matches the rebuilt original after removing the two aliases. On 2000–2022 and 2023–2025 matched rows, the alias removal changes ensemble features by RMSE 0.26432 and 0.19305, respectively.

## Fresh-sample coverage

The prediction target is the next union-calendar row's return divided by current daily volatility. A finite label also requires an observed next-row return for that asset. From 2023 through 2025 there are 781 union-calendar rows with a median of 55 assets that have both a graph and a valid next-row label. The median count with positive active-contract volume is 53.

Thirty-three return series terminate on April 3, 2026. The median graph-and-label asset count drops from 55 through April 3 to 22 afterward. Median positive-volume evidence falls from 51 assets to 19 across the same split. October 27 is the last signal date with valid next-row labels, with four eligible assets. On October 28, four assets have graphs, two have positive-volume evidence, and the sample contains no later return to label those signals.

The 2026 coverage check used original-universe mean16 and separate48 OLS models frozen after fitting on pre-2023 data, with both same-close and next-local-session ledger execution. On October 28 each portfolio retains 52 unfillable positions after liquidating what it can. Those positions represent 2.02–2.07 times gross-strategy NAV and lack marks on the final date. 2026 is treated as a coverage and execution stress period. The graph and coverage audits use feature values, quote availability, and execution coverage without evaluating prediction error or portfolio performance in 2023–2025.

## Regeneration

Run from the project root. These versions reproduce the Stage-A implementation and write Parquet files readable by the replication environment. Arrow 26 files produced during development were rewritten with Arrow 19 and checked for exact table and metadata equality. The completed shards were reused successfully in a second full CLI invocation.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e . \
  'pandas==2.2.3' 'pyarrow==19.0.0' 'numpy==2.5.5' 'scipy==1.18.1' \
  'cvxpy==1.9.4' 'clarabel==0.11.1' 'scs==3.3.2'
.venv/bin/python scripts/06_extension_graphs.py --variant all --workers 7
```

The command writes model-ready panels and their SHA-256 hashes under `results/extension/graphs/{original,dedup,original_control}/`. Each directory contains the ensemble, the five normalized network feature panels, individual features, daily volatility, returns, and availability. The graph-only audits are `input_audit.json`, `shared_family_decisions.csv`, `shared_family_feature_effect.csv`, `original_control/historical_checkpoint_agreement.csv`, `fresh_daily_coverage.csv`, and `fresh_asset_coverage.csv`. The separate 2026 ledger check is in `fresh_execution_edge_audit.csv`.
