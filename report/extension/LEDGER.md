# Execution and transaction costs

Each daily row is dated by the settlement that realizes portfolio P&L. A position carried into date \(t\) earns the locked simple return ending at that date. In the same-close research convention, the model uses the full date's features and fills at that date's settlement. Global markets close at different times, so the next-local-close test queues that decision and executes at the asset's first eligible close strictly later than the signal date. The asset return ending at the fill close accrues to the old book.

The default fill calendar uses finite settlements. The positive-volume sensitivity requires strictly positive recorded volume for the named active contract, joined by contract and date. Changed settlements can mark an existing position in that sensitivity even when a close is ineligible for fills. An unchanged settlement without positive volume counts as a stale mark. Results reflect vendor close and volume evidence, and contain no intraday timestamps or fill prices.

At the decision close, each name's notional target is direction times 15% divided by current annualized asset volatility and the number of eligible names. The denominator also counts exposures or queued orders in inaccessible markets. A valid zero signal can reserve capacity without taking exposure. A missing forecast or unusable volatility requests a flat target at an eligible close. The deadband and vote gate retain the executed direction when they block a finite signal while allowing regular risk sizing. Orders queue at a fixed decision-close dollar notional in the delayed convention.

## Marking and turnover

For beginning-of-day signed portfolio weights \(w_{i,t-1}\) and observed simple returns \(r_{i,t}\),

\[
g_t=\sum_i w_{i,t-1}r_{i,t},\quad
\widetilde w_{i,t}=w_{i,t-1}\frac{1+r_{i,t}}{1+g_t},\quad
\tau_t=(1+g_t)\sum_i |w_{i,t}-\widetilde w_{i,t}|.
\]

Turnover is absolute one-way traded notional as a fraction of starting NAV. Entries, exits, reversals, direction gates, changes in the active denominator, volatility, and resizing affect the actual orders. A day with no eligible market produces no fill in that market. Net return at \(c\) basis points per unit is \(g_t - 10^{-4}c\tau_t\). Cost scenarios use the same gross-equity book. They charge strategy position changes on the continuous series. Contract-roll execution costs and order size effects are outside this estimate.

An observed return on reopening after an ordinary holiday covers the gap back to the earlier observed quote. A disconnected return-block reset has a quote but no comparable return. Missing marks generate zero booked P&L under the stated marking convention, with unmarked exposure reported separately. That exposure's true P&L is censored. An announced terminal liquidation can close accessible positions. The ledger retains and reports remaining positions in unavailable markets. Evaluation that simply stops at a stated date reports exposure at that date and leaves regular orders in place.

The optional portfolio-level 15% target estimates volatility from the raw ledger's gross returns with a one-date-lagged 60-span EWMA. Before 20 observations provide a positive estimate, the multiplier is one. The multiplier enters the decision-close target, so changes still wait for eligible fills and generate trading costs.

## Fixed holding periods

The cohort ledger submits a new sleeve at each signal close with \(1/H\) of the risk budget for a holding period of \(H\) local sessions. For a close \(q_0\) with a signal and delay one, the position fills at \(q_1\), holds fixed quantities, and earns the marks after \(q_1\) through \(q_{H+1}\), where it exits. For delay zero, the corresponding entry and exit are \(q_0\) and \(q_H\). The \(q_j\) are consecutive eligible local closes for that asset. Calendar gaps defer the fill or expiry. The ledger adds tranche P&L daily, nets simultaneous entries and expiries in each contract before computing trading costs, and tracks both net portfolio exposure and the separate sleeves' absolute exposure. The annualization and cost calculation keep the daily portfolio equity in the same units as the main ledger.

## Shared terminal prices and paired performance

This exploratory calculation asks whether a pair of strategies keeps its ordering under an explicitly bounded final revaluation. The roll-aware books fix all fills, fees and earlier daily marks. For each unliquidated underlying family, both books receive the same hypothetical return \(\delta_i\) since its last observed mark, with \(|\delta_i|\le b=0.10\). One run includes all open positions. A second run limits changes to positions with no quote for over 30 calendar days. Exact alias positions are added with their signs before the comparison. The published sensitivity range is conditional on a specified budget. The paired time-series confidence intervals answer a separate sampling question.

For book \(j\) let \(a_{ji}=(1+g_{j,T})w_{ji,T}\) be its terminal weight in **beginning-of-day** NAV units. Only the final net return changes, by \(a_j^\top\delta\). The attainable change in the annualized arithmetic mean difference is bounded sharply by

\[
\pm b\,\frac{252}{T}\lVert a_L-a_R\rVert_1.
\]

The two limits follow by taking the signs of the differential exposures and their negatives. The smallest uniform percentage bound that can erase the observed mean gap is its absolute value divided by the coefficient of \(b\). The CSV leaves this radius empty when the differential loading is zero.

For each book, let \(S,Q\) denote the sum and sum of squares of the first \(T-1\) daily net returns. Its annualized sample Sharpe as a function of the complete last net return \(x\) is

\[
F(x)=\sqrt{\frac{252(T-1)}{T}}\,
\frac{S+x}{\sqrt{T(Q+x^2)-(S+x)^2}}.
\]

The feasible pairs of last returns form a translated sum of line segments in two dimensions. Sort the segment directions and walk the boundary. At each fixed right return, the left Sharpe reaches its extrema at a boundary point or the stationary value \(x=Q/S\), since its derivative has the sign of \(Q-Sx\). The implementation checks that extra chord when it intersects the polygon. Along each candidate segment, the two endpoint values and any marginal stationary point enclose each Sharpe. Bisect segments until the bound on further improvement is at most 0.00005 in Sharpe units. The saved endpoints correspond to feasible shared shocks. This is a numerical tolerance with ordinary floating-point arithmetic. A portfolio pair with no unresolved holdings gives a single value. [Geometric construction](https://doc.cgal.org/latest/Minkowski_sum_2/index.html) · [Implementation](../../src/network_momentum/extension_settlement.py) · [Independent checks](CODE_AUDIT.md)

Prior research studies distortion in reported risk-adjusted performance under smoothed marks and uncertainty in portfolio selection. Here the strategy weights have already been chosen. The question concerns the ordering of two realized ledgers with incomplete settlements. Booking the entire hypothetical return on the final date also changes sample volatility. Intermediate data gaps, historically available expiry metadata and realized liquidation prices remain uncertain. Each comparison has its own optimizing shock vector. [Getmansky, Lo and Makarov](https://www.nber.org/system/files/working_papers/w9571/w9571.pdf#page=2) · [Goldfarb and Iyengar](https://pubsonline.informs.org/doi/10.1287/moor.28.1.1.14260)

## Reproducibility

Run `PYTHONPATH=src python scripts/qa_extension_ledger.py` from the project directory. The QA files in `results/extension/qa/` compare historical recorded GMOM positions under the two fill calendars, two execution timings, and raw and portfolio-scaled implementations. They record the reported positions without forward returns, verify equality under a truncated simulation, verify no fills on blocked dates, and give asset-level evidence for outstanding book exposure after the historical forecast stream stops.

The tests cover local-market holiday carry, reopening P&L, stale marks, block resets, unavailable exits, directional gates, the turnover and cost formula, and the one-sleeve identity for immediate and delayed execution.
