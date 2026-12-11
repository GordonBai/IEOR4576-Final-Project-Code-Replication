"""Paired terminal revaluation scenarios for the fixed-quantity futures books."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .extension_controls import save_frame
from .extension_ledger import net_returns
from .paths import PROCESSED_DATA_DIR


def _boundary(weights, limit, stationary_left):
    """Return feasible family shocks for the boundary and a possible interior chord.

    Each family adds a line segment in the plane of the two final returns.
    Orient the segments rightwards and walk them by increasing slope, then
    traverse the opposite half. Retain full shock coordinates as witnesses.
    """
    sign = np.sign(np.where(weights[:, 0] != 0, weights[:, 0], weights[:, 1]))
    x, y = (weights * sign[:, None]).T
    order = np.argsort(np.arctan2(y, x))
    moves = np.diag(2 * limit * sign)[order]
    first = -limit * sign
    half = np.vstack([first, first + moves.cumsum(axis=0)])
    polygon = np.vstack([half, -half[1:]])
    edges = np.stack([polygon[:-1], polygon[1:]], axis=1)
    # For each fixed right return the left Sharpe is extremal at an endpoint
    # of the horizontal slice or at its one possible stationary point.
    left = half @ weights[:, 0]
    if left[0] < stationary_left < left[-1]:

        def intersection(target):
            i = np.searchsorted(left, target, side="right")
            t = (target - left[i - 1]) / (left[i] - left[i - 1])
            return half[i - 1] + t * (half[i] - half[i - 1])

        chord = np.stack([intersection(stationary_left), -intersection(-stationary_left)])
        edges = np.concatenate([edges, chord[None]])
    return edges


def paired_mark_bounds(returns, weights, limit=0.10, tolerance=5e-5):
    """Bound left minus right with one shared shock per unresolved family.

    Input rows are simultaneous daily net returns and signed final exposures
    in last-day *starting* NAV units, respectively. Report attainable extrema
    with an absolute numerical tolerance for the Sharpe optimization.
    """
    returns, weights = np.asarray(returns, dtype=float), np.asarray(weights, dtype=float)
    if returns.ndim != 2 or returns.shape[1] != 2 or weights.ndim != 2 or weights.shape[1] != 2:
        raise ValueError("Expected two portfolio columns")
    if not np.isfinite(returns).all() or not np.isfinite(weights).all():
        raise ValueError("Nonfinite portfolio inputs")
    if not (0 < limit <= 1 and 0 < tolerance < 1):
        raise ValueError("Invalid stress or error budget")
    n = len(returns)
    if n < 3 or (np.ptp(returns[:-1], axis=0) == 0).any():
        raise ValueError("Nonconstant prior returns are required for both Sharpes")
    prior = returns[:-1].sum(axis=0)
    squares = (returns[:-1] ** 2).sum(axis=0)
    last = returns[-1]
    critical = np.divide(squares, prior, out=np.full(2, np.inf), where=prior != 0)

    def sharpe(final):
        total = prior + final
        denom = np.sqrt(n * (squares + final**2) - total**2)
        return np.sqrt(252 * (n - 1) / n) * total / denom

    baseline = float(sharpe(last)[0] - sharpe(last)[1])
    low = high = baseline
    low_shock = high_shock = np.zeros(len(weights))
    edges = _boundary(weights, limit, critical[0] - last[0])
    while len(edges):
        final = last + edges @ weights
        scores = sharpe(final)
        gap = scores[:, :, 0] - scores[:, :, 1]
        i, j = np.unravel_index(gap.argmin(), gap.shape)
        if gap[i, j] < low:
            low, low_shock = gap[i, j], edges[i, j].copy()
        i, j = np.unravel_index(gap.argmax(), gap.shape)
        if gap[i, j] > high:
            high, high_shock = gap[i, j], edges[i, j].copy()
        # Each marginal derivative has the sign of Q - S * final. The
        # endpoints and the clipped stationary point bound the full edge.
        pivot = sharpe(np.clip(critical, final.min(axis=1), final.max(axis=1)))
        minimum = np.minimum(scores.min(axis=1), pivot)
        maximum = np.maximum(scores.max(axis=1), pivot)
        refine = (minimum[:, 0] - maximum[:, 1] < low - tolerance) | (
            maximum[:, 0] - minimum[:, 1] > high + tolerance
        )
        if not refine.any():
            break
        a, b = edges[refine].transpose(1, 0, 2)
        mid = (a + b) / 2
        edges = np.concatenate([np.stack([a, mid], axis=1), np.stack([mid, b], axis=1)])

    sensitivity = 252 / n * np.abs(weights[:, 0] - weights[:, 1]).sum()
    mean = 252 * (returns[:, 0] - returns[:, 1]).mean()
    summary = dict(
        shock_limit=limit,
        families=len(weights),
        mean_gap=mean,
        mean_min=mean - limit * sensitivity,
        mean_max=mean + limit * sensitivity,
        mean_tie_radius=abs(mean) / sensitivity if sensitivity else np.nan,
        sharpe_gap=baseline,
        sharpe_min=low,
        sharpe_max=high,
        sharpe_tolerance=tolerance if len(edges) else 0.0,
    )
    return summary, low_shock, high_shock


def settlement_scenarios(root, stage, variant):
    """Read the stored five-cohort ledgers and export scenarios and witnesses."""
    positions = pd.read_csv(root / "terminal_positions.csv").query("horizon == 5").copy()
    mapping = pd.read_csv(PROCESSED_DATA_DIR / "paper64_family_mapping_v3.csv")
    proxies = mapping.query('mapping_type == "shared_family_proxy"').set_index("paper_ticker")
    aliases = "family_" + proxies.lseg_contrcode.astype(int).astype(str)
    positions["family"] = positions.asset.map(aliases).fillna(positions.asset)
    if (
        positions.last_quote_age_days.isna().any()
        or (positions.groupby("family").last_quote_age_days.nunique() > 1).any()
    ):
        raise ValueError("Missing or inconsistent last quote age for a common settlement")

    def book(name, target, guard):
        path = root / name / "h5" / target / ("guard" if guard else "ordinary")
        ledger = pd.read_parquet(path / "ledger.parquet")
        held = positions.query("inputs == @name and target == @target and guard == @guard")
        weight = held.groupby("family").end_weight.sum() * (1 + ledger.gross_return.iloc[-1])
        return net_returns(ledger, 1), weight

    ages = positions.groupby("family").last_quote_age_days.first()
    summaries, witnesses = [], []
    for guard in (False, True):
        left, lw = book("mean16", "fill", guard)
        for name, target in (("mean16", "signal"), ("own8", "fill")):
            right, rw = book(name, target, guard)
            daily = pd.concat([left, right], axis=1)
            weights = pd.concat([lw, rw], axis=1, keys=["left", "right"]).fillna(0)
            for scope in ("all", "over_30d"):
                w = weights if scope == "all" else weights.loc[ages.reindex(weights.index) > 30]
                key = dict(
                    stage=stage,
                    variant=variant,
                    guard=guard,
                    scope=scope,
                    comparison=f"mean16_fill - {name}_{target}",
                )
                bounds, down, up = paired_mark_bounds(daily, w)
                summaries.append({**key, **bounds})
                if len(w):
                    witnesses.append(
                        w.reset_index().assign(**key, shock_at_min=down, shock_at_max=up)
                    )
            save_frame(pd.DataFrame(summaries), root / "settlement_bounds.csv")
    columns = [
        "family",
        "left",
        "right",
        "stage",
        "variant",
        "guard",
        "scope",
        "comparison",
        "shock_at_min",
        "shock_at_max",
    ]
    detail = pd.concat(witnesses, ignore_index=True) if witnesses else pd.DataFrame(columns=columns)
    save_frame(detail, root / "settlement_witnesses.csv")
