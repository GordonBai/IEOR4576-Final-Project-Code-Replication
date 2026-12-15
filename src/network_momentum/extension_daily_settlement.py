"""Common terminal-price shocks for the original daily sign books."""

from itertools import product

import numpy as np
import pandas as pd

from .extension_controls import BLOCKS, save_frame
from .extension_evaluation import Candidate, STAGES, price_inputs
from .extension_ledger import evaluate_prepared, net_returns, prepare_ledger_market
from .extension_settlement import paired_mark_bounds
from .paths import EXTENSION_DIR, PROCESSED_DATA_DIR, REPORT_DIR

SEEDS = (7, 42, 2026)
INPUTS = ("ensemble16", "separate48")
SUPPLEMENT = EXTENSION_DIR / "supplement"
TABLES = REPORT_DIR / "extension" / "supplement" / "tables"


def terminal_positions(ledger, details, prices, aliases):
    """Express unresolved signed positions in final-day starting gross NAV."""
    end = ledger.index[-1]
    terminal = details.xs(end, level="date")
    held = terminal.loc[terminal.weight_after_trade.ne(0)].copy()
    last_quote = prices.loc[:end, held.index].apply(pd.Series.last_valid_index)
    held["last_quote"] = pd.to_datetime(last_quote)
    held["last_quote_age_days"] = (end - held.last_quote).dt.days
    held["family"] = held.index.to_series().map(aliases).fillna(held.index.to_series())
    held["shock_weight"] = held.weight_after_trade * (1 + ledger.gross_return.iloc[-1])
    np.testing.assert_allclose(
        held.weight_after_trade.abs().sum(), ledger.gross_exposure_after_trade.iloc[-1]
    )
    np.testing.assert_allclose(
        held.loc[~held.markable, "weight_after_trade"].abs().sum(),
        ledger.unmarked_exposure_after_trade.iloc[-1],
    )
    if held.tradable.any() or held.last_quote.isna().any():
        raise ValueError("Terminal liquidation left tradable positions or positions without a quote")
    return held.reset_index()


def settle_pair(left, right, left_positions, right_positions):
    if not left.index.equals(right.index):
        raise ValueError("Paired books must share a settlement calendar")

    def family_weights(holdings):
        return holdings.groupby("family").shock_weight.sum()

    all_positions = pd.concat([left_positions, right_positions])
    ages = all_positions.groupby("family").last_quote_age_days
    if ages.nunique().gt(1).any():
        raise ValueError("Aliases in a shared family disagree on last quote age")
    weights = pd.concat(
        [family_weights(left_positions), family_weights(right_positions)],
        axis=1, keys=["left", "right"],
    ).fillna(0)
    weights["last_quote_age_days"] = ages.first()
    daily = pd.concat([net_returns(left, 1), net_returns(right, 1)], axis=1)
    for scope, family in (("all", weights), ("over_30d", weights.query("last_quote_age_days > 30"))):
        bounds, down, up = paired_mark_bounds(daily, family[["left", "right"]])
        for metric in ("mean", "sharpe"):
            gap = bounds[f"{metric}_gap"]
            low = bounds[f"{metric}_min"]
            high = bounds[f"{metric}_max"]
            tolerance = bounds["sharpe_tolerance"] if metric == "sharpe" else 0
            if gap == 0:
                classification = "base_tie"
            elif (gap > 0 and low < 0) or (gap < 0 and high > 0):
                classification = "reversible"
            elif (gap > 0 and low > tolerance) or (gap < 0 and high < -tolerance):
                classification = "preserved"
            else:
                classification = "boundary"
            bounds[f"{metric}_ranking"] = classification
        mean_up = bounds["shock_limit"] * np.sign((family.left - family.right).to_numpy())
        yield scope, bounds, family.reset_index().assign(
            shock_at_min=down, shock_at_max=up,
            shock_at_mean_min=-mean_up, shock_at_mean_max=mean_up,
        )


def run_daily_settlement(stages, models, include_turnover_match=False):
    if include_turnover_match and ("holdout" not in stages or "xgb" not in models):
        raise ValueError("The turnover match requires the holdout stage and XGB")
    if include_turnover_match:
        from .extension_turnover_match import smooth_signal

        turnover = pd.read_csv(TABLES / "turnover_holdout.csv").set_index("strategy")
        diagnostic_spans = {
            seed: float(turnover.at[f"ols_diagnostic_seed_{seed}", "span"]) for seed in SEEDS
        }
        if not all(np.isfinite(span) and span >= 1 for span in diagnostic_spans.values()):
            raise ValueError("Invalid holdout turnover matching spans")

    returns, prices, vol = price_inputs()
    market = prepare_ledger_market(returns, vol * np.sqrt(252), prices_wide=prices)
    mapping = pd.read_csv(PROCESSED_DATA_DIR / "paper64_family_mapping_v3.csv")
    proxies = mapping.query('mapping_type == "shared_family_proxy"').set_index("paper_ticker")
    aliases = "family_" + proxies.lseg_contrcode.astype(int).astype(str)
    summaries, witnesses, positions, exposures = [], [], [], []
    output = SUPPLEMENT / "settlements"
    for stage in stages:
        (block,) = STAGES[stage]
        start, end = BLOCKS[block]
        mechanism = pd.read_parquet(EXTENSION_DIR / "mechanism" / "original" / f"{block}.parquet")
        candidates = [Candidate("original", "ols", features, 7) for features in INPUTS]
        candidates += [
            Candidate("original", model, features, seed)
            for model, features, seed in product(models, INPUTS, SEEDS)
        ]
        books = {}
        def record(candidate, forecast, stored, *, require_stored=False):
            ledger, asset = evaluate_prepared(
                forecast, market, start=start, end=end, execution_delay=1,
                liquidate_at_end=True, include_asset_details=True,
            )
            if require_stored and not stored.exists():
                raise FileNotFoundError(stored)
            if stored.exists():
                reference = pd.read_parquet(stored).loc[:, ledger.columns]
                pd.testing.assert_frame_equal(ledger, reference, check_exact=True)
            close = terminal_positions(ledger, asset, prices, aliases)
            books[candidate.model, candidate.features, candidate.seed] = ledger, close
            key = dict(stage=stage, model=candidate.model, inputs=candidate.features, seed=candidate.seed)
            positions.append(close.assign(**key))
            exposures.append(dict(
                **key, end_date=ledger.index[-1], days=len(ledger),
                ledger_verified=stored.exists(), unresolved_assets=len(close),
                unresolved_families=close.family.nunique(),
                ending_gross_exposure=ledger.gross_exposure_after_trade.iloc[-1],
                ending_unmarked_exposure=ledger.unmarked_exposure_after_trade.iloc[-1],
                ending_stale_exposure=close.loc[
                    close.last_quote_age_days.gt(30), "weight_after_trade"
                ].abs().sum(),
                mean_mark_coverage=ledger.mark_coverage.mean(),
                ending_signed_exposure=close.weight_after_trade.sum(),
            ))
            save_frame(ledger, output / stage / candidate.location / "ledger.parquet")
        for candidate in candidates:
            source = SUPPLEMENT if candidate.model in ("rf", "ft") else EXTENSION_DIR
            forecast_path = source / "predictions" / candidate.location / f"{block}.parquet"
            forecast = pd.read_parquet(forecast_path, columns=["forecast"]).forecast
            if not forecast.index.equals(mechanism.index) or not np.isfinite(forecast).all():
                raise ValueError(f"Invalid or mixed forecast support: {forecast_path}")
            stored = (source / "evaluation" / stage / candidate.location
                      / "sign" / "next_close" / "ledger.parquet")
            record(candidate, forecast, stored)
            if candidate.model == "ols" and candidate.features == "ensemble16":
                ols_ensemble = forecast

        pairs = [(("ols", "separate48", 7), ("ols", "ensemble16", 7))]
        if "xgb" in models:
            strategy_root = SUPPLEMENT / "turnover"
            candidate = Candidate("original", "long_only", "ensemble16", 7)
            # Forecast support was checked against the same mechanism index for
            # each seed, so one constant-long ledger serves all three pairs.
            fixed_long = pd.Series(1.0, index=ols_ensemble.index, name="forecast")
            reference = strategy_root / (
                "long_only.parquet" if stage == "holdout" else "long_only_coverage.parquet"
            )
            if not reference.exists():
                # The turnover experiment only builds the holdout book. The full
                # replay in script 26 also saves a constant-long book for 2026.
                benchmark = Candidate("original", "long", "eligible", 7)
                reference = (
                    SUPPLEMENT / "evaluation" / stage / benchmark.location
                    / "sign" / "next_close" / "ledger.parquet"
                )
            record(candidate, fixed_long, reference)
            pairs.extend(
                (("xgb", "ensemble16", seed), ("long_only", "ensemble16", 7)) for seed in SEEDS
            )
            if include_turnover_match and stage == "holdout":
                wide = ols_ensemble.unstack()
                for seed, span in diagnostic_spans.items():
                    diagnostic = Candidate("original", "ols_turnover_match", "ensemble16", seed)
                    record(
                        diagnostic, smooth_signal(wide, span),
                        strategy_root / f"ols_diagnostic_seed_{seed}.parquet", require_stored=True,
                    )
                    pairs.append((("xgb", "ensemble16", seed), ("ols_turnover_match", "ensemble16", seed)))

        for model, seed in product(models, SEEDS):
            pairs.extend([((model, features, seed), ("ols", features, 7)) for features in INPUTS])
            pairs.append(((model, "separate48", seed), (model, "ensemble16", seed)))
        for left, right in pairs:
            left_ledger, left_positions = books[left]
            right_ledger, right_positions = books[right]
            for scope, bounds, witness in settle_pair(
                left_ledger, right_ledger, left_positions, right_positions
            ):
                key = dict(
                    stage=stage, scope=scope, left_model=left[0], left_inputs=left[1],
                    left_seed=left[2], right_model=right[0], right_inputs=right[1], right_seed=right[2],
                )
                summaries.append({**key, **bounds})
                witnesses.append(witness.assign(**key))
    for stem, frame in (
        ("bounds", pd.DataFrame(summaries)),
        ("witnesses", pd.concat(witnesses, ignore_index=True)),
        ("positions", pd.concat(positions, ignore_index=True)),
        ("exposure", pd.DataFrame(exposures)),
    ):
        save_frame(frame, TABLES / f"daily_settlement_{stem}.csv")
