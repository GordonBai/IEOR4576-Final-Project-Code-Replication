"""Diagnose and shrink the incremental forecast from separate graph horizons."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from network_momentum.extension_models import (
    BLOCKS,
    HISTORICAL_BLOCKS,
    VARIANTS,
    FitSettings,
    chronological_split,
    fit_predictor,
    load_extension_panel,
    test_rows,
)
from network_momentum.paths import EXTENSION_DIR

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _fit_pair(x_mean, x_separate, y, rows):
    return tuple(
        fit_predictor("ols", x[rows], y[rows], {}, 7, FitSettings()) for x in (x_mean, x_separate)
    )


def _forecast_pair(models, x_mean, x_separate, rows):
    mean, separate = models
    return mean.predict(x_mean[rows]), separate.predict(x_separate[rows])


def _condition(x):
    values = np.linalg.svd(StandardScaler().fit_transform(x), compute_uv=False)
    return values[0] / values[-1] if values[-1] > 0 else np.inf


def _contrast_geometry(own_mean, separate, y):
    spread = separate[:, 8:].reshape(-1, 5, 8)
    contrast = np.einsum("lk,akf->alf", helmert(5, full=False), spread).reshape(-1, 32)
    projected = LinearRegression().fit(own_mean, contrast).predict(own_mean)
    innovation = contrast - projected
    residual = y - LinearRegression().fit(own_mean, y).predict(own_mean)
    coefficients = LinearRegression().fit(innovation, residual).coef_
    return {
        "condition_full": _condition(separate),
        "condition_residual_contrasts": _condition(innovation),
        "fwl_coef_norm": np.linalg.norm(coefficients),
    }, coefficients


def _decompose(y, mean, separate, weight):
    increment = separate - mean
    residual = y - mean
    second_moment = (increment**2).mean()
    alignment = 2 * (increment * residual).mean()
    return {
        "rows": len(y),
        "delta_mse": second_moment - alignment,
        "variance_penalty": second_moment,
        "residual_alignment": alignment,
        "incremental_slope": alignment / (2 * second_moment) if second_moment > 0 else np.nan,
        "shrunk_delta_mse": weight**2 * second_moment - weight * alignment,
    }


def diagnose(variant: str, blocks: tuple[str, ...], graph_dir: Path | None, output: Path) -> None:
    panel = load_extension_panel(variant, graph_dir)
    target = panel.target.to_numpy()
    x_mean = panel.inputs["mean16"].to_numpy()
    x_separate = panel.inputs["separate48"].to_numpy()
    diagnostics, fitted = [], {}
    previous_coefficients = None
    output.mkdir(parents=True, exist_ok=True)
    for name in blocks:
        block = BLOCKS[name]
        if block.fit_cutoff not in fitted:
            split = chronological_split(panel, block.fit_cutoff)
            inner = _fit_pair(x_mean, x_separate, target, split.training)
            val_mean, val_separate = _forecast_pair(inner, x_mean, x_separate, split.validation)
            val_target = target[split.validation]
            scores = {
                weight: ((val_target - (val_mean + weight * (val_separate - val_mean))) ** 2).mean()
                for weight in WEIGHTS
            }
            weight = min(scores, key=scores.__getitem__)
            rows = split.development
            models = _fit_pair(x_mean, x_separate, target, rows)
            geometry, coefficients = _contrast_geometry(
                x_mean[rows], x_separate[rows], target[rows]
            )
            adjacent = np.nan
            if previous_coefficients is not None:
                denominator = np.linalg.norm(previous_coefficients) * np.linalg.norm(coefficients)
                if denominator > 0:
                    adjacent = (previous_coefficients @ coefficients) / denominator
            previous_coefficients = coefficients
            context = {
                "fit_cutoff": block.fit_cutoff,
                "validation_start": str(split.validation_start.date()),
                "validation_increment_weight": weight,
                "validation_mse_mean": scores[0.0],
                "validation_mse_shrunk": scores[weight],
                "adjacent_contrast_coef_cosine": adjacent,
                **geometry,
            }
            fitted[block.fit_cutoff] = (models, rows, context)

        models, rows, context = fitted[block.fit_cutoff]
        weight = context["validation_increment_weight"]
        test = test_rows(panel, block)
        labels = np.isfinite(target[test])
        if not labels.any():
            raise ValueError(f"no outcomes to score for {variant} {name}")
        mean, separate = _forecast_pair(models, x_mean, x_separate, test)
        pd.DataFrame(
            {"forecast": mean + weight * (separate - mean)},
            index=panel.target.index[test],
        ).to_parquet(
            output / f"{variant}_{name}_shrunk_forecast.parquet",
            engine="pyarrow",
        )
        test_stats = _decompose(target[test][labels], mean[labels], separate[labels], weight)
        development_stats = _decompose(
            target[rows],
            *_forecast_pair(models, x_mean, x_separate, rows),
            weight,
        )
        for sample, stats in (("development", development_stats), ("test", test_stats)):
            diagnostics.append(
                {"variant": variant, "block": name, "sample": sample, **context, **stats}
            )

    results = pd.DataFrame(diagnostics)
    results.to_csv(output / f"{variant}_{'_'.join(blocks)}_forecast_decomposition.csv", index=False)
    print(results.to_string(index=False))
    test = results.loc[results["sample"] == "test"]
    pooled = ("delta_mse", "variance_penalty", "residual_alignment", "shrunk_delta_mse")
    for metric in pooled:
        print(f"pooled test {metric}: {np.average(test[metric], weights=test['rows']):+.9f}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=HISTORICAL_BLOCKS)
    parser.add_argument(
        "--graph-dir", type=Path, help="explicitly select a materialized graph cache"
    )
    parser.add_argument("--output", type=Path, default=EXTENSION_DIR / "diagnostics" / "shrinkage")
    args = parser.parse_args()
    if any(block not in HISTORICAL_BLOCKS for block in args.blocks) and args.graph_dir is None:
        parser.error("recent-sample execution requires an explicit --graph-dir")
    diagnose(args.variant, tuple(args.blocks), args.graph_dir, args.output)


if __name__ == "__main__":
    main()
