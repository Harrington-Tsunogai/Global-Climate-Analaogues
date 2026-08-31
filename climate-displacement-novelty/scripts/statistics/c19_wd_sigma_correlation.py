
"""Correlation and scaled difference of the two dissimilarity metrics."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument(
        "--scaling", choices=("zscore", "rank"), default="zscore",
        help="common scale for the difference map: area-weighted z-scores "
             "or area-weighted percentile ranks",
    )
    parser.add_argument(
        "--diff-limit-percentile", type=float, default=98.0,
        help="symmetric colour limit of the difference map, percentile of "
             "|difference| (zscore scaling only; rank maps span ±1)",
    )
    parser.add_argument(
        "--graph-dir", type=Path,
        default=common.script_directory() / "graphs" / "wd_sigma",
    )
    parser.add_argument(
        "--table", type=Path,
        default=common.script_directory() / "graphs" / "tables"
        / "wd_sigma_correlation.csv",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_metrics(path: Path):
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        latitude = np.asarray(source["lat"][:], dtype=np.float64)
        longitude = np.asarray(source["lon"][:], dtype=np.float64)
        wasserstein = np.asarray(
            source["wasserstein_distance"][:], dtype=np.float64)
        sigma = np.asarray(source["sigma_dissimilarity"][:], dtype=np.float64)
        attributes = {name: source.getncattr(name) for name in source.ncattrs()}
    return latitude, longitude, wasserstein, sigma, attributes


def weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    mx, my = float(w @ x), float(w @ y)
    cov = float(w @ ((x - mx) * (y - my)))
    vx = float(w @ ((x - mx) ** 2))
    vy = float(w @ ((y - my) ** 2))
    return cov / np.sqrt(vx * vy)


def weighted_rank(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])

    ranks_sorted = (cumulative - 0.5 * weights[order]) / cumulative[-1]
    ranks = np.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted
    return ranks


def weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return weighted_pearson(weighted_rank(x, w), weighted_rank(y, w), w)


def scale_to_common(values: np.ndarray, weights: np.ndarray,
                    scaling: str) -> np.ndarray:
    if scaling == "rank":
        return weighted_rank(values, weights)
    w = weights / weights.sum()
    mean = float(w @ values)
    sd = float(np.sqrt(w @ ((values - mean) ** 2)))
    return (values - mean) / sd


def make_figure(destination: Path, latitude, longitude, wasserstein, sigma,
                joint, difference, label: str, scaling: str,
                stats: dict, diff_limit_percentile: float, dpi: int) -> None:
    import matplotlib.pyplot as plt

    step_lat, _ = mapping.coordinate_steps(latitude, longitude)

    fig = plt.figure(figsize=(13.5, 4.6))
    grid = fig.add_gridspec(
        1, 2, width_ratios=(1.0, 1.9), wspace=0.12,
        left=0.055, right=0.98, top=0.97, bottom=0.13,
    )
    left = fig.add_subplot(grid[0])

    hexes = left.hexbin(
        wasserstein[joint], sigma[joint], gridsize=60, bins="log",
        xscale="log", cmap="viridis", mincnt=1,
    )
    fig.colorbar(hexes, ax=left, fraction=0.05, pad=0.02, label="cells (log)")
    left.set_xlabel("Wasserstein distance (dimensionless, log scale)")
    left.set_ylabel("Sigma dissimilarity (σ)")
    left.annotate(
        f"Pearson r = {stats['pearson_r_weighted']:.3f}\n"
        f"Spearman ρ = {stats['spearman_rho_weighted']:.3f}\n"
        f"n = {stats['cells']:,}",
        xy=(0.03, 0.97), xycoords="axes fraction", va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85,
                  edgecolor="0.7"),
    )

    field = np.full(wasserstein.shape, np.nan)
    field[joint] = difference
    if scaling == "rank":
        limit = 1.0
        difference_label = "rank(σ) − rank(WD)"
    else:
        limit = float(np.percentile(np.abs(difference), diff_limit_percentile))
        difference_label = "z(σ) − z(WD)"


    from matplotlib.colors import Normalize

    right = mapping.make_map_axes(fig, grid[1], latitude, step_lat)
    image = mapping.draw_scalar_layer(
        right, longitude, latitude, field, "RdBu_r",
        Normalize(-limit, limit), zorder=2.0,
    )
    mapping.add_graticule(right)
    mapping.add_coastlines(right)
    bar = fig.colorbar(image, ax=right, fraction=0.04, pad=0.02,
                       label=difference_label)
    bar.outline.set_visible(False)

    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure saved: {destination}")


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    from scipy.stats import spearmanr

    rows = []
    for path in common.discover_products(
            args.input_dir, args.scenarios, args.periods):
        latitude, longitude, wasserstein, sigma, attributes = read_metrics(path)
        searched = np.isfinite(wasserstein)
        joint = searched & np.isfinite(sigma)
        dropped = int(searched.sum() - joint.sum())

        weights = mapping.area_weights(latitude, longitude)[joint]
        x, y = wasserstein[joint], sigma[joint]
        stats = {
            "cells": int(joint.sum()),
            "nonfinite_sigma_cells": dropped,
            "pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "pearson_r_weighted": weighted_pearson(x, y, weights),
            "spearman_rho": float(spearmanr(x, y).statistic),
            "spearman_rho_weighted": weighted_spearman(x, y, weights),
        }
        difference = (scale_to_common(y, weights, args.scaling)
                      - scale_to_common(x, weights, args.scaling))

        scenario = str(attributes.get("scenario", ""))
        period = str(attributes.get("period", ""))
        label = f"{common.scenario_label(scenario)} {common.period_label(period)}"
        print(f"{label}: r = {stats['pearson_r']:.3f}, "
              f"weighted r = {stats['pearson_r_weighted']:.3f}, "
              f"rho = {stats['spearman_rho']:.3f}, "
              f"weighted rho = {stats['spearman_rho_weighted']:.3f}, "
              f"n = {stats['cells']:,} "
              f"({dropped} non-finite sigma cells dropped)")

        make_figure(
            args.graph_dir / f"wd_sigma_{scenario}_{period}_{args.scaling}.png",
            latitude, longitude, wasserstein, sigma, joint, difference,
            label, args.scaling, stats, args.diff_limit_percentile, args.dpi)
        rows.append({"scenario": scenario, "period": period, **stats})

    args.table.parent.mkdir(parents=True, exist_ok=True)
    with open(args.table, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"table saved: {args.table}")


if __name__ == "__main__":
    main()
