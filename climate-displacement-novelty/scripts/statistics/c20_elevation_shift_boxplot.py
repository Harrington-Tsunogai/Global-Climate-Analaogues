
"""Elevational displacement to the analogue, and the elevation–novelty test."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common
import mahony_common as mahony


BANDS = ((None, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, None))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument(
        "--elevation-file", type=Path, default=mahony.default_elevation_file()
    )
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument(
        "--permutations", type=int, default=999,
        help="label permutations behind the Spearman p-value",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir", type=Path, default=mahony.default_output_directory()
    )
    parser.add_argument(
        "--table-dir", type=Path, default=script_dir / "graphs" / "tables"
    )
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def band_label(low: float | None, high: float | None) -> str:
    if low is None:
        return f"< {high:,.0f} m"
    if high is None:
        return f"> {low:,.0f} m"
    return f"{low:,.0f}–{high:,.0f} m"


def band_mask(elevation: np.ndarray, low: float | None, high: float | None) -> np.ndarray:
    mask = np.isfinite(elevation)
    if low is not None:
        mask &= elevation >= low
    if high is not None:
        mask &= elevation < high
    return mask


def weighted_rank(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    mid = cumulative - 0.5 * sorted_weights
    ranks = np.empty(values.shape, dtype=np.float64)
    ranks[order] = mid / sorted_weights.sum()
    return ranks


def weighted_spearman(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> float:
    rx = weighted_rank(x, weights)
    ry = weighted_rank(y, weights)
    total = weights.sum()
    mx = np.sum(weights * rx) / total
    my = np.sum(weights * ry) / total
    cov = np.sum(weights * (rx - mx) * (ry - my))
    sx = np.sqrt(np.sum(weights * (rx - mx) ** 2))
    sy = np.sqrt(np.sum(weights * (ry - my) ** 2))
    return float(cov / (sx * sy))


def spearman_permutation_p(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    observed: float,
    permutations: int,
    seed: int,
) -> float:
    generator = np.random.default_rng(seed)
    hits = 0
    for _ in range(permutations):
        shuffled = generator.permutation(y)
        if abs(weighted_spearman(x, shuffled, weights)) >= abs(observed):
            hits += 1
    return (hits + 1) / (permutations + 1)


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt

    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)
    data_list = [mahony.load_shift_data(path, args.elevation_file) for path in paths]

    rows: list[dict] = []
    figure, axes = plt.subplots(
        1, len(data_list), figsize=(4.2 * len(data_list), 4.2),
        sharey=True, squeeze=False,
    )

    for panel, data in enumerate(data_list):
        sigma = data.product.dissimilarity
        accepted = data.searched & (sigma <= args.threshold)
        novel = data.searched & (sigma > args.threshold)
        weights = data.area_km2


        axis = axes[0, panel]
        stats = []
        for low, high in BANDS:
            selected = accepted & band_mask(data.elevation, low, high)
            values = data.delta_elevation[selected]
            band_weights = weights[selected]
            quantiles = [
                float(mapping.weighted_quantile(values, band_weights, q))
                for q in (0.05, 0.25, 0.50, 0.75, 0.95)
            ]
            stats.append(
                {
                    "label": band_label(low, high),
                    "whislo": quantiles[0],
                    "q1": quantiles[1],
                    "med": quantiles[2],
                    "q3": quantiles[3],
                    "whishi": quantiles[4],
                    "fliers": [],
                }
            )
        axis.bxp(stats, showfliers=False, widths=0.55)
        axis.axhline(0.0, color="#888888", linewidth=0.8, linestyle=":")
        axis.set_title(data.product.label, fontsize=10)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        mapping.panel_label(axis, f"({chr(ord('a') + panel)})")
        if panel == 0:
            axis.set_ylabel("analogue minus focal elevation (m)")
        axis.set_xlabel("focal elevation")


        searched = data.searched & np.isfinite(sigma)
        finite_sigma = np.where(
            np.isinf(sigma[searched]),
            np.nanmax(sigma[searched][np.isfinite(sigma[searched])]) + 1.0,
            sigma[searched],
        )
        rho = weighted_spearman(
            data.elevation[searched], finite_sigma, weights[searched]
        )
        p_value = spearman_permutation_p(
            data.elevation[searched],
            finite_sigma,
            weights[searched],
            rho,
            args.permutations,
            args.seed,
        )
        lowland = band_mask(data.elevation, None, 1000.0)
        novel_low = weights[novel & lowland].sum() / weights[novel].sum()
        land_low = weights[searched & lowland].sum() / weights[searched].sum()

        row = {
            "scenario": data.product.label,
            "spearman_rho_sigma_vs_elevation": round(rho, 4),
            "permutation_p": (
                f"< {1.0 / (args.permutations + 1):.3f}"
                if p_value <= 1.0 / (args.permutations + 1)
                else round(p_value, 4)
            ),
            "novel_share_below_1000m_percent": round(100.0 * novel_low, 2),
            "land_share_below_1000m_percent": round(100.0 * land_low, 2),
        }
        for (low, high), stat in zip(BANDS, stats):
            key = band_label(low, high).replace(" ", "").replace("–", "_")
            row[f"median_delta_elevation_{key}"] = round(stat["med"], 1)
        rows.append(row)
        print(
            f"{data.product.label}: rho = {rho:.3f} (p {row['permutation_p']}), "
            f"novel below 1 km {100 * novel_low:.1f}% vs land {100 * land_low:.1f}%"
        )

    figure.tight_layout()
    destination = args.output_dir / "elevation_shift_boxplot.png"
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    print(f"wrote {destination}")

    args.table_dir.mkdir(parents=True, exist_ok=True)
    table = args.table_dir / "elevation_novelty_tests.csv"
    with open(table, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {table}")


if __name__ == "__main__":
    main()
