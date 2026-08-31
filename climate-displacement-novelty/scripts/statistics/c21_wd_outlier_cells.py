
"""Table of the hyper-arid cells whose Wasserstein distance is extreme."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common


REGIONS = (
    ("Atacama / Peruvian coastal desert", -30.0, -5.0, -80.0, -66.0),
    ("Namib coastal desert", -30.0, -10.0, 8.0, 18.0),
    ("Sahara", 15.0, 35.0, -18.0, 35.0),
    ("Arabian desert", 12.0, 32.0, 35.0, 60.0),
    ("Baja California / Sonora", 22.0, 32.0, -116.0, -108.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument(
        "--cutoff", type=float, default=50.0,
        help="cells with ensemble W2 above this value are listed (bulk p99 is 12-18)",
    )
    parser.add_argument(
        "--table-dir", type=Path, default=script_dir / "graphs" / "tables"
    )
    parser.add_argument(
        "--graph-dir", type=Path, default=script_dir / "graphs" / "wd_sigma"
    )
    parser.add_argument(
        "--reference-file", type=Path,
        default=common.analogue_data_directory()
        / "reference" / "REFERENCE_mean_1985.2014_land.nc",
        help="observed monthly normals (mm/day) used for the precipitation columns",
    )
    parser.add_argument("--reference-period", default="1985.2014")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    mx, my = float(w @ x), float(w @ y)
    cov = float(w @ ((x - mx) * (y - my)))
    vx = float(w @ ((x - mx) ** 2))
    vy = float(w @ ((y - my) ** 2))
    return cov / np.sqrt(vx * vy)


def region_name(latitude: float, longitude: float) -> str:
    for name, south, north, west, east in REGIONS:
        if south <= latitude <= north and west <= longitude <= east:
            return name
    return "other"


def read_reference_precipitation(path: Path, period: str):
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        daily = np.asarray(source["pr"][:], dtype=np.float64)
    monthly = daily * common.month_lengths(period)[:, None, None]
    return monthly.sum(axis=0), monthly.max(axis=0)


def draw_outlier_map(reference_product, per_scenario, region_area, output: Path,
                     dpi: int, cutoff: float) -> None:
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    scenario_colors = ("#0072B2", "#E69F00", "#009E73")
    marker_sizes = (66.0, 34.0, 12.0)

    figure = plt.figure(figsize=(9.4, 7.0))
    grid = figure.add_gridspec(
        2, 1, height_ratios=(2.35, 1.0), hspace=0.26, top=0.97, bottom=0.09,
        left=0.10, right=0.97,
    )
    step_lat, _ = mapping.coordinate_steps(
        reference_product.latitude, reference_product.longitude
    )
    axes = mapping.make_map_axes(
        figure, grid[0], reference_product.latitude, step_lat
    )
    mapping.add_graticule(axes)
    mapping.add_coastlines(axes, linewidth=0.4)
    for (label, lats, lons), color, size in zip(
        per_scenario, scenario_colors, marker_sizes
    ):
        total = sum(area for (region, scenario), area in region_area.items()
                    if scenario == label)
        axes.scatter(
            lons, lats, s=size, facecolors="none", edgecolors=color,
            linewidths=1.1, transform=ccrs.PlateCarree(), zorder=4.0,
            label=f"{label}: {len(lats)} cells, {total / 1e3:.0f}"
                  r" $\times$ 10$^3$ km$^2$",
        )
    axes.legend(loc="lower left", fontsize=7.2, frameon=False,
                bbox_to_anchor=(0.0, -0.02))
    axes.set_title("(a)", fontsize=9.5, loc="left", pad=4)

    bars = figure.add_subplot(grid[1])
    regions = [name for name, *_ in REGIONS] + ["other"]
    present = [name for name in regions
               if any(region == name for region, _ in region_area)]
    offsets = np.arange(len(present), dtype=float)
    width = 0.26
    for column, ((label, _, _), color) in enumerate(
        zip(per_scenario, scenario_colors)
    ):
        values = [region_area.get((region, label), 0.0) / 1e3 for region in present]
        bars.barh(offsets + (column - 1) * width, values, height=width,
                  color=color, label=label)
    bars.set_yticks(offsets)
    bars.set_yticklabels(present, fontsize=8)
    bars.invert_yaxis()
    bars.set_xlabel(r"outlier land area (10$^3$ km$^2$)", fontsize=8.5)
    bars.tick_params(labelsize=8)
    bars.set_title("(b)", fontsize=9.5, loc="left", pad=4)
    for spine in ("top", "right"):
        bars.spines[spine].set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {output}")


def main() -> None:
    args = parse_args()
    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)
    annual_pr, wettest_pr = read_reference_precipitation(
        args.reference_file, args.reference_period
    )

    cells: list[dict] = []
    summary: list[dict] = []
    per_scenario: list[tuple] = []
    region_area: dict[tuple, float] = {}
    reference_product = None
    for path in paths:
        product = mapping.read_analogues(path, "wasserstein_distance")
        sigma = mapping.read_analogues(path).dissimilarity
        distance = product.dissimilarity
        searched = np.isfinite(distance)
        latitude = np.repeat(
            product.latitude[:, None], product.longitude.size, axis=1
        )
        longitude = np.repeat(
            product.longitude[None, :], product.latitude.size, axis=0
        )

        step_lat, step_lon = mapping.coordinate_steps(
            product.latitude, product.longitude
        )
        cell_area = np.repeat(
            mapping.cell_area_km2(product.latitude, step_lat, step_lon)[:, None],
            product.longitude.size, axis=1,
        )
        reference_product = product

        outlier = searched & (distance > args.cutoff)
        rows_cols = np.nonzero(outlier)
        per_scenario.append(
            (product.label, latitude[rows_cols].tolist(), longitude[rows_cols].tolist())
        )
        for row, column in zip(*rows_cols):
            region = region_name(
                float(latitude[row, column]), float(longitude[row, column])
            )
            region_area[(region, product.label)] = region_area.get(
                (region, product.label), 0.0
            ) + float(cell_area[row, column])
            cells.append(
                {
                    "scenario": product.label,
                    "lat": float(latitude[row, column]),
                    "lon": float(longitude[row, column]),
                    "region": region,
                    "wasserstein_distance": round(float(distance[row, column]), 1),
                    "sigma_dissimilarity": (
                        round(float(sigma[row, column]), 2)
                        if np.isfinite(sigma[row, column])
                        else "inf"
                    ),
                    "annual_pr_mm": round(float(annual_pr[row, column]), 1),
                    "wettest_month_pr_mm": round(float(wettest_pr[row, column]), 1),
                }
            )

        both = searched & np.isfinite(sigma)
        kept = both & ~outlier
        outlier_annual = annual_pr[outlier]
        summary.append(
            {
                "scenario": product.label,
                "outlier_cells": int(outlier.sum()),
                "outlier_area_km2": round(float(cell_area[outlier].sum()), 0),
                "outlier_area_percent": round(
                    100.0 * float(cell_area[outlier].sum())
                    / float(cell_area[searched].sum()), 3
                ),
                "median_annual_pr_mm": round(
                    float(np.median(outlier_annual[np.isfinite(outlier_annual)])), 1
                ),
                "max_annual_pr_mm": round(
                    float(np.nanmax(outlier_annual)), 1
                ),
                "max_w2": round(float(distance[searched].max()), 1),
                "bulk_p99_w2": round(
                    float(mapping.weighted_quantile(
                        distance[kept], cell_area[kept], 0.99)), 2
                ),
                "pearson_r_all": round(
                    weighted_pearson(
                        distance[both], sigma[both], cell_area[both]), 3
                ),
                "pearson_r_without_outliers": round(
                    weighted_pearson(
                        distance[kept], sigma[kept], cell_area[kept]), 3
                ),
            }
        )
        print(
            f"{product.label}: {int(outlier.sum())} cells above W2 {args.cutoff:g}, "
            f"Pearson r {summary[-1]['pearson_r_all']} -> "
            f"{summary[-1]['pearson_r_without_outliers']} without them"
        )

    args.table_dir.mkdir(parents=True, exist_ok=True)
    cells.sort(key=lambda cell: -cell["wasserstein_distance"])
    for name, content in (
        ("wd_outlier_cells.csv", cells),
        ("wd_outlier_summary.csv", summary),
    ):
        destination = args.table_dir / name
        with open(destination, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(content[0].keys()))
            writer.writeheader()
            writer.writerows(content)
        print(f"wrote {destination}")

    draw_outlier_map(
        reference_product, per_scenario, region_area,
        args.graph_dir / "wd_outlier_map.png", args.dpi, args.cutoff,
    )


if __name__ == "__main__":
    main()
