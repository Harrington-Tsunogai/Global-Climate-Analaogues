
"""Compare area-weighted climate dissimilarity among elevation bands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common


FIELDS = (
    "scenario", "period", "elevation_band", "minimum_m", "maximum_m", "cell_count",
    "area_km2", "mean_dissimilarity", "median_dissimilarity", "novel_area_km2", "novel_area_percent",
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--elevation-file", type=Path, default=script_dir.parent.parent / "data" / "elevation" / "orog_W5E5v2.0.nc")
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--bins", type=float, nargs="+", default=[-500.0, 1000.0, 2000.0, 7500.0], help="Elevation edges in metres")
    parser.add_argument("--variable", choices=common.METRIC_CHOICES, default="sigma_dissimilarity")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument(
        "--table-thresholds", type=float, nargs="+", default=[2.0, 4.0],
        help="thresholds tabulated as percent of area above each",
    )
    parser.add_argument("--xmax", type=float)
    parser.add_argument("--output-dir", type=Path, default=script_dir / "graphs" / "density" / "elevation")
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


ELEVATION_VARIABLES = ("elevation", "orog")


def elevation_on_grid(path: Path, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    import netCDF4

    if not path.is_file():
        raise SystemExit(f"elevation input not found: {path}")
    with netCDF4.Dataset(path) as source:
        latitude_name = "latitude" if "latitude" in source.variables else "lat"
        longitude_name = "longitude" if "longitude" in source.variables else "lon"
        source_lat = np.asarray(source[latitude_name][:], dtype=np.float64)
        source_lon = np.asarray(source[longitude_name][:], dtype=np.float64)
        for variable_name in ELEVATION_VARIABLES:
            if variable_name in source.variables:
                elevation = np.ma.filled(source[variable_name][:], np.nan).astype(np.float64)
                break
        else:
            raise SystemExit(f"{path} provides none of {ELEVATION_VARIABLES}")
    rows = np.array([common.nearest_index(source_lat, value) for value in latitude])
    columns = np.array([common.nearest_index(source_lon, value, cyclic=True) for value in longitude])
    lat_tolerance = mapping.coordinate_steps(source_lat, source_lon)[0] / 2.0 + 1.0e-6
    lon_tolerance = mapping.coordinate_steps(source_lat, source_lon)[1] / 2.0 + 1.0e-6
    if np.max(np.abs(source_lat[rows] - latitude)) > lat_tolerance:
        raise ValueError("elevation latitude grid cannot be matched to analogue grid")
    if np.max(np.abs(mapping.wrap180(source_lon[columns] - longitude))) > lon_tolerance:
        raise ValueError("elevation longitude grid cannot be matched to analogue grid")
    return elevation[np.ix_(rows, columns)]


def main() -> None:
    args = parse_args()
    if len(args.bins) < 3 or any(b >= a for b, a in zip(args.bins, args.bins[1:])):
        raise SystemExit("--bins requires at least three strictly increasing edges")
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt

    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)
    products = [mapping.read_analogues(path, args.variable) for path in paths]
    common.validate_same_grid(
        *((product.latitude, product.longitude, str(product.path)) for product in products)
    )
    elevation = elevation_on_grid(args.elevation_file, products[0].latitude, products[0].longitude)
    all_values = np.concatenate([p.dissimilarity[np.isfinite(p.dissimilarity)] for p in products])
    xmax = args.xmax if args.xmax is not None else float(np.quantile(all_values, 0.995))
    xmax = max(xmax, args.threshold * 1.1)
    xgrid = np.linspace(0.0, xmax, 512)
    bands = list(zip(args.bins[:-1], args.bins[1:]))
    scenarios = [s for s in args.scenarios if any(p.scenario == s for p in products)]
    figure, axes = plt.subplots(1, len(scenarios), figsize=(5.0 * len(scenarios), 4.5), sharex=True, sharey=True, squeeze=False)
    colors = [mapping.OKABE_ITO[index % len(mapping.OKABE_ITO)] for index in range(len(bands))]
    period_styles = ["-", "--", ":", "-."]
    rows = []
    for panel, scenario in enumerate(scenarios):
        axis = axes[0, panel]
        for product in [p for p in products if p.scenario == scenario]:
            masks = common.product_masks(product, args.threshold)
            areas = mapping.area_weights(product.latitude, product.longitude)
            period_index = [common.period_filename(x) for x in args.periods].index(product.period.replace("-", "."))
            for band_index, (low, high) in enumerate(bands):
                band = np.isfinite(elevation) & (elevation >= low) & (elevation < high)
                selected = masks.searched & band
                values, weights = product.dissimilarity[selected], areas[selected]
                if not values.size:
                    continue
                summary = common.weighted_summary(values, weights)
                total_area = float(weights.sum())
                novel_area = float(areas[selected & masks.novel].sum())
                label = f"{low:g} to {high:g} m"
                row = {
                    "scenario": product.scenario, "period": product.period, "elevation_band": label,
                    "minimum_m": low, "maximum_m": high, "cell_count": int(selected.sum()),
                    "area_km2": round(total_area, 1), "mean_dissimilarity": round(summary["mean"], 4),
                    "median_dissimilarity": round(summary["median"], 4), "novel_area_km2": round(novel_area, 1),
                    "novel_area_percent": round(100.0 * novel_area / total_area, 3),
                }
                for table_threshold in args.table_thresholds:
                    above = float(weights[values > table_threshold].sum())
                    row[common.threshold_field(table_threshold)] = round(
                        100.0 * above / total_area, 3
                    )
                rows.append(row)
                axis.plot(xgrid, common.weighted_kde(values, weights, xgrid), color=colors[band_index], linestyle=period_styles[period_index % len(period_styles)], linewidth=1.8, label=f"{label}, {product.period}")
        axis.axvline(args.threshold, color="#555555", linewidth=0.9, linestyle=":")
        axis.set_title(common.scenario_label(scenario))
        axis.set_xlabel(common.metric_label(args.variable))
        axis.grid(linestyle=":", linewidth=0.5, alpha=0.5)
        mapping.panel_label(axis, f"({chr(ord('a') + panel)})")
    axes[0, 0].set_ylabel("Area-weighted density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)), fontsize=8)
    figure.tight_layout(rect=(0, 0.17, 1, 1))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "elevation_dissimilarity.png"
    mapping.save_figure(figure, figure_path, args.dpi)
    plt.close(figure)
    fields = FIELDS + tuple(
        common.threshold_field(threshold) for threshold in args.table_thresholds
    )
    print(f"  {common.write_rows(args.output_dir / 'elevation_summary.csv', rows, fields)}")
    unit = "sigma" if args.variable == "sigma_dissimilarity" else ""
    table_path = common.draw_threshold_table(
        rows,
        lambda row: (
            f"{common.scenario_label(row['scenario'])} {row['period']} — "
            f"{row['elevation_band']}"
        ),
        args.table_thresholds,
        args.output_dir / "elevation_threshold_table.png",
        "Dissimilarity by elevation band",
        args.dpi,
        unit=unit,
    )
    print(f"  {table_path}")
    print(f"  {figure_path}")


if __name__ == "__main__":
    main()
