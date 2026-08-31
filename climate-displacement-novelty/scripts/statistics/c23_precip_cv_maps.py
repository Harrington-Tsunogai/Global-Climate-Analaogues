
"""Coefficient of variation of precipitation, historical and projected."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common


MODELS = ("GFDL-ESM4", "MIROC6", "MPI-ESM1-2-HR", "MRI-ESM2-0")
HISTORICAL = ("historical", "1985.2014")
RAINLESS_MM = 1.0
RAINLESS_COLOR = "#f2e3c8"
FIELDS = (
    "period", "land_median_cv", "outlier_median_cv",
    "land_median_annual_sd_mm", "outlier_median_annual_sd_mm",
    "land_median_annual_pr_mm", "outlier_median_annual_pr_mm",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument(
        "--series-dir", type=Path,
        default=common.analogue_data_directory() / "series",
    )
    parser.add_argument("--analogue-dir", type=Path, default=common.analogue_directory())
    parser.add_argument(
        "--outlier-table", type=Path,
        default=script_dir / "graphs" / "tables" / "wd_outlier_cells.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=script_dir / "graphs" / "maps" / "variability" / "precip_cv_maps.png",
    )
    parser.add_argument(
        "--table-dir", type=Path, default=script_dir / "graphs" / "tables"
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def model_statistics(path: Path, period: str):
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        series = np.asarray(source["pr_ln"][:], dtype=np.float32)
    daily = common.physical_precipitation(series)
    del series
    lengths = common.month_lengths(period).astype(np.float32)
    monthly = daily * lengths[np.tile(np.arange(12), daily.shape[0] // 12), None, None]
    del daily
    years = monthly.reshape(monthly.shape[0] // 12, 12, *monthly.shape[1:])
    monthly_sd = years.std(axis=0, ddof=1)
    monthly_mean = years.mean(axis=0)
    del years, monthly
    annual_sd = monthly_sd.sum(axis=0)
    annual_mean = monthly_mean.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cv = np.where(annual_mean > 0, annual_sd / annual_mean, np.nan)
    return annual_sd, annual_mean, cv


def ensemble_statistics(series_dir: Path, scenario: str, period: str):
    fields = None
    for model in MODELS:
        path = series_dir / f"{model}_{scenario}_{common.period_filename(period)}.nc"
        if not path.is_file():
            raise SystemExit(f"missing series file: {path}")
        values = model_statistics(path, period)
        if fields is None:
            fields = [np.zeros_like(item) for item in values]
        for accumulator, item in zip(fields, values):
            accumulator += item
    return [item / len(MODELS) for item in fields]


def read_outliers(path: Path) -> dict[str, list[tuple[float, float]]]:
    outliers: dict[str, list[tuple[float, float]]] = {}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            scenario = row["scenario"].split()[0]
            outliers.setdefault(scenario, []).append(
                (float(row["lat"]), float(row["lon"]))
            )
    return outliers


def outlier_mask(shape, latitude, longitude, points) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for lat, lon in points:
        mask[
            common.nearest_index(latitude, lat),
            common.nearest_index(longitude, lon, cyclic=True),
        ] = True
    return mask


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import cartopy.crs as ccrs

    product = mapping.read_analogues(
        common.discover_products(args.analogue_dir, args.scenarios[:1], args.periods)[0],
        "wasserstein_distance",
    )
    land = np.isfinite(product.dissimilarity)
    step_lat, step_lon = mapping.coordinate_steps(product.latitude, product.longitude)
    area = np.repeat(
        mapping.cell_area_km2(product.latitude, step_lat, step_lon)[:, None],
        product.longitude.size, axis=1,
    )
    outliers = read_outliers(args.outlier_table)
    scenario_names = {s: common.scenario_label(s) for s in args.scenarios}

    period = args.periods[0]
    panels = [("historical", HISTORICAL[1],
               ensemble_statistics(args.series_dir, *HISTORICAL))]
    for scenario in args.scenarios:
        print(f"  computing ensemble CV for {scenario}")
        panels.append(
            (scenario, period, ensemble_statistics(args.series_dir, scenario, period))
        )

    all_points = sorted({p for pts in outliers.values() for p in pts})
    rows = []
    figure = plt.figure(figsize=(13.4, 7.3))
    grid = figure.add_gridspec(2, 2, hspace=0.14, wspace=0.05)
    norm = LogNorm(vmin=0.05, vmax=3.0)
    mesh = None
    for index, (scenario, panel_period, (annual_sd, annual_mean, cv)) in enumerate(panels):
        if scenario == "historical":
            title = "bias-adjusted historical ensemble, 1985-2014"
            points = all_points
        else:
            title = f"{scenario_names[scenario]} 2071-2100, ensemble"
            points = outliers.get(scenario_names[scenario], [])
        marks = outlier_mask(cv.shape, product.latitude, product.longitude, points)

        rainless = land & (annual_mean < RAINLESS_MM)
        layer = np.where(land & ~rainless, np.clip(cv, norm.vmin, norm.vmax), np.nan)
        axes = mapping.make_map_axes(figure, grid[index], product.latitude, step_lat)
        mesh = mapping.draw_scalar_layer(
            axes, product.longitude, product.latitude, layer,
            plt.get_cmap("viridis"), norm,
        )
        mapping.draw_categorical_layer(
            axes, product.longitude, product.latitude, rainless,
            RAINLESS_COLOR, zorder=2.1,
        )
        lat_grid, lon_grid = common.coordinate_grid(product.latitude, product.longitude)
        axes.scatter(
            lon_grid[marks], lat_grid[marks], s=16.0, facecolors="none",
            edgecolors="#D55E00", linewidths=0.9,
            transform=ccrs.PlateCarree(), zorder=4.0,
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(
            f"({chr(ord('a') + index)}) {title}", fontsize=9.5, loc="left", pad=4
        )

        selected = land & np.isfinite(cv)
        outlier_sel = marks & selected
        rows.append(
            {
                "period": title,
                "land_median_cv": round(float(
                    mapping.weighted_quantile(cv[selected], area[selected], 0.5)), 3),
                "outlier_median_cv": round(float(
                    np.median(cv[outlier_sel])) if outlier_sel.any() else np.nan, 3),
                "land_median_annual_sd_mm": round(float(
                    mapping.weighted_quantile(
                        annual_sd[selected], area[selected], 0.5)), 1),
                "outlier_median_annual_sd_mm": round(float(
                    np.median(annual_sd[outlier_sel])) if outlier_sel.any() else np.nan, 1),
                "land_median_annual_pr_mm": round(float(
                    mapping.weighted_quantile(
                        annual_mean[selected], area[selected], 0.5)), 1),
                "outlier_median_annual_pr_mm": round(float(
                    np.median(annual_mean[outlier_sel])) if outlier_sel.any() else np.nan, 1),
            }
        )
        print(
            f"  {title}: land median CV {rows[-1]['land_median_cv']}, "
            f"outlier median CV {rows[-1]['outlier_median_cv']} at "
            f"{rows[-1]['outlier_median_annual_pr_mm']} mm/yr"
        )

    bar = figure.colorbar(
        mesh, ax=figure.axes, orientation="horizontal", fraction=0.05,
        pad=0.05, aspect=42, shrink=0.62,
    )
    bar.set_label(
        "coefficient of variation of precipitation "
        "(sum of monthly interannual SDs / mean annual total)", fontsize=8.5,
    )
    handles = [
        Patch(facecolor=RAINLESS_COLOR, edgecolor="none",
              label=f"effectively rainless (< {RAINLESS_MM:g} mm yr$^{{-1}}$)"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=6,
               markerfacecolor="none", markeredgecolor="#D55E00",
               label="extreme-W2 outlier cell"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, fontsize=8,
                  bbox_to_anchor=(0.5, 0.0), frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {args.output}")

    destination = common.write_rows(
        args.table_dir / "precip_cv_summary.csv", rows, FIELDS
    )
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
