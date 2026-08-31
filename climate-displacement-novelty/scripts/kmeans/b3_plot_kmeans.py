
"""Map the analogue-displacement clusters written by ``b1_compute_kmeans.py``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping


SMALL_SHARE_OF_EVEN = 0.30
LARGE_SHARE_OF_EVEN = 0.90
SMALL_ARROW_WIDTH_SCALE = 0.5
LARGE_ARROW_WIDTH_SCALE = 1.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=script_dir / "data" / "kmeans",
        help="Directory of kmeans_SSP_START.END.nc files",
    )
    parser.add_argument(
        "--files", nargs="+", type=Path, help="Specific k-means files to plot"
    )
    parser.add_argument(
        "--graph-dir",
        type=Path,
        default=script_dir / "graphs" / "maps" / "kmeans",
    )
    parser.add_argument(
        "--color-by",
        choices=("distance", "cluster"),
        default="distance",
        help=(
            "Fill clusters by area-weighted median analogue distance "
            "(default) or by identity"
        ),
    )
    parser.add_argument(
        "--analogue-dir",
        type=Path,
        default=script_dir.parent / "analogues" / "data"
        / "analogues_wasserstein",
        help="Analogue files backing the median/medoid/mode arrow statistics",
    )
    parser.add_argument(
        "--arrow-stat",
        nargs="+",
        choices=mapping.ARROW_STATISTICS,
        default=["core"],
        help="Cluster-arrow representative statistic(s); every requested "
             "statistic writes its own maps (default: core, the real "
             "focal-analogue pair of each cluster's k-medoids core cell)",
    )
    parser.add_argument(
        "--arrow-width",
        type=float,
        default=0.015,
        help=(
            "Base quiver shaft width in inches for clusters near the even "
            "area share 100/K (default: 0.015); clusters below 0.30 of the "
            "even share use half and clusters at 0.90 or more use 1.5 times "
            "the base width"
        ),
    )
    parser.add_argument(
        "--cmap",
        default="turbo",
        help="Distance colour map (default: turbo, matching the legacy dense map)",
    )
    parser.add_argument(
        "--vmin",
        type=float,
        default=50.0,
        help="Fixed colour-scale minimum in km (default: 50)",
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=20_000.0,
        help="Fixed colour-scale maximum in km (default: 20000)",
    )
    parser.add_argument(
        "--columns", type=int, default=1, help="Columns in the combined figure"
    )
    parser.add_argument("--dpi", type=int, default=400)
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument(
        "--labels",
        dest="no_labels",
        action="store_false",
        help="Print cluster numbers (off by default)",
    )
    labels.add_argument("--no-labels", dest="no_labels", action="store_true")
    parser.set_defaults(no_labels=True)
    parser.add_argument(
        "--show-threshold-legend",
        action="store_true",
        help="Show an explanation for the grey above-threshold class",
    )
    parser.add_argument(
        "--show-footnote",
        action="store_true",
        help="Show the projection/domain explanation below the map",
    )
    parser.add_argument("--no-arrows", action="store_true")
    parser.add_argument("--no-combined", action="store_true")
    parser.add_argument("--no-singles", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def discover(args: argparse.Namespace) -> list[Path]:
    if args.files:
        paths = [path.resolve() for path in args.files]
    else:
        if not args.input_dir.is_dir():
            raise SystemExit(f"input directory not found: {args.input_dir}")
        paths = sorted(args.input_dir.glob("kmeans_*.nc"), key=mapping.sort_key)
    if not paths:
        raise SystemExit("no k-means files selected")
    return paths


def arrow_length_km(coordinates) -> float:
    lon0, lat0, lon1, lat1 = coordinates
    return float(mapping.great_circle_km(lat0, lon0, lat1, lon1))


def cluster_median_field(product: mapping.KMeansProduct) -> np.ndarray:
    field = np.full(product.class_id.shape, np.nan)
    medians = product.summary.get("median_distance_km")
    if medians is None:
        return field
    for cluster_id in range(1, product.cluster_count + 1):
        if cluster_id < medians.size:
            field[product.class_id == cluster_id] = medians[cluster_id]
    return field


def cluster_index_field(product: mapping.KMeansProduct) -> np.ndarray:
    field = np.full(product.class_id.shape, np.nan)
    clustered = product.class_id > 0
    field[clustered] = product.class_id[clustered]
    return field


def cluster_label_positions(product: mapping.KMeansProduct):
    latitude, longitude = product.latitude, product.longitude
    focal_lat, focal_lon = np.meshgrid(latitude, longitude, indexing="ij")
    weights = mapping.area_weights(latitude, longitude)
    positions = {}
    for cluster_id in range(1, product.cluster_count + 1):
        selected = product.class_id == cluster_id
        if not np.any(selected):
            continue
        weight = weights[selected]
        total = weight.sum()
        mean_lat = float((focal_lat[selected] * weight).sum() / total)
        radians = np.radians(focal_lon[selected])
        mean_lon = float(
            np.degrees(
                np.arctan2(
                    (np.sin(radians) * weight).sum() / total,
                    (np.cos(radians) * weight).sum() / total,
                )
            )
        )
        positions[cluster_id] = (mean_lon, mean_lat)
    return positions


_ANALOGUE_CACHE: dict[Path, object] = {}


def analogue_product_for(product: mapping.KMeansProduct, args):
    directory = getattr(args, "analogue_dir", None)
    if directory is None:
        return None
    path = Path(directory) / product.path.name.replace(
        "kmeans_", "analogues_", 1)
    if not path.is_file():
        return None
    if path not in _ANALOGUE_CACHE:
        _ANALOGUE_CACHE[path] = mapping.read_analogues(path)
    return _ANALOGUE_CACHE[path]


def arrow_coordinates(product: mapping.KMeansProduct, args, statistic: str):
    if statistic == "core":
        arrows = mapping.core_arrows(product)
        if arrows:
            return arrows
        print(f"    {product.path.name} stores no real-member cores "
              "(pre-k-medoids product; re-run b1_compute_kmeans.py); "
              "'core' arrows fall back to 'mean'")
    elif statistic != "mean":
        analogues = analogue_product_for(product, args)
        if analogues is None:
            print(f"    no analogue file for {product.path.name}; "
                  f"'{statistic}' arrows fall back to 'mean'")
        else:
            return mapping.representative_arrows(product, analogues, statistic)
    means = product.summary
    return {
        cluster_id: (
            means["focal_lon"][cluster_id],
            means["focal_lat"][cluster_id],
            means["analogue_lon"][cluster_id],
            means["analogue_lat"][cluster_id],
        )
        for cluster_id in range(1, product.cluster_count + 1)
        if cluster_id < means["focal_lat"].size
        and np.isfinite(means["focal_lat"][cluster_id])
        and np.isfinite(means["analogue_lat"][cluster_id])
    }


def resolve_arrow_stat(args, arrow_stat: str | None) -> str:
    if arrow_stat is not None:
        return arrow_stat
    requested = getattr(args, "arrow_stat", "core")
    return requested[0] if isinstance(requested, (list, tuple)) else requested


def cluster_area_percentages(product: mapping.KMeansProduct) -> np.ndarray:
    areas = mapping.area_weights(product.latitude, product.longitude)
    clustered = product.class_id > 0
    percentages = np.zeros(product.cluster_count + 1, dtype=np.float64)
    if not np.any(clustered):
        return percentages
    cluster_area = np.bincount(
        product.class_id[clustered].astype(np.intp),
        weights=areas[clustered],
        minlength=product.cluster_count + 1,
    )
    total = float(cluster_area[1:].sum())
    if total > 0.0:
        percentages[:] = 100.0 * cluster_area / total
    return percentages


def arrow_width_scale(area_percent: float, cluster_count: int) -> float:
    even_percent = 100.0 / max(cluster_count, 1)
    if area_percent < SMALL_SHARE_OF_EVEN * even_percent:
        return SMALL_ARROW_WIDTH_SCALE
    if area_percent >= LARGE_SHARE_OF_EVEN * even_percent:
        return LARGE_ARROW_WIDTH_SCALE
    return 1.0


def draw_panel(axes, product: mapping.KMeansProduct, norm, args,
               arrow_stat: str | None = None) -> object:
    import cartopy.crs as ccrs

    latitude, longitude = product.latitude, product.longitude
    mapping.draw_categorical_layer(
        axes,
        longitude,
        latitude,
        product.class_id == 0,
        "gray",
        zorder=1.5,
    )

    if args.color_by == "distance":
        mappable = mapping.draw_scalar_layer(
            axes,
            longitude,
            latitude,
            cluster_median_field(product),
            args.cmap,
            norm,
            zorder=2.0,
        )
    else:
        from matplotlib.colors import BoundaryNorm, ListedColormap

        colors = mapping.cluster_colors(product.class_id, product.cluster_count)
        mappable = mapping.draw_scalar_layer(
            axes,
            longitude,
            latitude,
            cluster_index_field(product),
            ListedColormap(colors),
            BoundaryNorm(np.arange(0.5, product.cluster_count + 1.5), len(colors)),
            zorder=2.0,
        )

    mapping.add_graticule(axes)
    mapping.add_coastlines(axes)
    mapping.draw_cluster_boundaries(axes, product.class_id, latitude, longitude)

    if not args.no_arrows:
        medians = product.summary.get("median_distance_km")
        statistic = resolve_arrow_stat(args, arrow_stat)
        base_width = getattr(args, "arrow_width", 0.015)
        area_percentages = cluster_area_percentages(product)
        for cluster_id, coordinates in sorted(
            arrow_coordinates(product, args, statistic).items()
        ):
            if args.color_by == "distance" and medians is not None:
                value = medians[cluster_id]
            else:
                value = cluster_id
            arrow_color = mappable.cmap(mappable.norm(value))
            width_scale = arrow_width_scale(
                area_percentages[cluster_id], product.cluster_count
            )
            width = base_width * width_scale


            mapping.draw_displacement_arrows(
                axes,
                *coordinates,
                color=arrow_color,
                width=width,
                halo=max(1.0, 80.0 * base_width) * width_scale,
                halo_color="#111111",
                zorder=6.0,
            )

    if not args.no_labels:
        for cluster_id, (lon, lat) in cluster_label_positions(product).items():
            axes.text(
                lon,
                lat,
                str(cluster_id),
                transform=ccrs.PlateCarree(),
                fontsize=5.5,
                color="#111111",
                ha="center",
                va="center",
                zorder=7.0,
                path_effects=_halo(),
            )
    return mappable


def _halo():
    import matplotlib.patheffects as pe

    return [pe.withStroke(linewidth=1.4, foreground="white")]


def shared_scale(products: list[mapping.KMeansProduct], args):
    if args.color_by != "distance":
        return None
    values = np.concatenate(
        [
            product.summary["median_distance_km"][1:][
                np.isfinite(product.summary["median_distance_km"][1:])
            ]
            for product in products
            if "median_distance_km" in product.summary
        ]
    )
    low, high = mapping.decade_bounds(values)
    return mapping.log_norm(args.vmin or low, args.vmax or high)


ARROW_DESCRIPTIONS = {
    "core": "Arrows are each cluster's core: the actual focal-to-analogue "
            "pair of the real member cell the k-medoids clustering is "
            "built around.",
    "modal-member": "Arrows are the actual focal-to-analogue displacement "
                    "of the member cell whose displacement is its "
                    "cluster's most common.",
    "mean": "Arrows run from each cluster's area-weighted mean focal cell "
            "to its area-weighted mean analogue.",
    "median": "Arrows show each cluster's component-wise median displacement "
              "from its area-weighted mean focal cell.",
    "medoid": "Arrows are the actual focal-to-analogue displacement of "
              "each cluster's most central member cell.",
    "mode": "Arrows show each cluster's most common (modal) displacement "
            "from its area-weighted mean focal cell.",
}


def footnote(figure, products: list[mapping.KMeansProduct],
             statistic: str = "core") -> None:
    product = products[0]
    step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    south, north = mapping.data_latitude_bounds(product.latitude, step)
    figure.text(
        0.5,
        0.0,
        f"Equal-area Eckert IV; W5E5 land domain {abs(south):.0f}S-"
        f"{north:.0f}N at {step:g}°. "
        + ARROW_DESCRIPTIONS.get(statistic, ARROW_DESCRIPTIONS["core"]),
        ha="center",
        va="bottom",
        fontsize=7,
        color="#444444",
    )


def legend(axes, product: mapping.KMeansProduct) -> None:
    axes.legend(
        handles=mapping.threshold_legend_handles(
            product.threshold, product.threshold_variable
        ),
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        fontsize=7.5,
        handlelength=1.4,
        handleheight=0.9,
        borderpad=0.2,
    )


def output_name(stem: str, color_by: str, statistic: str) -> str:
    suffix = "" if statistic == "core" else f"_{statistic}"
    return f"{stem}_{color_by}{suffix}.png"


def plot_single(product: mapping.KMeansProduct, norm, args,
                statistic: str = "core") -> Path:
    import matplotlib.pyplot as plt

    step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    figure = plt.figure(figsize=(9.0, 4.6))
    axes = mapping.make_map_axes(figure, (1, 1, 1), product.latitude, step)
    mappable = draw_panel(axes, product, norm, args, arrow_stat=statistic)
    mapping.panel_title(axes, product.label)

    if args.color_by == "distance":
        mapping.add_distance_colorbar(
            figure, mappable, axes, "Median analogue distance (km)"
        )
    if args.show_threshold_legend:
        legend(axes, product)
    if args.show_footnote:
        footnote(figure, [product], statistic)

    destination = args.graph_dir / output_name(
        product.path.stem, args.color_by, statistic)
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def plot_stat_comparison(product: mapping.KMeansProduct, norm, args) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    statistics = list(args.arrow_stat)
    rows, columns = mapping.grid_shape(len(statistics), args.columns)
    figure = plt.figure(figsize=(6.2 * columns, 3.3 * rows + 0.7))
    spec = GridSpec(rows, columns, figure=figure, hspace=0.16, wspace=0.04)
    step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    for index, statistic in enumerate(statistics):
        axes = mapping.make_map_axes(
            figure, spec[index // columns, index % columns],
            product.latitude, step,
        )
        draw_panel(axes, product, norm, args, arrow_stat=statistic)
        mapping.panel_title(axes, f"{product.label} — {statistic} arrow")
        mapping.panel_label(axes, f"({chr(ord('a') + index)})")
    destination = args.graph_dir / (
        f"{product.path.stem}_{args.color_by}_arrow_stats.png")
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def plot_combined(products: list[mapping.KMeansProduct], norm, args,
                  statistic: str = "core") -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    rows, columns = mapping.grid_shape(len(products), args.columns)
    figure = plt.figure(figsize=(6.2 * columns, 3.3 * rows + 0.7))
    spec = GridSpec(rows, columns, figure=figure, hspace=0.16, wspace=0.04)

    mappable = None
    for index, product in enumerate(products):
        step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
        axes = mapping.make_map_axes(
            figure, spec[index // columns, index % columns], product.latitude, step
        )
        mappable = draw_panel(
            axes, product, norm, args, arrow_stat=statistic) or mappable
        mapping.panel_title(axes, product.scenario_label)
        mapping.panel_label(axes, f"({chr(ord('a') + index)})")

    if args.color_by == "distance" and mappable is not None:
        colorbar = figure.colorbar(
            mappable,
            ax=figure.axes,
            orientation="horizontal",
            fraction=0.03,
            pad=0.03,
            aspect=45,
            shrink=0.55,
        )
        from matplotlib.ticker import LogFormatterMathtext

        colorbar.formatter = LogFormatterMathtext(10)
        colorbar.update_ticks()
        colorbar.ax.set_xlabel(
            "Median analogue distance (km)", fontsize=9
        )
        colorbar.ax.tick_params(labelsize=8)
        colorbar.outline.set_linewidth(0.4)

    if args.show_threshold_legend:
        figure.legend(
            handles=mapping.threshold_legend_handles(
                products[0].threshold, products[0].threshold_variable
            ),
            loc="lower left",
            bbox_to_anchor=(0.06, 0.012),
            fontsize=8,
            handlelength=1.4,
            handleheight=0.9,
        )
    if args.show_footnote:
        footnote(figure, products, statistic)

    destination = args.graph_dir / output_name(
        "kmeans_panels", args.color_by, statistic)
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()

    paths = discover(args)
    products = [mapping.read_kmeans(path) for path in paths]
    norm = shared_scale(products, args)
    if norm is not None:
        print(f"Shared colour scale: {norm.vmin:g} to {norm.vmax:g} km")

    if not args.no_singles:
        for product in products:
            for statistic in args.arrow_stat:
                destination = args.graph_dir / output_name(
                    product.path.stem, args.color_by, statistic)
                if destination.exists() and not args.overwrite:
                    print(f"  exists, skipped: {destination.name}")
                    continue
                print(f"  {plot_single(product, norm, args, statistic)}")

    if not args.no_combined and len(products) > 1:
        for statistic in args.arrow_stat:
            print(f"  {plot_combined(products, norm, args, statistic)}")

    if len(args.arrow_stat) > 1 and not args.no_arrows:
        for product in products:
            print(f"  {plot_stat_comparison(product, norm, args)}")


if __name__ == "__main__":
    main()
