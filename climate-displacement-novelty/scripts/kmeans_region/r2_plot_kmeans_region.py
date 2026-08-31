
"""Create the three regional K-means figure families."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "kmeans"))

import mapping
import region_mapping
import regions as region_definitions


ARROW_WIDTH = 0.015
ARROW_HALO = max(1.0, 80.0 * ARROW_WIDTH)
ARROW_HALO_COLOR = "#111111"
SMALL_SHARE_OF_EVEN = 0.30
LARGE_SHARE_OF_EVEN = 0.90
SMALL_ARROW_WIDTH_SCALE = 0.5
LARGE_ARROW_WIDTH_SCALE = 1.5


def arrow_width_scales(product, clusters) -> np.ndarray:
    area = product.summary.get("area_km2")
    scales = np.ones(len(clusters), dtype=np.float64)
    if area is None:
        return scales
    for position, cluster in enumerate(np.asarray(clusters, dtype=int)):
        siblings = product.clusters_of(int(product.cluster_region[cluster]))
        total = float(np.nansum(area[siblings]))
        if not np.isfinite(total) or total <= 0.0 or siblings.size == 0:
            continue
        share = float(area[cluster]) / total
        even = 1.0 / siblings.size
        if share < SMALL_SHARE_OF_EVEN * even:
            scales[position] = SMALL_ARROW_WIDTH_SCALE
        elif share >= LARGE_SHARE_OF_EVEN * even:
            scales[position] = LARGE_ARROW_WIDTH_SCALE
    return scales


def draw_tiered_arrows(axes, frame, arrows, colors, scales, **kwargs) -> int:
    truncated = 0
    scales = np.asarray(scales, dtype=np.float64)
    for scale in sorted(set(scales.tolist())):
        chosen = np.flatnonzero(scales == scale)
        report = region_mapping.draw_arrows(
            axes,
            frame,
            arrows[chosen],
            colors=[colors[position] for position in chosen],
            width=ARROW_WIDTH * scale,
            halo=ARROW_HALO * scale,
            halo_color=ARROW_HALO_COLOR,
            **kwargs,
        )
        truncated += report.truncated
    return truncated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scheme",
        default=region_definitions.DEFAULT_SCHEME,
        choices=tuple(region_definitions.SCHEMES),
    )
    parser.add_argument("--input-dir", type=Path, help="Default: data/kmeans_<scheme>")
    parser.add_argument("--files", nargs="+", type=Path)
    parser.add_argument("--graph-dir", type=Path, default=SCRIPT_DIR / "graphs")
    parser.add_argument(
        "--regions", nargs="+", metavar="CODE", help="Region codes to draw (default: all)"
    )
    parser.add_argument("--cmap", default="turbo")
    parser.add_argument("--vmin", type=float, default=50.0)
    parser.add_argument("--vmax", type=float, default=20_000.0)
    parser.add_argument(
        "--global-style",
        choices=("hemispheres", "eckert"),
        default="hemispheres",
        help=(
            "Global exits figure layout: two pole-centred hemisphere panels "
            "(default; transpolar arrows stay whole) or the single Eckert IV map"
        ),
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--no-context",
        dest="context",
        action="store_false",
        help="Hide other regions' land on clipped maps",
    )
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--no-clips", action="store_true")
    parser.add_argument("--no-global", action="store_true")
    parser.add_argument(
        "--no-clip-colorbar",
        dest="clip_colorbar",
        action="store_false",
        help="Write clip maps without their own colorbar (the manuscript "
             "sheets add one shared colorbar per sheet instead)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.input_dir is None:
        args.input_dir = SCRIPT_DIR / "data" / f"kmeans_{args.scheme}"
    return args


def selected_regions(product, requested) -> list[int]:
    present = product.present_regions()
    if not requested:
        return present
    wanted = {code.upper() for code in requested}
    selected = [index for index in present if product.code_of(index).upper() in wanted]
    missing = wanted - {product.code_of(index).upper() for index in selected}
    if missing:
        raise SystemExit(
            f"unknown region code(s) {', '.join(sorted(missing))}; "
            f"scheme {product.scheme} has {', '.join(product.region_code)}"
        )
    return selected


def cluster_distance_field(product, clusters=None) -> np.ndarray:
    field = np.full(product.class_id.shape, np.nan, dtype=np.float64)
    medians = product.summary.get("median_distance_km")
    if medians is None:
        return field
    if clusters is None:
        clusters = np.flatnonzero(product.cluster_region > 0)
    for cluster in np.asarray(clusters, dtype=int):
        if 0 < cluster < medians.size and np.isfinite(medians[cluster]):
            field[product.class_id == cluster] = medians[cluster]
    return field


def add_distance_colorbar(figure, mappable, axes) -> None:
    from matplotlib.ticker import LogFormatterMathtext

    bar = figure.colorbar(
        mappable, ax=axes, orientation="horizontal", fraction=0.045, pad=0.07, aspect=38
    )
    bar.formatter = LogFormatterMathtext(10)
    bar.update_ticks()
    bar.ax.set_xlabel("Median analogue distance (km)", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_linewidth(0.4)


def plot_reference(product, args) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    count = int(product.region_index.max())
    colors = mapping.cluster_colors(product.region_id, count)
    areas = mapping.area_weights(product.latitude, product.longitude)
    step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    figure = plt.figure(figsize=(10.0, 5.6))
    axes = mapping.make_map_axes(figure, (1, 1, 1), product.latitude, step)
    values = np.where(product.region_id > 0, product.region_id, np.nan).astype(float)
    mapping.draw_scalar_layer(
        axes,
        product.longitude,
        product.latitude,
        values,
        ListedColormap(colors),
        BoundaryNorm(np.arange(0.5, count + 1.5), count),
        zorder=2.0,
    )
    mapping.add_graticule(axes)
    mapping.add_coastlines(axes)
    mapping.draw_cluster_boundaries(
        axes, product.region_id, product.latitude, product.longitude, linewidth=0.55
    )
    for index in product.present_regions():
        lon, lat = region_definitions.region_center(
            product.region_id, product.latitude, product.longitude, index
        )
        axes.text(
            lon,
            lat,
            product.code_of(index),
            transform=ccrs.PlateCarree(),
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
        )
    total_area = areas[product.region_id > 0].sum()
    handles = [
        Patch(
            facecolor=colors[index - 1],
            edgecolor="none",
            label=(
                f"{product.code_of(index)}  {product.name_of(index)} "
                f"({100.0 * areas[product.region_id == index].sum() / total_area:.1f} %)"
            ),
        )
        for index in product.present_regions()
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        fontsize=8,
        handlelength=1.4,
    )
    destination = args.graph_dir / "reference" / f"reference_regions_{product.scheme}.png"
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def plot_clip(product, index: int, norm, args) -> Path:
    import matplotlib.pyplot as plt

    frame = region_mapping.frame_for(
        product, index, "clip", region_mapping.DEFAULT_PAD_FRACTION, "auto"
    )
    figure = plt.figure(figsize=(7.2, max(4.2, min(8.5, 7.2 * frame.aspect() + 0.8))))
    axes = region_mapping.make_axes(figure, (1, 1, 1), frame)
    values = cluster_distance_field(product, product.clusters_of(index))
    latitude, longitude, fields = region_mapping.crop(
        frame,
        product.latitude,
        product.longitude,
        {
            "values": values,
            "region_id": product.region_id.astype(float),
            "class_id": product.class_id.astype(float),
        },
    )
    region_id, class_id = fields["region_id"], fields["class_id"]
    if args.context:
        region_mapping.draw_mask(
            axes,
            frame,
            longitude,
            latitude,
            (region_id > 0) & (region_id != index),
            region_mapping.OTHER_LAND_COLOR,
            zorder=1.2,
        )
    region_mapping.draw_mask(
        axes,
        frame,
        longitude,
        latitude,
        (region_id == index) & (class_id == 0),
        mapping.ABOVE_THRESHOLD_COLOR,
        zorder=1.6,
    )
    mappable = region_mapping.draw_field(
        axes, frame, longitude, latitude, fields["values"], args.cmap, norm, zorder=2.0
    )
    region_mapping.add_graticule(axes, frame)
    mapping.add_coastlines(axes)
    region_mapping.draw_boundaries(
        axes,
        np.where(region_id == index, class_id, 0).astype(np.int16),
        latitude,
        longitude,
        frame.source_crs,
        color="#303030",
        linewidth=0.25,
    )
    region_mapping.draw_boundaries(
        axes,
        (region_id == index).astype(np.int16),
        latitude,
        longitude,
        frame.source_crs,
        color=region_mapping.REGION_EDGE_COLOR,
        linewidth=0.7,
        include_outer=True,
    )
    clusters, arrows = region_mapping.cluster_arrows(product, index)
    medians = product.summary["median_distance_km"][clusters]
    colors = [mappable.cmap(norm(value)) for value in medians]
    draw_tiered_arrows(
        axes,
        frame,
        arrows,
        colors,
        arrow_width_scales(product, clusters),
        zorder=6.0,
        keep_outside=True,
    )
    if getattr(args, "clip_colorbar", True):
        add_distance_colorbar(figure, mappable, axes)
    destination = (
        args.graph_dir
        / f"clip_{product.scheme}"
        / f"{product.path.stem}_{product.code_of(index)}_clip.png"
    )
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def endpoint_exceeds_clip(frame, arrows: np.ndarray) -> np.ndarray:
    shifted = frame.shift(arrows[:, 2])
    return ~(
        (shifted >= frame.west)
        & (shifted <= frame.east)
        & (arrows[:, 3] >= frame.south)
        & (arrows[:, 3] <= frame.north)
    )


def escaping_clusters(product, indices) -> tuple[np.ndarray, np.ndarray]:
    selected_clusters = []
    selected_arrows = []
    for index in indices:
        frame = region_mapping.frame_for(
            product, index, "clip", region_mapping.DEFAULT_PAD_FRACTION, "auto"
        )
        clusters, arrows = region_mapping.cluster_arrows(product, index)
        exceeds = endpoint_exceeds_clip(frame, arrows)
        selected_clusters.extend(clusters[exceeds].tolist())
        selected_arrows.extend(arrows[exceeds].tolist())
    return (
        np.asarray(selected_clusters, dtype=int),
        np.asarray(selected_arrows, dtype=float).reshape(-1, 4),
    )


def nice_decade_limits(values: np.ndarray) -> tuple[float, float] | None:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite) & (finite > 0.0)]
    if finite.size == 0:
        return None
    steps = np.array([1.0, 2.0, 5.0, 10.0])

    def floor_step(value: float) -> float:
        exponent = np.floor(np.log10(value))
        mantissa = value / 10.0**exponent
        return float(steps[steps <= mantissa + 1.0e-9].max() * 10.0**exponent)

    def ceil_step(value: float) -> float:
        exponent = np.floor(np.log10(value))
        mantissa = value / 10.0**exponent
        return float(steps[steps >= mantissa - 1.0e-9].min() * 10.0**exponent)

    low = floor_step(float(finite.min()))
    high = ceil_step(float(finite.max()))
    if high <= low:
        high = low * 10.0
    return low, high


def plot_global_exits(product, indices, norm, args) -> Path:
    clusters, arrows = escaping_clusters(product, indices)
    medians = (
        product.summary["median_distance_km"][clusters]
        if clusters.size
        else np.empty(0)
    )


    limits = nice_decade_limits(medians)
    if limits is not None:
        norm = mapping.log_norm(*limits)
    destination = (
        args.graph_dir
        / f"global_exits_{product.scheme}"
        / f"{product.path.stem}_global_exits.png"
    )
    if args.global_style == "eckert":
        return _global_exits_eckert(
            product, clusters, arrows, medians, norm, args, destination
        )
    return _global_exits_hemispheres(
        product, clusters, arrows, medians, norm, args, destination
    )


def _global_exits_eckert(
    product, clusters, arrows, medians, norm, args, destination: Path
) -> Path:
    import matplotlib.pyplot as plt

    step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    south, north = mapping.data_latitude_bounds(product.latitude, step)
    frame = region_mapping.Frame(
        center=0.0,
        west=-180.0,
        east=180.0,
        south=south,
        north=north,
        projection_name="eckert4",
        mode="global",
    )
    figure = plt.figure(figsize=(10.5, 5.6))
    axes = region_mapping.make_axes(figure, (1, 1, 1), frame)


    region_mapping.draw_mask(
        axes,
        frame,
        product.longitude,
        product.latitude,
        product.region_id > 0,
        region_mapping.OTHER_LAND_COLOR,
        zorder=1.0,
    )
    field = cluster_distance_field(product, clusters)
    mappable = region_mapping.draw_field(
        axes,
        frame,
        product.longitude,
        product.latitude,
        field,
        args.cmap,
        norm,
        zorder=2.0,
    )
    region_mapping.add_graticule(axes, frame)
    mapping.add_coastlines(axes)
    mapping.draw_cluster_boundaries(
        axes,
        product.region_id,
        product.latitude,
        product.longitude,
        linewidth=0.45,
    )
    if arrows.size:
        colors = [mappable.cmap(norm(value)) for value in medians]
        draw_tiered_arrows(
            axes,
            frame,
            arrows,
            colors,
            arrow_width_scales(product, clusters),
            zorder=6.0,
            keep_outside=True,
        )
    add_distance_colorbar(figure, mappable, axes)
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def _global_exits_hemispheres(
    product, clusters, arrows, medians, norm, args, destination: Path
) -> Path:
    import matplotlib.pyplot as plt

    step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    south, north = mapping.data_latitude_bounds(product.latitude, step)
    frames = (
        region_mapping.hemisphere_frame(True, south, north),
        region_mapping.hemisphere_frame(False, south, north),
    )
    figure = plt.figure(figsize=(11.4, 6.2))
    field = cluster_distance_field(product, clusters)
    mappable = None
    axes_list = []
    for position, frame in enumerate(frames):
        axes = region_mapping.make_hemisphere_axes(figure, (1, 2, position + 1), frame)
        axes_list.append(axes)
        latitude, longitude, fields = region_mapping.crop(
            frame,
            product.latitude,
            product.longitude,
            {
                "field": field,
                "region_id": product.region_id.astype(float),
            },
        )
        region_id = fields["region_id"]
        region_mapping.draw_mask(
            axes,
            frame,
            longitude,
            latitude,
            region_id > 0,
            region_mapping.OTHER_LAND_COLOR,
            zorder=1.0,
        )
        mappable = region_mapping.draw_field(
            axes, frame, longitude, latitude, fields["field"], args.cmap, norm,
            zorder=2.0,
        )
        region_mapping.add_polar_graticule(axes)
        mapping.add_coastlines(axes)
        mapping.draw_cluster_boundaries(
            axes,
            region_id.astype(np.int16),
            latitude,
            longitude,
            linewidth=0.45,
        )
        if arrows.size:
            colors = [mappable.cmap(norm(value)) for value in medians]
            draw_tiered_arrows(
                axes,
                frame,
                arrows,
                colors,
                arrow_width_scales(product, clusters),
                zorder=6.0,
                keep_outside=True,
                lat_limits=(frame.south, frame.north),
            )
        axes.set_title(
            "Northern hemisphere" if position == 0 else "Southern hemisphere",
            fontsize=9,
            pad=4,
        )
    add_distance_colorbar(figure, mappable, axes_list)
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def plot_global_exits_combined(products, indices_by_product, norm, args) -> Path:
    import matplotlib.pyplot as plt

    step, _ = mapping.coordinate_steps(products[0].latitude, products[0].longitude)
    south, north = mapping.data_latitude_bounds(products[0].latitude, step)
    frames = (
        region_mapping.hemisphere_frame(True, south, north),
        region_mapping.hemisphere_frame(False, south, north),
    )
    rows = len(products)
    figure = plt.figure(figsize=(11.4, 5.6 * rows + 0.9))
    grid = figure.add_gridspec(rows, 2, hspace=0.10, wspace=0.05)
    mappable = None
    all_axes = []
    for row, product in enumerate(products):
        clusters, arrows = escaping_clusters(product, indices_by_product[row])
        medians = (
            product.summary["median_distance_km"][clusters]
            if clusters.size
            else np.empty(0)
        )
        field = cluster_distance_field(product, clusters)
        for position, frame in enumerate(frames):
            axes = region_mapping.make_hemisphere_axes(
                figure, grid[row, position], frame
            )
            all_axes.append(axes)
            latitude, longitude, fields = region_mapping.crop(
                frame,
                product.latitude,
                product.longitude,
                {
                    "field": field,
                    "region_id": product.region_id.astype(float),
                },
            )
            region_id = fields["region_id"]
            region_mapping.draw_mask(
                axes, frame, longitude, latitude, region_id > 0,
                region_mapping.OTHER_LAND_COLOR, zorder=1.0,
            )
            mappable = region_mapping.draw_field(
                axes, frame, longitude, latitude, fields["field"],
                args.cmap, norm, zorder=2.0,
            )
            region_mapping.add_polar_graticule(axes)
            mapping.add_coastlines(axes)
            mapping.draw_cluster_boundaries(
                axes, region_id.astype(np.int16), latitude, longitude,
                linewidth=0.45,
            )
            if arrows.size:
                colors = [mappable.cmap(norm(value)) for value in medians]
                draw_tiered_arrows(
                    axes, frame, arrows, colors,
                    arrow_width_scales(product, clusters),
                    zorder=6.0, keep_outside=True,
                    lat_limits=(frame.south, frame.north),
                )
            if position == 0:
                axes.set_title(
                    f"({chr(ord('a') + row)}) {product.label}",
                    fontsize=10, loc="left", pad=6,
                )
    add_distance_colorbar(figure, mappable, all_axes)
    destination = (
        args.graph_dir
        / f"global_exits_{products[0].scheme}"
        / "kmeans_global_exits_combined.png"
    )
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def write_unless_present(destination: Path, overwrite: bool, callback) -> None:
    if destination.exists() and not overwrite:
        print(f"    exists, skipped: {destination}")
        return
    print(f"    {callback()}")


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    paths = region_mapping.discover(args.input_dir, args.files)
    products = [region_mapping.read(path) for path in paths]
    norm = mapping.log_norm(args.vmin, args.vmax)
    print(f"{len(products)} product(s); colour scale {norm.vmin:g}-{norm.vmax:g} km")

    if not args.no_reference:
        product = products[0]
        destination = args.graph_dir / "reference" / f"reference_regions_{product.scheme}.png"
        write_unless_present(destination, args.overwrite, lambda: plot_reference(product, args))

    for product in products:
        indices = selected_regions(product, args.regions)
        if not args.no_clips:
            print(f"  {product.path.name}: {len(indices)} clipped regional maps")
            for index in indices:
                destination = (
                    args.graph_dir
                    / f"clip_{product.scheme}"
                    / f"{product.path.stem}_{product.code_of(index)}_clip.png"
                )
                write_unless_present(
                    destination,
                    args.overwrite,
                    lambda index=index: plot_clip(product, index, norm, args),
                )
        if not args.no_global:
            destination = (
                args.graph_dir
                / f"global_exits_{product.scheme}"
                / f"{product.path.stem}_global_exits.png"
            )
            write_unless_present(
                destination,
                args.overwrite,
                lambda: plot_global_exits(product, indices, norm, args),
            )

    if not args.no_global and len(products) > 1:
        indices_by_product = [
            selected_regions(product, args.regions) for product in products
        ]
        destination = (
            args.graph_dir
            / f"global_exits_{products[0].scheme}"
            / "kmeans_global_exits_combined.png"
        )
        write_unless_present(
            destination,
            args.overwrite,
            lambda: plot_global_exits_combined(
                products, indices_by_product, norm, args
            ),
        )


if __name__ == "__main__":
    main()
