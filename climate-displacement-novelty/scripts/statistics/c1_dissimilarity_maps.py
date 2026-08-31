
"""Map minimum focal-local Wasserstein dissimilarity for current products."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--variable", choices=common.METRIC_CHOICES, default="sigma_dissimilarity")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--vmax", type=float, help="Shared upper colour limit; defaults to the 99.5th percentile")
    parser.add_argument(
        "--log-vmin", type=float, default=0.25,
        help="Lower limit of the full-range log-scale map; smaller values "
             "saturate at the bottom colour",
    )
    parser.add_argument(
        "--log-cmap", default="turbo",
        help="Colormap of the full-range map (default: turbo, matching "
             "the K-means family; any other name writes a "
             "_full_<scale>_<cmap> variant instead of overwriting the default)",
    )
    parser.add_argument(
        "--log-over", default=None,
        help="Colour for saturated (+inf) sigma on the full-range map "
             "(default: near-black for turbo, black for other colormaps — "
             "2026-08-22, was cyan, which read as a data colour)",
    )
    parser.add_argument(
        "--full-vmax", type=float, default=None,
        help="Upper limit of the full-range map's colour scale (default: "
             "the ensemble finite maximum); drawn as the labelled top tick "
             "of the colour bar",
    )
    parser.add_argument(
        "--full-scale", choices=("log", "linear"), default="log",
        help="Scale of the full-range map: 'log' spreads the low range; "
             "'linear' keeps the sigma axis uniform so a light-to-dark "
             "sequential map reads darker = higher sigma",
    )
    parser.add_argument("--output-dir", type=Path, default=script_dir / "graphs" / "maps" / "dissimilarity")
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def _resolve_cmap(name):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if name == "hsv":
        wheel = plt.get_cmap("hsv")
        return ListedColormap(wheel(np.linspace(2.0 / 3.0, 0.0, 256)), name="hsv_high_red")
    return plt.get_cmap(name).copy()


def full_range_prepared(product, finite_maximum, args):
    from matplotlib.colors import LogNorm, Normalize

    values = product.dissimilarity.copy()
    finite = np.isfinite(values)
    if args.full_scale == "linear":
        vmin = 0.0
        vmax = args.full_vmax if args.full_vmax is not None else max(finite_maximum, 1.0)
        norm = Normalize(vmin=vmin, vmax=vmax)
    else:
        vmin = args.log_vmin
        vmax = args.full_vmax if args.full_vmax is not None else max(finite_maximum, vmin * 10.0)
        norm = LogNorm(vmin=vmin, vmax=vmax)


        values[finite] = np.maximum(values[finite], vmin)
    cmap = _resolve_cmap(args.log_cmap)
    over = args.log_over or ("#1a001a" if args.log_cmap == "turbo" else "#000000")
    cmap.set_over(over)
    return values, cmap, norm, vmin, vmax


def _pin_top_tick(colorbar, vmin, vmax, args) -> None:
    if args.full_vmax is None:
        return
    ticks = [t for t in colorbar.get_ticks() if vmin <= t < vmax * 0.85]
    ticks.append(vmax)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{tick:g}" for tick in ticks])


def _marker_color(args) -> str:
    if args.full_scale == "log" and args.log_cmap == "turbo":
        return "white"
    return "#1a1a1a"


def full_range_figure(product, index, finite_maximum, args):
    import matplotlib.pyplot as plt

    values, cmap, norm, vmin, vmax = full_range_prepared(
        product, finite_maximum, args
    )
    lat_step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    figure = plt.figure(figsize=(10.5, 5.2))
    axes = mapping.make_map_axes(figure, (1, 1, 1), product.latitude, lat_step)
    layer = mapping.draw_scalar_layer(
        axes, product.longitude, product.latitude, values, cmap, norm
    )
    mapping.add_graticule(axes)
    mapping.add_coastlines(axes)
    mapping.panel_label(axes, f"({chr(ord('a') + index)})")
    mapping.panel_title(axes, product.label)
    colorbar = figure.colorbar(
        layer, ax=axes, pad=0.025, fraction=0.045,
        extend="both" if args.full_scale == "log" else "max",
    )
    colorbar.set_label(common.metric_label(args.variable))
    _pin_top_tick(colorbar, vmin, vmax, args)
    marker_color = _marker_color(args)
    for marker in (2.0, 4.0):
        if vmin < marker < vmax:
            colorbar.ax.axhline(marker, color=marker_color, linewidth=1.2)
            colorbar.ax.text(
                -0.35, marker, f"{marker:g} sigma",
                transform=colorbar.ax.get_yaxis_transform(),
                va="center", ha="right", fontsize=7,
            )
    suffix = "" if args.log_cmap == "turbo" else f"_{args.log_cmap}"
    destination = (
        args.output_dir
        / f"{product.path.stem}_{args.variable}_full_{args.full_scale}{suffix}.png"
    )
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def full_range_combined(products, finite_maximum, args):
    import matplotlib.pyplot as plt

    rows, columns = mapping.grid_shape(len(products), columns=2)
    figure = plt.figure(figsize=(6.7 * columns, 3.2 * rows))
    grid = figure.add_gridspec(rows, columns, hspace=0.18, wspace=0.06)
    layer = None
    vmin = vmax = None
    for index, product in enumerate(products):
        values, cmap, norm, vmin, vmax = full_range_prepared(
            product, finite_maximum, args
        )
        lat_step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
        axes = mapping.make_map_axes(figure, grid[index], product.latitude, lat_step)
        layer = mapping.draw_scalar_layer(
            axes, product.longitude, product.latitude, values, cmap, norm
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        mapping.panel_label(axes, f"({chr(ord('a') + index)})")
        mapping.panel_title(axes, product.label)

    if layer is not None:
        colorbar = figure.colorbar(
            layer,
            ax=figure.axes,
            orientation="horizontal",
            fraction=0.03,
            pad=0.03,
            aspect=45,
            shrink=0.55,
            extend="both" if args.full_scale == "log" else "max",
        )
        colorbar.ax.set_xlabel(common.metric_label(args.variable), fontsize=9)
        _pin_top_tick(colorbar, vmin, vmax, args)
        colorbar.ax.tick_params(labelsize=8)
        colorbar.outline.set_linewidth(0.4)
        marker_color = _marker_color(args)


        for marker, side in ((2.0, "right"), (4.0, "left")):
            if vmin < marker < vmax:
                colorbar.ax.axvline(marker, color=marker_color, linewidth=1.2)
                label = f"{marker:g} sigma"
                colorbar.ax.text(
                    marker, 1.25,
                    f"{label} " if side == "right" else f" {label}",
                    transform=colorbar.ax.get_xaxis_transform(),
                    va="bottom", ha=side, fontsize=7,
                )

    suffix = "" if args.log_cmap == "turbo" else f"_{args.log_cmap}"
    destination = (
        args.output_dir
        / f"analogues_{args.variable}_full_{args.full_scale}{suffix}_combined.png"
    )
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)
    products = [mapping.read_analogues(path, args.variable) for path in paths]
    finite = np.concatenate([p.dissimilarity[np.isfinite(p.dissimilarity)] for p in products])
    vmax = args.vmax if args.vmax is not None else float(np.quantile(finite, 0.995))
    vmax = max(vmax, args.threshold)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap(mapping.DEFAULT_SEQUENTIAL_CMAP).copy()
    cmap.set_over("#2b0a3d")

    for index, product in enumerate(products):
        lat_step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
        figure = plt.figure(figsize=(10.5, 5.2))
        axes = mapping.make_map_axes(figure, (1, 1, 1), product.latitude, lat_step)
        layer = mapping.draw_scalar_layer(
            axes, product.longitude, product.latitude, product.dissimilarity, cmap, norm
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        mapping.panel_label(axes, f"({chr(ord('a') + index)})")
        mapping.panel_title(axes, product.label)
        colorbar = figure.colorbar(layer, ax=axes, pad=0.025, fraction=0.045, extend="max")
        colorbar.set_label(common.metric_label(args.variable))
        colorbar.ax.axhline(args.threshold, color="white", linewidth=1.2)
        colorbar.ax.text(
            1.9, args.threshold, f"{args.threshold:g} sigma threshold" if args.variable == "sigma_dissimilarity" else f"D={args.threshold:g}",
            transform=colorbar.ax.get_yaxis_transform(), va="center", fontsize=7,
        )
        destination = args.output_dir / f"{product.path.stem}_{args.variable}.png"
        mapping.save_figure(figure, destination, args.dpi)
        plt.close(figure)
        print(f"  {destination}")
        finite_maximum = float(np.max(finite)) if finite.size else args.threshold
        print(f"  {full_range_figure(product, index, finite_maximum, args)}")

    finite_maximum = float(np.max(finite)) if finite.size else args.threshold
    if len(products) > 1:
        print(f"  {full_range_combined(products, finite_maximum, args)}")


if __name__ == "__main__":
    main()
