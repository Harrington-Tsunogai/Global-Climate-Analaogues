
"""Elevational and latitudinal shifts to the best analogue (Mahony Fig. 13)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common
import mahony_common as mahony


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--elevation-file", type=Path, default=mahony.default_elevation_file())
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument(
        "--elevation-range", type=float, default=1200.0,
        help="map colour limit for elevational distance, ± metres",
    )
    parser.add_argument(
        "--latitude-range", type=float, default=15.0,
        help="map colour limit for latitudinal distance, ± degrees",
    )
    parser.add_argument("--xmax", type=float, default=8.0, help="novelty display maximum, sigma")
    parser.add_argument(
        "--fractions", type=float, nargs="+", default=[50.0, 75.0, 95.0, 99.0],
        help="density-contour mass percentages",
    )
    parser.add_argument(
        "--no-null", action="store_true",
        help="omit the null-model row (e, f)",
    )
    parser.add_argument(
        "--no-suptitle", action="store_true",
        help="omit the figure-level title (manuscript figure style)",
    )
    parser.add_argument("--output-dir", type=Path, default=mahony.default_output_directory())
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def shift_map(figure, subplot_spec, data, values, limit, label, ends):
    from matplotlib.colors import Normalize

    lat_step, _ = mapping.coordinate_steps(
        data.product.latitude, data.product.longitude
    )
    axes = mapping.make_map_axes(
        figure, subplot_spec, data.product.latitude, lat_step
    )
    cmap = mahony.shift_colormap()
    layer = mapping.draw_scalar_layer(
        axes,
        data.product.longitude,
        data.product.latitude,
        np.where(data.searched, values, np.nan),
        cmap,
        Normalize(vmin=-limit, vmax=limit),
    )
    mapping.add_graticule(axes)
    mapping.add_coastlines(axes)
    colorbar = figure.colorbar(
        layer, ax=axes, pad=0.02, fraction=0.05, aspect=16, shrink=0.72,
        extend="both",
    )
    colorbar.set_label(label, fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    high, low = ends
    colorbar.ax.text(0.5, 1.03, high, transform=colorbar.ax.transAxes,
                     ha="center", va="bottom", fontsize=7)
    colorbar.ax.text(0.5, -0.03, low, transform=colorbar.ax.transAxes,
                     ha="center", va="top", fontsize=7)
    return axes


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt

    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for path in paths:
        data = mahony.load_shift_data(path, args.elevation_file)
        selected = data.searched
        novelty = data.novelty[selected]
        weights = data.area_km2[selected]
        delta_elevation = data.delta_elevation[selected]
        delta_poleward = data.delta_poleward
        poleward = delta_poleward[selected]

        elevation_limit = mahony.robust_symmetric_limit(
            delta_elevation, weights, 99.8, 250.0
        )
        latitude_limit = mahony.robust_symmetric_limit(
            poleward, weights, 99.8, 2.5
        )

        rows = 2 if args.no_null else 3
        figure = plt.figure(figsize=(12.6, 9.2 if args.no_null else 12.6))
        grid = figure.add_gridspec(
            rows, 2, height_ratios=(1.25,) + (1.0,) * (rows - 1),
            hspace=0.32, wspace=0.18,
        )

        axes_a = shift_map(
            figure, grid[0, 0], data, data.delta_elevation, args.elevation_range,
            "Elevational distance to best analogue (m)", ("Uphill", "Downhill"),
        )
        mapping.panel_label(axes_a, "(a)")
        mapping.panel_title(axes_a, "Elevational climate shifts")

        axes_b = shift_map(
            figure, grid[0, 1], data, delta_poleward, args.latitude_range,
            "Latitudinal distance to best analogue\n(°, poleward positive)",
            ("Poleward", "Equatorward"),
        )
        mapping.panel_label(axes_b, "(b)")
        mapping.panel_title(axes_b, "Latitudinal climate shifts")

        axes_c = figure.add_subplot(grid[1, 0])
        mahony.density_scatter_panel(
            axes_c, novelty, delta_elevation, weights,
            (0.0, args.xmax), (-elevation_limit, elevation_limit),
            fractions=tuple(args.fractions),
        )
        mahony.annotate_offscreen(
            axes_c, mahony.offscreen_share(novelty, weights, args.xmax), args.xmax, "σ"
        )
        axes_c.axhline(0.0, color="#777777", linewidth=0.7, linestyle="--")
        axes_c.set_xlabel("Novelty (σ dissimilarity of best analogue)")
        axes_c.set_ylabel("Elevational distance (m) to best analogue")
        mapping.panel_label(axes_c, "(c)")

        axes_d = figure.add_subplot(grid[1, 1])
        mahony.density_scatter_panel(
            axes_d, novelty, poleward, weights,
            (0.0, args.xmax), (-latitude_limit, latitude_limit),
            fractions=tuple(args.fractions),
        )
        mahony.annotate_offscreen(
            axes_d, mahony.offscreen_share(novelty, weights, args.xmax), args.xmax, "σ"
        )
        axes_d.axhline(0.0, color="#777777", linewidth=0.7, linestyle="--")
        axes_d.set_xlabel("Novelty (σ dissimilarity of best analogue)")
        axes_d.set_ylabel("Poleward distance (°) to best analogue")
        mapping.panel_label(axes_d, "(d)")

        if not args.no_null:
            for column, (values, limit, ylabel, label) in enumerate((
                (delta_elevation, elevation_limit,
                 "Elevational distance (m) to best analogue", "elevational"),
                (poleward, latitude_limit,
                 "Poleward distance (°) to best analogue", "latitudinal"),
            )):
                axis = figure.add_subplot(grid[2, column])
                mahony.null_scatter_panel(
                    axis, novelty, values, weights,
                    (0.0, args.xmax), (-limit, limit),
                    fractions=tuple(args.fractions),
                )
                axis.axhline(
                    0.0, color="#777777", linewidth=0.7, linestyle="--"
                )
                axis.set_xlabel("Novelty (σ dissimilarity of best analogue)")
                axis.set_ylabel(ylabel)
                axis.set_title(
                    f"Null model — {label} distance randomized",
                    fontsize=9,
                )
                mapping.panel_label(axis, f"({chr(ord('e') + column)})")

        if not args.no_suptitle:
            figure.suptitle(
                f"Climate shifts to the best analogue — {data.product.label}",
                y=0.985, fontweight="bold",
            )
        destination = (
            args.output_dir
            / f"fig13_climate_shifts_{data.product.scenario}_{common.period_filename(data.product.period)}.png"
        )
        mapping.save_figure(figure, destination, args.dpi)
        plt.close(figure)
        print(f"  {destination}")


if __name__ == "__main__":
    main()
