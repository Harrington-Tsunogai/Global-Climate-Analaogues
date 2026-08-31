
"""Novelty against topographic position and latitude (Mahony Fig. 12a, b)."""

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
        "--window-degrees", type=float, default=5.0,
        help="moving-window width for the local base elevation, degrees",
    )
    parser.add_argument(
        "--xmax", type=float, default=8.0,
        help="novelty display maximum in sigma, as in the paper",
    )
    parser.add_argument(
        "--fractions", type=float, nargs="+", default=[50.0, 75.0, 95.0, 99.0],
        help="density-contour mass percentages",
    )
    parser.add_argument(
        "--no-null", action="store_true",
        help="omit the null-model row (Mahony Fig. 12e, f analogue)",
    )
    parser.add_argument("--output-dir", type=Path, default=mahony.default_output_directory())
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def density_figure(
    plt, data_list, y_of, ylim, ylabel, destination, args, dpi
):
    rows = 1 if args.no_null else 2
    figure, axes = plt.subplots(
        rows, len(data_list), figsize=(4.6 * len(data_list), 4.4 * rows),
        sharex=True, sharey=True, squeeze=False,
    )
    for panel, data in enumerate(data_list):
        selected = data.searched
        x = data.novelty[selected]
        y = y_of(data)[selected]
        weights = data.area_km2[selected]

        axis = axes[0, panel]
        mahony.density_scatter_panel(
            axis, x, y, weights, (0.0, args.xmax), ylim,
            fractions=tuple(args.fractions),
        )
        mahony.annotate_offscreen(
            axis, mahony.offscreen_share(x, weights, args.xmax), args.xmax, "σ"
        )
        axis.set_title(data.product.label)
        mapping.panel_label(axis, f"({chr(ord('a') + panel)})")

        if rows == 2:
            null_axis = axes[1, panel]
            mahony.null_scatter_panel(
                null_axis, x, y, weights, (0.0, args.xmax), ylim,
                fractions=tuple(args.fractions),
            )
            null_axis.set_title(f"Null model — {data.product.label}")
            mapping.panel_label(
                null_axis, f"({chr(ord('a') + len(data_list) + panel)})"
            )
        axes[rows - 1, panel].set_xlabel(
            "Novelty (σ dissimilarity of best analogue)"
        )
    for row in range(rows):
        axes[row, 0].set_ylabel(ylabel)
    figure.tight_layout()
    mapping.save_figure(figure, destination, dpi)
    plt.close(figure)
    return destination


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt

    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)
    data_list = [mahony.load_shift_data(path, args.elevation_file) for path in paths]
    common.validate_same_grid(
        *(
            (d.product.latitude, d.product.longitude, str(d.product.path))
            for d in data_list
        )
    )

    reference = data_list[0]
    land = np.zeros(reference.elevation.shape, dtype=bool)
    for data in data_list:
        land |= data.searched
    step = mapping.coordinate_steps(reference.product.latitude, reference.product.longitude)[0]
    base = mahony.local_base_elevation(
        reference.elevation, land, args.window_degrees, step
    )
    topographic_position = reference.elevation - base

    position_values = topographic_position[land]
    position_weights = reference.area_km2[land]
    ymax = mahony.robust_symmetric_limit(
        position_values, position_weights, 99.9, 100.0
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    elevation_path = density_figure(
        plt,
        data_list,
        lambda data: topographic_position,
        (0.0, ymax),
        f"Metres above local base elevation ({args.window_degrees:g}° window)",
        args.output_dir / "fig12_novelty_vs_elevation.png",
        args,
        args.dpi,
    )
    print(f"  {elevation_path}")

    latitude_path = density_figure(
        plt,
        data_list,
        lambda data: data.focal_latitude,
        (-60.0, 90.0),
        "Latitude (°N)",
        args.output_dir / "fig12_novelty_vs_latitude.png",
        args,
        args.dpi,
    )
    print(f"  {latitude_path}")


if __name__ == "__main__":
    main()
