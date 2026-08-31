
"""Elevational against latitudinal shift, coloured by novelty (Mahony Fig. 14)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common
import mahony_common as mahony

DEFAULT_SIGMA_MAX = 8.0
X_LABEL = "Latitudinal distance (°, poleward positive) to best analogue"
Y_LABEL = "Elevational distance (m) to best analogue"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--elevation-file", type=Path, default=mahony.default_elevation_file())
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument(
        "--sigma-max", type=float, default=DEFAULT_SIGMA_MAX,
        help="novelty colour-scale maximum in sigma",
    )
    parser.add_argument("--point-size", type=float, default=1.6)
    parser.add_argument(
        "--jitter-degrees", type=float, default=None,
        help="display-only uniform x jitter, ± degrees; default half a grid "
             "cell, 0 disables",
    )
    parser.add_argument("--output-dir", type=Path, default=mahony.default_output_directory())
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def shared_limits(data_list) -> tuple[float, float]:
    all_latitude = np.concatenate(
        [d.delta_poleward[d.searched] for d in data_list]
    )
    all_elevation = np.concatenate(
        [d.delta_elevation[d.searched] for d in data_list]
    )
    all_weights = np.concatenate([d.area_km2[d.searched] for d in data_list])
    latitude_limit = mahony.robust_symmetric_limit(all_latitude, all_weights, 99.8, 2.5)
    elevation_limit = mahony.robust_symmetric_limit(all_elevation, all_weights, 99.8, 250.0)
    return latitude_limit, elevation_limit


def draw_panels(axes_row, data_list, sigma_max: float = DEFAULT_SIGMA_MAX,
                point_size: float = 1.6, jitter_degrees: float | None = None,
                first_letter: str = "a", titles: bool = True):
    from matplotlib.colors import Normalize

    latitude_limit, elevation_limit = shared_limits(data_list)
    cmap = mapping.truncated_cmap(mapping.DEFAULT_SEQUENTIAL_CMAP, 0.10, 1.0)
    cmap.set_over("#2b0a3d")
    norm = Normalize(vmin=0.0, vmax=sigma_max)

    grid_step = mapping.coordinate_steps(
        data_list[0].product.latitude, data_list[0].product.longitude
    )[0]
    jitter = (
        grid_step / 2.0 if jitter_degrees is None else jitter_degrees
    )
    generator = np.random.default_rng(0)

    layer = None
    for panel, (axis, data) in enumerate(zip(axes_row, data_list)):
        selected = data.searched
        x = data.delta_poleward[selected]
        if jitter > 0:
            x = x + generator.uniform(-jitter, jitter, x.shape)
        y = data.delta_elevation[selected]
        novelty = data.novelty[selected]
        order = np.argsort(novelty)
        layer = axis.scatter(
            x[order], y[order], c=novelty[order], cmap=cmap, norm=norm,
            s=point_size, linewidths=0, rasterized=True,
        )
        axis.axhline(0.0, color="#777777", linewidth=0.7, linestyle="--")
        axis.axvline(0.0, color="#777777", linewidth=0.7, linestyle="--")
        axis.set_xlim(-latitude_limit, latitude_limit)
        axis.set_ylim(-elevation_limit, elevation_limit)
        if titles:
            axis.set_title(data.product.label)
        mapping.panel_label(axis, f"({chr(ord(first_letter) + panel)})")
        if panel == 0:
            axis.set_xlabel(X_LABEL)
            axis.set_ylabel(Y_LABEL)
        else:
            axis.tick_params(labelleft=False)
        for x_pos, y_pos, ha, va, text in (
            (0.03, 0.97, "left", "top", "Uphill"),
            (0.03, 0.03, "left", "bottom", "Downhill"),
            (0.03, 0.53, "left", "bottom", "Equatorward"),
            (0.97, 0.53, "right", "bottom", "Poleward"),
        ):
            axis.text(
                x_pos, y_pos, text, transform=axis.transAxes, ha=ha, va=va,
                fontsize=8, color="#555555", fontstyle="italic",
            )
    return layer


def format_colorbar(colorbar, sigma_max: float) -> None:
    colorbar.set_label("Novelty (σ dissimilarity of best analogue)")
    ticks = np.arange(0.0, sigma_max + 0.5, 2.0)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{tick:g}σ" for tick in ticks])


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt

    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)
    data_list = [mahony.load_shift_data(path, args.elevation_file) for path in paths]

    figure, axes = plt.subplots(
        1, len(data_list), figsize=(4.5 * len(data_list) + 1.0, 4.6),
        sharex=True, sharey=True, squeeze=False,
    )
    layer = draw_panels(
        axes[0, :], data_list, sigma_max=args.sigma_max,
        point_size=args.point_size, jitter_degrees=args.jitter_degrees,
    )
    colorbar = figure.colorbar(
        layer, ax=axes[0, :].tolist(), pad=0.015, fraction=0.035, extend="max"
    )
    format_colorbar(colorbar, args.sigma_max)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "fig14_shift_novelty_scatter.png"
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    print(f"  {destination}")


if __name__ == "__main__":
    main()
