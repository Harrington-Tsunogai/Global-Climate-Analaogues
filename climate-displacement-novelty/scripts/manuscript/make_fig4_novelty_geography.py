
"""Figure 4 — the elevational, latitudinal, and topographic structure of novelty."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ARTICLE_DIR = Path(__file__).resolve().parent
CLIMATE_WD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIMATE_WD / "statistics"))
sys.path.insert(0, str(CLIMATE_WD / "novelty"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import novelty_common as nc
from novelty_common import mapping
import statistics_common as sc
import mahony_common as mahony
import c18_shift_novelty_scatter as c18
import figure_pdf

XMAX = 8.0
FRACTIONS = (50.0, 75.0, 95.0, 99.0)
WINDOW_DEGREES = 5.0
THRESHOLD = 2.0
BANDS = ((None, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, None))
SIGMA_MAX = 8.0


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


def draw_boxpanel(axis, data, first: bool) -> None:
    sigma = data.product.dissimilarity
    accepted = data.searched & (sigma <= THRESHOLD)
    weights = data.area_km2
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
    axis.set_title(data.product.scenario_label, fontsize=10)
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.set_xlabel("focal elevation")
    if first:
        axis.set_ylabel("analogue minus focal elevation (m)")


def main() -> None:
    nc.configure()

    paths = sc.discover_products(sc.analogue_directory(), list(sc.SCENARIOS), list(sc.PERIODS))
    data_list = [mahony.load_shift_data(path, mahony.default_elevation_file()) for path in paths]
    sc.validate_same_grid(
        *(
            (d.product.latitude, d.product.longitude, str(d.product.path))
            for d in data_list
        )
    )
    shift_reference = data_list[0]
    land = np.zeros(shift_reference.elevation.shape, dtype=bool)
    for data in data_list:
        land |= data.searched
    step = mapping.coordinate_steps(
        shift_reference.product.latitude, shift_reference.product.longitude
    )[0]
    base = mahony.local_base_elevation(
        shift_reference.elevation, land, WINDOW_DEGREES, step
    )
    topographic_position = shift_reference.elevation - base
    ymax = mahony.robust_symmetric_limit(
        topographic_position[land], shift_reference.area_km2[land], 99.9, 100.0
    )
    ylim = (0.0, ymax)
    ylabel = f"Metres above local base elevation ({WINDOW_DEGREES:g}° window)"


    figure = plt.figure(figsize=(13.4, 18.0))
    left, right = 0.065, 0.945
    gs_box = figure.add_gridspec(
        1, 3, top=0.988, bottom=0.800, left=left, right=right, wspace=0.10,
    )
    gs_scatter = figure.add_gridspec(
        1, 3, top=0.752, bottom=0.560, left=left, right=right, wspace=0.10,
    )
    gs_density = figure.add_gridspec(
        2, 3, top=0.512, bottom=0.035, left=left, right=right,
        hspace=0.24, wspace=0.10,
    )

    for panel, data in enumerate(data_list):
        axis = figure.add_subplot(gs_box[0, panel])
        draw_boxpanel(axis, data, first=(panel == 0))
        mapping.panel_label(axis, f"({chr(ord('a') + panel)})")
        if panel > 0:
            axis.set_yticklabels([])

    box_axes = [axis for axis in figure.axes if axis.get_subplotspec() is not None
                and axis.get_subplotspec().get_gridspec() is gs_box]
    low = min(axis.get_ylim()[0] for axis in box_axes)
    high = max(axis.get_ylim()[1] for axis in box_axes)
    for axis in box_axes:
        axis.set_ylim(low, high)


    scatter_axes = [figure.add_subplot(gs_scatter[0, panel]) for panel in range(3)]
    layer = c18.draw_panels(
        scatter_axes, data_list, sigma_max=SIGMA_MAX, first_letter="d"
    )
    colorbar_axis = figure.add_axes((0.955, 0.560, 0.011, 0.192))
    colorbar = figure.colorbar(layer, cax=colorbar_axis, extend="max")
    c18.format_colorbar(colorbar, SIGMA_MAX)
    colorbar.set_label("Novelty (σ)")
    colorbar.ax.tick_params(labelsize=9)

    density_axes = []
    for panel, data in enumerate(data_list):
        selected = data.searched
        x = data.novelty[selected]
        y = topographic_position[selected]
        weights = data.area_km2[selected]

        axis = figure.add_subplot(gs_density[0, panel])
        density_axes.append(axis)
        mahony.density_scatter_panel(
            axis, x, y, weights, (0.0, XMAX), ylim, fractions=FRACTIONS
        )
        mahony.annotate_offscreen(
            axis, mahony.offscreen_share(x, weights, XMAX), XMAX, "σ"
        )
        axis.set_title(data.product.scenario_label, fontsize=10)
        mapping.panel_label(axis, f"({chr(ord('g') + panel)})")
        if panel == 0:
            axis.set_ylabel(ylabel)
        else:
            axis.set_yticklabels([])

        null_axis = figure.add_subplot(gs_density[1, panel])
        density_axes.append(null_axis)
        mahony.null_scatter_panel(
            null_axis, x, y, weights, (0.0, XMAX), ylim, fractions=FRACTIONS
        )
        null_axis.set_title(f"Null model, {data.product.scenario_label}", fontsize=10)
        mapping.panel_label(
            null_axis, f"({chr(ord('j') + panel)})"
        )
        null_axis.set_xlabel("Novelty (σ)")
        if panel == 0:
            null_axis.set_ylabel(ylabel)
        else:
            null_axis.set_yticklabels([])

    destination = ARTICLE_DIR / "fig4_novelty_geography.png"
    nc.save(figure, destination, dpi=300)


    figure_pdf.save_pdf(
        figure, destination.with_suffix(".pdf"), rasterize_axes=density_axes
    )
    plt.close(figure)
    print(f"  wrote {destination}")


if __name__ == "__main__":
    main()
