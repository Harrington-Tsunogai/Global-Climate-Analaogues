
"""Figure 2 — per-feature attribution of the ensemble displacement of novel cells."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ARTICLE_DIR = Path(__file__).resolve().parent
CLIMATE_WD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIMATE_WD / "novelty"))
sys.path.insert(0, str(CLIMATE_WD / "statistics"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import attribution_common as attribution
import n6_novelty_indices as n6
import mapping
import statistics_common as common
import figure_pdf

THRESHOLD = 2.0
DOMINANCE_FRACTION = 2.0 / 3.0
TILE_ROWS = 16


def main() -> None:
    mapping.configure_matplotlib()

    paths = attribution.discover_components(
        attribution.data_directory(), list(common.SCENARIOS), list(common.PERIODS)
    )
    results = [
        n6.analyse(path, THRESHOLD, DOMINANCE_FRACTION, TILE_ROWS)
        for path in paths
    ]
    first = results[0].header
    for result in results[1:]:
        common.validate_same_grid(
            (first.latitude, first.longitude, str(first.path)),
            (result.header.latitude, result.header.longitude, str(result.path)),
        )

    rows, columns = mapping.grid_shape(len(results), columns=2)
    figure = plt.figure(figsize=(13.2, 3.9 * rows + 0.3))
    grid = figure.add_gridspec(rows, columns, hspace=0.16, wspace=0.04)
    cmap = ListedColormap((attribution.NON_NOVEL_COLOR, *attribution.CATEGORY_COLORS))
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1.0), cmap.N)

    for index, result in enumerate(results):
        lat_step, _ = mapping.coordinate_steps(
            result.header.latitude, result.header.longitude
        )
        axes = mapping.make_map_axes(
            figure, grid[index], result.header.latitude, lat_step
        )
        layer = np.full(result.category.shape, np.nan, dtype=np.float32)
        layer[result.searched] = result.category[result.searched]
        mapping.draw_scalar_layer(
            axes, result.header.longitude, result.header.latitude, layer, cmap, norm
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        mapping.panel_label(axes, f"({chr(ord('a') + index)})")
        mapping.panel_title(axes, result.header.scenario_label)


    handles = [
        Patch(facecolor=attribution.NON_NOVEL_COLOR, edgecolor="none",
              label=f"accepted analogue (at or below {THRESHOLD:g} sigma)")
    ]
    handles.extend(
        Patch(facecolor=color, edgecolor="none", label=label)
        for color, label in zip(attribution.CATEGORY_COLORS, attribution.CATEGORY_LABELS)
    )
    spare_axes = figure.add_subplot(grid[len(results)])
    spare_axes.axis("off")
    spare_axes.legend(
        handles=handles, loc="center", fontsize=9.5, frameon=False,
        handlelength=1.6, labelspacing=0.9,
    )
    figure.subplots_adjust(bottom=0.03, top=0.97)

    destination = ARTICLE_DIR / "fig2_attribution.png"
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    print(f"  wrote {destination}")
    figure_pdf.save_pdf(figure, destination.with_suffix(".pdf"))
    plt.close(figure)


if __name__ == "__main__":
    main()
