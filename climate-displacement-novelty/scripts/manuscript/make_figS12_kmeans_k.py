
"""Supplementary Fig. S12 — the SSP2-4.5 clustering at K = 10, 30, and 100."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIMATE_WD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIMATE_WD / "kmeans"))

import mapping
import b3_plot_kmeans as b3

K_VALUES = (10, 30, 100)
SCENARIO_FILE = "kmeans_ssp245_2071.2100.nc"
VMIN_KM, VMAX_KM = 50.0, 20_000.0
DESTINATION = HERE / "figS12_kmeans_k_sensitivity.png"


def panel_arguments() -> argparse.Namespace:
    return argparse.Namespace(
        color_by="distance",
        cmap="turbo",
        arrow_stat=["core"],
        arrow_width=0.015,
        analogue_dir=CLIMATE_WD / "analogues" / "data" / "analogues_wasserstein",
        no_arrows=False,
        no_labels=True,
    )


def main() -> None:
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterMathtext

    products = []
    for k in K_VALUES:
        path = CLIMATE_WD / "kmeans" / "data" / f"kmeans_k{k}" / SCENARIO_FILE
        if not path.is_file():
            raise SystemExit(f"missing sweep product: {path}")
        products.append(mapping.read_kmeans(path))

    args = panel_arguments()
    norm = mapping.log_norm(VMIN_KM, VMAX_KM)
    rows, columns = mapping.grid_shape(len(products), columns=2)
    figure = plt.figure(figsize=(6.2 * columns, 3.3 * rows + 0.7))
    from matplotlib.gridspec import GridSpec

    spec = GridSpec(rows, columns, figure=figure, hspace=0.16, wspace=0.04)
    mappable = None
    for index, (k, product) in enumerate(zip(K_VALUES, products)):
        step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
        axes = mapping.make_map_axes(
            figure, spec[index // columns, index % columns], product.latitude, step
        )
        mappable = b3.draw_panel(axes, product, norm, args) or mappable
        mapping.panel_title(axes, f"K = {k}")
        mapping.panel_label(axes, f"({chr(ord('a') + index)})")

    colorbar = figure.colorbar(
        mappable,
        ax=figure.axes,
        orientation="horizontal",
        fraction=0.03,
        pad=0.03,
        aspect=45,
        shrink=0.55,
    )
    colorbar.formatter = LogFormatterMathtext(10)
    colorbar.update_ticks()
    colorbar.ax.set_xlabel(
        "Median analogue distance (km)", fontsize=9
    )
    colorbar.ax.tick_params(labelsize=8)
    colorbar.outline.set_linewidth(0.4)

    mapping.save_figure(figure, DESTINATION, dpi=400)
    plt.close(figure)
    print(f"  wrote {DESTINATION}")


if __name__ == "__main__":
    main()
