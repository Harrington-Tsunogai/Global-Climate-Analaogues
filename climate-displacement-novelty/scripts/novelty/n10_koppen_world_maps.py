
"""World Köppen-Geiger maps: the present classification and each future one."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import koppen
import novelty_common as common
from novelty_common import mapping


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument(
        "--data-dir", type=Path, default=script_dir / "data",
        help="directory holding the novel_koppen products",
    )
    parser.add_argument(
        "--output", type=Path,
        default=script_dir / "graphs" / "novel_koppen" / "koppen_world_maps.png",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_product(path: Path) -> dict:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        return {
            "latitude": np.asarray(source["lat"][:], dtype=np.float64),
            "longitude": np.asarray(source["lon"][:], dtype=np.float64),
            "present_class": np.asarray(source["present_class"][:], dtype=np.int16),
            "ensemble_class": np.asarray(source["ensemble_class"][:], dtype=np.int16),
            "novel_mask": np.asarray(source["novel_mask"][:], dtype=np.int16),
            "scenario": str(source.scenario),
            "period": str(source.period),
            "threshold": float(source.threshold_sigma),
        }


def family_layer(class_index: np.ndarray) -> np.ndarray:
    family = koppen.koppen_family_index(class_index).astype(float)
    family[class_index < 0] = np.nan
    return family


def main() -> None:
    arguments = parse_arguments()
    common.configure()
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import cartopy.crs as ccrs

    products = []
    for scenario in arguments.scenarios:
        for period in arguments.periods:
            path = arguments.data_dir / f"novel_koppen_{scenario}_{period}.nc"
            if not path.exists():
                raise SystemExit(f"missing product: {path} (run novel_koppen_analysis.py)")
            products.append(read_product(path))

    reference = products[0]
    colors = koppen.family_colors()
    cmap = ListedColormap([colors[name] for name in koppen.KOPPEN_FAMILIES])
    norm = BoundaryNorm(np.arange(-0.5, len(koppen.KOPPEN_FAMILIES) + 0.5), cmap.N)

    panels = [
        ("1985-2014 (present)",
         family_layer(reference["present_class"]), None)
    ] + [
        (
            common.product_label(product["scenario"], product["period"]),
            family_layer(product["ensemble_class"]),
            product["novel_mask"].astype(float),
        )
        for product in products
    ]

    figure = plt.figure(figsize=(13.4, 7.6))
    grid = figure.add_gridspec(2, 2, hspace=0.13, wspace=0.04)
    for index, (title, layer, novel) in enumerate(panels):
        axes = common.map_axes(
            figure, grid[index], reference["latitude"], reference["longitude"]
        )
        mapping.draw_scalar_layer(
            axes, reference["longitude"], reference["latitude"], layer, cmap, norm,
            zorder=1.5,
        )
        if novel is not None:
            axes.contour(
                reference["longitude"], reference["latitude"], novel,
                levels=[0.5], colors="#1a1a1a", linewidths=0.6,
                transform=ccrs.PlateCarree(), zorder=3.0,
            )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(
            f"({chr(ord('a') + index)}) {title}", fontsize=9.5, loc="left", pad=4
        )

    handles = [
        Patch(facecolor=colors[name], edgecolor="none",
              label=koppen.KOPPEN_FAMILY_LABELS[name])
        for name in koppen.KOPPEN_FAMILIES
    ]
    handles.append(Line2D([0], [0], color="#1a1a1a", linewidth=1.2,
                          label=f"novel climate boundary "
                                f"(above {reference['threshold']:g} sigma)"))
    figure.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
                  bbox_to_anchor=(0.5, 0.02), columnspacing=1.2,
                  handlelength=1.3)
    figure.subplots_adjust(bottom=0.115, top=0.965)
    common.save(figure, arguments.output, arguments.dpi)
    plt.close(figure)
    print(f"  wrote {arguments.output}")


if __name__ == "__main__":
    main()
