
"""Name the climate that novel regions actually become."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import koppen
import novelty_common as common
from novelty_common import mapping


FIELDS = (
    "scenario", "period", "sigma_threshold", "koppen_family", "koppen_family_label",
    "novel_area_km2", "percent_novel_land", "percent_searched_land",
    "present_percent_searched_land",
)
RETENTION_FIELDS = (
    "scenario", "period", "sigma_threshold", "novel_percent_searched_land",
    "novel_area_km2", "name_retained_percent", "name_changed_percent",
    "group_retained_percent",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--input-dir", type=Path, default=common.ANALOGUE_DIR)
    parser.add_argument("--output-dir", type=Path, default=common.GRAPH_DIR)
    parser.add_argument("--table-dir", type=Path, default=common.TABLE_DIR)
    parser.add_argument("--threshold", type=float, default=common.DEFAULT_THRESHOLD)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def draw_atlas(results, present, destination: Path, dpi: int, threshold: float) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    colors = koppen.family_colors()
    cmap = ListedColormap([colors[name] for name in koppen.KOPPEN_FAMILIES])
    norm = BoundaryNorm(np.arange(-0.5, len(koppen.KOPPEN_FAMILIES) + 0.5), cmap.N)

    rows, columns = mapping.grid_shape(len(results), columns=2 if len(results) > 1 else 1)
    figure = plt.figure(figsize=(6.7 * columns, 3.0 * rows + 1.5))
    grid = figure.add_gridspec(rows, columns, hspace=0.14, wspace=0.04)

    for index, result in enumerate(results):
        axes = common.map_axes(
            figure, grid[index], present.latitude, present.longitude
        )
        mapping.draw_categorical_layer(
            axes,
            present.longitude,
            present.latitude,
            result["accepted"],
            common.NON_NOVEL_COLOR,
            zorder=1.0,
        )
        layer = np.where(result["novel"], result["future_family"], np.nan)
        layer = np.where(np.asarray(layer, dtype=float) >= 0, layer, np.nan)
        mapping.draw_scalar_layer(
            axes, present.longitude, present.latitude, layer, cmap, norm, zorder=2.0
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(
            f"({chr(ord('a') + index)}) {result['label']}",
            fontsize=9.5, loc="left", pad=4,
        )

    for index in range(len(results), rows * columns):
        figure.add_subplot(grid[index]).axis("off")

    handles = [
        Patch(facecolor=colors[name], edgecolor="none",
              label=koppen.KOPPEN_FAMILY_LABELS[name])
        for name in koppen.KOPPEN_FAMILIES
    ]
    handles.append(
        Patch(facecolor=common.NON_NOVEL_COLOR, edgecolor="none",
              label=f"analogue accepted (at or below {threshold:g} sigma)")
    )
    figure.legend(
        handles=handles, loc="lower center", ncol=5, fontsize=8,
        bbox_to_anchor=(0.5, 0.028), columnspacing=1.2, handlelength=1.3,
    )
    figure.subplots_adjust(bottom=0.09, top=0.965)
    common.save(figure, destination, dpi)
    plt.close(figure)


def draw_composition(results, present_shares, destination: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    colors = koppen.family_colors()
    labels = ["all land today"] + [result["label"] for result in results]
    columns = [present_shares] + [result["shares"] for result in results]

    figure, axes = plt.subplots(figsize=(10.4, 0.52 * len(labels) + 3.0))
    positions = np.arange(len(labels))
    left = np.zeros(len(labels))
    for family_id, name in enumerate(koppen.KOPPEN_FAMILIES):
        values = np.array([column[family_id] for column in columns])
        axes.barh(
            positions, values, left=left, height=0.66, color=colors[name],
            edgecolor="white", linewidth=0.8,
            label=koppen.KOPPEN_FAMILY_LABELS[name], zorder=3,
        )

        for position, value, start in zip(positions, values, left):
            if value >= 7.0:
                axes.text(
                    start + value / 2.0, position, f"{value:.0f}", ha="center",
                    va="center", fontsize=7.2, color="white", zorder=4,
                )
        left += values

    axes.set_yticks(positions)
    axes.set_yticklabels(labels, fontsize=8.5)
    axes.set_ylim(len(labels) - 0.5, -0.5)
    axes.set_xlim(0, 100)
    axes.set_xlabel("share of the row's land area (%)")
    axes.axhline(0.5, color=common.MUTED_INK, linewidth=0.7, linestyle=(0, (3, 3)), zorder=4)
    common.recessive_axes(axes, grid_axis="x")
    axes.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=4, fontsize=7.6,
        handlelength=1.1, columnspacing=1.0, handletextpad=0.5,
    )
    figure.tight_layout()
    common.save(figure, destination, dpi)
    plt.close(figure)


def main() -> None:
    arguments = parse_arguments()
    common.configure()
    present = common.load_present()
    paths = common.discover_products(
        arguments.scenarios, arguments.periods, arguments.input_dir,
        missing_ok=arguments.allow_missing,
    )

    results = []
    rows: list[dict] = []
    retention_rows: list[dict] = []
    present_shares = np.zeros(len(koppen.KOPPEN_FAMILIES))
    reference_land = None

    for path in paths:
        product = common.read_analogues(path)
        common.validate_same_grid(present, product)
        future = common.load_future(product.scenario, product.period)
        novel = product.novel(arguments.threshold)
        accepted = product.accepted(arguments.threshold)
        classified = novel & (future.family >= 0)
        if reference_land is None:
            reference_land = product.land
            for family_id in range(len(koppen.KOPPEN_FAMILIES)):
                present_shares[family_id] = common.area_share(
                    present.family == family_id, present.area_km2, product.land
                )

        novel_area = float(product.area_km2[classified].sum())
        searched_area = float(product.area_km2[product.land].sum())
        shares = np.zeros(len(koppen.KOPPEN_FAMILIES))
        for family_id, name in enumerate(koppen.KOPPEN_FAMILIES):
            selected = classified & (future.family == family_id)
            area = float(product.area_km2[selected].sum())
            shares[family_id] = 100.0 * area / novel_area if novel_area > 0 else np.nan
            rows.append(
                {
                    "scenario": product.scenario,
                    "period": common.period_label(product.period),
                    "sigma_threshold": arguments.threshold,
                    "koppen_family": name,
                    "koppen_family_label": koppen.KOPPEN_FAMILY_LABELS[name],
                    "novel_area_km2": round(area, 1),
                    "percent_novel_land": round(float(shares[family_id]), 3),
                    "percent_searched_land": round(100.0 * area / searched_area, 4),
                    "present_percent_searched_land": round(
                        float(present_shares[family_id]), 3
                    ),
                }
            )

        retained = common.area_share(
            future.family == present.family, product.area_km2, classified
        )
        group_retained = common.area_share(
            future.group == present.group, product.area_km2, classified
        )
        novel_percent = 100.0 * novel_area / searched_area
        retention_rows.append(
            {
                "scenario": product.scenario,
                "period": common.period_label(product.period),
                "sigma_threshold": arguments.threshold,
                "novel_percent_searched_land": round(novel_percent, 3),
                "novel_area_km2": round(novel_area, 1),
                "name_retained_percent": round(retained, 2),
                "name_changed_percent": round(100.0 - retained, 2),
                "group_retained_percent": round(group_retained, 2),
            }
        )
        print(
            f"  {product.label}: novel {novel_percent:5.1f}% of searched land; "
            f"{retained:4.1f}% of it keeps its Koppen family name"
        )
        results.append(
            {
                "label": product.label,
                "novel": classified,
                "accepted": accepted,
                "future_family": future.family,
                "novel_percent": novel_percent,
                "retained": retained,
                "shares": shares,
            }
        )

    draw_atlas(
        results, present, arguments.output_dir / "n1_novel_future_types_map.png",
        arguments.dpi, arguments.threshold,
    )
    draw_composition(
        results, present_shares,
        arguments.output_dir / "n1_novel_type_composition.png", arguments.dpi,
    )
    common.write_csv(arguments.table_dir / "n1_novel_future_types.csv", rows, FIELDS)
    common.write_csv(
        arguments.table_dir / "n1_type_name_retention.csv", retention_rows,
        RETENTION_FIELDS,
    )


if __name__ == "__main__":
    main()
