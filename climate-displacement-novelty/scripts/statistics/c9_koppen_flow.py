
"""Say the analogue result in a climate typology instead of in kilometres."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import viz_common as common
import mapping


NOVEL_LABEL = "no analogue"
NOVEL_COLOR = "#9e9e9e"
FIELDS = (
    "scenario", "period", "present_class", "future_class", "land_area_km2", "present_class_percent",
)
COMPOSITION_FIELDS = (
    "scenario", "period", "koppen_family", "present_area_percent", "future_area_percent", "change_points",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--input-dir", type=Path, default=common.ANALOGUE_DIR)
    parser.add_argument("--output-dir", type=Path, default=common.GRAPH_DIR / "koppen_flow")
    parser.add_argument("--threshold", type=float, default=common.DEFAULT_THRESHOLD)
    parser.add_argument(
        "--minimum-ribbon", type=float, default=0.15,
        help="draw a flow only when it exceeds this percentage of land area",
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--no-singles", action="store_true")
    return parser.parse_args()


def present_classification(latitude, longitude):
    climate = common.read_monthly_climate(common.HISTORICAL_FILE)
    common_lat = np.array_equal(climate.latitude, latitude)
    common_lon = np.array_equal(climate.longitude, longitude)
    if not (common_lat and common_lon):
        raise SystemExit("the historical climatology is not on the analogue grid")
    detailed = common.koppen_from_climate(climate, "1985.2014")
    return detailed, common.koppen_family_index(detailed)


def transition_matrix(product, families, threshold):
    count = len(common.KOPPEN_FAMILIES)
    matrix = np.zeros((count, count + 1), dtype=np.float64)

    rows, columns = np.divmod(product.flat_index, product.longitude.size)
    classified = product.land & (families >= 0)

    accepted = classified & (product.sigma <= threshold)
    target = np.full(product.shape, -1, dtype=np.int16)
    target[accepted] = families[rows[accepted], columns[accepted]]
    usable = accepted & (target >= 0)
    np.add.at(matrix, (families[usable], target[usable]), product.area_km2[usable])

    novel = classified & (product.sigma > threshold)
    np.add.at(matrix, (families[novel], count), product.area_km2[novel])
    return matrix


def detailed_matrix(product, detailed, threshold):
    count = len(common.KOPPEN_CLASSES)
    matrix = np.zeros((count, count + 1), dtype=np.float64)
    rows, columns = np.divmod(product.flat_index, product.longitude.size)
    classified = product.land & (detailed >= 0)

    accepted = classified & (product.sigma <= threshold)
    target = np.full(product.shape, -1, dtype=np.int16)
    target[accepted] = detailed[rows[accepted], columns[accepted]]
    usable = accepted & (target >= 0)
    np.add.at(matrix, (detailed[usable], target[usable]), product.area_km2[usable])

    novel = classified & (product.sigma > threshold)
    np.add.at(matrix, (detailed[novel], count), product.area_km2[novel])
    return matrix


def stack_positions(totals, gap_fraction=0.02):
    total = totals.sum()
    if total <= 0:
        return np.zeros((totals.size, 2))
    visible = int((totals > 0).sum())
    gap = gap_fraction / max(visible - 1, 1)
    heights = totals / total * (1.0 - gap_fraction)
    positions = np.zeros((totals.size, 2))
    cursor = 1.0
    for index, height in enumerate(heights):
        if totals[index] <= 0:
            positions[index] = (cursor, cursor)
            continue
        positions[index] = (cursor - height, cursor)
        cursor -= height + gap
    return positions


def ribbon(axes, x0, x1, left, right, color, alpha):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    middle = (x0 + x1) / 2.0
    vertices = [
        (x0, left[0]),
        (middle, left[0]), (middle, right[0]), (x1, right[0]),
        (x1, right[1]),
        (middle, right[1]), (middle, left[1]), (x0, left[1]),
        (x0, left[0]),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    axes.add_patch(
        PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=2)
    )


def draw_alluvial(axes, matrix, colors, minimum_fraction) -> None:
    families = list(common.KOPPEN_FAMILIES)
    labels_right = families + [NOVEL_LABEL]
    total = matrix.sum()

    left_totals = matrix.sum(axis=1)
    right_totals = matrix.sum(axis=0)
    left = stack_positions(left_totals)
    right = stack_positions(right_totals)

    node_width = 0.035
    x_left, x_right = 0.0, 1.0
    minimum_area = total * minimum_fraction / 100.0

    cursor_left = left[:, 1].copy()
    cursor_right = right[:, 1].copy()


    for source in range(matrix.shape[0]):
        for target in range(matrix.shape[1]):
            area = matrix[source, target]
            if area <= 0:
                continue
            height = area / total * (1.0 - 0.02)
            left_span = (cursor_left[source] - height, cursor_left[source])
            right_span = (cursor_right[target] - height, cursor_right[target])
            cursor_left[source] -= height
            cursor_right[target] -= height
            if area < minimum_area:
                continue
            color = NOVEL_COLOR if target == matrix.shape[1] - 1 else colors[families[source]]
            ribbon(
                axes, x_left + node_width, x_right - node_width,
                left_span, right_span, color,
                alpha=0.72 if target != source else 0.42,
            )

    for index, name in enumerate(families):
        if left_totals[index] <= 0:
            continue
        low, high = left[index]
        axes.add_patch(
            plt_rectangle(x_left, low, node_width, high - low, colors[name])
        )
        axes.text(
            x_left - 0.012, (low + high) / 2.0,
            f"{common.KOPPEN_FAMILY_LABELS[name]}   {100 * left_totals[index] / total:.1f}%",
            ha="right", va="center", fontsize=7.6, color=common.INK,
        )

    for index, name in enumerate(labels_right):
        if right_totals[index] <= 0:
            continue
        low, high = right[index]
        color = NOVEL_COLOR if name == NOVEL_LABEL else colors[name]
        axes.add_patch(
            plt_rectangle(x_right - node_width, low, node_width, high - low, color)
        )
        share = 100 * right_totals[index] / total
        label = NOVEL_LABEL if name == NOVEL_LABEL else common.KOPPEN_FAMILY_LABELS[name]
        axes.text(
            x_right + 0.012, (low + high) / 2.0,
            f"{share:.1f}%  {label}",
            ha="left", va="center", fontsize=7.6, color=common.INK,
        )

    axes.set_xlim(-0.30, 1.42)
    axes.set_ylim(-0.02, 1.02)
    axes.axis("off")
    axes.text(x_left, 1.035, "climate type today", fontsize=9, ha="left", fontweight="bold")
    axes.text(x_right, 1.035, "type of its closest analogue", fontsize=9, ha="right", fontweight="bold")


def plt_rectangle(x, y, width, height, color):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), width, height, facecolor=color, edgecolor="none", zorder=3)


def draw_composition(axes, products, matrices, colors) -> None:
    families = list(common.KOPPEN_FAMILIES)
    labels = ["today"] + [product.label for product in products]

    present = matrices[0].sum(axis=1)
    present = present / present.sum() * 100.0
    columns = [present] + [
        matrix.sum(axis=0) / matrix.sum() * 100.0 for matrix in matrices
    ]

    positions = np.arange(len(labels))
    left = np.zeros(len(labels))
    for index, name in enumerate(families):
        values = np.array([column[index] for column in columns])
        axes.barh(positions, values, left=left, height=0.66, color=colors[name],
                  edgecolor="white", linewidth=0.6, label=common.KOPPEN_FAMILY_LABELS[name], zorder=3)
        left += values
    novel = np.array([0.0] + [column[-1] for column in columns[1:]])
    axes.barh(positions, novel, left=left, height=0.66, color=NOVEL_COLOR,
              edgecolor="white", linewidth=0.6, label=NOVEL_LABEL, zorder=3)
    for position, value, start in zip(positions, novel, left):
        if value > 0.8:
            axes.text(start + value / 2.0, position, f"{value:.0f}%", ha="center", va="center",
                      fontsize=7.5, color="white")

    axes.set_yticks(positions)
    axes.set_yticklabels(labels, fontsize=8.5)
    axes.set_ylim(len(labels) - 0.5, -0.5)
    axes.set_xlim(0, 100)
    axes.set_xlabel("share of the land surface (%)")
    axes.axhline(0.5, color=common.MUTED_INK, linewidth=0.7, linestyle=(0, (3, 3)), zorder=4)
    common.recessive_axes(axes, grid_axis="x")
    axes.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=5, fontsize=7.5,
        handlelength=1.1, columnspacing=1.0, handletextpad=0.5,
    )


def main() -> None:
    arguments = parse_arguments()
    common.configure()
    import matplotlib.pyplot as plt

    products = common.load_products(arguments.scenarios, arguments.periods, arguments.input_dir)
    print("  classifying the 1985-2014 reference normals")
    detailed, families = present_classification(products[0].latitude, products[0].longitude)

    reference = products[0]
    group_area = {}
    groups = common.koppen_group_index(detailed)
    for index, group in enumerate(common.KOPPEN_GROUPS):
        selected = reference.land & (groups == index)
        group_area[group] = common.area_share(selected, reference.area_km2, reference.land)
    print(
        "  present-day land-area shares: "
        + ", ".join(f"{group} {share:.1f}%" for group, share in group_area.items())
    )

    matrices = [transition_matrix(product, families, arguments.threshold) for product in products]
    colors = common.family_colors()

    if not arguments.no_singles:
        for product, matrix in zip(products, matrices):
            figure, axes = plt.subplots(figsize=(11.0, 7.4))
            draw_alluvial(axes, matrix, colors, arguments.minimum_ribbon)
            axes.set_title(
                f"{product.label}: where each climate type's land area goes",
                fontsize=11, pad=16,
            )
            figure.text(
                0.5, 0.015,
                "Koppen-Geiger families of the 1985-2014 reference normals (ensemble mean of the bias-adjusted historical\n"
                "climatologies, anchored to W5E5), read at the cell and at its analogue.\n"
                "Both columns are percentages of the same total land area, so every type also gives up share to\n"
                "the no-analogue node; the composition figure is the one to compare types on. Flows below\n"
                f"{arguments.minimum_ribbon:g}% of land area are not drawn.",
                ha="center", fontsize=7.5, color=common.MUTED_INK,
            )
            common.save(
                figure,
                arguments.output_dir / f"koppen_flow_{product.scenario}_{product.period}.png",
                arguments.dpi,
            )
            plt.close(figure)

    figure, axes = plt.subplots(figsize=(10.0, 4.6))
    draw_composition(axes, products, matrices, colors)
    axes.set_title(
        "Land-area composition by climate type, today and as implied by each cell's analogue",
        fontsize=10.5, loc="left",
    )
    figure.tight_layout()
    common.save(figure, arguments.output_dir / "koppen_composition.png", arguments.dpi)
    plt.close(figure)

    rows = []
    composition_rows = []
    for product, matrix in zip(products, matrices):
        full = detailed_matrix(product, detailed, arguments.threshold)
        names = list(common.KOPPEN_CLASSES) + [NOVEL_LABEL]
        for source in range(full.shape[0]):
            source_total = full[source].sum()
            for target in range(full.shape[1]):
                if full[source, target] <= 0:
                    continue
                rows.append(
                    {
                        "scenario": product.scenario,
                        "period": product.period,
                        "present_class": common.KOPPEN_CLASSES[source],
                        "future_class": names[target],
                        "land_area_km2": round(float(full[source, target]), 1),
                        "present_class_percent": round(
                            100.0 * float(full[source, target]) / source_total, 3
                        ),
                    }
                )
        present = matrix.sum(axis=1) / matrix.sum() * 100.0
        future = matrix.sum(axis=0) / matrix.sum() * 100.0
        for index, name in enumerate(common.KOPPEN_FAMILIES):
            composition_rows.append(
                {
                    "scenario": product.scenario,
                    "period": product.period,
                    "koppen_family": name,
                    "present_area_percent": round(float(present[index]), 3),
                    "future_area_percent": round(float(future[index]), 3),
                    "change_points": round(float(future[index] - present[index]), 3),
                }
            )
        composition_rows.append(
            {
                "scenario": product.scenario,
                "period": product.period,
                "koppen_family": NOVEL_LABEL,
                "present_area_percent": 0.0,
                "future_area_percent": round(float(future[-1]), 3),
                "change_points": round(float(future[-1]), 3),
            }
        )

    common.write_csv(arguments.output_dir / "koppen_transitions.csv", rows, FIELDS)
    common.write_csv(
        arguments.output_dir / "koppen_composition.csv", composition_rows, COMPOSITION_FIELDS
    )


if __name__ == "__main__":
    main()
