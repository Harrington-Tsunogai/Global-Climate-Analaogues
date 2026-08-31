
"""How much land is novel at each sigma level — and where each level sits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import novelty_common as common
from novelty_common import mapping


DEFAULT_LEVELS = (2.0, 4.0, 6.0, 8.0)


LEVEL_RAMP = ("#fdd0a2", "#fd8d3c", "#d94701", "#7f2704", "#3f1302")

FIELDS = (
    "scenario", "period", "sigma_level", "area_above_km2", "percent_above",
    "band", "band_area_km2", "band_percent",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--input-dir", type=Path, default=common.ANALOGUE_DIR)
    parser.add_argument("--output-dir", type=Path, default=common.GRAPH_DIR)
    parser.add_argument("--table-dir", type=Path, default=common.TABLE_DIR)
    parser.add_argument(
        "--levels", type=float, nargs="+", default=list(DEFAULT_LEVELS),
        help=f"ascending sigma levels (default: {' '.join(map(str, DEFAULT_LEVELS))}; "
             "2 to 5 levels supported by the colour ramp)",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def level_colors(count: int) -> tuple[str, ...]:
    if not 2 <= count <= len(LEVEL_RAMP):
        raise SystemExit(f"--levels supports 2 to {len(LEVEL_RAMP)} values")
    if count == len(LEVEL_RAMP):
        return LEVEL_RAMP

    picks = np.linspace(0, len(LEVEL_RAMP) - 1, count).round().astype(int)
    return tuple(LEVEL_RAMP[pick] for pick in picks)


def band_labels(thresholds: tuple[float, ...]) -> tuple[str, ...]:
    inner = tuple(
        f"{low:g}–{high:g} sigma"
        for low, high in zip(thresholds[:-1], thresholds[1:])
    )
    return inner + (f"> {thresholds[-1]:g} sigma",)


def summarize(product, thresholds: tuple[float, ...]) -> dict:
    searched = float(product.area_km2[product.land].sum())
    above_km2, above_pct = [], []
    for threshold in thresholds:
        area = float(product.area_km2[product.novel(threshold)].sum())
        above_km2.append(area)
        above_pct.append(100.0 * area / searched)
    band_km2 = [
        high - low for high, low in zip(above_km2[:-1], above_km2[1:])
    ] + [above_km2[-1]]
    band_pct = [100.0 * area / searched for area in band_km2]

    level = np.zeros(product.sigma.shape, dtype=np.int8)
    for order, threshold in enumerate(thresholds, start=1):
        level[product.novel(threshold)] = order
    return {
        "label": product.scenario_label,
        "scenario": product.scenario,
        "period": product.period,
        "above_km2": above_km2,
        "above_pct": above_pct,
        "band_km2": band_km2,
        "band_pct": band_pct,
        "level": level,
        "accepted": product.accepted(thresholds[0]),
        "latitude": product.latitude,
        "longitude": product.longitude,
    }


def draw_band_bars(axes, results, thresholds, colors) -> None:
    labels = band_labels(thresholds)
    positions = np.arange(len(results))
    width = 0.8 / len(labels)
    for order, (label, color) in enumerate(zip(labels, colors)):
        offsets = positions + (order - (len(labels) - 1) / 2.0) * width
        values = [result["band_pct"][order] for result in results]
        axes.bar(
            offsets, values, width=width * 0.9, color=color,
            edgecolor="white", linewidth=0.6, zorder=3, label=label,
        )
        for offset, value in zip(offsets, values):
            axes.text(
                offset, value, f"{value:.2f}" if value < 10 else f"{value:.1f}",
                ha="center", va="bottom", fontsize=6.5,
                color=common.INK, zorder=4,
            )
    axes.set_xticks(positions)
    axes.set_xticklabels(
        [
            mapping.SCENARIO_LABELS.get(
                result["scenario"], result["scenario"].upper()
            )
            for result in results
        ],
        fontsize=8,
    )
    axes.set_ylabel("share of searched land (%)", fontsize=8)
    axes.tick_params(axis="y", labelsize=7.5)
    top = max(max(result["band_pct"]) for result in results)
    axes.set_ylim(0, top * 1.22)
    common.recessive_axes(axes, grid_axis="y")
    axes.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=1,
                handlelength=1.1, labelspacing=0.35)


def draw_atlas(results, thresholds, colors, destination: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(0.5, len(colors) + 1), cmap.N)

    rows, columns = mapping.grid_shape(len(results), columns=2 if len(results) > 1 else 1)
    figure = plt.figure(figsize=(6.7 * columns, 3.0 * rows + 1.5))
    grid = figure.add_gridspec(rows, columns, hspace=0.14, wspace=0.04)

    for index, result in enumerate(results):
        axes = common.map_axes(
            figure, grid[index], result["latitude"], result["longitude"]
        )
        mapping.draw_categorical_layer(
            axes, result["longitude"], result["latitude"], result["accepted"],
            common.NON_NOVEL_COLOR, zorder=1.0,
        )
        layer = np.where(result["level"] > 0, result["level"], np.nan)
        mapping.draw_scalar_layer(
            axes, result["longitude"], result["latitude"], layer, cmap, norm,
            zorder=2.0,
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(
            f"$\\mathbf{{({chr(ord('a') + index)})}}$ {result['label']}",
            fontsize=8.7, loc="left", pad=3,
        )


    bar_axes = None
    spare = list(range(len(results), rows * columns))
    if spare:
        bar_axes = figure.add_subplot(grid[spare[0]])
        draw_band_bars(bar_axes, results, thresholds, colors)
        bar_axes.set_title(
            f"$\\mathbf{{({chr(ord('a') + len(results))})}}$",
            fontsize=8.7, loc="left", pad=3,
        )
        spare = spare[1:]
    for index in spare:
        figure.add_subplot(grid[index]).axis("off")

    handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for color, label in zip(colors, band_labels(thresholds))
    ]
    handles.append(
        Patch(facecolor=common.NON_NOVEL_COLOR, edgecolor="none",
              label=f"analogue accepted (at or below {thresholds[0]:g} sigma)")
    )
    figure.legend(
        handles=handles, loc="lower center", ncol=len(handles), fontsize=8,
        bbox_to_anchor=(0.5, 0.015), columnspacing=1.2, handlelength=1.3,
    )
    figure.subplots_adjust(bottom=0.09, top=0.965)
    if bar_axes is not None:


        box = bar_axes.get_position()
        bar_axes.set_position(
            (box.x0 + box.width * 0.20, box.y0 + box.height * 0.18,
             box.width * 0.70, box.height * 0.66)
        )
    common.save(figure, destination, dpi)
    plt.close(figure)


def draw_comparison(results, thresholds, colors, destination: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    figure, axes = plt.subplots(figsize=(7.6, 4.2))
    positions = np.arange(len(results))
    width = 0.8 / len(thresholds)
    for order, (threshold, color) in enumerate(zip(thresholds, colors)):
        offsets = positions + (order - (len(thresholds) - 1) / 2.0) * width
        values = [result["above_pct"][order] for result in results]
        axes.bar(
            offsets, values, width=width * 0.92, color=color,
            edgecolor="white", linewidth=0.8, zorder=3,
            label=f"> {threshold:g} sigma",
        )
        for offset, value in zip(offsets, values):
            axes.text(
                offset, value, f"{value:.2f}" if value < 10 else f"{value:.1f}",
                ha="center", va="bottom", fontsize=8, color=common.INK, zorder=4,
            )

    axes.set_xticks(positions)
    axes.set_xticklabels([result["label"] for result in results], fontsize=9)
    axes.set_ylabel("share of searched land (%)")
    axes.set_ylim(0, max(result["above_pct"][0] for result in results) * 1.18)
    common.recessive_axes(axes, grid_axis="y")
    axes.set_title(
        "Novel area at " + ", ".join(f"{value:g}" for value in thresholds[:-1])
        + f", and {thresholds[-1]:g} sigma",
        fontsize=10.5, loc="left",
    )
    handles = [
        Patch(facecolor=color, edgecolor="none", label=f"> {threshold:g} sigma")
        for threshold, color in zip(thresholds, colors)
    ]
    axes.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=False)
    figure.text(
        0.5, -0.02,
        "Area-weighted share of searched land whose ensemble sigma dissimilarity at the"
        " Wasserstein analogue exceeds each threshold.",
        ha="center", fontsize=7.2, color=common.MUTED_INK,
    )
    figure.tight_layout()
    common.save(figure, destination, dpi)
    plt.close(figure)


def main() -> None:
    arguments = parse_arguments()
    thresholds = tuple(sorted(arguments.levels))
    colors = level_colors(len(thresholds))
    common.configure()
    paths = common.discover_products(
        arguments.scenarios, arguments.periods, arguments.input_dir,
        missing_ok=arguments.allow_missing,
    )

    results, rows = [], []
    labels = band_labels(thresholds)
    for path in paths:
        result = summarize(common.read_analogues(path), thresholds)
        results.append(result)
        for order, threshold in enumerate(thresholds):
            rows.append(
                {
                    "scenario": result["scenario"],
                    "period": common.period_label(result["period"]),
                    "sigma_level": f"{threshold:g}",
                    "area_above_km2": round(result["above_km2"][order], 1),
                    "percent_above": round(result["above_pct"][order], 3),
                    "band": labels[order],
                    "band_area_km2": round(result["band_km2"][order], 1),
                    "band_percent": round(result["band_pct"][order], 3),
                }
            )
        shares = ", ".join(
            f"> {threshold:g}: {percent:6.2f}%"
            for threshold, percent in zip(thresholds, result["above_pct"])
        )
        print(f"  {result['label']}: {shares}")

    draw_atlas(
        results, thresholds, colors,
        arguments.output_dir / "n8_sigma_threshold_map.png", arguments.dpi,
    )
    draw_comparison(
        results, thresholds, colors,
        arguments.output_dir / "n8_sigma_threshold_area.png", arguments.dpi,
    )
    common.write_csv(
        arguments.table_dir / "n8_sigma_threshold_area.csv", rows, FIELDS
    )


if __name__ == "__main__":
    main()
