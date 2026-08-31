
"""Create the six-index novelty atlas, composition graph, and table together."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np

NOVELTY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(NOVELTY_DIR))
sys.path.insert(0, str(NOVELTY_DIR.parent / "statistics"))

import attribution_common as attribution
import mapping
import statistics_common as common


SUMMARY_FIELDS = (
    "scenario", "period", "sigma_threshold", "dominance_fraction",
    "category_id", "category", "cell_count", "land_area_km2",
    "percent_searched_land", "percent_novel_land",
)


@dataclass
class Result:
    path: Path
    header: attribution.ComponentHeader
    category: np.ndarray
    searched: np.ndarray
    area: np.ndarray
    rows: list[dict]
    searched_area: float
    novel_area: float

    @property
    def novel_percent(self) -> float:
        return 100.0 * self.novel_area / self.searched_area


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=attribution.data_directory())
    parser.add_argument("--scenarios", nargs="+", choices=common.SCENARIOS,
                        default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--dominance-fraction", type=float, default=2.0 / 3.0,
                        help="positive or negative share required for a directional label")
    parser.add_argument("--tile-rows", type=int, default=16)
    parser.add_argument("--allow-missing", action="store_true",
                        help="draw an explicitly incomplete suite instead of failing")
    parser.add_argument(
        "--output-dir", type=Path,
        default=NOVELTY_DIR / "graphs" / "attribution" / "novelty_indices",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not math.isfinite(args.threshold) or args.threshold < 0.0:
        raise SystemExit("--threshold must be a finite non-negative number")
    if not math.isfinite(args.dominance_fraction) or not (
        0.5 < args.dominance_fraction < 1.0
    ):
        raise SystemExit("--dominance-fraction must be finite and between 0.5 and 1")
    if args.tile_rows < 1:
        raise SystemExit("--tile-rows must be at least 1")
    if args.dpi < 72:
        raise SystemExit("--dpi must be at least 72")
    if len(set(args.scenarios)) != len(args.scenarios):
        raise SystemExit("--scenarios must not contain duplicates")
    periods = [common.period_filename(item) for item in args.periods]
    if len(set(periods)) != len(periods):
        raise SystemExit("--periods must not contain duplicates")


def analyse(path: Path, threshold: float, dominance: float, tile_rows: int) -> Result:
    header = attribution.read_header(path)
    nlat, nlon = len(header.latitude), len(header.longitude)
    area = mapping.area_weights(header.latitude, header.longitude)
    category = np.zeros((nlat, nlon), dtype=np.int8)
    searched = np.zeros((nlat, nlon), dtype=bool)

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        for start in range(0, nlat, tile_rows):
            stop = min(start + tile_rows, nlat)
            distance = np.asarray(
                source["wasserstein_distance"][start:stop], dtype=np.float64
            )
            sigma = np.asarray(
                source["sigma_dissimilarity"][start:stop], dtype=np.float64
            )
            local_searched = attribution.searched_mask(distance, sigma)
            novel = local_searched & (sigma > threshold)
            residual = np.asarray(
                source["standardized_residual"][:, start:stop], dtype=np.float64
            )
            contribution = np.asarray(
                source["displacement_contribution"][:, start:stop], dtype=np.float64
            )
            if np.any(novel & ~np.all(np.isfinite(contribution), axis=0)):
                raise ValueError(f"novel cells have missing contributions in {path}")
            category[start:stop] = attribution.classify_novelty(
                residual, contribution, novel, header.feature_names, dominance
            )
            searched[start:stop] = local_searched

    searched_area = float(np.sum(area[searched], dtype=np.float64))
    novel_mask = category > 0
    novel_area = float(np.sum(area[novel_mask], dtype=np.float64))
    if searched_area <= 0.0:
        raise ValueError(f"no searched land cells in {path}")

    rows: list[dict] = []
    for category_id, name in enumerate(attribution.CATEGORY_NAMES, start=1):
        mask = category == category_id
        category_area = float(np.sum(area[mask], dtype=np.float64))
        rows.append(
            {
                "scenario": header.scenario,
                "period": common.period_label(header.period),
                "sigma_threshold": threshold,
                "dominance_fraction": dominance,
                "category_id": category_id,
                "category": name,
                "cell_count": int(np.count_nonzero(mask)),
                "land_area_km2": category_area,
                "percent_searched_land": 100.0 * category_area / searched_area,
                "percent_novel_land": (
                    100.0 * category_area / novel_area if novel_area > 0.0 else np.nan
                ),
            }
        )
    rows.append(
        {
            "scenario": header.scenario,
            "period": common.period_label(header.period),
            "sigma_threshold": threshold,
            "dominance_fraction": dominance,
            "category_id": "all",
            "category": "all-novel",
            "cell_count": int(np.count_nonzero(novel_mask)),
            "land_area_km2": novel_area,
            "percent_searched_land": 100.0 * novel_area / searched_area,
            "percent_novel_land": 100.0 if novel_area > 0.0 else np.nan,
        }
    )
    return Result(path, header, category, searched, area, rows, searched_area, novel_area)


def atomic_write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def composition_bars(axes, results: list[Result]) -> None:
    x = np.arange(len(results))
    bottom = np.zeros(len(results), dtype=np.float64)
    for category_id, (label, color) in enumerate(
        zip(attribution.CATEGORY_LABELS, attribution.CATEGORY_COLORS), start=1
    ):
        values = np.array(
            [result.rows[category_id - 1]["percent_searched_land"] for result in results]
        )
        axes.bar(x, values, bottom=bottom, width=0.72, color=color, label=label)
        bottom += values
    axes.set_yscale("log")
    floor = min(0.1, float(np.min(bottom[bottom > 0.0])) / 2.0) if np.any(bottom > 0.0) else 0.1
    axes.set_ylim(floor, max(5.0, float(np.max(bottom)) * 1.6))
    for position, total in zip(x, bottom):
        axes.text(position, total * 1.08, f"{total:.1f}%", ha="center", va="bottom", fontsize=8)
    axes.set_xticks(x)
    axes.set_xticklabels(
        [result.header.label.replace(" ", "\n", 1) for result in results], fontsize=8.5
    )
    axes.set_ylabel("Share of searched land area (%)")
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", color="#d9d9d9", linewidth=0.5)
    axes.set_axisbelow(True)


def draw_atlas(results: list[Result], destination: Path, dpi: int, threshold: float) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    rows, columns = mapping.grid_shape(len(results), columns=2)
    figure = plt.figure(figsize=(13.2, 3.9 * rows + 0.8))
    grid = figure.add_gridspec(rows, columns, hspace=0.16, wspace=0.04)
    cmap = ListedColormap((attribution.NON_NOVEL_COLOR, *attribution.CATEGORY_COLORS))
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1.0), cmap.N)

    for index, result in enumerate(results):
        lat_step, _ = mapping.coordinate_steps(result.header.latitude, result.header.longitude)
        axes = mapping.make_map_axes(figure, grid[index], result.header.latitude, lat_step)
        layer = np.full(result.category.shape, np.nan, dtype=np.float32)
        layer[result.searched] = result.category[result.searched]
        mapping.draw_scalar_layer(
            axes, result.header.longitude, result.header.latitude, layer, cmap, norm
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        mapping.panel_label(axes, f"({chr(ord('a') + index)})")
        mapping.panel_title(axes, result.header.label)


    spare = list(range(len(results), rows * columns))
    if spare:
        position = grid[spare[0]].get_position(figure)
        axes = figure.add_axes((
            position.x0 + 0.16 * position.width,
            position.y0 + 0.12 * position.height,
            0.72 * position.width,
            0.80 * position.height,
        ))
        composition_bars(axes, results)
        axes.text(
            -0.16, 1.02, f"({chr(ord('a') + len(results))})",
            transform=axes.transAxes, fontsize=11, fontweight="bold",
            ha="left", va="bottom",
        )
        spare = spare[1:]
    for index in spare:
        figure.add_subplot(grid[index]).axis("off")

    handles = [
        Patch(facecolor=attribution.NON_NOVEL_COLOR, edgecolor="none",
              label=f"accepted analogue (at or below {threshold:g} sigma)")
    ]
    handles.extend(
        Patch(facecolor=color, edgecolor="none", label=label)
        for color, label in zip(attribution.CATEGORY_COLORS, attribution.CATEGORY_LABELS)
    )
    figure.legend(
        handles=handles, loc="lower center", ncol=4, fontsize=8.2,
        bbox_to_anchor=(0.5, 0.005), columnspacing=1.4, handlelength=1.4,
    )
    figure.subplots_adjust(bottom=0.09, top=0.97)
    mapping.save_figure(figure, destination, dpi)
    plt.close(figure)


def draw_composition(results: list[Result], destination: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(11.5, 5.5))
    composition_bars(axes, results)
    axes.legend(ncol=3, loc="upper left", fontsize=8)
    figure.tight_layout()
    mapping.save_figure(figure, destination, dpi)
    plt.close(figure)


def draw_table(results: list[Result], destination: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    column_labels = ["Novel\n(% land)"] + [
        label.replace("-", "\n") for label in attribution.CATEGORY_LABELS
    ]
    cells = []
    row_labels = []
    for result in results:
        row_labels.append(result.header.label)
        cells.append(
            [f"{result.novel_percent:.2f}"]
            + [f"{result.rows[index]['percent_novel_land']:.2f}" for index in range(6)]
        )
    figure, axes = plt.subplots(figsize=(12.5, 0.62 * len(results) + 2.2))
    axes.axis("off")
    table = axes.table(
        cellText=cells, rowLabels=row_labels, colLabels=column_labels,
        cellLoc="center", rowLoc="right", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.5)
    for column in range(1, 7):
        table[(0, column)].set_facecolor(attribution.CATEGORY_COLORS[column - 1])
        table[(0, column)].set_text_props(color="white", weight="bold")
    table[(0, 0)].set_facecolor("#666666")
    table[(0, 0)].set_text_props(color="white", weight="bold")
    axes.set_title(
        "Six-index novelty table\ncategory columns are percent of novel land area",
        fontweight="bold", pad=12,
    )
    mapping.save_figure(figure, destination, dpi)
    plt.close(figure)


def self_test() -> None:
    residual = np.zeros((36, 1, 3), dtype=np.float64)
    contribution = np.zeros_like(residual)
    novel = np.ones((1, 3), dtype=bool)

    residual[1, 0, 0] = 1.0
    contribution[1, 0, 0] = 4.0
    residual[0, 0, 1] = 1.0
    residual[3, 0, 1] = -1.0
    contribution[0, 0, 1] = 1.0
    contribution[3, 0, 1] = 1.0
    residual[0, 0, 2] = -1.0
    contribution[0, 0, 2] = 4.0
    category = attribution.classify_novelty(
        residual, contribution, novel, attribution.EXPECTED_FEATURE_NAMES, 2.0 / 3.0
    )
    if not np.array_equal(category, [[1, 5, 6]]):
        raise AssertionError(f"classification self-test failed: {category}")
    print("self-test passed")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    validate_args(args)
    mapping.configure_matplotlib()

    paths = attribution.discover_components(
        args.input_dir, args.scenarios, args.periods, missing_ok=args.allow_missing
    )
    results = [
        analyse(path, args.threshold, args.dominance_fraction, args.tile_rows)
        for path in paths
    ]
    first = results[0].header
    for result in results[1:]:
        common.validate_same_grid(
            (first.latitude, first.longitude, str(first.path)),
            (result.header.latitude, result.header.longitude, str(result.path)),
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for result in results for row in result.rows]
    csv_path = args.output_dir / "novelty_index_summary.csv"
    atlas_path = args.output_dir / "novelty_index_maps.png"
    graph_path = args.output_dir / "novelty_index_composition.png"
    table_path = args.output_dir / "novelty_index_table.png"
    atomic_write_csv(csv_path, rows)
    draw_atlas(results, atlas_path, args.dpi, args.threshold)
    draw_composition(results, graph_path, args.dpi)
    draw_table(results, table_path, args.dpi)
    for path in (atlas_path, graph_path, table_path, csv_path):
        print(f"  {path}")


if __name__ == "__main__":
    main()
