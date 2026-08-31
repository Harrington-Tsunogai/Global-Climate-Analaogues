
"""Figures for the agreement suite: novelty, its vote, and model spread."""

from __future__ import annotations

import argparse
import csv
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import agreement_common as common
from agreement_common import mapping


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=common.DATA_DIR)
    parser.add_argument("--table-dir", type=Path, default=common.TABLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=common.GRAPH_DIR)
    parser.add_argument("--dpi", type=int, default=250)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def configure() -> None:
    plt.rcParams.update({
        "figure.facecolor": common.SURFACE,
        "axes.facecolor": common.SURFACE,
        "savefig.facecolor": common.SURFACE,
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": common.INK,
        "axes.labelcolor": common.INK_SECONDARY,
        "xtick.labelcolor": common.INK_SECONDARY,
        "ytick.labelcolor": common.INK_SECONDARY,
        "legend.frameon": False,
    })


def save(figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    if path.suffix == ".png":
        figure.savefig(path.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"  wrote {path}")


def read_agreement(path: Path) -> dict:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        entry = {
            "latitude": np.asarray(source["lat"][:], dtype=np.float64),
            "longitude": np.asarray(source["lon"][:], dtype=np.float64),
            "category": np.asarray(source["category"][:], dtype=np.int8),
            "vote": np.asarray(source["models_novel_count"][:], dtype=np.int16),
            "iqr": np.asarray(source["model_sigma_iqr"][:], dtype=np.float64),
            "scenario": str(source.scenario),
            "period": common.period_filename(str(source.period)),
            "threshold": float(source.threshold_sigma),
            "model_count": len(source.dimensions["model"]),
        }
    scenario_name = mapping.SCENARIO_LABELS.get(
        entry["scenario"], entry["scenario"].upper())
    entry["label"] = f"{scenario_name} {common.period_label(entry['period'])}"
    entry["searched"] = entry["category"] > 0
    entry["area"] = mapping.area_weights(entry["latitude"], entry["longitude"])
    return entry


def discover(data_dir: Path) -> list[dict]:
    paths = sorted(data_dir.glob("agreement_*.nc"))
    if not paths:
        raise SystemExit(f"no agreement products found in {data_dir}; "
                         "run d1_compute_agreement.py first")
    return [read_agreement(path) for path in paths]


def read_table(path: Path) -> list[dict]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


def panel_grid(figure_title: str, subtitle: str, count: int):


    del figure_title, subtitle
    rows, columns = mapping.grid_shape(count, columns=2 if count > 1 else 1)
    height = 3.0 * rows + 0.6
    figure = plt.figure(figsize=(6.7 * columns, height))
    grid = figure.add_gridspec(rows, columns, hspace=0.14, wspace=0.04)
    figure.subplots_adjust(top=(height - 0.25) / height)
    return figure, grid, rows, columns


def map_panel(figure, spec, entry):
    axes = mapping.make_map_axes(
        figure, spec, entry["latitude"],
        mapping.coordinate_steps(entry["latitude"], entry["longitude"])[0])
    mapping.add_graticule(axes)
    mapping.add_coastlines(axes)
    return axes


def figure_categories(entries, destination: Path, dpi: int) -> None:
    codes = sorted(common.CATEGORY_COLORS)
    cmap = ListedColormap([common.CATEGORY_COLORS[code] for code in codes])
    norm = BoundaryNorm(np.arange(codes[0] - 0.5, codes[-1] + 1.0), cmap.N)
    figure, grid, rows, columns = panel_grid(
        "Where the models back the novelty verdict, and where they contest it",
        "Consensus novelty (sigma of the ensemble-mean climate) against the "
        "per-model vote (each model's own sigma over the same threshold)",
        len(entries))
    for index, entry in enumerate(entries):
        axes = map_panel(figure, grid[index], entry)
        layer = np.where(entry["searched"], entry["category"], np.nan).astype(float)
        mapping.draw_scalar_layer(axes, entry["longitude"], entry["latitude"],
                                  layer, cmap, norm, zorder=2.0)
        axes.set_title(
            f"({chr(ord('a') + index)}) {entry['label']}",
            fontsize=9.5, loc="left", pad=4)
    for index in range(len(entries), rows * columns):
        figure.add_subplot(grid[index]).axis("off")
    handles = [Patch(facecolor=common.CATEGORY_COLORS[code], edgecolor="none",
                     label=common.CATEGORY_NAMES[code]) for code in codes]
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5,
                  bbox_to_anchor=(0.5, 0.02))
    figure.subplots_adjust(bottom=0.11)
    save(figure, destination, dpi)


def figure_vote(entries, destination: Path, dpi: int) -> None:
    model_count = max(entry["model_count"] for entry in entries)


    ylgnbu = plt.get_cmap("YlGnBu")
    steps = [ylgnbu(value) for value in np.linspace(0.0, 1.0, model_count + 1)]
    cmap = ListedColormap(steps)
    norm = BoundaryNorm(np.arange(-0.5, model_count + 1.0), cmap.N)
    figure, grid, rows, columns = panel_grid(
        "The vote behind the map: models calling each cell novel",
        "Count of models whose own sigma dissimilarity exceeds the threshold "
        "(darker = more models agree the cell is novel)",
        len(entries))
    image = None
    for index, entry in enumerate(entries):
        axes = map_panel(figure, grid[index], entry)
        layer = np.where(entry["vote"] >= 0, entry["vote"], np.nan).astype(float)
        image = mapping.draw_scalar_layer(
            axes, entry["longitude"], entry["latitude"], layer, cmap, norm,
            zorder=2.0)
        axes.set_title(
            f"({chr(ord('a') + index)}) {entry['label']}",
            fontsize=9.5, loc="left", pad=4)
    for index in range(len(entries), rows * columns):
        figure.add_subplot(grid[index]).axis("off")


    bar = figure.colorbar(image, ax=figure.axes, orientation="horizontal",
                          fraction=0.03, pad=0.03, aspect=45, shrink=0.55,
                          ticks=range(model_count + 1))
    bar.ax.set_xlabel("models with own sigma above the threshold", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_visible(False)
    save(figure, destination, dpi)


def figure_iqr(entries, destination: Path, dpi: int) -> None:
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    steps = [common.BLUE_RAMP[int(round(i))] for i in
             np.linspace(0, len(common.BLUE_RAMP) - 1, len(edges) - 1)]
    cmap = ListedColormap(steps)
    cmap.set_over(common.BLUE_RAMP[-1])
    norm = BoundaryNorm(edges, cmap.N)
    figure, grid, rows, columns = panel_grid(
        "How much the models disagree about the sigma itself",
        "Inter-quartile range of the per-model sigma dissimilarity at the "
        "selected analogue (darker = models spread more)",
        len(entries))
    image = None
    for index, entry in enumerate(entries):
        axes = map_panel(figure, grid[index], entry)
        image = mapping.draw_scalar_layer(
            axes, entry["longitude"], entry["latitude"], entry["iqr"],
            cmap, norm, zorder=2.0)
        axes.set_title(
            f"({chr(ord('a') + index)}) {entry['label']}",
            fontsize=9.5, loc="left", pad=4)
    for index in range(len(entries), rows * columns):
        figure.add_subplot(grid[index]).axis("off")
    bar = figure.colorbar(image, ax=figure.axes, fraction=0.025, pad=0.02,
                          extend="max")
    bar.set_label("model_sigma inter-quartile range (sigma)", fontsize=9)
    bar.outline.set_visible(False)
    figure.subplots_adjust(bottom=0.06)
    save(figure, destination, dpi)


def figure_summary(summary_rows, model_rows, destination: Path, dpi: int,
                   threshold: float) -> None:
    products: dict[tuple[str, str], dict] = defaultdict(dict)
    for row in summary_rows:
        products[(row["scenario"], row["period"])][row["definition"]] = float(
            row["novel_area_percent"])
    model_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in model_rows:
        model_values[(row["scenario"], row["period"])].append(
            float(row["novel_area_percent"]))
    keys = sorted(products)
    labels = [
        f"{mapping.SCENARIO_LABELS.get(scenario, scenario.upper())} {period}"
        for scenario, period in keys
    ]

    figure, axes = plt.subplots(figsize=(9.2, 0.62 * len(keys) + 2.4))
    positions = np.arange(len(keys))
    axes.barh(positions,
              [products[key]["consensus"] for key in keys],
              height=0.55, color="#2a78d6", zorder=2,
              label="ensemble sigma (published definition)")
    for position, key in zip(positions, keys):
        values = model_values[key]
        axes.scatter(values, np.full(len(values), position), s=42,
                     facecolor="#eb6834", edgecolor=common.SURFACE,
                     linewidths=0.8, zorder=4,
                     label="one dot per model (own sigma)"
                     if position == 0 else None)
        axes.plot([products[key]["model_mean"]] * 2,
                  [position - 0.33, position + 0.33], color=common.INK,
                  linewidth=1.6, zorder=5,
                  label="model-mean sigma (upper bound)"
                  if position == 0 else None)
    axes.set_yticks(positions, labels, fontsize=9)
    axes.invert_yaxis()
    axes.set_xlabel(f"novel area at {threshold:g} sigma "
                    "(% of searched land)")
    axes.grid(axis="x", color="#e1e0d9", zorder=0)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(length=0)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
                fontsize=8.5, columnspacing=1.4, handlelength=1.4)
    save(figure, destination, dpi)


def figure_sweep(sweep_rows, destination: Path, dpi: int,
                 threshold: float) -> None:
    products: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in sweep_rows:
        products[(row["scenario"], row["period"])].append(row)
    keys = sorted(products)
    rows_, columns = mapping.grid_shape(len(keys), columns=2 if len(keys) > 1 else 1)
    figure, axes_grid = plt.subplots(
        rows_, columns, figsize=(5.4 * columns, 3.4 * rows_),
        squeeze=False, sharex=True, sharey=True)
    for index, key in enumerate(keys):
        axes = axes_grid[index // columns][index % columns]
        rows = sorted(products[key], key=lambda row: float(row["threshold"]))
        x = [float(row["threshold"]) for row in rows]
        axes.fill_between(
            x, [float(row["least_sensitive_model"]) for row in rows],
            [float(row["most_sensitive_model"]) for row in rows],
            color="#cde2fb", zorder=1, label="across-model range")
        axes.plot(x, [float(row["consensus"]) for row in rows],
                  color="#2a78d6", linewidth=2.0, zorder=4, label="ensemble sigma")
        axes.plot(x, [float(row["majority_vote"]) for row in rows],
                  color="#2a78d6", linewidth=1.4, linestyle=(0, (4, 2)),
                  zorder=3, label="majority of models")
        axes.plot(x, [float(row["model_mean"]) for row in rows],
                  color="#eb6834", linewidth=1.6, zorder=3,
                  label="model-mean sigma")
        axes.axvline(threshold, color="#c3c2b7", linewidth=1.1,
                     linestyle=(0, (2, 2)), zorder=2)
        axes.set_title(
            f"{mapping.SCENARIO_LABELS.get(key[0], key[0].upper())} {key[1]}",
            fontsize=10, loc="left")
        axes.grid(color="#e1e0d9", zorder=0)
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
    for index in range(len(keys), rows_ * columns):
        axes_grid[index // columns][index % columns].axis("off")
    for column in range(columns):
        axes_grid[-1][column].set_xlabel("sigma threshold")
    for row_index in range(rows_):
        axes_grid[row_index][0].set_ylabel("novel area (% searched land)")
    handles, labels = axes_grid[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5,
                  bbox_to_anchor=(0.5, -0.015))
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, destination, dpi)


def render_all(data_dir: Path, table_dir: Path, output_dir: Path,
               dpi: int) -> None:
    configure()
    entries = discover(data_dir)
    threshold = entries[0]["threshold"]
    figure_categories(entries, output_dir / "f1_agreement_categories.png", dpi)
    figure_vote(entries, output_dir / "f2_models_novel_count.png", dpi)
    figure_iqr(entries, output_dir / "f3_model_sigma_iqr.png", dpi)
    figure_summary(read_table(table_dir / "novel_area_summary.csv"),
                   read_table(table_dir / "model_novel_area.csv"),
                   output_dir / "f4_novel_area_summary.png", dpi, threshold)
    figure_sweep(read_table(table_dir / "threshold_sweep.csv"),
                 output_dir / "f5_threshold_sweep.png", dpi, threshold)


def self_test() -> None:
    import d1_compute_agreement as d1

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for scenario in ("ssp126", "ssp245"):
            common.write_synthetic_product(
                root / f"analogues_{scenario}_2071.2100.nc",
                scenario=scenario, period="2071-2100",
                seed=hash(scenario) % 1000)
        arguments = argparse.Namespace(
            threshold=2.0, robust_fraction=common.ROBUST_FRACTION,
            minority_fraction=common.MINORITY_FRACTION,
            output_dir=root / "data", table_dir=root / "tables",
            overwrite=True)
        d1.process(sorted(root.glob("analogues_*.nc")), arguments)
        render_all(root / "data", root / "tables", root / "graphs", dpi=110)
        for name in ("f1_agreement_categories", "f2_models_novel_count",
                     "f3_model_sigma_iqr", "f4_novel_area_summary",
                     "f5_threshold_sweep"):
            assert (root / "graphs" / f"{name}.png").is_file(), name
    print("self-test passed")


def main() -> None:
    arguments = parse_arguments()
    if arguments.self_test:
        self_test()
        return
    render_all(arguments.data_dir, arguments.table_dir, arguments.output_dir,
               arguments.dpi)


if __name__ == "__main__":
    main()
