
"""Area-weighted analogue-distance and novel-climate summaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common


FIELDS = (
    "scenario", "period", "land_cells", "land_area_km2", "within_threshold_area_km2",
    "novel_area_km2", "novel_area_percent", "median_wd", "mean_distance_km",
    "q1_distance_km", "median_distance_km", "q3_distance_km", "p90_distance_km",
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--threshold-variable", choices=common.METRIC_CHOICES, default="sigma_dissimilarity")
    parser.add_argument("--output-dir", type=Path, default=script_dir / "graphs" / "summary")
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def collect(args: argparse.Namespace) -> list[dict]:
    rows = []
    for path in common.discover_products(args.input_dir, args.scenarios, args.periods):
        product = mapping.read_analogues(path, args.threshold_variable)
        masks = common.product_masks(product, args.threshold)
        areas = mapping.area_weights(product.latitude, product.longitude)
        distances = product.distance_km()
        usable = masks.within & np.isfinite(distances)
        summary = common.weighted_summary(distances[usable], areas[usable])
        land_area = float(areas[masks.searched].sum())
        novel_area = float(areas[masks.novel].sum())
        wasserstein = mapping.read_analogues(path, "wasserstein_distance").dissimilarity
        wd_cells = masks.searched & np.isfinite(wasserstein)
        row = {
            "scenario": product.scenario, "period": product.period,
            "land_cells": int(masks.searched.sum()), "land_area_km2": round(land_area, 1),
            "within_threshold_area_km2": round(float(areas[masks.within].sum()), 1),
            "novel_area_km2": round(novel_area, 1),
            "novel_area_percent": round(100.0 * novel_area / land_area, 3),
            "median_wd": round(float(mapping.weighted_quantile(
                wasserstein[wd_cells], areas[wd_cells], 0.5)), 2),
            **{f"{name}_distance_km": round(value, 2) for name, value in summary.items()},
            "_distance": distances[usable], "_weights": areas[usable],
        }
        rows.append(row)
        print(f"  {product.label}: median {summary['median']:.0f} km; novel {row['novel_area_percent']:.2f}%")
    return rows


def plot(rows: list[dict], args: argparse.Namespace) -> Path:
    import matplotlib.pyplot as plt

    scenarios = [item for item in args.scenarios if any(r["scenario"] == item for r in rows)]
    periods = [common.period_filename(item) for item in args.periods]
    positions = np.arange(len(scenarios), dtype=float)
    width = 0.8 / max(len(periods), 1)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 7.0), sharex=True)
    for period_index, period in enumerate(periods):
        offset = (period_index - (len(periods) - 1) / 2.0) * width
        for scenario_index, scenario in enumerate(scenarios):


            match = next((r for r in rows if r["scenario"] == scenario
                          and common.period_filename(r["period"]) == period), None)
            if match is None:
                continue
            color = mapping.OKABE_ITO[scenario_index % len(mapping.OKABE_ITO)]
            box = top.bxp(
                [common.weighted_box(match["_distance"], match["_weights"])],
                positions=[positions[scenario_index] + offset], widths=width * 0.85,
                showmeans=True, showfliers=False, patch_artist=True,
                medianprops={"color": "#111111", "linewidth": 1.3},
                meanprops={"marker": "o", "markersize": 3.5, "markerfacecolor": "white", "markeredgecolor": "#111111"},
            )
            box["boxes"][0].set(facecolor=color, alpha=0.45 + 0.35 * period_index, edgecolor="#333333")
            bottom.bar(
                positions[scenario_index] + offset, match["novel_area_percent"], width=width * 0.85,
                color=color, alpha=0.45 + 0.35 * period_index, edgecolor="#333333", linewidth=0.5,
                label=common.period_label(period) if scenario_index == 0 else None,
            )
    top.set_ylabel("Analogue distance (km)")
    top.set_yscale("symlog", linthresh=10.0, linscale=0.3)
    top.set_ylim(bottom=0)
    bottom.set_ylabel("Land area without analogue (%)")
    bottom.set_xticks(positions, [common.scenario_label(item) for item in scenarios])
    if len(periods) > 1:
        bottom.legend(title="Period", ncol=len(periods))
    for letter, axis in zip("ab", (top, bottom)):
        axis.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        mapping.panel_label(axis, f"({letter})")
    figure.tight_layout()
    destination = args.output_dir / "analogue_distance_and_novel_area.png"
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    rows = collect(args)
    output_rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in rows]
    print(f"  {common.write_rows(args.output_dir / 'analogue_summary.csv', output_rows, FIELDS)}")
    print(f"  {plot(rows, args)}")


if __name__ == "__main__":
    main()
