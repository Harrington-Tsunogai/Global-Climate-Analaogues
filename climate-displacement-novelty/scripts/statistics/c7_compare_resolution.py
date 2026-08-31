
"""Compare the analogue search across grid resolutions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping


FIELDS = (
    "scenario",
    "period",
    "resolution",
    "land_cells",
    "land_area_km2",
    "analogue_area_km2",
    "novel_area_percent",
    "self_analogue_percent",
    "mean_km",
    "q1_km",
    "median_km",
    "q3_km",
    "p90_km",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    analogues = script_dir.parent / "analogues" / "data"
    parser.add_argument(
        "--native-dir",
        type=Path,
        default=analogues / "analogues_wasserstein",
        help="Analogue products on the pipeline's 0.5 degree working grid",
    )
    parser.add_argument(
        "--regridded-root",
        type=Path,
        default=analogues,
        help="Parent of the regridded_<res>deg trees",
    )
    parser.add_argument(
        "--resolutions",
        type=float,
        nargs="+",
        default=[1.0, 2.0],
        help="Coarse resolutions to include alongside the native grid",
    )
    parser.add_argument("--scenarios", nargs="+", default=["ssp126", "ssp245", "ssp370"])
    parser.add_argument(
        "--periods", nargs="+", default=["2071.2100"]
    )
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument(
        "--threshold-variable",
        default="sigma_dissimilarity",
        choices=("sigma_dissimilarity", "wasserstein_distance"),
    )
    parser.add_argument(
        "--graph-dir", type=Path, default=script_dir / "graphs" / "resolution"
    )
    parser.add_argument(
        "--table-dir", type=Path, default=script_dir / "graphs" / "tables"
    )
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def resolution_directories(args: argparse.Namespace) -> dict[str, Path]:
    directories = {mapping.resolution_label(0.5): args.native_dir}
    for resolution in args.resolutions:
        directories[mapping.resolution_label(resolution)] = (
            args.regridded_root
            / f"regridded_{resolution:.1f}deg"
            / "analogues_wasserstein"
        )
    return directories


def statistics(path: Path, args: argparse.Namespace) -> dict:
    product = mapping.read_analogues(path, args.threshold_variable)
    areas = mapping.area_weights(product.latitude, product.longitude)

    searched = (
        ~np.isnan(product.dissimilarity)
        & np.isfinite(product.analogue_lat)
        & np.isfinite(product.analogue_lon)
    )
    within = searched & (product.dissimilarity <= args.threshold)
    novel = searched & ~within

    distance = product.distance_km()
    usable = within & np.isfinite(distance)
    values, weights = distance[usable], areas[usable]
    total = weights.sum()

    land_area = float(areas[searched].sum())
    return {
        "scenario": product.scenario,
        "period": product.period,
        "land_cells": int(searched.sum()),
        "land_area_km2": round(land_area, 1),
        "analogue_area_km2": round(float(areas[within].sum()), 1),
        "novel_area_percent": round(100.0 * float(areas[novel].sum()) / land_area, 3),


        "self_analogue_percent": round(
            100.0 * float(weights[values < 1.0e-6].sum()) / float(areas[within].sum()), 3
        )
        if total
        else np.nan,
        "mean_km": round(float((values * weights).sum() / total), 2) if total else np.nan,
        "q1_km": round(float(mapping.weighted_quantile(values, weights, 0.25)), 2),
        "median_km": round(float(mapping.weighted_quantile(values, weights, 0.5)), 2),
        "q3_km": round(float(mapping.weighted_quantile(values, weights, 0.75)), 2),
        "p90_km": round(float(mapping.weighted_quantile(values, weights, 0.90)), 2),
        "_values": values,
        "_weights": weights,
    }


def collect(args: argparse.Namespace) -> list[dict]:
    rows = []
    for label, directory in resolution_directories(args).items():
        for scenario in args.scenarios:
            for period in args.periods:
                path = directory / f"analogues_{scenario}_{period}.nc"
                if not path.is_file():
                    print(f"  missing, skipped: {path}")
                    continue
                row = statistics(path, args)
                row["resolution"] = label
                rows.append(row)
                print(
                    f"  {label:>6} {scenario} {period}: "
                    f"median {row['median_km']:.0f} km, "
                    f"novel {row['novel_area_percent']:.2f}%"
                )
    if not rows:
        raise SystemExit("no analogue products found for any requested resolution")
    return rows


def write_csv(rows: list[dict], destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in FIELDS})
    return destination


def box_statistics(row: dict) -> dict:
    values, weights = row["_values"], row["_weights"]
    q1 = mapping.weighted_quantile(values, weights, 0.25)
    median = mapping.weighted_quantile(values, weights, 0.5)
    q3 = mapping.weighted_quantile(values, weights, 0.75)
    spread = q3 - q1
    return {
        "mean": float((values * weights).sum() / weights.sum()),
        "med": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "whislo": float(max(values.min(), q1 - 1.5 * spread)),
        "whishi": float(min(values.max(), q3 + 1.5 * spread)),
        "fliers": [],
    }


def plot(rows: list[dict], args: argparse.Namespace) -> Path:
    import matplotlib.pyplot as plt

    threshold_name = (
        "sigma" if args.threshold_variable == "sigma_dissimilarity" else "D"
    )
    labels = [
        label
        for label in resolution_directories(args)
        if any(row["resolution"] == label for row in rows)
    ]
    groups = sorted({(row["scenario"], row["period"]) for row in rows})
    positions = np.arange(len(groups))
    width = 0.8 / max(len(labels), 1)

    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(1.9 * len(groups) + 3.0, 7.0), sharex=True
    )

    for index, label in enumerate(labels):
        offset = (index - (len(labels) - 1) / 2.0) * width
        color = mapping.RESOLUTION_COLORS.get(
            label, mapping.OKABE_ITO[index % len(mapping.OKABE_ITO)]
        )
        summaries, centres, novel = [], [], []
        for group_index, (scenario, period) in enumerate(groups):


            match = [
                row
                for row in rows
                if row["resolution"] == label
                and row["scenario"] == scenario
                and row["period"] == period
            ]
            if not match:
                continue
            summaries.append(box_statistics(match[0]))
            centres.append(positions[group_index] + offset)
            novel.append((positions[group_index] + offset, match[0]["novel_area_percent"]))

        if summaries:
            boxes = top.bxp(
                summaries,
                positions=centres,
                widths=width * 0.85,
                showfliers=False,
                showmeans=True,
                patch_artist=True,
                boxprops=dict(linewidth=0.8),
                whiskerprops=dict(linewidth=0.8),
                capprops=dict(linewidth=0.8),
                medianprops=dict(linewidth=1.4, color="#1a1a1a"),
                meanprops=dict(
                    marker="o",
                    markersize=3.5,
                    markerfacecolor="white",
                    markeredgecolor="#1a1a1a",
                    markeredgewidth=0.8,
                ),
            )
            for patch in boxes["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.75)
                patch.set_edgecolor("#333333")
            boxes["boxes"][0].set_label(label)
        if novel:
            bottom.bar(
                [item[0] for item in novel],
                [item[1] for item in novel],
                width=width * 0.85,
                color=color,
                edgecolor="#333333",
                linewidth=0.5,
                label=label,
            )


    top.set_yscale("symlog", linthresh=10.0, linscale=0.3)
    top.set_ylim(bottom=0.0)
    top.set_ylabel("Analogue distance (km)")
    top.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    top.set_axisbelow(True)
    top.legend(title="Grid", fontsize=8, title_fontsize=8, ncol=len(labels))
    top.set_title(
        "Area-weighted analogue distance where an analogue exists "
        f"within {args.threshold:g} {threshold_name}",
        fontsize=10,
    )

    bottom.set_ylabel("Land area with no analogue (%)")
    bottom.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    bottom.set_axisbelow(True)
    bottom.set_xticks(positions)
    bottom.set_xticklabels(
        [
            f"{mapping.SCENARIO_LABELS.get(scenario, scenario)}\n{period}"
            for scenario, period in groups
        ]
    )
    bottom.set_title(
        f"Land area above {args.threshold:g} {threshold_name}", fontsize=10
    )

    for letter, axis in zip("ab", (top, bottom)):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.text(
            -0.06,
            1.02,
            f"({letter})",
            transform=axis.transAxes,
            fontsize=11,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    figure.text(
        0.5,
        0.005,
        "Boxes are area-weighted quartiles with the area-weighted mean marked; "
        "whiskers reach 1.5 IQR; the distance axis is linear below 10 km so that "
        "self-analogue cells at 0 km remain visible.",
        ha="center",
        fontsize=7,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 1))

    destination = args.graph_dir / "resolution_comparison.png"
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    rows = collect(args)
    print(f"  {write_csv(rows, args.table_dir / 'resolution_stats.csv')}")
    print(f"  {plot(rows, args)}")


if __name__ == "__main__":
    main()
