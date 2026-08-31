
"""Tabulate the analogue-displacement clusters for the article."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping


CLUSTER_FIELDS = (
    "scenario",
    "period",
    "resolution_deg",
    "cluster",
    "cells",
    "land_area_km2",
    "area_percent",
    "mean_distance_km",
    "median_distance_km",
    "maximum_distance_km",
    "centroid_displacement_km",
    "mean_sigma_dissimilarity",
    "focal_lat",
    "focal_lon",
    "analogue_lat",
    "analogue_lon",
)

SCENARIO_FIELDS = (
    "scenario",
    "period",
    "resolution_deg",
    "land_cells",
    "land_area_km2",
    "above_threshold_percent",
    "clustered_percent",
    "area_weighted_mean_distance_km",
    "area_weighted_median_distance_km",
    "area_weighted_q1_distance_km",
    "area_weighted_q3_distance_km",
    "threshold",
    "threshold_variable",
    "n_clusters",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--input-dir", type=Path, default=script_dir / "data" / "kmeans"
    )
    parser.add_argument("--files", nargs="+", type=Path)
    parser.add_argument(
        "--table-dir", type=Path, default=script_dir / "graphs" / "tables"
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Also write cluster_summary.md, ready to paste into a manuscript",
    )
    parser.add_argument("--decimals", type=int, default=2)
    return parser.parse_args()


def discover(args: argparse.Namespace) -> list[Path]:
    if args.files:
        paths = [path.resolve() for path in args.files]
    else:
        if not args.input_dir.is_dir():
            raise SystemExit(f"input directory not found: {args.input_dir}")
        paths = sorted(args.input_dir.glob("kmeans_*.nc"), key=mapping.sort_key)
    if not paths:
        raise SystemExit("no k-means files selected")
    return paths


def round_or_blank(value, decimals: int):
    if value is None or not np.isfinite(value):
        return ""
    return round(float(value), decimals)


def cluster_rows(product: mapping.KMeansProduct, decimals: int) -> list[dict]:
    latitude, longitude = product.latitude, product.longitude
    step, _ = mapping.coordinate_steps(latitude, longitude)
    areas = mapping.area_weights(latitude, longitude)
    summary = product.summary

    land = product.class_id >= 0
    land_area = float(areas[land].sum())

    rows = []
    for cluster_id in range(0, product.cluster_count + 1):
        selected = product.class_id == cluster_id
        if not np.any(selected):
            continue
        area = float(areas[selected].sum())
        focal_lat = summary["focal_lat"][cluster_id]
        focal_lon = summary["focal_lon"][cluster_id]
        analogue_lat = summary["analogue_lat"][cluster_id]
        analogue_lon = summary["analogue_lon"][cluster_id]
        centroid_shift = float(
            mapping.great_circle_km(focal_lat, focal_lon, analogue_lat, analogue_lon)
        )
        rows.append(
            {
                "scenario": product.scenario,
                "period": product.period,
                "resolution_deg": round(step, 3),
                "cluster": cluster_id,
                "cells": int(selected.sum()),
                "land_area_km2": round(area, 1),
                "area_percent": round_or_blank(100.0 * area / land_area, decimals),
                "mean_distance_km": round_or_blank(
                    summary["mean_distance_km"][cluster_id], decimals
                ),
                "median_distance_km": round_or_blank(
                    summary["median_distance_km"][cluster_id], decimals
                ),
                "maximum_distance_km": round_or_blank(
                    summary["maximum_distance_km"][cluster_id], decimals
                ),
                "centroid_displacement_km": round_or_blank(centroid_shift, decimals),
                "mean_sigma_dissimilarity": round_or_blank(
                    summary["mean_sigma_dissimilarity"][cluster_id], 3
                ),
                "focal_lat": round_or_blank(focal_lat, decimals),
                "focal_lon": round_or_blank(focal_lon, decimals),
                "analogue_lat": round_or_blank(analogue_lat, decimals),
                "analogue_lon": round_or_blank(analogue_lon, decimals),
            }
        )
    return rows


def scenario_row(product: mapping.KMeansProduct, decimals: int) -> dict:
    latitude, longitude = product.latitude, product.longitude
    step, _ = mapping.coordinate_steps(latitude, longitude)
    areas = mapping.area_weights(latitude, longitude)

    land = product.class_id >= 0
    above = product.class_id == 0
    clustered = product.class_id > 0
    land_area = float(areas[land].sum())

    distances = product.summary.get("_grid_distance_km")
    if distances is None:
        weighted = {name: np.nan for name in ("mean", "median", "q1", "q3")}
    else:
        usable = clustered & np.isfinite(distances)
        values = distances[usable]
        weights = areas[usable]
        total = weights.sum()
        weighted = {
            "mean": float((values * weights).sum() / total) if total > 0 else np.nan,
            "median": float(mapping.weighted_quantile(values, weights, 0.5)),
            "q1": float(mapping.weighted_quantile(values, weights, 0.25)),
            "q3": float(mapping.weighted_quantile(values, weights, 0.75)),
        }

    return {
        "scenario": product.scenario,
        "period": product.period,
        "resolution_deg": round(step, 3),
        "land_cells": int(land.sum()),
        "land_area_km2": round(land_area, 1),
        "above_threshold_percent": round_or_blank(
            100.0 * float(areas[above].sum()) / land_area, decimals
        ),
        "clustered_percent": round_or_blank(
            100.0 * float(areas[clustered].sum()) / land_area, decimals
        ),
        "area_weighted_mean_distance_km": round_or_blank(weighted["mean"], decimals),
        "area_weighted_median_distance_km": round_or_blank(weighted["median"], decimals),
        "area_weighted_q1_distance_km": round_or_blank(weighted["q1"], decimals),
        "area_weighted_q3_distance_km": round_or_blank(weighted["q3"], decimals),
        "threshold": product.threshold,
        "threshold_variable": product.threshold_variable,
        "n_clusters": product.cluster_count,
    }


def write_csv(path: Path, fields: tuple, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_markdown(path: Path, fields: tuple, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        handle.write("| " + " | ".join(fields) + " |\n")
        handle.write("|" + "|".join(["---"] * len(fields)) + "|\n")
        for row in rows:
            handle.write("| " + " | ".join(str(row[name]) for name in fields) + " |\n")
    return path


def main() -> None:
    args = parse_args()
    clusters, scenarios = [], []
    for path in discover(args):
        product = mapping.read_kmeans(path)
        clusters.extend(cluster_rows(product, args.decimals))
        scenarios.append(scenario_row(product, args.decimals))
        print(
            f"  {path.name}: {product.cluster_count} clusters, "
            f"{scenarios[-1]['above_threshold_percent']}% of land above "
            f"{product.threshold:g} sigma"
        )

    print(f"  {write_csv(args.table_dir / 'cluster_summary.csv', CLUSTER_FIELDS, clusters)}")
    print(
        f"  {write_csv(args.table_dir / 'scenario_summary.csv', SCENARIO_FIELDS, scenarios)}"
    )
    if args.markdown:
        print(
            f"  {write_markdown(args.table_dir / 'cluster_summary.md', CLUSTER_FIELDS, clusters)}"
        )
        print(
            f"  {write_markdown(args.table_dir / 'scenario_summary.md', SCENARIO_FIELDS, scenarios)}"
        )


if __name__ == "__main__":
    main()
