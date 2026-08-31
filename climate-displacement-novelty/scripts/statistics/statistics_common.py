
"""Shared readers and statistics for the Climate_ERA5_Analogues figure scripts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import mapping


SCENARIOS = ("ssp126", "ssp245", "ssp370")
PERIODS = ("2071.2100",)
METRIC_CHOICES = ("sigma_dissimilarity", "wasserstein_distance")


def script_directory() -> Path:
    return Path(__file__).resolve().parent


def analogue_directory() -> Path:
    return script_directory().parent / "analogues" / "data" / "analogues_wasserstein"


def analogue_data_directory() -> Path:
    return script_directory().parent / "analogues" / "data"


def scenario_label(scenario: str) -> str:
    return mapping.SCENARIO_LABELS.get(scenario, scenario.upper())


def period_filename(value: str) -> str:
    return value.replace("-", ".")


def period_label(value: str) -> str:
    return value.replace(".", "-")


def product_path(directory: Path, scenario: str, period: str) -> Path:
    return directory / f"analogues_{scenario}_{period_filename(period)}.nc"


def discover_products(
    directory: Path, scenarios: list[str], periods: list[str], *, missing_ok: bool = True
) -> list[Path]:
    paths = []
    for scenario in scenarios:
        for period in periods:
            path = product_path(directory, scenario, period)
            if path.is_file():
                paths.append(path)
            elif missing_ok:
                print(f"  missing, skipped: {path}")
            else:
                raise SystemExit(f"required analogue product not found: {path}")
    if not paths:
        raise SystemExit(f"no analogue products found in {directory}")
    return paths


def metric_label(variable: str) -> str:
    if variable == "sigma_dissimilarity":
        return "Minimum climate dissimilarity (sigma)"
    return "Minimum Wasserstein distance"


def short_metric_label(variable: str) -> str:
    return "sigma" if variable == "sigma_dissimilarity" else "D"


@dataclass
class Masks:
    searched: np.ndarray
    within: np.ndarray
    novel: np.ndarray


def product_masks(product: mapping.AnalogueProduct, threshold: float) -> Masks:
    searched = (
        np.isfinite(product.dissimilarity)
        & np.isfinite(product.analogue_lat)
        & np.isfinite(product.analogue_lon)
    )
    within = searched & (product.dissimilarity <= threshold)
    return Masks(searched=searched, within=within, novel=searched & ~within)


def weighted_summary(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    if values.size == 0:
        return {name: np.nan for name in ("mean", "q1", "median", "q3", "p90")}
    return {
        "mean": float(np.average(values, weights=weights)),
        "q1": float(mapping.weighted_quantile(values, weights, 0.25)),
        "median": float(mapping.weighted_quantile(values, weights, 0.50)),
        "q3": float(mapping.weighted_quantile(values, weights, 0.75)),
        "p90": float(mapping.weighted_quantile(values, weights, 0.90)),
    }


def weighted_box(values: np.ndarray, weights: np.ndarray) -> dict[str, float | list]:
    summary = weighted_summary(values, weights)
    spread = summary["q3"] - summary["q1"]
    return {
        "mean": summary["mean"],
        "med": summary["median"],
        "q1": summary["q1"],
        "q3": summary["q3"],
        "whislo": float(max(np.nanmin(values), summary["q1"] - 1.5 * spread)),
        "whishi": float(min(np.nanmax(values), summary["q3"] + 1.5 * spread)),
        "fliers": [],
    }


def weighted_kde(values: np.ndarray, weights: np.ndarray, grid: np.ndarray) -> np.ndarray:
    from scipy.stats import gaussian_kde

    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    if values.size < 2 or np.ptp(values) <= np.finfo(float).eps:
        return np.full_like(grid, np.nan, dtype=np.float64)
    return gaussian_kde(values, weights=weights, bw_method="scott")(grid)


def write_rows(path: Path, rows: list[dict], fields: tuple[str, ...]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
    return path


def nearest_index(coordinates: np.ndarray, value: float, *, cyclic: bool = False) -> int:
    coordinates = np.asarray(coordinates, dtype=np.float64)
    difference = mapping.wrap180(coordinates - value) if cyclic else coordinates - value
    return int(np.argmin(np.abs(difference)))


def coordinate_grid(latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(latitude, longitude, indexing="ij")


def physical_precipitation(pr_ln: np.ndarray) -> np.ndarray:
    return np.expm1(np.asarray(pr_ln, dtype=np.float64))


def month_lengths(period: str) -> np.ndarray:
    import calendar

    start, end = map(int, period_filename(period).split("."))
    counts = np.zeros(12, dtype=np.float64)
    for year in range(start, end + 1):
        counts += [calendar.monthrange(year, month)[1] for month in range(1, 13)]
    return counts / (end - start + 1)


def threshold_field(threshold: float) -> str:
    return f"percent_above_{threshold:g}"


def draw_threshold_table(
    rows: list[dict],
    row_label,
    thresholds: list[float],
    destination,
    title: str,
    dpi: int,
    unit: str = "sigma",
):
    import matplotlib.pyplot as plt

    column_labels = ["Area\n(10$^6$ km$^2$)", "Mean", "Median"] + [
        f"% area\n> {threshold:g} {unit}" for threshold in thresholds
    ]
    row_labels = [row_label(row) for row in rows]
    cells = [
        [
            f"{row['area_km2'] / 1.0e6:.2f}",
            f"{row['mean_dissimilarity']:.2f}",
            f"{row['median_dissimilarity']:.2f}",
        ]
        + [f"{row[threshold_field(t)]:.2f}" for t in thresholds]
        for row in rows
    ]
    figure, axes = plt.subplots(figsize=(9.8, 0.42 * len(rows) + 2.0))
    axes.axis("off")
    table = axes.table(
        cellText=cells, rowLabels=row_labels, colLabels=column_labels,
        cellLoc="center", rowLoc="right", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.5)
    for column in range(len(column_labels)):
        table[(0, column)].set_facecolor("#666666")
        table[(0, column)].set_text_props(color="white", weight="bold")
    axes.set_title(title, fontweight="bold", pad=12)
    mapping.save_figure(figure, destination, dpi)
    plt.close(figure)
    return destination


def validate_same_grid(*items: tuple[np.ndarray, np.ndarray, str]) -> None:
    base_lat, base_lon, base_name = items[0]
    for latitude, longitude, name in items[1:]:
        if not np.array_equal(base_lat, latitude) or not np.array_equal(base_lon, longitude):
            raise ValueError(f"grid mismatch between {base_name} and {name}")
