
"""Supplementary Figure S28 — novel climate area under alternative definitions, models, grids."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARTICLE_DIR = Path(__file__).resolve().parent
CLIMATE_WD = Path(__file__).resolve().parents[1]

import figure_pdf

SCENARIO_KEYS = ("ssp126", "ssp245", "ssp370")
SCENARIOS = ("SSP1-2.6", "SSP2-4.5", "SSP3-7.0")
COLORS = ("#0072B2", "#E69F00", "#009E73")
MARKERS = ("o", "s", "^")


def read_rows() -> list[tuple[str, str, tuple[float, float, float]]]:
    definitions: dict[str, dict[str, float]] = {}
    with open(CLIMATE_WD / "agreement/tables/novel_area_summary.csv") as handle:
        for row in csv.DictReader(handle):
            definitions.setdefault(row["definition"], {})[row["scenario"]] = float(
                row["novel_area_percent"]
            )

    models: dict[str, dict[str, float]] = {}
    with open(CLIMATE_WD / "agreement/tables/model_novel_area.csv") as handle:
        for row in csv.DictReader(handle):
            models.setdefault(row["model"], {})[row["scenario"]] = float(
                row["novel_area_percent"]
            )

    resolutions: dict[str, dict[str, float]] = {}
    with open(CLIMATE_WD / "statistics/graphs/tables/resolution_stats.csv") as handle:
        for row in csv.DictReader(handle):
            resolutions.setdefault(row["resolution"], {})[row["scenario"]] = float(
                row["novel_area_percent"]
            )

    def triple(source: dict[str, float]) -> tuple[float, float, float]:
        return tuple(round(source[key], 2) for key in SCENARIO_KEYS)

    rows: list[tuple[str, str, tuple[float, float, float]]] = [
        ("Ensemble σ > 2 at 0.5° (main)", "main", triple(definitions["consensus"])),
    ]
    for model in ("GFDL-ESM4", "MIROC6", "MPI-ESM1-2-HR", "MRI-ESM2-0"):
        rows.append((model, "model", triple(models[model])))
    rows += [
        ("Model-mean sigma", "definition", triple(definitions["model_mean"])),
        ("All four models", "definition", triple(definitions["all_models"])),
        ("Majority of models", "definition", triple(definitions["majority"])),
        ("Any single model", "definition", triple(definitions["any_model"])),
        ("Ensemble at 1.0°", "resolution", triple(resolutions["1°"])),
        ("Ensemble at 2.0°", "resolution", triple(resolutions["2°"])),
    ]
    return rows


def main() -> None:
    rows = read_rows()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "figure.dpi": 100,
            "savefig.facecolor": "white",
        }
    )
    figure, axis = plt.subplots(figsize=(6.8, 4.6))

    positions = []
    y = 0.0
    previous_group = None
    for label, group, _ in rows:
        if previous_group is not None and group != previous_group:
            y -= 0.55
        positions.append(y)
        y -= 1.0
        previous_group = group

    for (label, group, values), position in zip(rows, positions):
        axis.plot(
            [min(values), max(values)],
            [position, position],
            color="#cccccc",
            linewidth=1.0,
            zorder=1,
        )
    for scenario, color, marker in zip(SCENARIOS, COLORS, MARKERS):
        index = SCENARIOS.index(scenario)
        axis.scatter(
            [values[index] for _, _, values in rows],
            positions,
            s=34,
            color=color,
            marker=marker,
            label=scenario,
            zorder=3,
            edgecolors="white",
            linewidths=0.6,
        )

    for index, color in enumerate(COLORS):
        axis.axvline(
            rows[0][2][index], color=color, linewidth=0.8, alpha=0.35, zorder=0
        )

    axis.set_yticks(positions)
    axis.set_yticklabels([label for label, _, _ in rows])
    axis.set_xlabel("novel climate area (% of searched land, 2071–2100)")
    axis.set_xlim(0, 40)
    axis.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(loc="upper right", frameon=False, fontsize=9, borderaxespad=0.2)

    group_labels = {"model": "individual\nmodels", "definition": "ensemble\ndefinitions",
                    "resolution": "coarser\ngrids"}
    seen = set()
    for (label, group, _), position in zip(rows, positions):
        if group in group_labels and group not in seen:
            seen.add(group)
            rows_in_group = [
                p for (l, g, v), p in zip(rows, positions) if g == group
            ]
            axis.text(
                40.8,
                sum(rows_in_group) / len(rows_in_group),
                group_labels[group],
                fontsize=7.5,
                color="#666666",
                va="center",
                ha="left",
            )

    figure.tight_layout()
    destination = ARTICLE_DIR / "figS28_novel_area_robustness.png"
    figure.savefig(destination, dpi=400, bbox_inches="tight")
    figure_pdf.save_pdf(figure, destination.with_suffix(".pdf"))
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
