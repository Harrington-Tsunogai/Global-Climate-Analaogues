#!/usr/bin/env python3
"""
Grouped stacked‑bar graph of six novel‑climate categories (Tas/Pr × plus/variation/minus)
computed from dissimilarity vectors produced by **1.dissimilarity.py**.

"""

import os
import numpy as np
from netCDF4 import Dataset
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Base typography for this figure
BASE_FONTSIZE = 14
ANNOTATION_FONTSIZE = 10
LEGEND_FONTSIZE = 12

plt.rcParams.update({"font.size": BASE_FONTSIZE})

# ───────────────────────── helper: category assignment ─────────────────────────

def compute_category(vec: np.ndarray) -> int:
    """Return category code 0–5 given a 36‑component dissimilarity vector."""
    tas = vec[0:24]
    pr = vec[24:36]

    e_tas = np.sum(tas ** 2)
    e_pr = np.sum(pr ** 2)
    primary = 0 if e_tas >= e_pr else 1  # 0 = Tas, 1 = Pr
    monthly = tas if primary == 0 else pr
    e_tot = e_tas if primary == 0 else e_pr

    e_pos = np.sum(monthly[monthly > 0] ** 2)
    e_neg = np.sum(monthly[monthly < 0] ** 2)

    if e_pos > (2.0 / 3.0) * e_tot:
        sign = 0  # plus
    elif e_neg > (2.0 / 3.0) * e_tot:
        sign = 2  # minus
    else:
        sign = 1  # variation

    return primary * 3 + sign  # integer 0‑5


# Category labels (not used in plotting but handy for debugging)
CATEGORY_LABELS = [
    "Warmer",
    "Thermoseasonal",
    "Cooler",
    "Wetter",
    "Pluviseasonal",
    "Drier",
]

# ───────────────────────── parameters ─────────────────────────

THRESHOLD = 8.8  # total_dissimilarity threshold

# ───────────────────────── counting helper ─────────────────────────

def get_counts(scenario: str, period: str):
    """Return (total_valid_area, counts[6], percentages[6]) for one scenario+period."""

    nc_path = f"data/dissim_vectors_{scenario}_{period}.nc"
    if not os.path.exists(nc_path):
        print(f"[WARN] {nc_path} not found – skipping.")
        return None

    with Dataset(nc_path) as ds:
        lat = ds.variables["lat"][:]
        lon = ds.variables["lon"][:]
        vec = ds.variables["dissimilarity_vector"][:]  # (lat, lon, 36)
        total = ds.variables["total_dissimilarity"][:]  # (lat, lon)

    # Make latitude ascending for cosine‑lat weights
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        vec = vec[::-1, :, :]
        total = total[::-1, :]

    area_lat = np.cos(np.deg2rad(lat))  # (nlat,)
    area_grid = area_lat[:, None] * np.ones(lon.size)  # (nlat, nlon)

    valid = np.isfinite(total)
    selected = valid & (total > THRESHOLD)

    total_area = np.sum(area_grid[valid])

    counts = np.zeros(6, dtype=np.float64)
    idx_lat, idx_lon = np.where(selected)

    for i, j in zip(idx_lat, idx_lon):
        cat = compute_category(vec[i, j, :])
        counts[cat] += area_grid[i, j]

    perc = (counts / total_area * 100.0) if total_area > 0 else np.zeros_like(counts)
    return total_area, counts, perc


# ───────────────────────── plotting ─────────────────────────

def plot_grouped_stacked_bars(
    scenarios: list[str],
    periods: list[str],
    out_png: str = "graphs/6index/grouped_bars_area.png",
):
    colors = [
        "#8B0000",
        "#FF0000",
        "#FFA07A",
        "#00008B",
        "#4169E1",
        "#87CEFA",
    ]

    labels = [
        "Warmer",
        "Thermoseasonal",
        "Cooler",
        "Wetter",
        "Pluviseasonal",
        "Drier",
    ]

    bar_w = 0.28
    gap = 0.07
    offsets = [-bar_w / 2 - gap / 2, bar_w / 2 + gap / 2]

    # Leave space on the right for a legend so text fits in the saved figure
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(right=0.78)

    group_x = np.arange(len(scenarios))

    # — load once —
    results: dict[str, dict[str, tuple]] = {s: {} for s in scenarios}
    for s in scenarios:
        for p in periods:
            res = get_counts(s, p)
            if res is not None:
                results[s][p] = res

    # — draw —
    for i, s in enumerate(scenarios):
        for j, p in enumerate(periods):
            if p not in results[s]:
                continue
            _, _, perc = results[s][p]
            x = group_x[i] + offsets[j]
            bottom = 0.0
            for c in range(6):
                ax.bar(
                    x,
                    perc[c],
                    width=bar_w,
                    bottom=bottom,
                    color=colors[c],
                    edgecolor=None,
                )
                bottom += perc[c]

            # Add period label on top of each bar (prettified for display)
            display_p = p.replace(".", "-")
            ax.text(
                x,
                bottom + 1,
                display_p,
                ha="center",
                va="bottom",
                fontsize=ANNOTATION_FONTSIZE,
                rotation=0,
            )

    ax.set_xticks(group_x)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("Area size (%)")
    ax.set_ylim(0, )
    ax.set_xlim(-0.5, len(scenarios) - 0.5)

    label_char = 'a'
    ax.text(-0.10, 1.05, label_char, transform=ax.transAxes,
    fontsize=20, fontweight='bold', va='top', ha='left', zorder=10)

    # Use a proper legend (uncolored text) placed to the right, inside the figure
    handles = [Patch(facecolor=colors[i], edgecolor="none") for i in range(len(labels))]
    ax.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        borderaxespad=0.0,
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=1200)
    plt.close(fig)
    print(f"✓ Saved {out_png}")


# ───────────────────────── main ─────────────────────────

def main():
    scenarios = ["ssp126", "ssp245", "ssp585"]
    periods = ["2041.2070", "2071.2100"]
    plot_grouped_stacked_bars(scenarios, periods)


if __name__ == "__main__":
    main()
