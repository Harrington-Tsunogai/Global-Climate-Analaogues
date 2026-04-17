#!/usr/bin/env python3
"""Coastal vs Inland SEDmin density – area‑weighted
===================================================
Builds KDE density plots (weighted by true cell area) **and** writes a
CSV summary whose layout exactly matches the user specification:

```
Coast_total_km2,<value>
Inland_total_km2,<value>

Scenario,<sspXXX>
Period,<yyyy‑yyyy>
Region,Area_km2,Mean_SEDmin,Median_SEDmin,Below_thr_km2,Above_thr_km2,Below_thr_pct,Above_thr_pct
Coast,...
Inland,...

<blank line>  # between every period–scenario pair
```

Key implementation details
--------------------------
1. **Area weights** – every statistic and every KDE uses
   `cell_area_km2 ∝ cos φ`.  KDE weights are first normalised so that
   `Σw = 1` (as required by `gaussian_kde`).
2. **KD‑tree** – coastal / inland masks are found purely from geometry;
   weighting is irrelevant here, so the classic chord‑distance method is
   retained.
3. **CSV writing** – we *manually* write blocks with ``csv.writer`` to
   honour the exact order & blank‑line spacing instead of using
   `DictWriter`.
4. **Script speed‑ups** – masks, area weights and coastal distances are
   computed **once** and reused for all datasets.

2025‑07‑10 – Revised per user feedback
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.spatial import cKDTree
from scipy import ndimage

# ────────────────────────────────
# CONSTANTS & PATHS
# ────────────────────────────────
DATA_DIR   = "../climate_0.25/data/analogues"
OUT_DIR    = Path("graphs/density/SEDmin_coast")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS  = ["ssp126", "ssp245", "ssp585"]
PERIODS    = ["2041.2070", "2071.2100"]

SED_THRESH = 8.8                     # threshold line in plot & table
EARTH_RADIUS = 6_371.0               # km
DEG2RAD      = np.pi / 180.0
CELL_DDEG    = 0.5                   # grid‑spacing degrees
CELL_AREA_CONST = (
    EARTH_RADIUS ** 2 *             # R²
    (CELL_DDEG * DEG2RAD) *         # Δφ
    (CELL_DDEG * DEG2RAD)           # Δλ
)                                    # all but cos φ factor
COAST_THRESH = 100.0                 # km → coastal vs inland cut‑off

# text & plot styling ------------------------------------------------------
FONT_SIZE_TITLE  = 14                # subplot titles
FONT_SIZE_LABEL  = 12                # axis labels
FONT_SIZE_TICK   = 12                # tick labels
FONT_SIZE_LEGEND = 12                # legend text

COLOR = {
    ("coastal", "2041.2070"): "tab:blue",
    ("inland",  "2041.2070"): "tab:cyan",
    ("coastal", "2071.2100"): "tab:red",
    ("inland",  "2071.2100"): "tab:orange",
}
LINESTYLE = {"coastal": "-", "inland": "--"}
X_MIN, X_MAX = 0.0, 30.0
X_GRID       = np.linspace(X_MIN, X_MAX, 512)

# Configure matplotlib font sizes globally
plt.rcParams.update({
    'font.size': FONT_SIZE_TICK,
    'axes.titlesize': FONT_SIZE_TITLE,
    'axes.labelsize': FONT_SIZE_LABEL,
    'xtick.labelsize': FONT_SIZE_TICK,
    'ytick.labelsize': FONT_SIZE_TICK,
    'legend.fontsize': FONT_SIZE_LEGEND,
})

# ────────────────────────────────
# 1. GRID & STATIC MASK CALCULATIONS  (executed once)
# ────────────────────────────────
# We only need one NetCDF file to discover the lat/lon grid size & land mask.

sample_fp = f"{DATA_DIR}/analogues_{SCENARIOS[0]}_{PERIODS[0]}.nc"
with nc.Dataset(sample_fp) as ds:
    lat = ds.variables["lat"][:]   # (n_lat,)
    lon = ds.variables["lon"][:]   # (n_lon,)
    sed_sample = ds.variables["dissimilarity"][:]

lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")

# ---------------- land / sea mask ----------------
sea_mask  = np.isnan(sed_sample.reshape(lat.size, lon.size))
land_mask = ~sea_mask

# ---------------- coastline detection (KD‑tree) ---
# Identify land cells touching sea; then compute great‑circle distance from
# every land cell to nearest coastline cell.

structure = np.ones((3, 3), dtype=bool)
adjacent_to_sea = ndimage.binary_dilation(sea_mask, structure) & land_mask
coastline_mask = adjacent_to_sea

# Helper → spherical → Cartesian (unit‑sphere)

def sph2cart(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Return *n*×3 Cartesian coordinates on unit sphere."""
    lon_rad, lat_rad = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)
    return np.column_stack((x, y, z))

coast_xyz = sph2cart(lon_grid[coastline_mask], lat_grid[coastline_mask])
coast_tree = cKDTree(coast_xyz)

# Chord distance on unit sphere → angular distance → km
land_xyz = sph2cart(lon_grid[land_mask], lat_grid[land_mask])
chord_dist, _ = coast_tree.query(land_xyz, k=1)
angular_dist = 2.0 * np.arcsin(np.clip(chord_dist / 2.0, 0.0, 1.0))
land2coast_km = EARTH_RADIUS * angular_dist

# Map back into 2‑D masks
coastal_mask = np.zeros_like(land_mask, dtype=bool)
coastal_mask[land_mask] = land2coast_km <= COAST_THRESH
inland_mask = land_mask & (~coastal_mask)

# ---------------- per‑cell area (km²) ------------
lat_rad_grid = np.deg2rad(lat_grid)
cell_area_km2 = CELL_AREA_CONST * np.abs(np.cos(lat_rad_grid))  # shape (n_lat, n_lon)

# Pre‑compute global region areas (used for header lines) --------------
COAST_TOTAL_KM2  = float(cell_area_km2[coastal_mask].sum())
INLAND_TOTAL_KM2 = float(cell_area_km2[inland_mask].sum())

# ────────────────────────────────
# 2. FIGURE LAYOUT SET‑UP
# ────────────────────────────────
fig, axes = plt.subplots(
    nrows=1, ncols=3, figsize=(15, 6), sharex=True, sharey=True
)
axes = axes.flatten()

# ────────────────────────────────
# 3. DATA STRUCTURE FOR SUMMARY LINES
# ────────────────────────────────
#   summary[(scenario, period, region)] = {dict of stats}

summary: dict[tuple[str, str, str], dict[str, float]] = {}

# Helper — weighted median --------------------------------------------------

def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return weighted median of a 1‑D array."""
    sorter = np.argsort(values)
    v_sorted, w_sorted = values[sorter], weights[sorter]
    cumsum = np.cumsum(w_sorted)
    cutoff = 0.5 * w_sorted.sum()
    return float(v_sorted[cumsum >= cutoff][0])

# ────────────────────────────────
# 4. MAIN COMPUTATION LOOP  (SCENARIOS × PERIODS)
# ────────────────────────────────
for ax, scenario in zip(axes, SCENARIOS):

    for period in PERIODS:
        # ---------- load SEDmin grid (period, scenario) -------------
        fpath = f"{DATA_DIR}/analogues_{scenario}_{period}.nc"
        with nc.Dataset(fpath) as ds:
            sed_raw = ds.variables["dissimilarity"][:]

        sed_grid = sed_raw.reshape(lat.size, lon.size)
        valid_mask = ~np.isnan(sed_grid)

        # -------- iterate regions (coastal / inland) ----------------
        for region_name, region_mask in [
            ("coastal", coastal_mask),
            ("inland",  inland_mask),
        ]:
            mask = region_mask & valid_mask
            if not np.any(mask):
                continue  # skip empty region

            data = sed_grid[mask]
            w_km2 = cell_area_km2[mask]
            w_norm = w_km2 / w_km2.sum()  # KDE wants Σw = 1

            # ---- weighted statistics ----------------------------------
            mean_val   = float(np.average(data, weights=w_km2))
            median_val = weighted_median(data, w_km2)

            below = data < SED_THRESH
            area_below = float(w_km2[below].sum())
            area_above = float(w_km2[~below].sum())
            area_total = float(w_km2.sum())

            summary[(scenario, period, region_name)] = {
                "area_km2": round(area_total, 2),
                "mean": round(mean_val, 4),
                "median": round(median_val, 4),
                "below_km2": round(area_below, 2),
                "above_km2": round(area_above, 2),
                "below_pct": round(100.0 * area_below / area_total, 3),
                "above_pct": round(100.0 * area_above / area_total, 3),
            }

            # ---- KDE plot ---------------------------------------------
            kde = gaussian_kde(data, bw_method="scott", weights=w_norm)
            label = f"{region_name.capitalize()} {period}"
            ax.plot(
                X_GRID, kde(X_GRID),
                color=COLOR[(region_name, period)],
                linestyle=LINESTYLE[region_name], lw=3,
                label=label,
            )

    # Axes cosmetics -----------------------------------------------------
    ax.set_xlim(X_MIN, X_MAX)
    ax.grid(alpha=0.3, ls="--", lw=0.5)
    # Only show y-label for the leftmost subplot
    if ax == axes[0]:
        ax.set_ylabel("Area‑weighted density", fontsize=FONT_SIZE_LABEL)
    ax.set_title(f"Scenario: {scenario}", fontsize=FONT_SIZE_TITLE, pad=10)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZE_TICK)

# Add letter label 'd' in top-left corner of the figure
axes[0].text(-0.20, 1.07, 'd', transform=axes[0].transAxes,
             fontsize=20, fontweight='bold', va='top', ha='left', zorder=10)

# Shared x‑label & legend ---------------------------------------------------
fig.text(0.5, 0.04, "SEDmin", ha='center', fontsize=FONT_SIZE_LABEL)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels, 
    loc="upper center", 
    bbox_to_anchor=(0.5, -0.01), 
    ncol=4,
    fontsize=FONT_SIZE_LEGEND,
    frameon=True,
    fancybox=False,
    shadow=False,
    edgecolor='black',
    framealpha=1.0
)

plt.subplots_adjust(bottom=0.15)

# Save figure --------------------------------------------------------------
fig_path = OUT_DIR / "SEDmin_density_coastal_vs_inland.png"
fig.savefig(fig_path, dpi=1200, bbox_inches='tight')
plt.close(fig)
print(f"Saved figure → {fig_path}")

# ────────────────────────────────
# 5. WRITE CUSTOM‑FORMATTED CSV
# ────────────────────────────────

def write_custom_csv(path: Path) -> None:
    """Write CSV exactly matching the requested block layout."""

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)

        # ---- global header lines -----------------------------------
        writer.writerow(["Coast_km2", f"{COAST_TOTAL_KM2:.2f}", "Inland_km2", f"{INLAND_TOTAL_KM2:.2f}"])

        writer.writerow([]) # blank line after header

        # ---- blocks per <scenario, period> -------------------------
        for scn in SCENARIOS:
            for per in PERIODS:
                writer.writerow(["Period", per, "Scenario", scn])

                # column header for the two region rows
                writer.writerow([
                    "Region", "Mean_SEDmin", "Median_SEDmin", "novel (%)",
                ])

                for reg in ("coastal", "inland"):
                    stats = summary.get((scn, per, reg))
                    if stats is None:
                        # write empty line if region missing (shouldn't happen)
                        writer.writerow([reg.capitalize()] + ["NA"] * 7)
                    else:
                        writer.writerow([
                            reg.capitalize(),
                            round(stats["mean"], 2),
                            round(stats["median"], 2),
                            round(stats["above_pct"], 2)
                        ])

                writer.writerow([])  # blank line between pairs

# Call the writer -----------------------------------------------------------
csv_path = OUT_DIR / "SEDmin_weighted_summary.csv"
write_custom_csv(csv_path)
print(f"Saved table   → {csv_path}")
