#!/usr/bin/env python3
"""
Prime‑novelty month proportions (SSP5‑8.5, 2071‑2100)
====================================================
This version keeps the **native resolution** of the input file — no regridding
whatsoever — and computes the share of global *land* area (all finite grid
cells) for which each calendar month provides the *largest* contribution to
novel climate **after filtering by the > 8.8 total‑dissimilarity threshold**.

Only one scenario‑period is handled: **SSP5‑8.5 / 2071‑2100**.

Output: ``graphs/12month/prime_month_ssp585_2071.2100.png``
"""

import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import os

# ──────────────────────────────────────────────────────────────
# Fixed target: SSP5‑8.5, 2071‑2100
# ──────────────────────────────────────────────────────────────

SCENARIO = "ssp585"
PERIOD   = "2071.2100"
INFILE   = f"data/dissim_vectors_{SCENARIO}_{PERIOD}.nc"

# ──────────────────────────────────────────────────────────────
# Plot styling (unified text sizes)
# ──────────────────────────────────────────────────────────────

FONTSIZE = 12
ANNOT_FONTSIZE = FONTSIZE
PANEL_FONTSIZE = int(FONTSIZE * 1.6)

# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def great_circle_weights(lat: np.ndarray) -> np.ndarray:
    """Return 1‑D latitude weight = cos φ for equal‑angle grid‑cells."""
    return np.cos(np.deg2rad(lat))


def prime_month_index(vec36: np.ndarray) -> int:
    """Return the calendar month (0‑11) that contributes most to novelty.

    For month *m* we sum the squared dissimilarity of all variables that
    correspond to that month (0, 12, 24 … for Tas, TasMin, Pr).  The month
    whose sum is largest is considered the *prime novelty month*.
    """
    energy = np.zeros(12)
    for m in range(12):
        energy[m] = np.sum(vec36[m::12] ** 2)
    return int(np.argmax(energy))

# ──────────────────────────────────────────────────────────────
# Load data
# ──────────────────────────────────────────────────────────────

with Dataset(INFILE, "r") as ds:
    lat  = ds.variables["lat"][:]
    lon  = ds.variables["lon"][:]
    dvec = ds.variables["dissimilarity_vector"][:]  # (nlat, nlon, 36)
    total = ds.variables["total_dissimilarity"][:]

nlat, nlon = total.shape
lat_w = great_circle_weights(lat)[:, None]          # broadcast to lon dim
cell_area = lat_w * np.ones((nlat, nlon))           # proportional areas

# ──────────────────────────────────────────────────────────────
# Masks
# ──────────────────────────────────────────────────────────────

mask_land  = np.isfinite(total)                     # all valid grids
mask_novel = mask_land & (total > 8.8)              # above‑threshold grids

# ──────────────────────────────────────────────────────────────
# Prime month per grid (only on novel mask)
# ──────────────────────────────────────────────────────────────

prime_month = np.full((nlat, nlon), -1, dtype=int)
for i in range(nlat):
    for j in range(nlon):
        if mask_novel[i, j]:
            prime_month[i, j] = prime_month_index(dvec[i, j, :])

# ──────────────────────────────────────────────────────────────
# Area‑weighted histogram → proportion of *all land* area
# ──────────────────────────────────────────────────────────────

area_land  = np.sum(cell_area[mask_land])
month_area = np.zeros(12)
for m in range(12):
    month_area[m] = np.sum(cell_area[(prime_month == m)])

prop = month_area / area_land * 100  # % of land area

# ──────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────

months = np.arange(1, 13)
fig, ax = plt.subplots(figsize=(10, 5))
bar = ax.bar(months, prop, color=plt.cm.turbo(np.linspace(0, 1, 12)))
ax.set_xticks(months)
ax.set_xlabel("Calendar month", fontsize=FONTSIZE)
ax.set_ylabel("Area size (%)", fontsize=FONTSIZE)
ax.tick_params(axis="both", labelsize=FONTSIZE)
ax.set_ylim(0, prop.max() * 1.1)

for b in bar:
    height = b.get_height()
    ax.annotate(
        f"{height:.2f}%",
        xy=(b.get_x() + b.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=ANNOT_FONTSIZE,
    )

label_char = 'c'
ax.text(
    -0.05,
    1.05,
    label_char,
    transform=ax.transAxes,
    fontsize=20,
    fontweight='bold',
    va='top',
    ha='left',
    zorder=10,
)

os.makedirs("graphs/12month", exist_ok=True)
outfile = f"graphs/12month/prime_month_{SCENARIO}_{PERIOD}.png"
plt.tight_layout()
plt.savefig(outfile, dpi=1200)
print(f"✓ Saved {outfile}")
