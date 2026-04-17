#!/usr/bin/env python3
"""
Dissimilarity *category map* (6‑index) + non‑novel class
=======================================================
For one **scenario** / **period** this script plots a global 0.25° map in an
Eckert IV projection.  Key points:

* **Input**: ``data/dissim_vectors_{scenario}_{period}.nc`` written by
  ``1.dissimilarity.py``.  It contains

  - ``lat``  (nlat)
  - ``lon``  (nlon)
  - ``dissimilarity_vector``  (nlat×nlon×36)
  - ``total_dissimilarity``   (nlat×nlon)

* **Novel vs non‑novel**: cells with
  ``total_dissimilarity > 8.8`` are classified into the usual six novel‑climate
  categories; cells ≤ 8.8 are coloured lime‑green and labelled *non‑novel*.

* **All valid cells** (land **and** sea) are kept.  Only the existing NaNs in
  the input (sea or missing data) are left blank.

* **Colours**: same red/blue palette for the six novel categories plus a vivid
  yellow‑green (``#32CD32``) for non‑novel.

* **Output**: ``maps/6index/dissimilarity_{scenario}_{period}.png``.
"""

from __future__ import annotations

import os
import numpy as np
from netCDF4 import Dataset
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import cartopy.crs as ccrs
from matplotlib.cm import ScalarMappable

plt.rcParams.update({"font.size": 14})

# ─────────────────────────────────────────────────────────────────────────────
# Helper – 6‑index category assignment for *novel* cells
# ─────────────────────────────────────────────────────────────────────────────

def compute_category(vec: np.ndarray) -> tuple[int, str]:
    """Return (category_code 0‒5, label) for a 36‑component dissimilarity vector."""
    tas = vec[0:24]   # tasmax + tasmin combined (24 values)
    pr  = vec[24:36]  # precipitation (12 values)

    e_tas = np.sum(tas ** 2)
    e_pr  = np.sum(pr ** 2)
    primary = int(np.argmax([e_tas, e_pr]))  # 0 = Tas, 1 = Pr
    monthly = tas if primary == 0 else pr
    e_tot   = e_tas if primary == 0 else e_pr

    e_pos = np.sum((monthly[monthly > 0]) ** 2)
    e_neg = np.sum((monthly[monthly < 0]) ** 2)

    if e_pos > (2 / 3) * e_tot:
        sign = "plus"
    elif e_neg > (2 / 3) * e_tot:
        sign = "minus"
    else:
        sign = "variation"

    table = {0: {"plus": 0, "variation": 1, "minus": 2},  # Tas
             1: {"plus": 3, "variation": 4, "minus": 5}}  # Pr
    labels = [
    "Warmer",
    "Thermoseasonal",
    "Cooler",
    "Wetter",
    "Pluviseasonal",
    "Drier",
    ]

    code = table[primary][sign]
    return code, labels[code]

# ─────────────────────────────────────────────────────────────────────────────
# Plotting routine
# ─────────────────────────────────────────────────────────────────────────────

def plot_dissimilarity_category(
    scenario: str,
    period: str,
    output_dir: str = "maps/6index",
):
    """Create the 0.25° global category map."""

    # ---------- 1) Read data -------------------------------------------------
    nc_file = f"data/dissim_vectors_{scenario}_{period}.nc"
    if not os.path.exists(nc_file):
        raise FileNotFoundError(nc_file)

    with Dataset(nc_file, "r") as ds:
        lats  = ds.variables["lat"][:]
        lons  = ds.variables["lon"][:]
        vecs  = ds.variables["dissimilarity_vector"][:]  # (lat, lon, 36)
        total = ds.variables["total_dissimilarity"][:]   # (lat, lon)

    nlat, nlon = total.shape

    # ---------- 2) Prepare category grid ------------------------------------
    grid = np.full((nlat, nlon), np.nan, dtype=np.float32)
    labels_map = {
        0: "Warmer", 1: "Thermoseasonal", 2: "Cooler",
        3: "Wetter", 4: "Pluviseasonal", 5: "Drier",
        6: "Non-Novel",
    }

    thresh = 8.8
    for i in range(nlat):
        for j in range(nlon):
            td = total[i, j]
            if not np.isfinite(td):  # original NaN (sea) → remain NaN
                continue
            if td <= thresh:
                grid[i, j] = 6  # non‑novel
            else:
                grid[i, j], _ = compute_category(vecs[i, j, :])

    # ---------- 3) Colormap (7 categories) ----------------------------------
    colors = [
        "#8B0000",  # tas_plus      – dark red
        "#FF0000",  # tas_variation – bright red
        "#FFA07A",  # tas_minus     – light salmon
        "#000080",  # pr_plus       – navy
        "#1E90FF",  # pr_variation  – dodger blue
        "#87CEEB",  # pr_minus      – sky blue
        "#d3d3d3",  # non‑novel     – lime green
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1), cmap.N)

    # ---------- 4) Build edges for pcolormesh -------------------------------
    # (assume regular 0.25° grid)
    dlat = dlon = 0.125
    lat_edges = np.append(lats - dlat, lats[-1] + dlat)
    lon_edges = np.append(lons - dlon, lons[-1] + dlon)
    lon_grid, lat_grid = np.meshgrid(lon_edges, lat_edges)

    # ---------- 5) Figure ----------------------------------------------------
    fig, ax = plt.subplots(
        figsize=(9, 5.5),
        subplot_kw={"projection": ccrs.EckertIV()},
    )
    fig.subplots_adjust(left=0.05, right=0.95, top=0.98, bottom=0.02)

    pcm = ax.pcolormesh(
        lon_grid,
        lat_grid,
        grid,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
    )

    label_char = 'b'
    ax.text(0.025, 0.975, label_char, transform=ax.transAxes,
    fontsize=20, fontweight='bold', va='top', ha='left', zorder=10)

    # ---------- 7) Save ------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    out_png = os.path.join(output_dir, f"dissimilarity_{scenario}_{period}.png")
    fig.savefig(out_png, dpi=1200, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {out_png}")

# ─────────────────────────────────────────────────────────────────────────────
# CLI helper
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_dissimilarity_category("ssp585", "2071.2100")
