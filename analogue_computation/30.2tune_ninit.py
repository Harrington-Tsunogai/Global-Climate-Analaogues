#!/usr/bin/env python
"""
tune_ninit.py
────────────────────────────────────────────────────────────────────
Loops through every scenario/period, runs GPU K-Means with a fixed K
but varying n_init values, and records inertia + runtime for each.
Outputs  (1) CSV  (2) line plot (log-y) for quick inspection.
"""

# ── stdlib ──────────────────────────────────────────────────────────
import os, time, csv, math
from pathlib import Path

# ── third-party ─────────────────────────────────────────────────────
import numpy as np
import cupy as cp
from netCDF4 import Dataset
from cuml.cluster import KMeans as cuKMeans
import matplotlib.pyplot as plt

# ────────────────────────────────────────────────────────────────────
# 1. USER SETTINGS  ––––––––––––––––––––––––––––––––––––––––––––––––––
#    (edit these as needed – you asked not to use CLI flags)
# ────────────────────────────────────────────────────────────────────
SCENARIOS       = ["ssp126", "ssp245", "ssp370", "ssp585"]
PERIODS         = ["2041.2070", "2071.2100"]
K_TARGET        = 20                          # <<<<<< fixed K
N_INIT_VALUES   = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]  # <<<<<< sweep list
THRESHOLD       = 8.8                         # class-0 cut-off

# locations (mirrors 30.2kmeans.py style)
ANA_DIR   = Path("data/analogues")
OUT_DIR   = Path("graphs/n_int")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ────────────────────────────────────────────────────────────────────
# 2. HELPER – build the same feature matrix as compute_kmeans.py
# ────────────────────────────────────────────────────────────────────
def build_feature_matrix(src_nc: Path, threshold: float):
    """Read analogue NetCDF → feature matrix (float32, on GPU)."""
    with Dataset(src_nc) as nc:
        lat = nc["lat"][:]
        lon = nc["lon"][:]
        res_lat = np.ma.masked_invalid(nc["result_lat"][:])
        res_lon = np.ma.masked_invalid(nc["result_lon"][:])
        diss    = np.ma.masked_invalid(nc["dissimilarity"][:])

    lon_grid, lat_grid = np.meshgrid(lon, lat)
    class0_mask  = diss > threshold
    sea_mask     = diss.mask
    mask         = (~class0_mask) & (~sea_mask)           # cluster area

    lat_b, lon_b = lat_grid[mask], lon_grid[mask]
    lat_r, lon_r = res_lat[mask], res_lon[mask]

    lon_b_adj = lon_b * np.cos(np.deg2rad(lat_b))
    lon_r_adj = lon_r * np.cos(np.deg2rad(lat_r))

    X = np.stack(
        [lat_b,
         lon_b_adj,
         lat_r - lat_b,
         lon_r_adj - lon_b_adj],
        axis=1,
    ).astype(np.float32)

    return cp.asarray(X)                                  # GPU array

# ────────────────────────────────────────────────────────────────────
# 3. MAIN LOOP
# ────────────────────────────────────────────────────────────────────
for period in PERIODS:
    for scenario in SCENARIOS:

        # ------- 3.1  prepare paths --------------------------------
        src_file   = ANA_DIR / f"analogues_{scenario}_{period}.nc"
        csv_path   = OUT_DIR / f"ninit_{scenario}_{period}.csv"
        png_path   = OUT_DIR / f"ninit_{scenario}_{period}.png"

        print(f"\n▶ {scenario}  {period}")

        # ------- 3.2  build features once --------------------------
        X_gpu = build_feature_matrix(src_file, THRESHOLD)

        # storage
        rows, inertias, times = [], [], []

        # ------- 3.3  sweep over n_init ----------------------------
        for n_init in N_INIT_VALUES:
            print(f"   n_init = {n_init:>3} … ", end="", flush=True)
            km = cuKMeans(
                n_clusters=K_TARGET,
                n_init=n_init,
                init="scalable-k-means++",
                random_state=0,
            )
            t0 = time.perf_counter()
            km.fit(X_gpu)
            sec = time.perf_counter() - t0
            inertia = float(km.inertia_)
            print(f"inertia={inertia:,.0f}  time={sec:.1f}s")

            rows.append((n_init, inertia, sec))
            inertias.append(inertia)
            times.append(sec)

        # ------- 3.4  write CSV -----------------------------------
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["n_init", "inertia", "seconds"])
            w.writerows(rows)
        print(f"   ↳ saved table  →  {csv_path}")

        # ------- 3.5  plot inertia vs n_init -----------------------
        plt.figure(figsize=(6, 4))
        plt.plot(N_INIT_VALUES, inertias, "-o", linewidth=1.5, markersize=5)
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("n_init (log scale)")
        plt.ylabel("Inertia (log scale)")
        plt.title(f"Elbow for fixed K={K_TARGET}\n{scenario}  {period}")
        plt.grid(True, which="both", ls="--", lw=0.4)
        plt.tight_layout()
        plt.savefig(png_path, dpi=600)
        plt.close()
        print(f"   ↳ saved plot   →  {png_path}")
