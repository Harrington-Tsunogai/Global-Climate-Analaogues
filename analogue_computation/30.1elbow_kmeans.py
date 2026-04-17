#!/usr/bin/env python
"""
elbow_kmeans.py ─ Determine optimal K‑Means cluster count via elbow method
────────────────────────────────────────────────────────────────────────────
* Reads  analogue NetCDF files produced for each scenario / period
    data/analogues/analogues_{scenario}_{period}.nc
* Builds the **same four‑feature matrix** used by 30.2kmeans.py
* Computes K‑Means inertia for **k = k_min‥k_max** (defaults below)
* Saves a log‑scaled elbow plot to:
    graphs/elbow/elbow_{scenario}_{period}.png
* Appends a row to:
    graphs/elbow/best_k_summary.csv
  containing the chosen K determined by a simple knee‑slope heuristic.

Activate your RAPIDS env first (as in 30.2kmeans).
"""
# ── core / GPU libs ─────────────────────────────────────────────────────────
import os, csv, math, numpy as np, cupy as cp
from netCDF4 import Dataset
from cuml.cluster import KMeans as cuKMeans
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatter

# ── SETTINGS (edit here – no CLI args needed) ───────────────────────────────
scenarios = ["ssp126", "ssp245", "ssp370", "ssp585"]
periods   = ["2041.2070", "2071.2100"]

k_min    = 2          # inclusive
k_max    = 50         # inclusive  (aka max_k)
max_iter = 300        # safeguard
n_init   = 1          # single start per k (faster)

# paths mirrors 30.2kmeans.py -------------------------------------------------
base_in  = "data/analogues"
plot_dir = "graphs/elbow"
os.makedirs(plot_dir, exist_ok=True)
summary_csv = os.path.join(plot_dir, "best_k_summary.csv")

# ── helper: feature builder (exactly as in 30.2kmeans) ──────────────────────

def build_features(src_nc):
    with Dataset(src_nc) as nc:
        lat  = nc["lat"][:]
        lon  = nc["lon"][:]
        res_lat = np.ma.masked_invalid(nc["result_lat"][:])
        res_lon = np.ma.masked_invalid(nc["result_lon"][:])
        diss    = np.ma.masked_invalid(nc["dissimilarity"][:])

    lon_grid, lat_grid = np.meshgrid(lon, lat)
    class0_mask  = diss > 8.8                # threshold identical
    sea_mask     = diss.mask
    idx          = np.where(~class0_mask & ~sea_mask)
    lat_b, lon_b = lat_grid[idx], lon_grid[idx]
    lat_r, lon_r = res_lat[idx],  res_lon[idx]

    lon_b_adj = lon_b * np.cos(np.deg2rad(lat_b))
    lon_r_adj = lon_r * np.cos(np.deg2rad(lat_r))

    X = np.stack([lat_b,
                  lon_b_adj,
                  lat_r - lat_b,
                  lon_r_adj - lon_b_adj], axis=1).astype(np.float32)
    return cp.asarray(X)   # GPU array

# ── helper: knee‑slope heuristic ─────────────────────────────────────────────

def choose_k(inertia):
    """Return best k index based on max fractional drop between successive ks."""
    drops = [(inertia[i-1] - inertia[i]) / inertia[i-1] for i in range(1, len(inertia))]
    best  = int(np.argmax(drops)) + 1  # +1 shifts to k index after drop
    return best + k_min                # map to actual k value

# ── main loops ───────────────────────────────────────────────────────────────
if not os.path.exists(summary_csv):
    with open(summary_csv, "w", newline="") as f:
        csv.writer(f).writerow(["scenario", "period", "best_k"])

for period in periods:
    for scenario in scenarios:
        print(f"↻ {scenario} {period}  building features…", flush=True)
        src_nc = f"{base_in}/analogues_{scenario}_{period}.nc"
        X_gpu  = build_features(src_nc)

        inertia = []
        for k in range(k_min, k_max + 1):
            km = cuKMeans(n_clusters=k, n_init=n_init,
                           init="scalable-k-means++",
                           max_iter=max_iter, random_state=0)
            km.fit(X_gpu)
            inertia.append(float(km.inertia_))
            print(f"   k={k:2d}  inertia={inertia[-1]:.4e}", flush=True)

        # plot elbow ---------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6, 4))
        ks = list(range(k_min, k_max + 1))
        ax.plot(ks, inertia, marker="o", lw=1.2)
        ax.set_xticks(ks)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(LogFormatter(base=10))
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel("Inertia (log scale)")
        ax.set_title(f"Elbow – {scenario.upper()} / {period}")
        fig.tight_layout()
        out_png = f"{plot_dir}/elbow_{scenario}_{period}2.png"
        fig.savefig(out_png, dpi=400)
        plt.close(fig)
        print(f"   ↳ saved {out_png}")

        # choose best k & record ---------------------------------------------
        best_k = choose_k(inertia)
        with open(summary_csv, "a", newline="") as f:
            csv.writer(f).writerow([scenario, period, best_k])
        print(f"   ↳ best_k = {best_k}\n", flush=True)
