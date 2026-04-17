#!/usr/bin/env python
"""
--------------------------------------------------
• reads   …/data/kmeans/kmeans_<scenario>_<period>.nc   (written by compute_kmeans.py)
• appends cluster summaries (incl. area_prop) to graphs/tables/KMeans/cluster_summary.csv
"""
# ── stdlib ─────────────────────────────────────────────────────────────
import os, csv, math
# ── third-party ────────────────────────────────────────────────────────
import numpy as np
from netCDF4 import Dataset

# ── configuration (unchanged) ──────────────────────────────────────────
scenarios  = [
#    "ssp126", 
    "ssp245", 
#    "ssp585"
    ]

periods    = [
#    "2041.2070", 
    "2071.2100"
    ]

out_tbl_dir = "graphs/tables/KMeans"
os.makedirs(out_tbl_dir, exist_ok=True)
csv_path   = os.path.join(out_tbl_dir, "cluster_summary.csv")
first_block = True                                     # blank rows between blocks

# ── helper: great-circle distance (for area weighting) ─────────────────
def cell_area_km2(lat_deg, dlat, dlon):
    """Approx. area of 1°×1° lat-lon cell scaled by cos φ."""
    return 111.0 * dlat * 111.0 * dlon * np.cos(np.deg2rad(lat_deg))

# ── main loops ─────────────────────────────────────────────────────────
for period in periods:
    for scenario in scenarios:

        # 1 ▸ read the compact NetCDF written by compute_kmeans.py
        src = f"../climate_0.25/data/kmeans/kmeans_{scenario}_{period}.nc"
        with Dataset(src) as nc:
            lat  = nc["lat"][:]
            lon  = nc["lon"][:]
            cls  = nc["class_id"][:]                       # −1 sea, 0 class-0, ≥1 clusters
            mdist = nc["mean_distance_km"][:]              # cluster-dimensioned (0…N)
            base_lat  = nc["base_lat"][:]
            base_lon  = nc["base_lon"][:]
            anal_lat  = nc["analogue_lat"][:]
            anal_lon  = nc["analogue_lon"][:]

        lon_grid, lat_grid = np.meshgrid(lon, lat)
        sea_mask    = cls == -1
        class0_mask = cls == 0
        n_clusters  = int(cls.max())                       # = 20

        # ------------------------------------------------------------------
        # 2 ▸ cluster-level areas & proportions  (identical to KMeans_cu.py)
        # ------------------------------------------------------------------
        lat_res_deg = abs(lat[1] - lat[0]) if len(lat) > 1 else 1.0
        lon_res_deg = abs(lon[1] - lon[0]) if len(lon) > 1 else 1.0

        cluster_area_km2   = np.zeros(n_clusters + 1)
        for cid in range(0, n_clusters + 1):
            mask = cls == cid
            if not np.any(mask):
                continue
            lats = lat_grid[mask]
            cluster_area_km2[cid] = np.sum(
                cell_area_km2(lats, lat_res_deg, lon_res_deg)
            )
        land_area = cluster_area_km2.sum()                 # excludes sea (-1)
        

        # ------------------------------------------------------------------
        # 6 ▸ CSV – identical layout incl. area_prop (%)
        # ------------------------------------------------------------------
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if not first_block:
                w.writerow([])
            first_block = False

            w.writerow(["Period", period])
            w.writerow(["Scenario", scenario])
            w.writerow(["cluster", "mean_distance (km)", "area_prop (%)",
                        "base_lat", "base_lon", "analogue_lat", "analogue_lon"])

            for cid in range(0, n_clusters + 1):
                if math.isnan(mdist[cid]) or cluster_area_km2[cid] == 0:
                    continue
                w.writerow([
                    cid,
                    round(float(mdist[cid]), 2),
                    round(100 * cluster_area_km2[cid] / land_area, 2),
                    round(float(base_lat[cid]), 2),
                    round(float(base_lon[cid]), 2),
                    round(float(anal_lat[cid]), 2),
                    round(float(anal_lon[cid]), 2),
                ])

        print(f"✓ {scenario} {period} : CSV rows appended")
