#!/usr/bin/env python
"""
GPU K-Means for analogue-distance clusters
──────────────────────────────────────────
• Reads    ../climate_0.25/data/analogues/analogues_{scenario}_{period}.nc
• Computes class-0 mask, runs cuML-KMeans, summarises each cluster
• **Writes** ../climate_0.25/data/kmeans/kmeans_{scenario}_{period}.nc
  (classification grid + per-cluster summary variables)

 To activate this environment, use                                                                                                                                                                                                                                                                                                                             
 $ conda activate rapids-25.06 
"""
# Core + GPU libs
import os, numpy as np, cupy as cp
from netCDF4 import Dataset
from cuml.cluster import KMeans as cuKMeans

# ------------------------------------------------------------------
# Helper ─ great-circle distance (km)
# ------------------------------------------------------------------
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    a = (np.sin((lat2-lat1)/2)**2 +
         np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

# ------------------------------------------------------------------
# User settings (unchanged)
# ------------------------------------------------------------------
scenarios  = [
    "ssp126", 
    "ssp245", 
    "ssp585"
    ]
periods    = [
    "2041.2070", 
    "2071.2100"
    ]

threshold  = 8.8
n_clusters = 20
max_iter = 300        # safeguard
init = 'k-means++'
n_init     = 10000                         # random restarts

out_dir = "data/kmeans"
os.makedirs(out_dir, exist_ok=True)

# ------------------------------------------------------------------
# Main loops
# ------------------------------------------------------------------
for period in periods:
    for scenario in scenarios:
        # –– 1.  read analogue file ––                                      
        src = f"data/analogues/analogues_{scenario}_{period}.nc"
        with Dataset(src) as nc:
            lat  = nc.variables["lat"][:]
            lon  = nc.variables["lon"][:]
            res_lat = np.ma.masked_invalid(nc["result_lat"][:])
            res_lon = np.ma.masked_invalid(nc["result_lon"][:])
            diss    = np.ma.masked_invalid(nc["dissimilarity"][:])

        lon_grid, lat_grid = np.meshgrid(lon, lat)
        dist = haversine(lon_grid, lat_grid, res_lon, res_lat)

        class0_mask  = diss > threshold          # above threshold
        sea_mask     = diss.mask                 # missing ⇒ sea
        cluster_mask = (~class0_mask) & (~sea_mask)

        # –– 2.  features + cuML-KMeans ––                                   
        idx          = np.where(cluster_mask)
        lat_b, lon_b = lat_grid[idx], lon_grid[idx]
        lat_r, lon_r = res_lat[idx], res_lon[idx]

        # longitude scaling by cos φ (great-circle ≈ Euclidean)
        lon_b_adj = lon_b * np.cos(np.deg2rad(lat_b))
        lon_r_adj = lon_r * np.cos(np.deg2rad(lat_r))

        X = np.stack([lat_b,
                      lon_b_adj,
                      lat_r - lat_b,
                      lon_r_adj - lon_b_adj], axis=1).astype(np.float32)
        X_gpu = cp.asarray(X)
        km = cuKMeans(n_clusters=n_clusters,
                      n_init=n_init,
                      init="scalable-k-means++",
                      random_state=0).fit(X_gpu)
        labels = cp.asnumpy(km.labels_)

        # full-size classification grid (-1 = sea, 0 = class0)
        cls = np.full(diss.shape, -1, np.int16)   # keeps file small
        cls[class0_mask] = 0
        cls[idx]         = labels + 1             # shift by +1
        #                ↑ creates same object as in original code

        # –– 3.  cluster-level summary ––                                     
        summaries = {}
        for cid in range(n_clusters + 1):
            m = cls == cid
            if not m.any():          # empty cluster
                continue
            summaries[cid] = {
                "mean_distance_km": dist[m].mean(dtype=np.float64),
                "base_lat"        : lat_grid[m].mean(dtype=np.float64),
                "base_lon"        : lon_grid[m].mean(dtype=np.float64),
                "analogue_lat"    : res_lat[m].mean(dtype=np.float64),
                "analogue_lon"    : res_lon[m].mean(dtype=np.float64),
            }

        # –– 4.  write result NetCDF ––                                       
        dst = f"{out_dir}/kmeans_{scenario}_{period}.nc"
        with Dataset(dst, "w") as nc:
            # dimensions
            nc.createDimension("lat", len(lat))
            nc.createDimension("lon", len(lon))
            nc.createDimension("cluster", n_clusters + 1)

            # coords
            nc.createVariable("lat",  "f4", ("lat",))[:] = lat
            nc.createVariable("lon",  "f4", ("lon",))[:] = lon

            # classification grid
            v_cls = nc.createVariable("class_id", "i2", ("lat", "lon"),
                                      zlib=True, complevel=4)
            v_cls.long_name = "−1 sea, 0 above-threshold, 1…N k-means cluster"
            v_cls[:] = cls

            # per-cluster variables
            for var in ("mean_distance_km", "base_lat", "base_lon",
                        "analogue_lat", "analogue_lon"):
                vv = nc.createVariable(var, "f4", ("cluster",))
                vv.long_name = var
                vv[:] = np.array([summaries.get(i, {}).get(var, np.nan)
                                  for i in range(n_clusters + 1)],
                                 dtype=np.float32)

            nc.setncatts({
                "source_analogue_file": os.path.basename(src),
                "similarity_threshold": threshold,
                "n_clusters"          : n_clusters,
                "note"               : "class_id == −1 sea, 0 above threshold, "
                                       "1…N k-means clusters"
            })

        print(f"✓ wrote {dst}")
