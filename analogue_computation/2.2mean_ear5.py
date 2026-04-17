#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERA5 0.25°  →  land-only monthly means (1995-2024)
Outputs: data/mean/ERA5_mean_1995.2024.nc
Parallel: Dask (GPU if cupy + dask-cuda are available, else multi-CPU)
"""

import os
import numpy as np
import xarray as xr
from multiprocessing import freeze_support
from dask.distributed import Client, LocalCluster

# ───────── optional GPU support ─────────
try:
    import cupy as cp
    from dask_cuda import LocalCUDACluster
    GPU = True
except ImportError:
    GPU = False

# ───────── file paths ─────────
DATA_FILE = "data/combined/ERA5_1995-2024.nc"
LSM_FILE  = "../data/land-sea-mask/land_sea_mask_era5.nc"
OUT_FILE  = "data/mean/ERA5_mean_1995.2024.nc"

def main():
    # ── Dask cluster ───────────────────────────────────────────────────────
    if GPU:
        cluster = LocalCUDACluster()
    else:
        cluster = LocalCluster(n_workers=os.cpu_count(), threads_per_worker=1)
    client = Client(cluster)

    # ── open ERA5 with lazy chunks ─────────────────────────────────────────
    ds = xr.open_dataset(DATA_FILE, chunks={"year_month": 120})

    # ── precipitation floor & unit fixes ───────────────────────────────────
    min_pos = ds["pr"].where(ds["pr"] > 0).min()
    ds["pr"] = ds["pr"].where(ds["pr"] >= min_pos / 2, min_pos / 2)         #
    ds["tasmax"] = ds["tasmax"] + 273.15                                    #
    ds["tasmin"] = ds["tasmin"] + 273.15

    # ── longitude to −180…180 ─────────────────────────────────────────────
    if ds.lon.max() > 180:
        ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180).sortby("lon")#

    # ── load & align ERA5 land-sea mask (already 0.25°) ───────────────────
    lsm = (xr.open_dataset(LSM_FILE)["lsm"]
             .isel(valid_time=0)
             .rename({"latitude": "lat", "longitude": "lon"}))
    if lsm.lat[0] > lsm.lat[-1]:
        lsm = lsm.sortby("lat")
    if lsm.lon.max() > 180:
        lsm = lsm.assign_coords(lon=((lsm.lon + 180) % 360) - 180).sortby("lon")

    # ensure exact grid alignment; nearest if any small offset remains
    if not np.array_equal(lsm.lat, ds.lat) or not np.array_equal(lsm.lon, ds.lon):
        lsm = lsm.interp_like(ds, method="nearest")

    land_mask = lsm > 0.5
    ds = ds.where(land_mask, np.nan)                                        # mask ocean points

    # ── optional: move chunks to GPU memory ───────────────────────────────
    if GPU:
        ds = ds.map_blocks(cp.asarray)

    # ── add year / month coords, compute monthly mean ─────────────────────
    years  = ds["year_month"].str.slice(0, 4).astype(int).data
    months = ds["year_month"].str.slice(5, 7).astype(int).data
    ds = ds.assign_coords(year=("year_month", years),
                          month=("year_month", months))

    monthly = ds.groupby("month").mean("year_month", skipna=True)

    # ── reduce precision to save space ─────────────────────────────────────
    for v in monthly.data_vars:
        if np.issubdtype(monthly[v].dtype, np.floating):
            monthly[v] = monthly[v].astype("float32")
        elif np.issubdtype(monthly[v].dtype, np.integer):
            monthly[v] = monthly[v].astype("int32")

    # ── write output ──────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    monthly.to_netcdf(
        OUT_FILE,
        encoding={k: {"zlib": True, "complevel": 4} for k in monthly.data_vars},
    )
    print(f"✓ Monthly land-only means saved to {OUT_FILE}")

    client.close()

if __name__ == "__main__":
    freeze_support()
    main()
