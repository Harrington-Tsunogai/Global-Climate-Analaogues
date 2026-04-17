#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monthly-mean → 0.25° resample in one pass.
Outputs are written to data/resample_mean/*.nc
Parallel: Dask (CPU) or Dask-CUDA + CuPy (GPU).
"""

import os
import numpy as np
import xarray as xr
import xesmf as xe
from dask.distributed import Client, LocalCluster
from multiprocessing import freeze_support

try:
    import cupy as cp           # optional GPU
    from dask_cuda import LocalCUDACluster
    GPU = True
except ImportError:
    GPU = False


def preprocess(ds: xr.Dataset) -> xr.Dataset:
    """Unit conversions & longitudinal shift."""
    ds = ds.copy()
    ds["pr"] = ds["pr"] * 86400                       #convert precipitation from kg m^2 s^-1 to mm/day
    min_pos = ds["pr"].where(ds["pr"] > 0).min()      # compute minimum positive precipitation value
    ds["pr"] = ds["pr"].where(ds["pr"] >= min_pos/2, min_pos/2)   # Replace values below half of the minimum positive value
    if ds.lon.max() > 180:                            # if longitudes are in 0-360 range, shift to -180 to 180
        ds = ds.assign_coords(
            lon=((ds.lon + 180) % 360) - 180
        ).sortby("lon")
    return ds


def monthly_mean(ds: xr.Dataset, start: int, end: int) -> xr.Dataset:
    # slice out the YYYY and MM parts as numbers
    year_da  = ds["year_month"].str.slice(0, 4).astype(int)
    month_da = ds["year_month"].str.slice(5, 7).astype(int)

    # pass the underlying array, not the DataArray itself
    ds = ds.assign_coords(
        year=("year_month", year_da.data),     # Uses .data so xarray doesn't mistake a DataArray for a coordiante
        month=("year_month", month_da.data)
    )

    subset = ds.where((ds.year >= start) & (ds.year <= end), drop=True)
    return subset.groupby("month").mean("year_month", skipna=True)



def main():
    # ───── parallel back‐end ────────────────────────────────────────────────
    if GPU:
        cluster = LocalCUDACluster()                  # one worker per GPU
    else:
        cluster = LocalCluster(n_workers=os.cpu_count(),
                               threads_per_worker=1)  # CPU only
    client = Client(cluster)

    # ───── load & prepare land mask ────────────────────────────────────────
    LSM_FILE = "../data/land-sea-mask/land_sea_mask_era5.nc"
    lsm = (xr.open_dataset(LSM_FILE)["lsm"]
             .isel(valid_time=0)
             .rename({"latitude": "lat", "longitude": "lon"}))
    if lsm.lat[0] > lsm.lat[-1]:
        lsm = lsm.sortby("lat")
    if lsm.lon.max() > 180:
        lsm = (lsm
               .assign_coords(lon=((lsm.lon + 180) % 360) - 180)
               .sortby("lon"))
    # extract raw boolean mask (NumPy array) to avoid DataArray‐in‐variable issues
    land_mask = (lsm > 0.5).data

    # ───── define output grid as plain NumPy arrays ─────────────────────────
    lat_out = np.arange(-90.00,  90.00 + 0.25, 0.25)
    lon_out = np.arange(-180.00, 180.00,      0.25)
    grid_out = {"lon": lon_out, "lat": lat_out}

    # ───── models / scenarios / periods ────────────────────────────────────
    MODELS   = ["MRI-ESM2-0",
                "MPI-ESM1-2-LR","MIROC6",
                "MIROC-ES2L",
                "INM-CM5-0",
                "INM-CM4-8",
                "GFDL-ESM4",
                "FGOALS-g3",
                "CNRM-ESM2-1",
                "CNRM-CM6-1-HR",
                "CNRM-CM6-1",
                "AWI-CM-1-1-MR",
                "ACCESS-CM2"]

    SCENARIOS = [
        "ssp126",
        "ssp245",
        "ssp370", 
        "ssp585"
    ]
    PERIODS   = {
#        "1995-2024": (1995, 2024),
        "2041-2070": (2041, 2070),
        "2071-2100": (2071, 2100)
    }

    # ───── main processing loop ─────────────────────────────────────────────
    for scen in SCENARIOS:
        print(f"▶ scenario {scen}")
        for mod in MODELS:
            print(f"  • {mod}")
            f_in = f"data/combined/{mod}_{scen}_1993-2100.nc"
            if not os.path.isfile(f_in):
                print("    (missing, skipped)")
                continue

            ds = preprocess(xr.open_dataset(f_in, chunks={"year_month": 120}))   # makes each Dask chunk 120 time steps

            for tag, (y0, y1) in PERIODS.items():
                ds_mean = monthly_mean(ds, y0, y1)

                # build regridder from dict of 1D arrays
                regridder = xe.Regridder(
                    ds_mean, grid_out, "bilinear",
                    extrap_method="nearest_s2d",
                    periodic=True,
                    ignore_degenerate=True
                )
                ds_out = (regridder(ds_mean)           # build a fresh weight matrix
                          .ffill("lat").bfill("lat")   # fills the polar and dateline gaps produced by interpolation
                          .ffill("lon").bfill("lon")
                          .where(land_mask, np.nan))   # set ocean grid-cells to NaN

                # down‐cast floats and write
                for v in ds_out.data_vars:
                    if np.issubdtype(ds_out[v].dtype, np.floating):
                        ds_out[v] = ds_out[v].astype("float32")

                out_dir = "data/mean"
                os.makedirs(out_dir, exist_ok=True)
                f_out = f"{out_dir}/{mod}_{scen}_{tag.replace('-', '.')}.nc"
                ds_out.to_netcdf(
                    f_out,
                    encoding={k: {"zlib": True, "complevel": 4}
                              for k in ds_out.data_vars}
                )
                print(f"    saved → {f_out}")

            ds.close()

    print("✓ all jobs finished")
    client.close()


if __name__ == "__main__":
    freeze_support()
    main()
