#!/usr/bin/env python3
"""
Re-grid all monthly products from:
  • 5ensemble.py   → data/ensemble/ensemble_<scenario>_<period>.nc  (8 files)      # 4× SSP × 2 periods
  • 6std.py        → data/ensemble/std.nc                                         # 1 file
  • 2.2mean_ear5.py→ data/mean/ERA5_mean_1995.2024.nc                             # 1 file
and save them at 0.5 ° and 1.0 ° resolution, masking each coarse cell to NaN
when >50 % of its underlying 0.25 ° tiles are sea (already NaN).
Result: 10 NetCDFs in      data/regridded_0.5deg/
        10 NetCDFs in      data/regridded_1.0deg/
"""

import os
import numpy as np
import xarray as xr
from typing import List

# ── configuration ────────────────────────────────────────────────
RESOLUTIONS = [0.5, 1.0, 2.0]                      # ° per coarse grid
SCENARIOS   = ["ssp126", "ssp245", "ssp585"]
PERIODS     = ["2041.2070", "2071.2100"]

INFILES: List[str] = (
    [f"data/ensemble/ensemble_{s}_{p}.nc"
     for s in SCENARIOS for p in PERIODS] +   # 8 ensemble products
    ["data/ensemble/std.nc",                  # std   (6std.py)
     "data/mean/ERA5_mean_1995.2024.nc"]      # ERA5  (2.2mean_ear5.py)
)

NATIVE_RES = 0.25                             # original grid step (°)

# ── helpers ──────────────────────────────────────────────────────
def _canonical(ds: xr.Dataset) -> xr.Dataset:
    """Sort lat (S→N) and lon (-180…180)."""
    if ds.lon.max() > 180:
        ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180)
    ds = ds.sortby("lon").sortby("lat")
    return ds

def _build_coarse_mask(ds: xr.Dataset, res: float) -> xr.DataArray:
    """
    Return 2-D mask (1 = land, NaN = sea) on the coarse grid,
    using >50 % land threshold from the native NaN pattern.
    """
    land_bool = ds[list(ds.data_vars)[0]].notnull()        # True = land
    factor    = int(round(res / NATIVE_RES))               # 2 (0.5°) or 4 (1°)

    # mean() on boolean → fraction of land in the block
    frac_land = land_bool.coarsen(lat=factor, lon=factor, boundary="trim").mean()
    coarse_mask = xr.where(frac_land >= 0.5, 1, np.nan)

    # align mask coords to new grid (nearest keeps values intact)
    new_lat = np.arange(-90,  90 + 1e-6, res)              # include +90
    new_lon = np.arange(-180, 180,       res)              # exclude +180
    coarse_mask = coarse_mask.interp(lat=new_lat, lon=new_lon, method="nearest")
    return coarse_mask

def _regrid_dataset(ds: xr.Dataset, res: float) -> xr.Dataset:
    """Linear-interpolate the dataset to the target grid."""
    new_lat = np.arange(-90,  90 + 1e-6, res)
    new_lon = np.arange(-180, 180,       res)
    return ds.interp(lat=new_lat, lon=new_lon, method="linear")

# ── main routine ─────────────────────────────────────────────────
def main() -> None:
    for res in RESOLUTIONS:
        out_dir = f"data/regridded_{res:.1f}deg"
        os.makedirs(out_dir, exist_ok=True)

        for f in INFILES:
            print(f"[{res:.1f}°] processing {os.path.basename(f)}")
            ds_native = _canonical(xr.open_dataset(f))

            # build mask once per file (cheap compared with interp)
            mask = _build_coarse_mask(ds_native, res)

            # interpolate values
            ds_coarse = _regrid_dataset(ds_native, res)

            # enforce sea / land condition
            ds_coarse = ds_coarse.where(mask.notnull())

            # compress & save
            base = os.path.splitext(os.path.basename(f))[0]
            out_path = os.path.join(out_dir, f"{base}_{res:.1f}deg.nc")
            comp = {v: {"zlib": True, "complevel": 4} for v in ds_coarse.data_vars}
            ds_coarse.to_netcdf(out_path, encoding=comp)

if __name__ == "__main__":
    main()
