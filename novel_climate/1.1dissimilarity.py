#!/usr/bin/env python3
"""
Compute monthly dissimilarity vectors for **every** grid cell (land or sea) and
save them together with the total dissimilarity score.

Changes compared with the previous version
-----------------------------------------
1. **No threshold filtering** – every finite grid cell is processed.
2. **Sea‐area handling** – cells that already contain NaNs (e.g. over ocean)
   are kept as NaN in the output; nothing is masked out.
3. **Grid‑shaped output** – results are written on regular (lat, lon) grids so
   the output can be opened directly as a map.  The monthly dissimilarity
   vector is stored along a third dimension of length 36 (12 months × 3 vars).
"""

import os
import numpy as np
from netCDF4 import Dataset

# -----------------------------------------------------------------------------
# Helper
# -----------------------------------------------------------------------------

def _init_output_arrays(nlat: int, nlon: int):
    """Pre‑allocate output arrays filled with NaNs."""
    dissim_vecs = np.full((nlat, nlon, 36), np.nan, dtype=np.float32)
    return dissim_vecs


# -----------------------------------------------------------------------------
# Core routine for one scenario/period
# -----------------------------------------------------------------------------

def process_scenario_period(
    scenario: str,
    period: str,
    past_lat: np.ndarray,
    past_lon: np.ndarray,
    tasmax_past: np.ndarray,
    tasmin_past: np.ndarray,
    pr_past: np.ndarray,
    tasmax_std: np.ndarray,
    tasmin_std: np.ndarray,
    pr_std: np.ndarray,
):
    """Compute dissimilarity vectors for *all* grid cells."""

    # ---------------------------------------------------------------------
    # 1.  Open future ensemble and analogue files
    # ---------------------------------------------------------------------
    fut_path = f"../climate_0.25/data/ensemble/ensemble_{scenario}_{period}.nc"
    ana_path = f"../climate_0.25/data/analogues/analogues_{scenario}_{period}.nc"

    with Dataset(fut_path, "r") as ds_fut:
        tasmax_future = np.transpose(ds_fut.variables["tasmax"][:], (1, 2, 0))
        tasmin_future = np.transpose(ds_fut.variables["tasmin"][:], (1, 2, 0))
        pr_future = np.transpose(ds_fut.variables["pr"][:], (1, 2, 0))

    with Dataset(ana_path, "r") as ds_ana:
        target_lat = ds_ana.variables["lat"][:]  # 1‑D
        target_lon = ds_ana.variables["lon"][:]  # 1‑D
        dissimilarity = ds_ana.variables["dissimilarity"][:]  # 2‑D (lat×lon)
        result_lat = ds_ana.variables["result_lat"][:]
        result_lon = ds_ana.variables["result_lon"][:]

    nlat, nlon = dissimilarity.shape

    # ---------------------------------------------------------------------
    # 2.  Allocate output arrays (lat × lon × 36)
    # ---------------------------------------------------------------------
    dissim_vecs = _init_output_arrays(nlat, nlon)

    # ---------------------------------------------------------------------
    # 3.  Loop over every grid cell
    # ---------------------------------------------------------------------
    for i in range(nlat):
        for j in range(nlon):
            total_dissim = dissimilarity[i, j]

            # Keep NaNs (sea area) untouched
            if not np.isfinite(total_dissim):
                continue

            # Analogue location → indices in past climatology
            anal_lat = result_lat[i, j]
            anal_lon = result_lon[i, j]
            past_i_arr = np.where(np.isclose(past_lat, anal_lat))[0]
            past_j_arr = np.where(np.isclose(past_lon, anal_lon))[0]

            if past_i_arr.size == 0 or past_j_arr.size == 0:
                # Could not match analogue cell – leave as NaN
                continue

            past_i = past_i_arr[0]
            past_j = past_j_arr[0]

            # Skip if any needed value is NaN (e.g. analogue falls over sea)
            if (
                np.isnan(tasmax_future[i, j, :]).any()
                or np.isnan(tasmin_future[i, j, :]).any()
                or np.isnan(pr_future[i, j, :]).any()
                or np.isnan(tasmax_past[past_i, past_j, :]).any()
                or np.isnan(tasmin_past[past_i, past_j, :]).any()
                or np.isnan(pr_past[past_i, past_j, :]).any()
                or np.isnan(tasmax_std[i, j, :]).any()
                or np.isnan(tasmin_std[i, j, :]).any()
                or np.isnan(pr_std[i, j, :]).any()
            ):
                continue

            # ----------------------------------------------------------------
            #   (future − past) / std  for each of the 3 variables
            # ----------------------------------------------------------------
            diff_tasmax = (
                tasmax_future[i, j, :] - tasmax_past[past_i, past_j, :]
            ) / tasmax_std[i, j, :]
            diff_tasmin = (
                tasmin_future[i, j, :] - tasmin_past[past_i, past_j, :]
            ) / tasmin_std[i, j, :]
            diff_pr = (
                pr_future[i, j, :] - pr_past[past_i, past_j, :]
            ) / pr_std[i, j, :]

            # Concatenate → 36‑component vector
            dissim_vecs[i, j, :] = np.concatenate([diff_tasmax, diff_tasmin, diff_pr])

    # ---------------------------------------------------------------------
    # 4.  Write results to NetCDF (lat × lon × component grid)
    # ---------------------------------------------------------------------
    out_path = f"data/dissim_vectors_{scenario}_{period}.nc"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with Dataset(out_path, "w", format="NETCDF4") as ds_out:
        # Dimensions
        ds_out.createDimension("lat", nlat)
        ds_out.createDimension("lon", nlon)
        ds_out.createDimension("component", 36)

        # Coordinate vars
        lat_var = ds_out.createVariable("lat", "f4", ("lat",))
        lon_var = ds_out.createVariable("lon", "f4", ("lon",))
        lat_var[:] = target_lat
        lon_var[:] = target_lon

        # Data vars
        dissim_var = ds_out.createVariable(
            "dissimilarity_vector", "f4", ("lat", "lon", "component"), fill_value=np.nan
        )
        total_var = ds_out.createVariable(
            "total_dissimilarity", "f4", ("lat", "lon"), fill_value=np.nan
        )

        dissim_var[:, :, :] = dissim_vecs
        total_var[:, :] = dissimilarity  # copy from analogue file

        ds_out.description = (
            "Monthly dissimilarity (future − past)/std for tasmax, tasmin, pr.\n"
            "Vector components 0–11 tasmax, 12–23 tasmin, 24–35 pr.\n"
            "NaNs over ocean are preserved."
        )

    print(
        f"Scenario {scenario}, period {period}: output written → {out_path}"
    )


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main():
    scenarios = [
    "ssp126", 
    "ssp245", 
    "ssp585"
    ]

    periods = [
        "2041.2070", 
        "2071.2100"
        ]

    # --------------------------  Past climatology  ------------------------
    past_path = "../climate_0.25/data/mean/ERA5_mean_1995.2024.nc"
    with Dataset(past_path, "r") as ds_past:
        past_lat = ds_past.variables["lat"][:]
        past_lon = ds_past.variables["lon"][:]
        tasmax_past = np.transpose(ds_past.variables["tasmax"][:], (1, 2, 0))
        tasmin_past = np.transpose(ds_past.variables["tasmin"][:], (1, 2, 0))
        pr_past = np.transpose(ds_past.variables["pr"][:], (1, 2, 0))

    # -----------------------  Ensemble standard deviation  ----------------
    std_path = "../climate_0.25/data/ensemble/std.nc"
    with Dataset(std_path, "r") as ds_std:
        tasmax_std = np.transpose(ds_std.variables["tasmax_std"][:], (1, 2, 0))
        tasmin_std = np.transpose(ds_std.variables["tasmin_std"][:], (1, 2, 0))
        pr_std = np.transpose(ds_std.variables["pr_std"][:], (1, 2, 0))

    # -----------------------------  Loop  ---------------------------------
    for scn in scenarios:
        for per in periods:
            process_scenario_period(
                scn,
                per,
                past_lat,
                past_lon,
                tasmax_past,
                tasmin_past,
                pr_past,
                tasmax_std,
                tasmin_std,
                pr_std,
            )


if __name__ == "__main__":
    main()
