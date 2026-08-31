
"""Pipeline data products from the ISIMIP3b monthly archives (stage i3)."""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd_common as wd
from i2_aggregate_monthly import MODEL_PREFIX, PERIODS

SECONDS_PER_DAY = 86400.0
ALL_SCENARIOS = ("historical", *wd.SCENARIOS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=None,
                        help="download root (default: wd.isimip_root())")
    parser.add_argument("--resolutions", type=float, nargs="+",
                        default=[0.5, 1.0, 2.0])
    parser.add_argument("--compression", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def find_monthly_file(root: Path, model: str, scenario: str,
                      variable: str) -> Path:
    prefix = MODEL_PREFIX[model]
    pattern = re.compile(
        rf"^{prefix}_{wd.MEMBER}_w5e5_{scenario}_({variable}Adjust|"
        rf"{variable})_global_monthly_\d{{4}}_\d{{4}}\.nc$")
    for directory in (root / "monthly", root / "monthly_derived"):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if pattern.match(path.name):
                    return path
    raise FileNotFoundError(
        f"no monthly {variable} file for {model} {scenario}; run i1/i2")


def read_monthly(path: Path, first: int, last: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with netCDF4.Dataset(path) as handle:
        name = next(v for v in handle.variables
                    if handle[v].ndim == 3 and v not in ("time_bnds",))
        times = handle["time"]
        dates = netCDF4.num2date(times[:], times.units,
                                 getattr(times, "calendar", "standard"))
        years = np.array([d.year for d in dates])
        months = np.array([d.month for d in dates])
        keep = np.flatnonzero((years >= first) & (years <= last))
        expected = (last - first + 1) * 12
        if keep.size != expected:
            raise RuntimeError(f"{path.name}: {keep.size} months in "
                               f"{first}-{last}, expected {expected}")
        order = np.lexsort((months[keep], years[keep]))
        keep = keep[order]
        if not (np.all(np.diff(keep) == 1)):
            raw = handle[name][:][keep]
        else:
            raw = handle[name][keep[0]:keep[-1] + 1]
        data = np.ma.filled(np.ma.masked_invalid(raw), np.nan).astype(
            np.float64)
        if "lat" in handle.variables and "lon" in handle.variables:
            lat = np.asarray(handle["lat"][:], dtype=np.float64)
            lon = np.asarray(handle["lon"][:], dtype=np.float64)
        else:


            if (handle.dimensions["lat"].size, handle.dimensions["lon"].size) \
                    != (360, 720):
                raise RuntimeError(f"{path.name}: no coordinates and not "
                                   "the 0.5-degree ISIMIP grid")
            lat = 89.75 - 0.5 * np.arange(360)
            lon = -179.75 + 0.5 * np.arange(720)
        units = getattr(handle[name], "units", "")
    if "kg" not in units and not units.startswith("K"):
        print(f"  note: {path.name} units '{units}'", flush=True)
    if lat[0] > lat[-1]:
        lat = lat[::-1].copy()
        data = data[:, ::-1]
    wrapped = ((lon + 180.0) % 360.0) - 180.0
    if not np.all(np.diff(wrapped) > 0):
        order = np.argsort(wrapped)
        lon = wrapped[order]
        data = data[:, :, order]
    else:
        lon = wrapped
    return data, lat, lon


def load_land_mask(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with netCDF4.Dataset(root / "static" / "landseamask_no-ant.nc") as handle:
        mask = np.ma.filled(
            np.ma.masked_invalid(handle["mask"][:]), np.nan).astype(
            np.float64)
        if mask.ndim == 3:
            mask = mask[0]
        lat = np.asarray(handle["lat"][:], dtype=np.float64)
        lon = np.asarray(handle["lon"][:], dtype=np.float64)
    if lat[0] > lat[-1]:
        lat = lat[::-1].copy()
        mask = mask[::-1]
    land = np.isfinite(mask) & (mask > 0.5) & (lat[:, None] > -60.0)
    return lat, lon, land


def block_mean(field: np.ndarray, lat: np.ndarray, factor: int,
               min_fraction: float = 0.5) -> np.ndarray:
    *lead, ny, nx = field.shape
    shaped = field.reshape(-1, ny // factor, factor, nx // factor, factor)
    weights = np.cos(np.deg2rad(lat)).reshape(1, ny // factor, factor, 1, 1)
    finite = np.isfinite(shaped)
    weighted = np.where(finite, shaped, 0.0) * weights
    weight_sum = np.where(finite, weights, 0.0).sum(axis=(2, 4))
    total_weight = np.broadcast_to(weights, shaped.shape).sum(axis=(2, 4))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = weighted.sum(axis=(2, 4)) / weight_sum
    mean = np.where(weight_sum / total_weight >= min_fraction, mean, np.nan)
    return mean.reshape(*lead, ny // factor, nx // factor)


def detrended_residuals(yearly: np.ndarray) -> np.ndarray:
    years = yearly.shape[0]
    t = np.arange(years, dtype=np.float64)
    t_center = t - t.mean()
    denominator = float((t_center ** 2).sum())
    x = np.asarray(yearly, dtype=np.float64)
    x_mean = x.mean(axis=0)
    slope = np.tensordot(t_center, x - x_mean, axes=(0, 0)) / denominator
    return (x - x_mean) - t_center.reshape(
        -1, *([1] * (x.ndim - 1))) * slope[None]


def area_mean(field: np.ndarray, lat: np.ndarray) -> float:
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones_like(field)
    finite = np.isfinite(field)
    return float(np.nansum(np.where(finite, field, 0.0) * weights)
                 / np.sum(weights[finite]))


def month_time_axis(first_year: int, n_months: int) -> np.ndarray:
    import datetime

    return netCDF4.date2num(
        [datetime.datetime(first_year + index // 12, index % 12 + 1, 15)
         for index in range(n_months)],
        "days since 1950-01-01", "standard")


VARIABLE_UNITS = {"pr_ln": "ln(mm day-1 + 1)", "tasmax": "K", "tasmin": "K",
                  "pr": "mm day-1", "pr_ln_model_std": "ln(mm day-1 + 1)",
                  "tasmax_model_std": "K", "tasmin_model_std": "K",
                  "reference_model_std": "K"}


def write_dataset(path: Path, variables: dict, lat, lon, attrs: dict,
                  compression: int, first_year: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}.nc")
    with netCDF4.Dataset(temporary, "w") as out:
        sample = next(iter(variables.values()))
        if first_year is not None:
            out.createDimension("time", sample.shape[0])
            var = out.createVariable("time", "f8", ("time",))
            var.units = "days since 1950-01-01"
            var.calendar = "standard"
            var[:] = month_time_axis(first_year, sample.shape[0])
            dims = ("time", "lat", "lon")
        else:
            out.createDimension("month", 12)
            var = out.createVariable("month", "i2", ("month",))
            var[:] = np.arange(1, 13, dtype=np.int16)
            dims = ("month", "lat", "lon")
        out.createDimension("lat", lat.size)
        out.createDimension("lon", lon.size)
        out.createVariable("lat", "f8", ("lat",))[:] = lat
        out.createVariable("lon", "f8", ("lon",))[:] = lon
        for name, values in variables.items():
            handle = out.createVariable(
                name, "f4", dims, zlib=compression > 0,
                complevel=compression, fill_value=np.float32(np.nan))
            handle[:] = values.astype(np.float32)
            if name in VARIABLE_UNITS:
                handle.units = VARIABLE_UNITS[name]
        for key, value in attrs.items():
            out.setncattr(key, value)
        out.setncattr("history",
                      time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                      + " created by Climate_WD/analogues/"
                        "i3_prepare_products.py")
    temporary.replace(path)
    print(f"  wrote {path.relative_to(wd.analogue_data_root().parent)}",
          flush=True)


def write_variability(resolution: float, residuals: np.ndarray,
                      land: np.ndarray, lat, lon, compression: int) -> None:
    n_samples = residuals.shape[0]
    dof = n_samples - 2 * len(wd.MODELS)
    packed = residuals[:, :, land]
    sum_squares = np.einsum("skn,skn->kn", packed, packed)
    sd = np.sqrt(sum_squares / dof)

    n_land = packed.shape[2]
    correlation_packed = np.empty((wd.FEATURE_COUNT, wd.FEATURE_COUNT,
                                   n_land), dtype=np.float32)
    chunk = 8192
    cells = np.moveaxis(packed, 2, 0)
    for start in range(0, n_land, chunk):
        block = np.asarray(cells[start:start + chunk], dtype=np.float64)
        cov = np.einsum("nsj,nsk->njk", block, block)
        scale = np.sqrt(np.einsum("njj->nj", cov))
        scale = np.maximum(scale, wd.SD_FLOOR)
        corr = cov / (scale[:, :, None] * scale[:, None, :])
        correlation_packed[:, :, start:start + chunk] = np.moveaxis(
            corr, 0, 2).astype(np.float32)

    ny, nx = land.shape
    sd_field = np.full((wd.FEATURE_COUNT, ny, nx), np.nan, dtype=np.float32)
    sd_field[:, land] = sd.astype(np.float32)
    corr_field = np.full((wd.FEATURE_COUNT, wd.FEATURE_COUNT, ny, nx),
                         np.nan, dtype=np.float32)
    corr_field[:, :, land] = correlation_packed

    path = wd.variability_path(resolution)
    if path.parent.is_symlink():
        path.parent.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with netCDF4.Dataset(temporary, "w", format="NETCDF4") as out:
        out.createDimension("feature", wd.FEATURE_COUNT)
        out.createDimension("feature_2", wd.FEATURE_COUNT)
        out.createDimension("lat", lat.size)
        out.createDimension("lon", lon.size)
        out.createVariable("feature", "i2", ("feature",))[:] = \
            np.arange(wd.FEATURE_COUNT, dtype=np.int16)
        feature = out.createVariable("feature_name", str, ("feature",))
        feature[:] = np.asarray(wd.feature_names(), dtype=object)
        out.createVariable("lat", "f8", ("lat",))[:] = lat
        out.createVariable("lon", "f8", ("lon",))[:] = lon
        options = dict(zlib=True, complevel=compression,
                       fill_value=np.float32(np.nan))
        var = out.createVariable("standard_deviation", "f4",
                                 ("feature", "lat", "lon"), **options)
        var[:] = sd_field
        var.long_name = ("pooled SD of the linearly detrended historical "
                         "1985-2014 yearly features of the four "
                         "bias-adjusted models")
        var = out.createVariable("correlation", "f4",
                                 ("feature", "feature_2", "lat", "lon"),
                                 **options)
        var[:] = corr_field
        var.long_name = ("36x36 feature correlation of the same pooled "
                         "detrended historical yearly features")
        count = out.createVariable("valid_year_count", "i2", ("lat", "lon"),
                                   zlib=True, complevel=compression,
                                   fill_value=np.int16(0))
        field = np.zeros((lat.size, lon.size), dtype=np.int16)
        field[land] = n_samples
        count[:] = field
        out.title = ("Interannual variability statistics for the "
                     "Wasserstein pipeline sigma null")
        out.sd_source = (f"pooled over {', '.join(wd.MODELS)} ISIMIP3b "
                         "bias-adjusted historical 1985-2014, linearly "
                         "detrended per model and feature; "
                         f"{n_samples} samples, {dof} residual dof")
        out.correlation_source = out.sd_source
        out.correlation_rationale = (
            "a single 30-year record cannot estimate a full-rank 36x36 "
            "correlation (at most 28 dof after detrending); pooling the "
            "four bias-adjusted historical records gives 112 residual "
            "dof of W5E5-calibrated interannual covariability")
        out.reference = wd.LANGE_REFERENCE
        out.w5e5_reference = wd.W5E5_REFERENCE
        out.history = (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                       + " created by Climate_WD/analogues/"
                         "i3_prepare_products.py")
    temporary.replace(path)
    print(f"  wrote {path}", flush=True)


def main() -> int:
    args = parse_args()
    root = args.source or wd.isimip_root()

    if not args.overwrite and all(
            wd.variability_path(r).exists() for r in args.resolutions):
        print("all products exist; use --overwrite")
        return 0

    lat05, lon05, land05 = load_land_mask(root)
    print(f"ISIMIP 0.5 deg grid: {lat05.size}x{lon05.size}, "
          f"{int(land05.sum())} land cells (no Antarctica, > 60S)",
          flush=True)

    grids: dict[float, int | None] = {}
    for resolution in args.resolutions:
        grids[resolution] = (None if resolution == 0.5
                             else int(round(resolution / 0.5)))
    coarse_land = {}
    for resolution, factor in grids.items():
        if factor:
            probe = block_mean(
                np.where(land05, 1.0, np.nan)[None], lat05, factor)[0]
            coarse_land[resolution] = np.isfinite(probe)


    residual_pool: dict[float, list[np.ndarray]] = {
        resolution: [] for resolution in args.resolutions}
    hist_log_clim: dict[float, dict[str, np.ndarray]] = {
        resolution: {} for resolution in args.resolutions}
    hist_phys_clim: dict[float, dict[str, np.ndarray]] = {
        resolution: {} for resolution in args.resolutions}
    ssp_log_clim: dict[float, dict[str, dict[str, np.ndarray]]] = {
        resolution: {ssp: {} for ssp in wd.SCENARIOS}
        for resolution in args.resolutions}

    for model in wd.MODELS:
        for scenario in ALL_SCENARIOS:
            first, last = PERIODS[scenario]
            period = wd.scenario_period(scenario)
            print(f"[{model} {scenario}] reading monthly sources",
                  flush=True)
            fields = {}
            for variable in ("pr", "tasmax", "tasmin"):
                path = find_monthly_file(root, model, scenario, variable)
                data, lat, lon = read_monthly(path, first, last)
                if not (np.allclose(lat, lat05)
                        and np.allclose(lon, lon05)):
                    raise SystemExit(f"{path.name}: grid mismatch with the "
                                     "ISIMIP land mask")
                fields[variable] = data
            fields["pr"] *= SECONDS_PER_DAY

            land_pr = area_mean(
                np.where(land05, fields["pr"].mean(axis=0), np.nan), lat05)
            print(f"  tripwire: land-mean annual precipitation "
                  f"{land_pr:.2f} mm/day", flush=True)
            if not 1.0 < land_pr < 4.0:
                raise SystemExit(
                    f"{model} {scenario}: implausible land-mean "
                    f"precipitation {land_pr:.2f} mm/day; refusing to "
                    "write products")
            crossings = np.count_nonzero(
                (fields["tasmin"] > fields["tasmax"])[:, land05])
            if crossings:
                raise SystemExit(f"{model} {scenario}: {crossings} monthly "
                                 "tasmin > tasmax cells")

            base_attrs = {
                "title": "ISIMIP3b bias-adjusted CMIP6 monthly series, "
                         "ISIMIP grid, land cells",
                "model": model, "member": wd.MEMBER, "scenario": scenario,
                "period": period.replace(".", "-"),
                "bias_adjustment": "ISIMIP3BASD v2.5 onto W5E5 (applied "
                                   "upstream by ISIMIP); " +
                                   wd.LANGE_REFERENCE,
                "land_mask": "ISIMIP landseamask_no-ant, north of 60S",
            }

            for resolution in args.resolutions:
                factor = grids[resolution]
                if factor is None:
                    lat_r, lon_r = lat05, lon05
                    physical = {
                        name: np.where(land05[None], values, np.nan)
                        for name, values in fields.items()}
                else:
                    lat_r = lat05.reshape(-1, factor).mean(axis=1)
                    lon_r = lon05.reshape(-1, factor).mean(axis=1)
                    physical = {
                        name: block_mean(
                            np.where(land05[None], values, np.nan),
                            lat05, factor)
                        for name, values in fields.items()}
                log_monthly = {
                    "pr_ln": np.log1p(np.maximum(physical["pr"], 0.0)),
                    "tasmax": physical["tasmax"],
                    "tasmin": physical["tasmin"]}
                attrs = base_attrs | {
                    "resolution_deg": f"{resolution:.1f}",
                    "precipitation_transformation":
                        "ln((pr + 1 mm day-1) / (1 mm day-1))"}

                series_path = wd.model_series_path(resolution, model,
                                                  scenario)
                if args.overwrite or not series_path.exists():
                    write_dataset(series_path, log_monthly, lat_r, lon_r,
                                  attrs, args.compression, first_year=first)

                years = last - first + 1
                log_clim = {name: values.reshape(
                    years, 12, *values.shape[1:]).mean(axis=0)
                    for name, values in log_monthly.items()}
                phys_clim = {name: values.reshape(
                    years, 12, *values.shape[1:]).mean(axis=0)
                    for name, values in physical.items()}
                root_r = wd.resolution_root(resolution)
                write_dataset(
                    root_r / "log_transformed" / "mean"
                    / f"{model}_{scenario}_{period}.nc",
                    log_clim, lat_r, lon_r,
                    attrs | {"climatology_method":
                             f"mean of monthly values over {first}-{last}"},
                    args.compression)
                write_dataset(
                    root_r / "mean" / f"{model}_{scenario}_{period}.nc",
                    phys_clim, lat_r, lon_r,
                    attrs | {"climatology_method":
                             f"mean of monthly values over {first}-{last}"},
                    args.compression)

                if scenario == "historical":
                    hist_log_clim[resolution][model] = log_clim
                    hist_phys_clim[resolution][model] = phys_clim
                    stacked = np.stack([log_monthly[name]
                                        for name in wd.VARIABLES], axis=1)
                    yearly = wd.monthly_to_yearly_features(stacked)
                    residual_pool[resolution].append(
                        detrended_residuals(yearly).astype(np.float32))
                else:
                    ssp_log_clim[resolution][scenario][model] = log_clim
                del physical, log_monthly
            del fields

    for resolution in args.resolutions:
        lat_r = (lat05 if grids[resolution] is None
                 else lat05.reshape(-1, grids[resolution]).mean(axis=1))
        lon_r = (lon05 if grids[resolution] is None
                 else lon05.reshape(-1, grids[resolution]).mean(axis=1))
        land_r = (land05 if grids[resolution] is None
                  else coarse_land[resolution])
        root_r = wd.resolution_root(resolution)
        print(f"[{resolution:.1f} deg] ensemble and reference products "
              f"({int(land_r.sum())} land cells)", flush=True)

        ensemble_attrs = {
            "period": "2071-2100",
            "ensemble_method": "arithmetic mean over models in analysis "
                               "space; spread is the inter-model standard "
                               "deviation",
            "ddof": np.int16(1),
            "model_count": np.int16(len(wd.MODELS)),
            "models": ", ".join(wd.MODELS),
            "members": ", ".join(wd.MEMBER for _ in wd.MODELS),
            "precipitation_ensemble_space":
                "ln((pr + 1 mm day-1) / (1 mm day-1))",
            "resolution_deg": f"{resolution:.1f}"}
        for scenario in ALL_SCENARIOS:
            period = wd.scenario_period(scenario)
            source = (hist_log_clim[resolution] if scenario == "historical"
                      else ssp_log_clim[resolution][scenario])
            stack = np.stack([np.stack([source[model][name]
                                        for name in wd.VARIABLES])
                              for model in wd.MODELS])
            mean = np.nanmean(stack, axis=0)
            spread = np.nanstd(stack, axis=0, ddof=1)
            values = {}
            for index, name in enumerate(wd.VARIABLES):
                values[name] = mean[index]
                values[f"{name}_model_std"] = spread[index]
            write_dataset(
                root_r / "log_transformed" / "ensemble"
                / f"ensemble_{scenario}_{period}.nc",
                values, lat_r, lon_r,
                ensemble_attrs | {
                    "title": "ISIMIP3b ensemble monthly climatology, "
                             "analysis space",
                    "scenario": scenario,
                    "period": period.replace(".", "-")},
                args.compression)

        reference_attrs = {
            "title": "Reference normals: ensemble mean of the four "
                     "ISIMIP3b bias-adjusted historical climatologies",
            "period": "1985-2014",
            "models": ", ".join(wd.MODELS),
            "rationale": "ISIMIP3BASD maps every model's historical "
                         "distribution onto W5E5, so this ensemble mean "
                         "estimates the W5E5 observational climatology",
            "reference": wd.LANGE_REFERENCE,
            "w5e5_reference": wd.W5E5_REFERENCE,
            "resolution_deg": f"{resolution:.1f}"}
        log_stack = {
            name: np.nanmean(np.stack(
                [hist_log_clim[resolution][model][name]
                 for model in wd.MODELS]), axis=0)
            for name in wd.VARIABLES}
        write_dataset(
            wd.reference_normals_path(resolution),
            log_stack, lat_r, lon_r,
            reference_attrs | {"precipitation_transformation":
                               "ln((pr + 1 mm day-1) / (1 mm day-1))"},
            args.compression)
        phys_stack = {
            name: np.nanmean(np.stack(
                [hist_phys_clim[resolution][model][name]
                 for model in wd.MODELS]), axis=0)
            for name in ("pr", "tasmax", "tasmin")}
        phys_stack["reference_model_std"] = np.nanstd(
            np.stack([hist_phys_clim[resolution][model]["tasmax"]
                      for model in wd.MODELS]), axis=0, ddof=1)
        write_dataset(
            wd.reference_physical_normals_path(resolution),
            phys_stack, lat_r, lon_r, reference_attrs, args.compression)

        residuals = np.concatenate(residual_pool[resolution], axis=0)
        write_variability(resolution, residuals, land_r, lat_r, lon_r,
                          args.compression)
        residual_pool[resolution] = []
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
