
"""Aggregate the ISIMIP3b daily archive to monthly means (stage i2)."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd_common as wd

MODEL_PREFIX = {"GFDL-ESM4": "gfdl-esm4", "MIROC6": "miroc6",
                "MPI-ESM1-2-HR": "mpi-esm1-2-hr", "MRI-ESM2-0": "mri-esm2-0"}
PERIODS = {"historical": wd.REFERENCE_YEARS,
           "ssp126": wd.FUTURE_YEARS,
           "ssp245": wd.FUTURE_YEARS,
           "ssp370": wd.FUTURE_YEARS}

PLAUSIBLE = {"tasmax": (150.0, 350.0), "tasmin": (150.0, 350.0),
             "pr": (0.0, 0.01)}


def tasks(root: Path) -> list[tuple[str, str, str]]:
    combos = []
    for model in wd.MODELS:
        for scenario in ("historical", *wd.SCENARIOS):
            for variable in ("tasmax", "tasmin"):
                combos.append((model, scenario, variable))

            monthly = root / "monthly"
            prefix = MODEL_PREFIX[model]
            pattern = re.compile(
                rf"^{prefix}_{wd.MEMBER}_w5e5_{scenario}_(prAdjust|pr)_"
                rf"global_monthly_\d{{4}}_\d{{4}}\.nc$")
            if not any(pattern.match(p.name) for p in monthly.glob("*.nc")):
                combos.append((model, scenario, "pr"))
    return combos


def output_path(root: Path, model: str, scenario: str,
                variable: str) -> Path:
    first, last = PERIODS[scenario]
    name = (f"{MODEL_PREFIX[model]}_{wd.MEMBER}_w5e5_{scenario}_{variable}"
            f"_global_monthly_{first}_{last}.nc")
    return root / "monthly_derived" / name


def aggregate(root: Path, model: str, scenario: str,
              variable: str) -> str:
    first, last = PERIODS[scenario]
    destination = output_path(root, model, scenario, variable)
    if destination.exists():
        return "present"
    source_dir = root / "daily" / model / scenario
    files = sorted(source_dir.glob(f"*_{variable}_global_daily_*.nc"))
    files = [path for path in files
             if (match := re.search(r"_(\d{4})_(\d{4})\.nc$", path.name))
             and int(match.group(1)) <= last
             and int(match.group(2)) >= first]
    if not files:
        raise RuntimeError(f"no daily files for {model} {scenario} "
                           f"{variable} under {source_dir}")

    n_months = (last - first + 1) * 12
    sums = counts = None
    lat = lon = None
    for path in files:
        with netCDF4.Dataset(path) as handle:
            if lat is None:
                lat = np.asarray(handle["lat"][:], dtype=np.float64)
                lon = np.asarray(handle["lon"][:], dtype=np.float64)
                sums = np.zeros((n_months, lat.size, lon.size),
                                dtype=np.float64)
                counts = np.zeros(n_months, dtype=np.int32)
            times = handle["time"]
            dates = netCDF4.num2date(times[:], times.units,
                                     getattr(times, "calendar", "standard"))
            years = np.array([d.year for d in dates])
            months = np.array([d.month for d in dates])
            in_range = (years >= first) & (years <= last)
            data = handle[variable]
            for month_key in np.unique(
                    (years * 12 + months - 1)[in_range]):
                indices = np.flatnonzero(
                    (years * 12 + months - 1) == month_key)
                slot = int(month_key) - first * 12
                block = np.ma.filled(
                    np.ma.masked_invalid(data[indices[0]:indices[-1] + 1]),
                    np.nan).astype(np.float64)
                sums[slot] += block.sum(axis=0)
                counts[slot] += block.shape[0]
    if (counts < 28).any():
        raise RuntimeError(
            f"{model} {scenario} {variable}: incomplete months "
            f"(min {counts.min()} days); daily archive incomplete?")
    monthly = (sums / counts[:, None, None]).astype(np.float32)

    low, high = PLAUSIBLE[variable]
    finite = monthly[np.isfinite(monthly)]
    if finite.size and not (low <= finite.min() and finite.max() <= high):
        raise RuntimeError(
            f"{model} {scenario} {variable}: monthly means outside "
            f"[{low}, {high}] ({finite.min():.3g}..{finite.max():.3g}); "
            "refusing to write")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    with netCDF4.Dataset(temporary, "w") as out:
        out.createDimension("time", n_months)
        out.createDimension("lat", lat.size)
        out.createDimension("lon", lon.size)
        var = out.createVariable("time", "f8", ("time",))
        var.units = "days since 1850-01-01"
        var.calendar = "standard"
        import datetime

        var[:] = netCDF4.date2num(
            [datetime.datetime(year, month, 15)
             for year in range(first, last + 1) for month in range(1, 13)],
            var.units, var.calendar)
        out.createVariable("lat", "f8", ("lat",))[:] = lat
        out.createVariable("lon", "f8", ("lon",))[:] = lon
        data = out.createVariable(variable, "f4", ("time", "lat", "lon"),
                                  zlib=True, complevel=4,
                                  fill_value=np.float32(np.nan))
        data[:] = monthly
        data.long_name = f"monthly mean of daily {variable}"
        data.units = "K" if variable.startswith("tas") else "kg m-2 s-1"
        out.model = model
        out.member = wd.MEMBER
        out.scenario = scenario
        out.aggregation = "calendar-month mean of the ISIMIP3b daily field"
        out.source_files = ", ".join(path.name for path in files)
        out.reference = wd.LANGE_REFERENCE
        out.history = (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                       + " created by Climate_WD/analogues/"
                         "i2_aggregate_monthly.py")
    temporary.replace(destination)
    return "written"


def worker(task: tuple[str, str, str, str]) -> tuple[str, str]:
    root, model, scenario, variable = task
    label = f"{model} {scenario} {variable}"
    started = time.monotonic()
    try:
        status = aggregate(Path(root), model, scenario, variable)
    except Exception as error:
        return label, f"FAILED: {error}"
    return label, f"{status} ({time.monotonic() - started:.0f}s)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=None,
                        help="download root (default: wd.isimip_root())")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.source or wd.isimip_root()

    combos = tasks(root)
    pending = [(str(root), *combo) for combo in combos
               if not output_path(root, *combo).exists()]
    print(f"{len(combos)} combinations, {len(pending)} to aggregate",
          flush=True)
    if not pending:
        return 0
    failures = 0
    with multiprocessing.Pool(args.workers) as pool:
        for label, status in pool.imap_unordered(worker, pending):
            print(f"  {label}: {status}", flush=True)
            failures += status.startswith("FAILED")
    print(f"done ({failures} failures)", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
