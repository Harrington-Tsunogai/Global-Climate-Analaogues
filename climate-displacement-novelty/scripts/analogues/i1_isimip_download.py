
"""Download the ISIMIP3b (Lange 2019) bias-adjusted model data to the ISIMIP archive."""

from __future__ import annotations

import argparse
import os
import csv
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

DEST_ROOT = Path(os.environ.get("CLIMATE_WD_ISIMIP", str(Path(__file__).resolve().parents[2] / "isimip_archive")))

OGGM_MONTHLY = ("https://cluster.klima.uni-bremen.de/~oggm/cmip6/"
                "isimip3b/unflattened/monthly/")
ISIMIP_INPUT = ("https://files.isimip.org/ISIMIP3b/InputData/"
                "climate/atmosphere/bias-adjusted/global/daily")
ISIMIP_SECONDARY = ("https://files.isimip.org/ISIMIP3b/SecondaryInputData/"
                    "climate/atmosphere/bias-adjusted/global/daily")
ISIMIP_MASKS = ("https://files.isimip.org/ISIMIP3b/InputData/"
                "geo_conditions/landseamask/")


MODELS = {
    "GFDL-ESM4": ("GFDL-ESM4", "gfdl-esm4", True),
    "MIROC6": ("MIROC6", "miroc6", False),
    "MPI-ESM1-2-HR": ("MPI-ESM1-2-HR", "mpi-esm1-2-hr", True),
    "MRI-ESM2-0": ("MRI-ESM2-0", "mri-esm2-0", True),
}
MEMBER = "r1i1p1f1"
SCENARIOS = ("historical", "ssp126", "ssp245", "ssp370")
PERIODS = {"historical": (1985, 2014), "ssp126": (2071, 2100),
           "ssp245": (2071, 2100), "ssp370": (2071, 2100)}
DAILY_VARIABLES = ("tasmax", "tasmin")

CHUNK_BYTES = 8 << 20
RETRIES = 5
TIMEOUT = 120

_print_lock = threading.Lock()


def log(message: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def listing(session: requests.Session, url: str) -> list[str]:
    response = session.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    return [match.group(1)
            for match in re.finditer(r'href="([^"?/][^"]*\.nc)"',
                                     response.text)]


def year_overlap(name: str, period: tuple[int, int]) -> bool:
    match = re.search(r"_(\d{4})_(\d{4})\.nc$", name)
    if not match:
        return False
    start, end = int(match.group(1)), int(match.group(2))
    return start <= period[1] and end >= period[0]


def daily_base(model: str, scenario: str) -> str:
    primary = MODELS[model][2]
    if primary and scenario != "ssp245":
        return ISIMIP_INPUT
    return ISIMIP_SECONDARY


def build_manifest(session: requests.Session) -> list[tuple[str, Path]]:
    manifest: list[tuple[str, Path]] = []

    monthly_names = listing(session, OGGM_MONTHLY)
    monthly_pr_missing: list[tuple[str, str]] = []
    for model, (_, prefix, _) in MODELS.items():
        for scenario in SCENARIOS:
            pattern = re.compile(
                rf"^{prefix}_{MEMBER}_w5e5_{scenario}_(prAdjust|pr)_"
                rf"global_monthly_\d{{4}}_\d{{4}}\.nc$")
            matches = [name for name in monthly_names if pattern.match(name)]
            if matches:
                for name in matches:
                    manifest.append((OGGM_MONTHLY + name,
                                     DEST_ROOT / "monthly" / name))
            else:
                monthly_pr_missing.append((model, scenario))

    for model, (dirname, _, _) in MODELS.items():
        for scenario in SCENARIOS:
            base = daily_base(model, scenario)
            url = f"{base}/{scenario}/{dirname}/"
            names = listing(session, url)
            wanted = list(DAILY_VARIABLES)
            if (model, scenario) in monthly_pr_missing:
                wanted.append("pr")
            for variable in wanted:
                tagged = [name for name in names
                          if f"_{variable}_global_daily_" in name
                          and year_overlap(name, PERIODS[scenario])]
                if not tagged:
                    raise RuntimeError(
                        f"no daily {variable} files for {model} {scenario} "
                        f"at {url}")
                for name in tagged:
                    manifest.append(
                        (url + name,
                         DEST_ROOT / "daily" / model / scenario / name))

    for name in ("landseamask.nc", "landseamask_no-ant.nc"):
        manifest.append((ISIMIP_MASKS + name, DEST_ROOT / "static" / name))

    return manifest


def remote_size(session: requests.Session, url: str) -> int:
    response = session.head(url, timeout=TIMEOUT, allow_redirects=True)
    response.raise_for_status()
    return int(response.headers["Content-Length"])


def fetch(session: requests.Session, url: str, destination: Path) -> str:
    expected = remote_size(session, url)
    if destination.exists():
        if destination.stat().st_size == expected:
            return "present"
        log(f"size mismatch, refetching: {destination.name}")
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")

    for attempt in range(1, RETRIES + 1):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset > expected:
                part.unlink()
                offset = 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with session.get(url, stream=True, timeout=TIMEOUT,
                             headers=headers) as response:
                response.raise_for_status()
                mode = "ab" if offset and response.status_code == 206 else "wb"
                with open(part, mode) as sink:
                    for block in response.iter_content(CHUNK_BYTES):
                        sink.write(block)
            if part.stat().st_size != expected:
                raise IOError(
                    f"got {part.stat().st_size} of {expected} bytes")
            part.rename(destination)
            return "downloaded"
        except Exception as error:
            log(f"attempt {attempt}/{RETRIES} failed for "
                f"{destination.name}: {error}")
            time.sleep(min(60, 5 * attempt))
    return "FAILED"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the manifest and total size, fetch "
                             "nothing")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "Climate_WD/i1 (analogue pipeline)"
    log("building manifest from server listings ...")
    manifest = build_manifest(session)
    log(f"{len(manifest)} files in scope")

    sizes: dict[str, int] = {}
    todo: list[tuple[str, Path]] = []
    have = 0
    for url, destination in manifest:
        sizes[url] = remote_size(session, url)
        if (destination.exists()
                and destination.stat().st_size == sizes[url]):
            have += 1
        else:
            todo.append((url, destination))
    total = sum(sizes.values())
    remaining = sum(sizes[url] for url, _ in todo)
    log(f"total {total / 1e9:.1f} GB; already present {have} files; "
        f"to fetch {len(todo)} files, {remaining / 1e9:.1f} GB")

    if args.dry_run:
        for url, destination in manifest:
            state = "have" if (url, destination) not in todo else "todo"
            print(f"  {state}  {sizes[url] / 1e9:6.2f} GB  "
                  f"{destination.relative_to(DEST_ROOT)}")
        return 0

    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    results: dict[Path, str] = {
        destination: "present"
        for url, destination in manifest if (url, destination) not in todo}
    started = time.monotonic()
    done_bytes = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        local = threading.local()

        def worker(url: str, destination: Path) -> tuple[Path, str]:
            if not hasattr(local, "session"):
                local.session = requests.Session()
                local.session.headers["User-Agent"] = session.headers[
                    "User-Agent"]
            return destination, fetch(local.session, url, destination)

        futures = {pool.submit(worker, url, destination): url
                   for url, destination in todo}
        for future in as_completed(futures):
            destination, status = future.result()
            results[destination] = status
            if status == "FAILED":
                failures += 1
                log(f"FAILED {destination.name}")
            else:
                done_bytes += destination.stat().st_size
                elapsed = time.monotonic() - started
                rate = done_bytes / max(elapsed, 1) / 1e6
                log(f"done {destination.name}  "
                    f"[{done_bytes / 1e9:.1f}/{remaining / 1e9:.1f} GB, "
                    f"{rate:.0f} MB/s avg]")

    with open(DEST_ROOT / "download_manifest.csv", "w", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["url", "destination", "bytes", "status"])
        for url, destination in manifest:
            writer.writerow([url, str(destination), sizes[url],
                             results.get(destination, "?")])

    log(f"finished: {len(manifest) - failures}/{len(manifest)} files ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
