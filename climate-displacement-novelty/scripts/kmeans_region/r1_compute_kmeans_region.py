
"""K-Medoids of Wasserstein analogue displacements, run inside each region."""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "kmeans"))

import mapping
import regions as region_definitions

b1 = mapping.load_sibling("b1_compute_kmeans.py")

DEFAULT_CLUSTERS = 20
DEFAULT_N_INIT = 5000
FILE_PATTERN = re.compile(r"^analogues_(?P<scenario>[^_]+)_(?P<period>[\d.]+)\.nc$")
CLUSTER_VARIABLES = (
    *b1.SUMMARY_VARIABLES,
    *b1.CORE_VARIABLES,
    "area_km2",
)
METHOD_REFERENCE = b1.METHOD_REFERENCE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=SCRIPT_DIR.parent / "analogues" / "data" / "analogues_wasserstein",
        help="Directory of analogues_SSP_START.END.nc files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: data/kmeans_<scheme> next to this script",
    )
    parser.add_argument("--files", nargs="+", type=Path)
    parser.add_argument(
        "--scheme",
        default=region_definitions.DEFAULT_SCHEME,
        choices=tuple(region_definitions.SCHEMES),
        help=f"Region scheme (default: {region_definitions.DEFAULT_SCHEME})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=b1.DEFAULT_THRESHOLD,
        help=f"Class 0 above this value (default: {b1.DEFAULT_THRESHOLD:g} sigma)",
    )
    parser.add_argument(
        "--threshold-variable",
        default="sigma_dissimilarity",
        choices=("sigma_dissimilarity", "wasserstein_distance"),
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=DEFAULT_CLUSTERS,
        help=f"K inside every region (default: {DEFAULT_CLUSTERS})",
    )
    parser.add_argument(
        "--region-clusters",
        nargs="+",
        default=(),
        metavar="CODE=K",
        help="Per-region K overrides, e.g. --region-clusters AFR=8 OCE=4",
    )
    parser.add_argument(
        "--min-region-cells",
        type=int,
        default=50,
        help="Regions with fewer clustered cells keep one cluster (default: 50)",
    )
    parser.add_argument(
        "--n-init",
        type=int,
        default=DEFAULT_N_INIT,
        help=(
            f"Random restarts per region (default: {DEFAULT_N_INIT}; the regional "
            "problems are small enough that the global stage's 10,000 restarts "
            "are not needed)"
        ),
    )
    parser.add_argument("--max-iter", type=int, default=b1.DEFAULT_MAX_ITER)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--longitude-scaling", choices=("focal", "legacy"), default="focal"
    )
    parser.add_argument(
        "--no-island-fill",
        action="store_true",
        help=(
            "Drop land cells outside every region polygon instead of giving them "
            "the region of the nearest assigned cell"
        ),
    )
    parser.add_argument(
        "--compression-level", type=int, choices=range(0, 10), default=4, metavar="0..9"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = SCRIPT_DIR / "data" / f"kmeans_{args.scheme}"
    return args


def validate_args(args: argparse.Namespace) -> dict[str, int]:
    if args.n_clusters < 1:
        raise SystemExit("--n-clusters must be at least 1")
    if args.n_init < 1 or args.max_iter < 1:
        raise SystemExit("--n-init and --max-iter must be at least 1")
    if not np.isfinite(args.threshold):
        raise SystemExit("--threshold must be finite")

    codes = {region.code for region in region_definitions.scheme_regions(args.scheme)}
    overrides: dict[str, int] = {}
    for item in args.region_clusters:
        code, _, value = item.partition("=")
        if code not in codes or not value.isdigit() or int(value) < 1:
            raise SystemExit(
                f"--region-clusters expects CODE=K with CODE in {sorted(codes)}: {item!r}"
            )
        overrides[code] = int(value)
    return overrides


def discover_files(args: argparse.Namespace) -> list[Path]:
    if args.files:
        return [path.resolve() for path in args.files]
    if not args.input_dir.is_dir():
        raise SystemExit(f"input directory not found: {args.input_dir}")
    found = sorted(
        path for path in args.input_dir.glob("*.nc") if FILE_PATTERN.match(path.name)
    )
    if not found:
        raise SystemExit(f"no analogues_*.nc files found in {args.input_dir}")
    return found


def analogue_region(
    region_id: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    analogue_lat: np.ndarray,
    analogue_lon: np.ndarray,
) -> np.ndarray:
    latitude_step, longitude_step = mapping.coordinate_steps(latitude, longitude)
    rows = np.rint((analogue_lat - latitude[0]) / latitude_step)


    columns = np.rint(np.mod(analogue_lon - longitude[0], 360.0) / longitude_step)
    valid = np.isfinite(rows) & np.isfinite(columns)
    rows = np.clip(np.nan_to_num(rows), 0, latitude.size - 1).astype(np.intp)
    columns = np.mod(np.nan_to_num(columns), longitude.size).astype(np.intp)
    result = np.where(valid, region_id[rows, columns], 0)
    return result.astype(np.int16)


def cluster_counts(
    regions: list, clustered_per_region: dict[int, int], args, overrides: dict[str, int]
) -> dict[int, int]:
    counts = {}
    for region in regions:
        available = clustered_per_region.get(region.index, 0)
        if available == 0:
            counts[region.index] = 0
            continue
        requested = overrides.get(region.code, args.n_clusters)
        if available < args.min_region_cells:
            requested = 1
        counts[region.index] = int(min(requested, available))
    return counts


def fit_region(
    features: np.ndarray,
    sample_weight: np.ndarray,
    backend: str,
    clusters: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, float]:
    settings = SimpleNamespace(
        n_clusters=clusters,
        n_init=args.n_init,
        max_iter=args.max_iter,
        random_state=args.random_state,
    )
    return b1.fit_kmeans(features, sample_weight, backend, settings)


def validate_existing(path: Path, args: argparse.Namespace, overrides) -> tuple[bool, str]:
    try:
        with netCDF4.Dataset(path) as output:
            output.set_auto_mask(False)
            for name in ("class_id", "region_id", "analogue_region_id", *CLUSTER_VARIABLES):
                if name not in output.variables:
                    return False, f"missing {name}"
            if str(getattr(output, "kmeans_variant", "")) != b1.KMEANS_VARIANT:
                return False, "clustering variant differs"
            if str(getattr(output, "region_scheme", "")) != args.scheme:
                return False, "region scheme differs"
            if str(getattr(output, "threshold_variable", "")) != args.threshold_variable:
                return False, "threshold variable differs"
            if not np.isclose(float(getattr(output, "threshold", np.nan)), args.threshold):
                return False, "threshold differs"
            if int(getattr(output, "n_clusters_per_region", -1)) != args.n_clusters:
                return False, "K per region differs"
            if int(getattr(output, "n_init", -1)) != args.n_init:
                return False, "n_init differs"
            if int(getattr(output, "max_iter", -1)) != args.max_iter:
                return False, "max_iter differs"
            if int(getattr(output, "random_state", -1)) != args.random_state:
                return False, "random state differs"
            if int(getattr(output, "min_region_cells", -1)) != args.min_region_cells:
                return False, "minimum region cells differs"
            expected_scaling = (
                "wrapped(analogue_lon - focal_lon) * cos(focal_lat)"
                if args.longitude_scaling == "focal"
                else "analogue_lon*cos(analogue_lat) - focal_lon*cos(focal_lat)"
            )
            if str(getattr(output, "longitude_scaling", "")) != expected_scaling:
                return False, "longitude scaling differs"
            if int(getattr(output, "island_fill_enabled", -1)) != int(
                not args.no_island_fill
            ):
                return False, "island-fill setting differs"
            recorded = str(getattr(output, "region_cluster_overrides", ""))
            wanted = ", ".join(f"{code}={value}" for code, value in sorted(overrides.items()))
            if recorded != wanted:
                return False, "per-region K overrides differ"
            if (
                str(getattr(output, "kmeans_sample_weighting", ""))
                != b1.KMEANS_SAMPLE_WEIGHTING
            ):
                return False, "K-Means sample weighting differs"
            if (
                str(getattr(output, "kmeans_weight_normalization", ""))
                != b1.KMEANS_WEIGHT_NORMALIZATION
            ):
                return False, "K-Means weight normalization differs"
            if (
                str(getattr(output, "cluster_summary_weighting", ""))
                != b1.CLUSTER_SUMMARY_WEIGHTING
            ):
                return False, "cluster summary weighting differs"
    except Exception as exc:
        return False, f"cannot read output: {exc}"
    return True, "complete"


def write_output(
    destination: Path,
    data: dict,
    classification: np.ndarray,
    region_id: np.ndarray,
    analogue_region_id: np.ndarray,
    distance_km: np.ndarray,
    summaries: dict,
    cluster_region: np.ndarray,
    cluster_local_id: np.ndarray,
    centres: np.ndarray,
    inertia: dict[int, float],
    regions: list,
    islands_filled: int,
    backend: str,
    source_path: Path,
    args: argparse.Namespace,
    overrides: dict[str, int],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.nc")
    temporary.unlink(missing_ok=True)
    clusters = centres.shape[0]
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    compress = dict(zlib=args.compression_level > 0, complevel=args.compression_level)

    try:
        with netCDF4.Dataset(temporary, "w") as output:
            output.createDimension("lat", data["lat"].size)
            output.createDimension("lon", data["lon"].size)
            output.createDimension("cluster", clusters + 1)
            output.createDimension("region", len(regions))
            output.createDimension("feature", centres.shape[1])

            latitude = output.createVariable("lat", "f8", ("lat",))
            latitude.units = "degrees_north"
            latitude[:] = data["lat"]
            longitude = output.createVariable("lon", "f8", ("lon",))
            longitude.units = "degrees_east"
            longitude[:] = data["lon"]

            index = output.createVariable("cluster", "i2", ("cluster",))
            index.long_name = "0 above threshold, 1..N regional k-means cluster"
            index[:] = np.arange(clusters + 1, dtype=np.int16)

            grid = output.createVariable("class_id", "i2", ("lat", "lon"), **compress)
            grid.long_name = (
                "-1 sea or no result, 0 above threshold, "
                "1..N regional k-means cluster (numbered region by region)"
            )
            grid[:] = classification

            region_grid = output.createVariable("region_id", "i2", ("lat", "lon"), **compress)
            region_grid.long_name = "1-based region index, 0 sea or unassigned"
            region_grid[:] = region_id

            analogue_grid = output.createVariable(
                "analogue_region_id", "i2", ("lat", "lon"), **compress
            )
            analogue_grid.long_name = (
                "region containing this cell's analogue, 0 where there is none"
            )
            analogue_grid[:] = analogue_region_id

            distances = output.createVariable(
                "analogue_distance_km",
                "f4",
                ("lat", "lon"),
                fill_value=np.float32(np.nan),
                **compress,
            )
            distances.long_name = "great-circle distance from the focal cell to its analogue"
            distances.units = "km"
            distances[:] = np.where(classification >= 0, distance_km, np.nan)

            for name in CLUSTER_VARIABLES:
                variable = output.createVariable(name, "f4", ("cluster",))
                variable.long_name = (
                    "spherical area represented by the cluster"
                    if name == "area_km2"
                    else b1.SUMMARY_LONG_NAMES.get(name, b1.CORE_LONG_NAMES.get(name))
                )
                if name.endswith("_km"):
                    variable.units = "km"
                elif name.endswith("_km2"):
                    variable.units = "km2"
                elif name.endswith("_lat"):
                    variable.units = "degrees_north"
                elif name.endswith("_lon"):
                    variable.units = "degrees_east"
                variable[:] = np.array(
                    [summaries.get(cid, {}).get(name, np.nan) for cid in range(clusters + 1)],
                    dtype=np.float32,
                )

            region_of_cluster = output.createVariable("cluster_region", "i2", ("cluster",))
            region_of_cluster.long_name = "region index of each cluster, 0 for class 0"
            region_of_cluster[:] = cluster_region
            local_id = output.createVariable("cluster_local_id", "i2", ("cluster",))
            local_id.long_name = "cluster number inside its own region, 1..K"
            local_id[:] = cluster_local_id

            region_index = output.createVariable("region", "i2", ("region",))
            region_index.long_name = "1-based region index"
            region_index[:] = np.array([region.index for region in regions], dtype=np.int16)
            for name, values in (
                ("region_code", [region.code for region in regions]),
                ("region_name", [region.name for region in regions]),
            ):
                variable = output.createVariable(name, str, ("region",))
                for position, value in enumerate(values):
                    variable[position] = value
            region_inertia = output.createVariable("region_inertia", "f8", ("region",))
            region_inertia.long_name = (
                "area-weighted k-means inertia of each region's own fit"
            )
            region_inertia[:] = np.array(
                [inertia.get(region.index, np.nan) for region in regions], dtype=np.float64
            )

            centre_variable = output.createVariable(
                "cluster_center", "f4", ("cluster", "feature")
            )
            centre_variable.long_name = (
                "k-medoids core in feature space (a real member cell)"
            )
            centre_variable.feature_order = (
                "focal_lat, focal_lon*cos(focal_lat), analogue_lat - focal_lat, "
                "longitude displacement"
            )
            padded = np.full((clusters + 1, centres.shape[1]), np.nan, np.float32)
            padded[1:] = centres
            centre_variable[:] = padded

            output.setncatts(
                {
                    "title": (
                        "Per-region K-Medoids clusters of Wasserstein "
                        "analogue displacements (real-member cores)"
                    ),
                    "scenario": str(data["attributes"].get("scenario", "")),
                    "period": str(data["attributes"].get("period", "")),
                    "source_analogue_file": source_path.name,
                    "source_analogue_history": str(data["attributes"].get("history", "")),
                    "region_scheme": args.scheme,
                    "region_count": np.int32(len(regions)),
                    "region_codes": ", ".join(region.code for region in regions),
                    "region_assignment": (
                        "first matching polygon in priority order; land outside "
                        "every polygon takes the region of the nearest assigned cell"
                        if not args.no_island_fill
                        else "first matching polygon in priority order; unassigned land dropped"
                    ),
                    "region_islands_filled": np.int32(islands_filled),
                    "island_fill_enabled": np.int8(not args.no_island_fill),
                    "threshold_variable": args.threshold_variable,
                    "threshold": np.float64(args.threshold),
                    "threshold_note": (
                        f"class 0 cells have {args.threshold_variable} > {args.threshold:g}"
                    ),
                    "n_clusters": np.int32(clusters),
                    "n_clusters_per_region": np.int32(args.n_clusters),
                    "region_cluster_overrides": ", ".join(
                        f"{code}={value}" for code, value in sorted(overrides.items())
                    ),
                    "min_region_cells": np.int32(args.min_region_cells),
                    "n_init": np.int32(args.n_init),
                    "max_iter": np.int32(args.max_iter),
                    "random_state": np.int32(args.random_state),
                    "kmeans_backend": backend,
                    "kmeans_variant": b1.KMEANS_VARIANT,
                    "core_definition": (
                        "each cluster core is the member cell whose feature "
                        "vector is nearest the cluster's area-weighted mean "
                        "after Lloyd refinement; core_* variables give that "
                        "cell's actual focal and analogue coordinates"
                    ),
                    "kmeans_scope": "one independent fit per region",
                    "kmeans_sample_weighting": b1.KMEANS_SAMPLE_WEIGHTING,
                    "kmeans_weight_normalization": b1.KMEANS_WEIGHT_NORMALIZATION,
                    "cluster_summary_weighting": b1.CLUSTER_SUMMARY_WEIGHTING,
                    "feature_order": (
                        "focal_lat, focal_lon*cos(focal_lat), "
                        "analogue_lat - focal_lat, longitude displacement"
                    ),
                    "longitude_scaling": (
                        "wrapped(analogue_lon - focal_lon) * cos(focal_lat)"
                        if args.longitude_scaling == "focal"
                        else "analogue_lon*cos(analogue_lat) - focal_lon*cos(focal_lat)"
                    ),
                    "distance_metric": (
                        f"great-circle distance on a sphere with radius "
                        f"{b1.EARTH_RADIUS_KM} km"
                    ),
                    "cluster_longitude_summary": (
                        "area-weighted circular mean; latitude summaries are "
                        "area-weighted arithmetic means"
                    ),
                    "area_definition": (
                        "exact spherical cell area "
                        "R^2 dlon (sin(north_bound) - sin(south_bound)); "
                        "bounds clipped at poles"
                    ),
                    "note": (
                        "class_id -1 sea or no result, 0 above threshold, 1..N "
                        "clusters numbered region by region; cluster index 0 "
                        "summarises the above-threshold class of the whole domain"
                    ),
                    "method_reference": METHOD_REFERENCE,
                    "history": (
                        f"{timestamp} created by "
                        "Climate_WD/kmeans_region/r1_compute_kmeans_region.py"
                    ),
                }
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def process_file(
    source_path: Path, args: argparse.Namespace, overrides: dict[str, int], backend: str
) -> None:
    destination = args.output_dir / source_path.name.replace("analogues_", "kmeans_", 1)
    if destination.exists() and not args.overwrite:
        valid, reason = validate_existing(destination, args, overrides)
        if valid:
            print(f"    exists, skipped: {destination.name}")
            return
        print(f"    regenerating {destination.name}: {reason}")

    data = b1.read_analogues(source_path, args.threshold_variable)
    latitude, longitude = data["lat"], data["lon"]
    focal_lat, focal_lon = np.meshgrid(latitude, longitude, indexing="ij")
    dissimilarity = data["dissimilarity"]

    above_threshold, clustered = b1.classify(
        dissimilarity, data["analogue_lat"], data["analogue_lon"], args.threshold
    )
    searched = above_threshold | clustered
    if not clustered.any():
        raise SystemExit(
            f"{source_path.name}: no cell is at or below "
            f"{args.threshold_variable} {args.threshold:g}"
        )

    regions = region_definitions.scheme_regions(args.scheme)
    region_id, islands_filled = region_definitions.assign_grid(
        latitude, longitude, searched, regions, fill=not args.no_island_fill
    )
    unassigned = int(np.count_nonzero(searched & (region_id == 0)))
    clustered &= region_id > 0
    above_threshold &= region_id > 0

    distance_km = np.where(
        searched,
        b1.great_circle_km(focal_lat, focal_lon, data["analogue_lat"], data["analogue_lon"]),
        np.nan,
    )
    areas = mapping.area_weights(latitude, longitude)

    per_region = {
        region.index: int(np.count_nonzero(clustered & (region_id == region.index)))
        for region in regions
    }
    counts = cluster_counts(regions, per_region, args, overrides)
    print(
        f"    {int(searched.sum())} searched cells, "
        f"{int(above_threshold.sum())} above threshold, "
        f"{int(clustered.sum())} clustered, "
        f"{islands_filled} island cells assigned by nearest neighbour"
        + (f", {unassigned} dropped" if unassigned else "")
    )

    classification = np.full(dissimilarity.shape, -1, dtype=np.int16)
    classification[above_threshold] = 0
    centres: list[np.ndarray] = []
    cluster_region = [0]
    cluster_local_id = [0]
    inertia: dict[int, float] = {}
    core_pairs: dict[int, dict[str, float]] = {}
    offset = 0

    for region in regions:
        selected = clustered & (region_id == region.index)
        clusters = counts[region.index]
        if clusters == 0:
            print(f"      {region.code:<4} no clustered cell")
            continue
        features = b1.build_features(
            focal_lat[selected],
            focal_lon[selected],
            data["analogue_lat"][selected],
            data["analogue_lon"][selected],
            args.longitude_scaling,
        )
        labels, region_centres, init_inertia = fit_region(
            features, areas[selected], backend, clusters, args
        )
        labels, core_indices, region_inertia, iterations = b1.refine_to_medoids(
            features, areas[selected], labels, region_centres, args.max_iter
        )
        region_centres = np.asarray(features, dtype=np.float64)[core_indices]
        classification[selected] = (labels + offset + 1).astype(np.int16)
        centres.append(region_centres)
        for position, member in enumerate(core_indices):
            core_pairs[offset + 1 + position] = {
                "core_focal_lat": float(focal_lat[selected][member]),
                "core_focal_lon": float(focal_lon[selected][member]),
                "core_analogue_lat": float(data["analogue_lat"][selected][member]),
                "core_analogue_lon": float(data["analogue_lon"][selected][member]),
            }
        cluster_region.extend([region.index] * region_centres.shape[0])
        cluster_local_id.extend(range(1, region_centres.shape[0] + 1))
        inertia[region.index] = region_inertia
        offset += region_centres.shape[0]
        print(
            f"      {region.code:<4} {int(selected.sum()):>7} cells, "
            f"K={region_centres.shape[0]}, inertia {init_inertia:,.1f} -> "
            f"{region_inertia:,.1f} ({iterations} medoid iterations)"
        )

    if not centres:
        raise SystemExit(f"{source_path.name}: no region produced a cluster")

    summaries = {}
    for cluster_id in range(offset + 1):
        if not np.any(classification == cluster_id):
            continue
        summary = b1.summarise(
            classification,
            cluster_id,
            distance_km,
            data["sigma"],
            focal_lat,
            focal_lon,
            data["analogue_lat"],
            data["analogue_lon"],
            areas,
        )
        summary["area_km2"] = float(areas[classification == cluster_id].sum())
        summary.update(core_pairs.get(cluster_id, {}))
        summaries[cluster_id] = summary

    write_output(
        destination,
        data,
        classification,
        region_id,
        analogue_region(
            region_id, latitude, longitude, data["analogue_lat"], data["analogue_lon"]
        ),
        distance_km,
        summaries,
        np.array(cluster_region, dtype=np.int16),
        np.array(cluster_local_id, dtype=np.int16),
        np.concatenate(centres, axis=0),
        inertia,
        regions,
        islands_filled,
        backend,
        source_path,
        args,
        overrides,
    )
    print(f"    wrote {destination} ({offset} clusters in {len(inertia)} regions)")


def run_self_test() -> None:
    region_definitions.run_self_test()

    latitude = np.array([-10.0, 0.0, 10.0])
    longitude = np.array([-90.0, 0.0, 90.0])
    region_id = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]], dtype=np.int16)
    analogue_lat = np.array([[0.0, 10.0, -10.0]] * 3)
    analogue_lon = np.array([[90.0, -90.0, 0.0]] * 3)
    found = analogue_region(region_id, latitude, longitude, analogue_lat, analogue_lon)
    assert found.tolist() == [[3, 1, 2]] * 3, found


    edge = analogue_region(
        region_id,
        latitude,
        longitude,
        np.array([[0.0]]),
        np.array([[-90.0 - 360.0]]),
    )
    assert edge.tolist() == [[1]], edge


    missing = analogue_region(
        region_id, latitude, longitude, np.array([[np.nan]]), np.array([[np.nan]])
    )
    assert missing.tolist() == [[0]], missing

    regions = region_definitions.scheme_regions("broad6")
    settings = SimpleNamespace(n_clusters=6, min_region_cells=50)
    counts = cluster_counts(regions, {1: 1000, 2: 20, 3: 4}, settings, {"EUR": 3})
    assert counts[1] == 6, counts
    assert counts[2] == 1, counts
    assert counts[3] == 1, counts
    assert counts[6] == 0, counts
    counts = cluster_counts(regions, {2: 1000}, settings, {"EUR": 3})
    assert counts[2] == 3, counts
    print("self-test passed")


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    overrides = validate_args(args)

    backend = b1.choose_backend(args.backend)
    regions = region_definitions.scheme_regions(args.scheme)
    print(
        f"K-Means backend: {backend}; sample weights: "
        f"{b1.KMEANS_SAMPLE_WEIGHTING} ({b1.KMEANS_WEIGHT_NORMALIZATION}); "
        f"scheme {args.scheme} "
        f"({len(regions)} regions: {', '.join(region.code for region in regions)})"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for source_path in discover_files(args):
        print(f"Clustering {source_path.name}")
        process_file(source_path, args, overrides, backend)


if __name__ == "__main__":
    main()
