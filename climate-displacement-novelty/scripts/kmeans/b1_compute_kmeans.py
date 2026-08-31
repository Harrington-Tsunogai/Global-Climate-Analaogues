
"""Cluster Wasserstein analogue displacements with K-Medoids."""

from __future__ import annotations

import argparse
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np

import mapping


EARTH_RADIUS_KM = 6371.0088
DEFAULT_THRESHOLD = 2.0


DEFAULT_CLUSTERS = 30
DEFAULT_N_INIT = 10000
DEFAULT_MAX_ITER = 300
FILE_PATTERN = re.compile(r"^analogues_(?P<scenario>[^_]+)_(?P<period>[\d.]+)\.nc$")
SUMMARY_VARIABLES = (
    "cell_count",
    "mean_distance_km",
    "median_distance_km",
    "maximum_distance_km",
    "mean_sigma_dissimilarity",
    "focal_lat",
    "focal_lon",
    "analogue_lat",
    "analogue_lon",
)
SUMMARY_LONG_NAMES = {
    "cell_count": "number of grid cells",
    "mean_distance_km": "area-weighted mean analogue distance",
    "median_distance_km": "area-weighted median analogue distance",
    "maximum_distance_km": "maximum analogue distance",
    "mean_sigma_dissimilarity": "area-weighted mean sigma dissimilarity",
    "focal_lat": "area-weighted mean focal latitude",
    "focal_lon": "area-weighted circular mean focal longitude",
    "analogue_lat": "area-weighted mean analogue latitude",
    "analogue_lon": "area-weighted circular mean analogue longitude",
}
CORE_VARIABLES = (
    "core_focal_lat",
    "core_focal_lon",
    "core_analogue_lat",
    "core_analogue_lon",
)
CORE_LONG_NAMES = {
    "core_focal_lat": "focal latitude of the cluster core (real member cell)",
    "core_focal_lon": "focal longitude of the cluster core (real member cell)",
    "core_analogue_lat": "analogue latitude of the cluster core's real pair",
    "core_analogue_lon": "analogue longitude of the cluster core's real pair",
}
KMEANS_VARIANT = (
    "k-medoids: real-member cores, squared Euclidean, Lloyd refinement "
    "initialised from a weighted k-means fit"
)
METHOD_REFERENCE = (
    "Mahony, C. R., Cannon, A. J., Wang, T., and Aitken, S. N. (2017), "
    "Global Change Biology 23, 3934-3955, https://doi.org/10.1111/gcb.13645"
)
KMEANS_SAMPLE_WEIGHTING = "exact spherical grid-cell area"
KMEANS_WEIGHT_NORMALIZATION = "mean 1 over the cells passed to each fit"
CLUSTER_SUMMARY_WEIGHTING = "exact spherical grid-cell area"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=script_dir.parent / "analogues" / "data" / "analogues_wasserstein",
        help=(
            "Directory of analogues_SSP_START.END.nc files (default: the stage-w1 "
            "products next door in analogues/data)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "data" / "kmeans",
        help="Directory for kmeans_SSP_START.END.nc files",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        help="Specific analogue files (default: every analogue file in input-dir)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=(
            "Cells with dissimilarity above this value become class 0 "
            f"(default: {DEFAULT_THRESHOLD:g} sigma)"
        ),
    )
    parser.add_argument(
        "--threshold-variable",
        default="sigma_dissimilarity",
        choices=("sigma_dissimilarity", "wasserstein_distance"),
        help="Variable the threshold applies to (default: sigma_dissimilarity)",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=DEFAULT_CLUSTERS,
        help=f"K (default: {DEFAULT_CLUSTERS})",
    )
    parser.add_argument(
        "--n-init",
        type=int,
        default=DEFAULT_N_INIT,
        help=f"Random restarts (default: {DEFAULT_N_INIT})",
    )
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="auto selects cuML when it can initialize a device",
    )
    parser.add_argument(
        "--longitude-scaling",
        choices=("focal", "legacy"),
        default="focal",
        help=(
            "focal: wrapped displacement scaled by cos(focal lat); "
            "legacy: unwrapped difference of independently scaled longitudes"
        ),
    )
    parser.add_argument(
        "--compression-level", type=int, choices=range(0, 10), default=4, metavar="0..9"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run a small deterministic feature/summary test and exit",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.n_clusters < 1:
        raise SystemExit("--n-clusters must be at least 1")
    if args.n_init < 1:
        raise SystemExit("--n-init must be at least 1")
    if args.max_iter < 1:
        raise SystemExit("--max-iter must be at least 1")
    if not np.isfinite(args.threshold):
        raise SystemExit("--threshold must be finite")


def wrap_longitude(delta: np.ndarray) -> np.ndarray:
    return (delta + 180.0) % 360.0 - 180.0


def great_circle_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1r, lon1r, lat2r, lon2r = (
        np.radians(lat1),
        np.radians(lon1),
        np.radians(lat2),
        np.radians(lon2),
    )
    inner = (
        np.sin((lat2r - lat1r) / 2.0) ** 2
        + np.cos(lat1r) * np.cos(lat2r) * np.sin((lon2r - lon1r) / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(inner, 0.0, 1.0)))


def circular_mean_longitude(
    values: np.ndarray, weights: np.ndarray | None = None
) -> float:
    radians = np.radians(values.astype(np.float64))
    if weights is None:
        weights = np.ones(radians.shape, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    if total <= 0.0:
        return float("nan")
    return float(
        np.degrees(
            np.arctan2(
                np.sum(np.sin(radians) * weights) / total,
                np.sum(np.cos(radians) * weights) / total,
            )
        )
    )


def build_features(
    focal_lat: np.ndarray,
    focal_lon: np.ndarray,
    analogue_lat: np.ndarray,
    analogue_lon: np.ndarray,
    scaling: str,
) -> np.ndarray:
    focal_cos = np.cos(np.deg2rad(focal_lat))
    if scaling == "legacy":
        longitude_position = focal_lon * focal_cos
        longitude_offset = (
            analogue_lon * np.cos(np.deg2rad(analogue_lat)) - longitude_position
        )
    else:
        longitude_position = focal_lon * focal_cos
        longitude_offset = wrap_longitude(analogue_lon - focal_lon) * focal_cos
    return np.stack(
        [
            focal_lat,
            longitude_position,
            analogue_lat - focal_lat,
            longitude_offset,
        ],
        axis=1,
    ).astype(np.float32)


def choose_backend(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        import cupy
        from cuml.cluster import KMeans
    except Exception as exc:
        if requested == "cuda":
            raise SystemExit(f"cuML/CuPy unavailable: {exc}")
        return "cpu"
    try:
        import cupy

        cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        if requested == "cuda":
            raise SystemExit(f"no usable CUDA device: {exc}")
        return "cpu"
    return "cuda"


def fit_kmeans(
    features: np.ndarray,
    sample_weight: np.ndarray,
    backend: str,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, float]:
    clusters = min(args.n_clusters, features.shape[0])
    if clusters < args.n_clusters:
        print(
            f"    only {features.shape[0]} cells available; K reduced to {clusters}"
        )
    weights = normalise_sample_weight(sample_weight, features.shape[0])
    if backend == "cuda":
        import cupy as cp
        from cuml.cluster import KMeans as cuKMeans

        model = cuKMeans(
            n_clusters=clusters,
            n_init=args.n_init,
            max_iter=args.max_iter,
            init="scalable-k-means++",
            random_state=args.random_state,
        ).fit(cp.asarray(features), sample_weight=cp.asarray(weights))
        return (
            cp.asnumpy(model.labels_).astype(np.int32),
            cp.asnumpy(model.cluster_centers_).astype(np.float64),
            float(model.inertia_),
        )

    from sklearn.cluster import KMeans

    if args.n_init > 100:
        print(
            f"    warning: {args.n_init} CPU restarts of {features.shape[0]} cells "
            "will be slow; --n-init 10 is usually enough for a CPU check"
        )
    model = KMeans(
        n_clusters=clusters,
        n_init=args.n_init,
        max_iter=args.max_iter,
        init="k-means++",
        random_state=args.random_state,
    ).fit(features, sample_weight=weights)
    return (
        model.labels_.astype(np.int32),
        model.cluster_centers_.astype(np.float64),
        float(model.inertia_),
    )


def refine_to_medoids(
    features: np.ndarray,
    sample_weight: np.ndarray,
    labels: np.ndarray,
    centres: np.ndarray,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    points = np.asarray(features, dtype=np.float64)
    weights = normalise_sample_weight(sample_weight, points.shape[0]).astype(
        np.float64
    )
    labels = np.asarray(labels, dtype=np.int32).copy()
    means = np.asarray(centres, dtype=np.float64).copy()
    clusters = means.shape[0]
    core_indices = np.full(clusters, -1, dtype=np.int64)

    for iteration in range(1, max_iter + 1):


        for cluster in range(clusters):
            members = np.flatnonzero(labels == cluster)
            if members.size == 0:
                continue
            nearest = np.argmin(
                ((points[members] - means[cluster]) ** 2).sum(axis=1)
            )
            core_indices[cluster] = members[nearest]
        if np.any(core_indices < 0):
            raise ValueError("k-means left a cluster with no members")
        cores = points[core_indices]

        best_distance = np.full(points.shape[0], np.inf)
        new_labels = np.zeros(points.shape[0], dtype=np.int32)
        for cluster in range(clusters):
            distance = ((points - cores[cluster]) ** 2).sum(axis=1)
            better = distance < best_distance
            new_labels[better] = cluster
            best_distance[better] = distance[better]

        converged = bool(np.array_equal(new_labels, labels))
        labels = new_labels
        if converged:
            break

        totals = np.bincount(labels, weights=weights, minlength=clusters)
        occupied = totals > 0.0
        for column in range(points.shape[1]):
            sums = np.bincount(
                labels, weights=weights * points[:, column], minlength=clusters
            )
            means[occupied, column] = sums[occupied] / totals[occupied]

    inertia = float((weights * best_distance).sum())
    return labels, core_indices, inertia, iteration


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


def read_analogues(path: Path, threshold_variable: str) -> dict:
    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        required = ("lat", "lon", "analogue_lat", "analogue_lon", threshold_variable)
        missing = [name for name in required if name not in source.variables]
        if missing:
            raise SystemExit(f"{path.name} is missing {', '.join(missing)}")
        data = {
            "lat": np.asarray(source["lat"][:], dtype=np.float64),
            "lon": np.asarray(source["lon"][:], dtype=np.float64),
            "analogue_lat": np.asarray(source["analogue_lat"][:], dtype=np.float64),
            "analogue_lon": np.asarray(source["analogue_lon"][:], dtype=np.float64),
            "dissimilarity": np.asarray(source[threshold_variable][:], dtype=np.float64),
            "attributes": {name: source.getncattr(name) for name in source.ncattrs()},
        }
        if "sigma_dissimilarity" in source.variables:
            data["sigma"] = np.asarray(
                source["sigma_dissimilarity"][:], dtype=np.float64
            )
        else:
            data["sigma"] = data["dissimilarity"]
    return data


def classify(
    dissimilarity: np.ndarray,
    analogue_lat: np.ndarray,
    analogue_lon: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    searched = (
        ~np.isnan(dissimilarity)
        & np.isfinite(analogue_lat)
        & np.isfinite(analogue_lon)
    )
    above_threshold = searched & (dissimilarity > threshold)
    return above_threshold, searched & ~above_threshold


def normalise_sample_weight(sample_weight: np.ndarray, sample_count: int) -> np.ndarray:
    weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.shape != (sample_count,):
        raise ValueError(
            f"sample_weight shape {weights.shape} does not match "
            f"{sample_count} feature rows"
        )
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("sample_weight must contain finite positive cell areas")
    return (weights / weights.mean()).astype(np.float32)


def finite_weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    usable = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(usable):
        return float("nan")
    return float(np.average(values[usable], weights=weights[usable]))


def validate_existing(path: Path, args: argparse.Namespace) -> tuple[bool, str]:
    try:
        with netCDF4.Dataset(path) as output:
            output.set_auto_mask(False)
            for name in (
                "class_id",
                "analogue_distance_km",
                *SUMMARY_VARIABLES,
                *CORE_VARIABLES,
            ):
                if name not in output.variables:
                    return False, f"missing {name}"
            if str(getattr(output, "kmeans_variant", "")) != KMEANS_VARIANT:
                return False, "clustering variant differs"
            classification = np.asarray(output["class_id"][:])
            if classification.min() < -1:
                return False, "class_id below -1"
            clusters = output.dimensions["cluster"].size - 1
            clustered_cells = int((classification > 0).sum())
            if clusters not in {args.n_clusters, clustered_cells}:
                return False, f"{clusters} clusters, requested {args.n_clusters}"
            if int(getattr(output, "n_init", -1)) != args.n_init:
                return False, "n_init differs"
            if int(getattr(output, "max_iter", -1)) != args.max_iter:
                return False, "max_iter differs"
            if int(getattr(output, "random_state", -1)) != args.random_state:
                return False, "random state differs"
            if str(getattr(output, "threshold_variable", "")) != args.threshold_variable:
                return False, "threshold variable differs"
            if not np.isclose(float(getattr(output, "threshold", np.nan)), args.threshold):
                return False, "threshold differs"
            expected_scaling = (
                "wrapped(analogue_lon - focal_lon) * cos(focal_lat)"
                if args.longitude_scaling == "focal"
                else "analogue_lon*cos(analogue_lat) - focal_lon*cos(focal_lat)"
            )
            if str(getattr(output, "longitude_scaling", "")) != expected_scaling:
                return False, "longitude scaling differs"
            if (
                str(getattr(output, "kmeans_sample_weighting", ""))
                != KMEANS_SAMPLE_WEIGHTING
            ):
                return False, "K-Means sample weighting differs"
            if (
                str(getattr(output, "kmeans_weight_normalization", ""))
                != KMEANS_WEIGHT_NORMALIZATION
            ):
                return False, "K-Means weight normalization differs"
            if (
                str(getattr(output, "cluster_summary_weighting", ""))
                != CLUSTER_SUMMARY_WEIGHTING
            ):
                return False, "cluster summary weighting differs"
    except Exception as exc:
        return False, f"cannot read output: {exc}"
    return True, "complete"


def summarise(
    classification: np.ndarray,
    cluster_id: int,
    distance_km: np.ndarray,
    sigma: np.ndarray,
    focal_lat: np.ndarray,
    focal_lon: np.ndarray,
    analogue_lat: np.ndarray,
    analogue_lon: np.ndarray,
    area_km2: np.ndarray,
) -> dict:
    selected = classification == cluster_id
    distances = distance_km[selected]
    weights = area_km2[selected]
    return {
        "cell_count": float(selected.sum()),
        "mean_distance_km": finite_weighted_mean(distances, weights),
        "median_distance_km": float(
            mapping.weighted_quantile(distances, weights, 0.5)
        ),
        "maximum_distance_km": float(distances.max()),
        "mean_sigma_dissimilarity": finite_weighted_mean(sigma[selected], weights),
        "focal_lat": finite_weighted_mean(focal_lat[selected], weights),
        "focal_lon": circular_mean_longitude(focal_lon[selected], weights),
        "analogue_lat": finite_weighted_mean(analogue_lat[selected], weights),
        "analogue_lon": circular_mean_longitude(analogue_lon[selected], weights),
    }


def write_output(
    destination: Path,
    data: dict,
    classification: np.ndarray,
    distance_km: np.ndarray,
    summaries: dict,
    centres: np.ndarray,
    core_pairs: np.ndarray,
    inertias: tuple[float, float, int],
    backend: str,
    source_path: Path,
    args: argparse.Namespace,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.nc")
    temporary.unlink(missing_ok=True)
    clusters = centres.shape[0]
    inertia, init_inertia, refinement_iterations = inertias
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        with netCDF4.Dataset(temporary, "w") as output:
            output.createDimension("lat", data["lat"].size)
            output.createDimension("lon", data["lon"].size)
            output.createDimension("cluster", clusters + 1)
            output.createDimension("feature", centres.shape[1])

            latitude = output.createVariable("lat", "f8", ("lat",))
            latitude.units = "degrees_north"
            latitude[:] = data["lat"]
            longitude = output.createVariable("lon", "f8", ("lon",))
            longitude.units = "degrees_east"
            longitude[:] = data["lon"]

            cluster_index = output.createVariable("cluster", "i2", ("cluster",))
            cluster_index.long_name = "0 above threshold, 1..K k-medoids cluster"
            cluster_index[:] = np.arange(clusters + 1, dtype=np.int16)

            grid = output.createVariable(
                "class_id",
                "i2",
                ("lat", "lon"),
                zlib=args.compression_level > 0,
                complevel=args.compression_level,
            )
            grid.long_name = (
                "-1 sea or no result, 0 above threshold, 1..K k-medoids cluster"
            )
            grid[:] = classification

            distances = output.createVariable(
                "analogue_distance_km",
                "f4",
                ("lat", "lon"),
                zlib=args.compression_level > 0,
                complevel=args.compression_level,
                fill_value=np.float32(np.nan),
            )
            distances.long_name = (
                "great-circle distance from the focal cell to its analogue"
            )
            distances.units = "km"
            distances[:] = np.where(classification >= 0, distance_km, np.nan)

            for name in SUMMARY_VARIABLES:
                variable = output.createVariable(name, "f4", ("cluster",))
                variable.long_name = SUMMARY_LONG_NAMES[name]
                if name.endswith("_km"):
                    variable.units = "km"
                elif name.endswith("_lat"):
                    variable.units = "degrees_north"
                elif name.endswith("_lon"):
                    variable.units = "degrees_east"
                variable[:] = np.array(
                    [
                        summaries.get(index, {}).get(name, np.nan)
                        for index in range(clusters + 1)
                    ],
                    dtype=np.float32,
                )

            for index, name in enumerate(CORE_VARIABLES):
                variable = output.createVariable(name, "f4", ("cluster",))
                variable.long_name = CORE_LONG_NAMES[name]
                variable.units = (
                    "degrees_north" if name.endswith("_lat") else "degrees_east"
                )
                variable[:] = core_pairs[:, index].astype(np.float32)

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
                        "K-Medoids clusters of Wasserstein analogue "
                        "displacements (real-member cores)"
                    ),
                    "scenario": str(data["attributes"].get("scenario", "")),
                    "period": str(data["attributes"].get("period", "")),
                    "source_analogue_file": source_path.name,
                    "source_analogue_history": str(
                        data["attributes"].get("history", "")
                    ),
                    "threshold_variable": args.threshold_variable,
                    "threshold": np.float64(args.threshold),
                    "threshold_note": (
                        "class 0 cells have "
                        f"{args.threshold_variable} > {args.threshold:g}"
                    ),
                    "n_clusters": np.int32(clusters),
                    "n_init": np.int32(args.n_init),
                    "max_iter": np.int32(args.max_iter),
                    "random_state": np.int32(args.random_state),
                    "kmeans_backend": backend,
                    "kmeans_variant": KMEANS_VARIANT,
                    "kmeans_inertia": np.float64(inertia),
                    "kmeans_init_inertia": np.float64(init_inertia),
                    "medoid_refinement_iterations": np.int32(
                        refinement_iterations
                    ),
                    "core_definition": (
                        "each cluster core is the member cell whose feature "
                        "vector is nearest the cluster's area-weighted mean "
                        "after Lloyd refinement; core_* variables give that "
                        "cell's actual focal and analogue coordinates"
                    ),
                    "kmeans_sample_weighting": KMEANS_SAMPLE_WEIGHTING,
                    "kmeans_weight_normalization": KMEANS_WEIGHT_NORMALIZATION,
                    "cluster_summary_weighting": CLUSTER_SUMMARY_WEIGHTING,
                    "cell_area_definition": (
                        "exact spherical area R^2 dlon "
                        "(sin(north_bound) - sin(south_bound)); bounds clipped at poles"
                    ),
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
                        "great-circle distance on a sphere with radius "
                        f"{EARTH_RADIUS_KM} km"
                    ),
                    "cluster_longitude_summary": (
                        "area-weighted circular mean; latitude summaries are "
                        "area-weighted arithmetic means"
                    ),
                    "note": (
                        "class_id -1 sea or no result, 0 above threshold, "
                        "1..K k-medoids clusters; cluster index 0 summarises "
                        "the above-threshold class; cluster cores are real "
                        "member cells (core_* variables)"
                    ),
                    "method_reference": METHOD_REFERENCE,
                    "history": (
                        f"{timestamp} created by Climate_WD/kmeans/b1_compute_kmeans.py"
                    ),
                }
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def process_file(
    source_path: Path, args: argparse.Namespace, backend: str
) -> None:
    destination = args.output_dir / source_path.name.replace(
        "analogues_", "kmeans_", 1
    )
    if destination.exists() and not args.overwrite:
        valid, reason = validate_existing(destination, args)
        if valid:
            print(f"    exists, skipped: {destination.name}")
            return
        print(f"    regenerating {destination.name}: {reason}")

    data = read_analogues(source_path, args.threshold_variable)
    focal_lat, focal_lon = np.meshgrid(data["lat"], data["lon"], indexing="ij")
    dissimilarity = data["dissimilarity"]

    above_threshold, clustered = classify(
        dissimilarity,
        data["analogue_lat"],
        data["analogue_lon"],
        args.threshold,
    )
    searched = above_threshold | clustered
    if not clustered.any():
        raise SystemExit(
            f"{source_path.name}: no cell is at or below "
            f"{args.threshold_variable} {args.threshold:g}"
        )

    distance_km = np.where(
        searched,
        great_circle_km(
            focal_lat, focal_lon, data["analogue_lat"], data["analogue_lon"]
        ),
        np.nan,
    )
    area_km2 = mapping.area_weights(data["lat"], data["lon"])

    features = build_features(
        focal_lat[clustered],
        focal_lon[clustered],
        data["analogue_lat"][clustered],
        data["analogue_lon"][clustered],
        args.longitude_scaling,
    )
    print(
        f"    {int(searched.sum())} searched cells, "
        f"{int(above_threshold.sum())} above threshold, "
        f"{features.shape[0]} clustered"
    )
    labels, centres, init_inertia = fit_kmeans(
        features, area_km2[clustered], backend, args
    )
    initial_labels = labels
    labels, core_indices, inertia, refinement_iterations = refine_to_medoids(
        features, area_km2[clustered], labels, centres, args.max_iter
    )
    centres = np.asarray(features, dtype=np.float64)[core_indices]
    print(
        f"    medoid refinement: {refinement_iterations} iterations, "
        f"{int((labels != initial_labels).sum())} cells re-assigned, "
        f"inertia {init_inertia:,.1f} -> {inertia:,.1f}"
    )

    core_pairs = np.full((centres.shape[0] + 1, len(CORE_VARIABLES)), np.nan)
    core_pairs[1:, 0] = focal_lat[clustered][core_indices]
    core_pairs[1:, 1] = focal_lon[clustered][core_indices]
    core_pairs[1:, 2] = data["analogue_lat"][clustered][core_indices]
    core_pairs[1:, 3] = data["analogue_lon"][clustered][core_indices]

    classification = np.full(dissimilarity.shape, -1, dtype=np.int16)
    classification[above_threshold] = 0
    classification[clustered] = labels.astype(np.int16) + 1

    summaries = {}
    for cluster_id in range(centres.shape[0] + 1):
        if not np.any(classification == cluster_id):
            continue
        summaries[cluster_id] = summarise(
            classification,
            cluster_id,
            distance_km,
            data["sigma"],
            focal_lat,
            focal_lon,
            data["analogue_lat"],
            data["analogue_lon"],
            area_km2,
        )

    write_output(
        destination,
        data,
        classification,
        distance_km,
        summaries,
        centres,
        core_pairs,
        (inertia, init_inertia, refinement_iterations),
        backend,
        source_path,
        args,
    )
    print(f"    wrote {destination} (inertia {inertia:,.1f})")


def run_self_test() -> None:
    wrapped = wrap_longitude(np.array([-179.0 - 175.0, 350.0, -350.0]))
    assert np.allclose(wrapped, [6.0, -10.0, 10.0]), wrapped

    across = great_circle_km(
        np.array([0.0]), np.array([179.5]), np.array([0.0]), np.array([-179.5])
    )
    assert abs(float(across[0]) - 2.0 * np.pi * EARTH_RADIUS_KM / 360.0) < 1.0e-6

    features = build_features(
        np.array([0.0]),
        np.array([179.5]),
        np.array([0.0]),
        np.array([-179.5]),
        "focal",
    )
    assert abs(float(features[0, 3]) - 1.0) < 1.0e-5, features
    legacy = build_features(
        np.array([0.0]),
        np.array([179.5]),
        np.array([0.0]),
        np.array([-179.5]),
        "legacy",
    )
    assert abs(float(legacy[0, 3]) + 359.0) < 1.0e-2, legacy

    antimeridian = circular_mean_longitude(np.array([179.0, -179.0]))
    assert abs(abs(antimeridian) - 180.0) < 1.0e-9, antimeridian
    assert abs(circular_mean_longitude(np.array([-1.0, 3.0])) - 1.0) < 1.0e-9

    dissimilarity = np.array([[0.5, 6.0], [np.inf, np.nan]])
    coordinates = np.array([[10.0, 10.0], [10.0, np.nan]])
    above, clustered = classify(dissimilarity, coordinates, coordinates, 4.0)
    assert above.tolist() == [[False, True], [True, False]], above
    assert clustered.tolist() == [[True, False], [False, False]], clustered

    weights = normalise_sample_weight(np.array([2.0, 1.0]), 2)
    assert np.allclose(weights, [4.0 / 3.0, 2.0 / 3.0]), weights
    assert finite_weighted_mean(
        np.array([1.0, 3.0, np.inf]), np.array([3.0, 1.0, 100.0])
    ) == 1.5
    assert np.isnan(
        finite_weighted_mean(np.array([np.inf]), np.array([1.0]))
    )

    pole_areas = mapping.cell_area_km2(np.array([89.75, 90.0]), 0.25, 0.25)
    assert np.all(pole_areas > 0.0), pole_areas

    weighted_antimeridian = circular_mean_longitude(
        np.array([170.0, -170.0]), np.array([3.0, 1.0])
    )
    assert 174.0 < weighted_antimeridian < 176.0, weighted_antimeridian

    summary = summarise(
        np.array([[1, 1]], dtype=np.int16),
        1,
        np.array([[0.0, 10.0]]),
        np.array([[1.0, 3.0]]),
        np.array([[0.0, 10.0]]),
        np.array([[170.0, -170.0]]),
        np.array([[1.0, 11.0]]),
        np.array([[175.0, -165.0]]),
        np.array([[9.0, 1.0]]),
    )
    assert summary["cell_count"] == 2.0
    assert np.isclose(summary["mean_distance_km"], 1.0)
    assert summary["median_distance_km"] == 0.0
    assert np.isclose(summary["mean_sigma_dissimilarity"], 1.2)
    assert np.isclose(summary["focal_lat"], 1.0)

    classification = np.full((2, 2), -1, dtype=np.int16)
    classification[above] = 0
    classification[clustered] = 1
    assert classification.tolist() == [[1, 0], [0, -1]], classification


    points = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.4, 0.0, 0.0],
            [10.0, 10.0, 0.0, 0.0],
            [10.0, 11.0, 0.0, 0.0],
            [9.0, 10.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    start_labels = np.array([0, 0, 0, 1, 1, 0], dtype=np.int32)
    start_means = np.array(
        [[1.5, 2.07, 0.0, 0.0], [10.0, 10.5, 0.0, 0.0]], dtype=np.float64
    )
    labels, cores, inertia, iterations = refine_to_medoids(
        points, np.ones(points.shape[0]), start_labels, start_means, 10
    )
    assert labels.tolist() == [0, 0, 0, 1, 1, 1], labels
    assert sorted(cores.tolist()) == [2, 3], cores
    assert np.isfinite(inertia) and iterations >= 2, (inertia, iterations)
    relabels, recores, _, reiterations = refine_to_medoids(
        points, np.ones(points.shape[0]), labels, points[cores].astype(
            np.float64), 10
    )
    assert relabels.tolist() == labels.tolist() and reiterations == 1
    print("self-test passed")


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    validate_args(args)

    backend = choose_backend(args.backend)
    print(
        f"K-Means backend: {backend}; sample weights: "
        f"{KMEANS_SAMPLE_WEIGHTING} ({KMEANS_WEIGHT_NORMALIZATION})"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for source_path in discover_files(args):
        print(f"Clustering {source_path.name}")
        process_file(source_path, args, backend)


if __name__ == "__main__":
    main()
