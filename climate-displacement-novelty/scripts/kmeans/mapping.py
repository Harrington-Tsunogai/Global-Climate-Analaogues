
"""Shared map, geometry, and figure helpers for the k-means figure scripts."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


EARTH_RADIUS_KM = 6371.0088


OKABE_ITO = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#F0E442",
    "#7F7F7F",
)


RESOLUTION_COLORS = {
    "0.25°": "#0072B2",
    "0.5°": "#009E73",
    "1°": "#E69F00",
    "2°": "#D55E00",
}


def resolution_label(degrees: float) -> str:
    return f"{degrees:g}°"

ABOVE_THRESHOLD_COLOR = "#9e9e9e"
SEA_COLOR = "#ffffff"
COASTLINE_COLOR = "#4d4d4d"
ARROW_COLOR = "#111111"
ARROW_HALO = "#ffffff"
DEFAULT_SEQUENTIAL_CMAP = "magma_r"

SCENARIO_LABELS = {
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0",
    "ssp585": "SSP5-8.5",
}


def configure_matplotlib() -> None:
    cache_dir = Path(tempfile.gettempdir()) / "climate-nex-matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": False,
        }
    )


def wrap180(values):
    return (np.asarray(values, dtype=np.float64) + 180.0) % 360.0 - 180.0


def great_circle_km(lat1, lon1, lat2, lon2):
    rlat1, rlat2 = np.radians(lat1), np.radians(lat2)
    rdlat = rlat2 - rlat1
    rdlon = np.radians(wrap180(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1)))
    inner = np.sin(rdlat / 2.0) ** 2 + np.cos(rlat1) * np.cos(rlat2) * np.sin(
        rdlon / 2.0
    ) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(inner, 0.0, 1.0)))


def cell_area_km2(latitude, latitude_step: float, longitude_step: float):
    half = math.radians(latitude_step) / 2.0
    centres = np.radians(np.asarray(latitude, dtype=np.float64))
    north = np.sin(np.minimum(centres + half, np.pi / 2.0))
    south = np.sin(np.maximum(centres - half, -np.pi / 2.0))
    return EARTH_RADIUS_KM**2 * math.radians(longitude_step) * (north - south)


def coordinate_steps(latitude: np.ndarray, longitude: np.ndarray) -> tuple[float, float]:
    latitude_step = abs(float(latitude[1] - latitude[0])) if latitude.size > 1 else 1.0
    longitude_step = (
        abs(float(longitude[1] - longitude[0])) if longitude.size > 1 else 1.0
    )
    return latitude_step, longitude_step


def area_weights(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    latitude_step, longitude_step = coordinate_steps(latitude, longitude)
    column = cell_area_km2(latitude, latitude_step, longitude_step)
    return np.repeat(column[:, None], longitude.size, axis=1)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile):
    order = np.argsort(values)
    sorted_values, sorted_weights = values[order], weights[order]
    cumulative = np.cumsum(sorted_weights)
    if cumulative[-1] <= 0:
        return np.nan
    cumulative = cumulative / cumulative[-1]
    return np.interp(quantile, cumulative, sorted_values)


@dataclass
class KMeansProduct:
    path: Path
    latitude: np.ndarray
    longitude: np.ndarray
    class_id: np.ndarray
    summary: dict = field(default_factory=dict)
    attributes: dict = field(default_factory=dict)

    @property
    def cluster_count(self) -> int:
        return int(self.class_id.max())

    @property
    def threshold(self) -> float:
        return float(self.attributes.get("threshold", np.nan))

    @property
    def threshold_variable(self) -> str:
        return str(self.attributes.get("threshold_variable", "sigma_dissimilarity"))

    @property
    def scenario(self) -> str:
        return str(self.attributes.get("scenario", ""))

    @property
    def period(self) -> str:
        return str(self.attributes.get("period", ""))

    @property
    def label(self) -> str:
        scenario = SCENARIO_LABELS.get(self.scenario, self.scenario.upper())
        return f"{scenario} {self.period.replace('.', '-')}".strip()

    @property
    def scenario_label(self) -> str:
        return SCENARIO_LABELS.get(self.scenario, self.scenario.upper())


@dataclass
class AnalogueProduct:
    path: Path
    latitude: np.ndarray
    longitude: np.ndarray
    analogue_lat: np.ndarray
    analogue_lon: np.ndarray
    dissimilarity: np.ndarray
    attributes: dict = field(default_factory=dict)

    @property
    def scenario(self) -> str:
        return str(self.attributes.get("scenario", ""))

    @property
    def period(self) -> str:
        return str(self.attributes.get("period", ""))

    @property
    def label(self) -> str:
        scenario = SCENARIO_LABELS.get(self.scenario, self.scenario.upper())
        return f"{scenario} {self.period.replace('.', '-')}".strip()

    @property
    def scenario_label(self) -> str:
        return SCENARIO_LABELS.get(self.scenario, self.scenario.upper())

    def distance_km(self) -> np.ndarray:
        focal_lat, focal_lon = np.meshgrid(self.latitude, self.longitude, indexing="ij")
        return great_circle_km(
            focal_lat, focal_lon, self.analogue_lat, self.analogue_lon
        )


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
    "core_focal_lat",
    "core_focal_lon",
    "core_analogue_lat",
    "core_analogue_lon",
)


def read_kmeans(path: Path) -> KMeansProduct:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        summary = {
            name: np.asarray(source[name][:], dtype=np.float64)
            for name in SUMMARY_VARIABLES
            if name in source.variables
        }
        product = KMeansProduct(
            path=Path(path),
            latitude=np.asarray(source["lat"][:], dtype=np.float64),
            longitude=np.asarray(source["lon"][:], dtype=np.float64),
            class_id=np.asarray(source["class_id"][:], dtype=np.int16),
            summary=summary,
            attributes={name: source.getncattr(name) for name in source.ncattrs()},
        )
        if "analogue_distance_km" in source.variables:
            product.summary["_grid_distance_km"] = np.asarray(
                source["analogue_distance_km"][:], dtype=np.float64
            )
    return product


def read_analogues(path: Path, dissimilarity_variable: str = "sigma_dissimilarity"):
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        return AnalogueProduct(
            path=Path(path),
            latitude=np.asarray(source["lat"][:], dtype=np.float64),
            longitude=np.asarray(source["lon"][:], dtype=np.float64),
            analogue_lat=np.asarray(source["analogue_lat"][:], dtype=np.float64),
            analogue_lon=np.asarray(source["analogue_lon"][:], dtype=np.float64),
            dissimilarity=np.asarray(
                source[dissimilarity_variable][:], dtype=np.float64
            ),
            attributes={name: source.getncattr(name) for name in source.ncattrs()},
        )


ARROW_STATISTICS = ("core", "modal-member", "mean", "median", "medoid", "mode")


def core_arrows(
    product: KMeansProduct,
) -> dict[int, tuple[float, float, float, float]]:
    names = (
        "core_focal_lon",
        "core_focal_lat",
        "core_analogue_lon",
        "core_analogue_lat",
    )
    summary = product.summary
    if any(name not in summary for name in names):
        return {}
    arrows: dict[int, tuple[float, float, float, float]] = {}
    for cluster_id in range(1, product.cluster_count + 1):
        if cluster_id >= summary[names[0]].size:
            continue
        coordinates = tuple(
            float(summary[name][cluster_id]) for name in names
        )
        if all(np.isfinite(value) for value in coordinates):
            arrows[cluster_id] = coordinates
    return arrows


def representative_arrows(
    product: KMeansProduct, analogues, statistic: str
) -> dict[int, tuple[float, float, float, float]]:
    if statistic not in ARROW_STATISTICS or statistic in ("mean", "core"):
        raise ValueError(f"unsupported arrow statistic: {statistic}")

    latitude, longitude = product.latitude, product.longitude
    focal_lat, focal_lon = np.meshgrid(latitude, longitude, indexing="ij")
    weights = area_weights(latitude, longitude)
    valid = (
        (product.class_id > 0)
        & np.isfinite(analogues.analogue_lat)
        & np.isfinite(analogues.analogue_lon)
    )
    delta_lat = analogues.analogue_lat - focal_lat
    cos_focal = np.cos(np.radians(focal_lat))
    delta_lon_scaled = wrap180(analogues.analogue_lon - focal_lon) * cos_focal

    summary = product.summary
    arrows: dict[int, tuple[float, float, float, float]] = {}
    for cluster_id in range(1, product.cluster_count + 1):
        selected = valid & (product.class_id == cluster_id)
        if not np.any(selected) or cluster_id >= summary["focal_lat"].size:
            continue
        weight = weights[selected]
        anchor_lat = float(summary["focal_lat"][cluster_id])
        anchor_lon = float(summary["focal_lon"][cluster_id])
        if not (np.isfinite(anchor_lat) and np.isfinite(anchor_lon)):
            continue

        if statistic == "modal-member":
            step_lat, step_lon = _modal_displacement(
                delta_lat[selected], delta_lon_scaled[selected], weight
            )
            member = int(np.argmin(
                (delta_lat[selected] - step_lat) ** 2
                + (delta_lon_scaled[selected] - step_lon) ** 2
            ))
            arrows[cluster_id] = (
                float(focal_lon[selected][member]),
                float(focal_lat[selected][member]),
                float(analogues.analogue_lon[selected][member]),
                float(analogues.analogue_lat[selected][member]),
            )
            continue

        if statistic == "medoid":
            median_features = np.array([
                weighted_quantile(focal_lat[selected], weight, 0.5),
                weighted_quantile(
                    (focal_lon * cos_focal)[selected], weight, 0.5),
                weighted_quantile(delta_lat[selected], weight, 0.5),
                weighted_quantile(delta_lon_scaled[selected], weight, 0.5),
            ])
            features = np.column_stack((
                focal_lat[selected],
                (focal_lon * cos_focal)[selected],
                delta_lat[selected],
                delta_lon_scaled[selected],
            ))
            member = int(np.argmin(
                np.sum((features - median_features) ** 2, axis=1)))
            arrows[cluster_id] = (
                float(focal_lon[selected][member]),
                float(focal_lat[selected][member]),
                float(analogues.analogue_lon[selected][member]),
                float(analogues.analogue_lat[selected][member]),
            )
            continue

        if statistic == "median":
            step_lat = weighted_quantile(delta_lat[selected], weight, 0.5)
            step_lon = weighted_quantile(
                delta_lon_scaled[selected], weight, 0.5)
        else:
            step_lat, step_lon = _modal_displacement(
                delta_lat[selected], delta_lon_scaled[selected], weight
            )
        cos_anchor = max(np.cos(np.radians(anchor_lat)), 0.05)
        end_lat = float(np.clip(anchor_lat + step_lat, -89.9, 89.9))
        end_lon = float(wrap180(anchor_lon + step_lon / cos_anchor))
        arrows[cluster_id] = (anchor_lon, anchor_lat, end_lon, end_lat)
    return arrows


def _modal_displacement(delta_lat, delta_lon_scaled, weights,
                        bins: int = 61, smooth_bins: float = 1.5):
    from scipy.ndimage import gaussian_filter

    edges = []
    for values in (delta_lon_scaled, delta_lat):
        low = weighted_quantile(values, weights, 0.01)
        high = weighted_quantile(values, weights, 0.99)
        if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
            low, high = float(np.min(values)), float(np.max(values) + 1e-6)
        edges.append(np.linspace(low, high, bins + 1))
    histogram, lon_edges, lat_edges = np.histogram2d(
        delta_lon_scaled, delta_lat,
        bins=(edges[0], edges[1]), weights=weights,
    )
    smoothed = gaussian_filter(histogram, smooth_bins)
    lon_index, lat_index = np.unravel_index(
        np.argmax(smoothed), smoothed.shape)
    step_lon = 0.5 * (lon_edges[lon_index] + lon_edges[lon_index + 1])
    step_lat = 0.5 * (lat_edges[lat_index] + lat_edges[lat_index + 1])
    return float(step_lat), float(step_lon)


def load_sibling(filename: str):
    import importlib.util

    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(path.stem.replace(".", "_"), path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sort_key(path: Path) -> tuple:
    stem = path.stem
    parts = stem.split("_")
    scenario = parts[1] if len(parts) > 2 else stem
    period = parts[2] if len(parts) > 2 else ""
    return (scenario, period)


def data_latitude_bounds(latitude: np.ndarray, step: float) -> tuple[float, float]:
    return (
        max(float(latitude.min()) - step / 2.0, -90.0),
        min(float(latitude.max()) + step / 2.0, 90.0),
    )


def make_map_axes(figure, subplot_spec, latitude: np.ndarray, step: float):
    import cartopy.crs as ccrs

    projection = ccrs.EckertIV()
    if isinstance(subplot_spec, tuple):
        axes = figure.add_subplot(*subplot_spec, projection=projection)
    else:
        axes = figure.add_subplot(subplot_spec, projection=projection)
    axes.set_global()

    south, north = data_latitude_bounds(latitude, step)
    corners = projection.transform_points(
        ccrs.PlateCarree(), np.array([0.0, 0.0]), np.array([south, north])
    )
    axes.set_ylim(float(corners[0, 1]), float(corners[1, 1]))
    axes.spines["geo"].set_linewidth(0.4)
    axes.spines["geo"].set_edgecolor("#666666")
    return axes


def add_coastlines(axes, linewidth: float = 0.3, zorder: float = 3.5) -> bool:
    try:
        axes.coastlines(
            resolution="110m",
            linewidth=linewidth,
            color=COASTLINE_COLOR,
            zorder=zorder,
        )
    except Exception:
        return False
    return True


def add_graticule(axes, linewidth: float = 0.25) -> None:
    import cartopy.crs as ccrs
    from matplotlib.ticker import FixedLocator

    grid = axes.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linewidth=linewidth,
        color="#8c8c8c",
        alpha=0.45,
        linestyle=":",
        zorder=3.2,
    )
    grid.xlocator = FixedLocator([-120, -60, 0, 60, 120])
    grid.ylocator = FixedLocator([-30, 0, 30, 60])


def panel_label(axes, text: str) -> None:
    axes.text(
        0.01,
        1.0,
        text,
        transform=axes.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def panel_title(axes, text: str) -> None:
    axes.set_title(text, pad=4)


def draw_categorical_layer(axes, longitude, latitude, mask, color, zorder=1.0):
    import cartopy.crs as ccrs
    from matplotlib.colors import ListedColormap

    if not np.any(mask):
        return None
    values = np.ma.masked_where(~mask, np.ones(mask.shape, dtype=float))
    return axes.pcolormesh(
        longitude,
        latitude,
        values,
        cmap=ListedColormap([color]),
        vmin=0.0,
        vmax=1.0,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=zorder,
        rasterized=True,
    )


def draw_scalar_layer(axes, longitude, latitude, values, cmap, norm, zorder=2.0):
    import cartopy.crs as ccrs

    return axes.pcolormesh(
        longitude,
        latitude,
        np.ma.masked_invalid(values),
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=zorder,
        rasterized=True,
    )


def cluster_adjacency(class_id: np.ndarray, cluster_count: int) -> dict[int, set]:
    adjacency: dict[int, set] = {cid: set() for cid in range(1, cluster_count + 1)}

    def register(left: np.ndarray, right: np.ndarray) -> None:
        valid = (left > 0) & (right > 0) & (left != right)
        for a, b in np.unique(np.stack([left[valid], right[valid]], axis=1), axis=0):
            adjacency[int(a)].add(int(b))
            adjacency[int(b)].add(int(a))

    register(class_id[:-1, :], class_id[1:, :])
    register(class_id[:, :-1], class_id[:, 1:])
    register(class_id[:, -1], class_id[:, 0])
    return adjacency


def cluster_colors(class_id: np.ndarray, cluster_count: int, palette=OKABE_ITO) -> list:
    adjacency = cluster_adjacency(class_id, cluster_count)
    order = sorted(adjacency, key=lambda cid: len(adjacency[cid]), reverse=True)
    assigned: dict[int, int] = {}
    for cid in order:
        used = {assigned[n] for n in adjacency[cid] if n in assigned}
        for slot in range(len(palette)):
            if slot not in used:
                assigned[cid] = slot
                break
        else:
            assigned[cid] = len(palette) - 1
    return [palette[assigned.get(cid, len(palette) - 1)] for cid in range(1, cluster_count + 1)]


def draw_cluster_boundaries(axes, class_id, latitude, longitude, linewidth=0.3):
    import cartopy.crs as ccrs

    try:
        from affine import Affine
        from rasterio import features as rfeatures
        from shapely.geometry import shape
        from shapely.ops import unary_union
    except Exception:
        return False

    labels = class_id.astype(np.int16).copy()
    labels[labels <= 0] = 0
    if not np.any(labels > 0):
        return False

    latitude_step, longitude_step = coordinate_steps(latitude, longitude)
    if latitude.size > 1 and latitude[1] > latitude[0]:
        transform = Affine.translation(
            longitude.min() - longitude_step / 2.0, latitude.min() - latitude_step / 2.0
        ) * Affine.scale(longitude_step, latitude_step)
    else:
        transform = Affine.translation(
            longitude.min() - longitude_step / 2.0, latitude.max() + latitude_step / 2.0
        ) * Affine.scale(longitude_step, -latitude_step)

    try:
        polygons: dict[int, list] = {}
        for geometry, value in rfeatures.shapes(
            labels, mask=(labels > 0), transform=transform
        ):
            if geometry is None:
                continue
            polygons.setdefault(int(value), []).append(shape(geometry))

        merged = [unary_union(parts) for parts in polygons.values() if parts]
        merged = [item for item in merged if item is not None and not item.is_empty]
        if not merged:
            return False
        outer = unary_union(merged)
        boundaries = unary_union([item.boundary for item in merged])
        internal = boundaries.difference(outer.boundary)
        if internal is None or internal.is_empty:
            return False
        axes.add_geometries(
            [internal],
            ccrs.PlateCarree(),
            facecolor="none",
            edgecolor="#1a1a1a",
            linewidth=linewidth,
            zorder=4.0,
        )
    except Exception:
        return False
    return True


def seam_split(lon_start, lat_start, lon_end, lat_end, return_indices=False):
    epsilon = 1.0e-9
    start_lon = wrap180(np.atleast_1d(lon_start))
    start_lat = np.atleast_1d(np.asarray(lat_start, dtype=np.float64))
    end_lon = wrap180(np.atleast_1d(lon_end))
    end_lat = np.atleast_1d(np.asarray(lat_end, dtype=np.float64))

    delta_lon = wrap180(end_lon - start_lon)
    crosses = np.abs(end_lon - start_lon) > (180.0 - epsilon)
    straight = ~crosses

    headed = np.empty((0, 4))
    headless = np.empty((0, 4))

    if np.any(straight):
        headed = np.stack(
            [
                start_lon[straight],
                start_lat[straight],
                start_lon[straight] + delta_lon[straight],
                end_lat[straight],
            ],
            axis=1,
        )

    if np.any(crosses):
        lon0 = start_lon[crosses]
        lat0 = start_lat[crosses]
        step = delta_lon[crosses]
        seam = np.where(step >= 0.0, 180.0, -180.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = np.clip((seam - lon0) / step, 0.0, 1.0)
        middle_lat = lat0 + fraction * (end_lat[crosses] - lat0)

        headless = np.stack([lon0, lat0, seam, middle_lat], axis=1)
        entry = np.where(seam == 180.0, -180.0, 180.0)
        exit_lon = (lon0 + step) - np.sign(step) * 360.0
        headed = np.concatenate(
            [
                headed,
                np.stack([entry, middle_lat, exit_lon, end_lat[crosses]], axis=1),
            ]
        )
    if return_indices:
        crossing_indices = np.flatnonzero(crosses)
        headed_indices = np.concatenate(
            [np.flatnonzero(straight), crossing_indices]
        )
        return headless, headed, crossing_indices, headed_indices
    return headless, headed


def _project(axes, lon, lat):
    import cartopy.crs as ccrs

    points = axes.projection.transform_points(
        ccrs.PlateCarree(), np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    )
    return points[:, 0], points[:, 1]


def draw_arrows(
    axes,
    segments,
    with_head: bool,
    color=ARROW_COLOR,
    values=None,
    cmap=None,
    norm=None,
    width=0.006,
    alpha=1.0,
    halo=0.0,
    halo_color=ARROW_HALO,
    zorder=5.0,
):
    import matplotlib.patheffects as pe

    if segments.size == 0:
        return None
    x0, y0 = _project(axes, segments[:, 0], segments[:, 1])
    x1, y1 = _project(axes, segments[:, 2], segments[:, 3])
    u, v = x1 - x0, y1 - y0
    finite = np.isfinite(u) & np.isfinite(v) & ((np.abs(u) + np.abs(v)) > 1.0e-9)
    if not np.any(finite):
        return None

    head = dict(headwidth=3.0, headlength=3.2, headaxislength=2.6) if with_head else dict(
        headwidth=0.0, headlength=0.0, headaxislength=0.0
    )
    arguments = dict(
        units="inches",
        width=width,
        scale_units="xy",
        scale=1,
        pivot="tail",
        zorder=zorder,
        alpha=alpha,
        **head,
    )
    if values is not None:
        quiver = axes.quiver(
            x0[finite], y0[finite], u[finite], v[finite], np.asarray(values)[finite],
            cmap=cmap, norm=norm, **arguments,
        )
    else:
        quiver = axes.quiver(
            x0[finite], y0[finite], u[finite], v[finite], color=color, **arguments
        )
    if halo > 0:
        quiver.set_path_effects(
            [pe.Stroke(linewidth=halo, foreground=halo_color), pe.Normal()]
        )
    quiver.set_rasterized(True)
    return quiver


def draw_displacement_arrows(
    axes,
    lon_start,
    lat_start,
    lon_end,
    lat_end,
    color=ARROW_COLOR,
    values=None,
    cmap=None,
    norm=None,
    width=0.006,
    alpha=1.0,
    halo=0.0,
    halo_color=ARROW_HALO,
    zorder=5.0,
):
    headless, headed, headless_indices, headed_indices = seam_split(
        lon_start, lat_start, lon_end, lat_end, return_indices=True
    )
    value_array = None if values is None else np.atleast_1d(np.asarray(values))
    handle = None
    for segments, indices, has_head in (
        (headless, headless_indices, False),
        (headed, headed_indices, True),
    ):
        result = draw_arrows(
            axes,
            segments,
            has_head,
            color=color,
            values=None if value_array is None else value_array[indices],
            cmap=cmap,
            norm=norm,
            width=width,
            alpha=alpha,
            halo=halo,
            halo_color=halo_color,
            zorder=zorder,
        )
        if has_head and result is not None:
            handle = result
    return handle


def decimation_step(valid_count: int, maximum: int) -> int:
    if valid_count <= maximum or maximum < 1:
        return 1
    return int(math.sqrt(valid_count / maximum)) + 1


def sample_to_maximum(mask: np.ndarray, maximum: int) -> np.ndarray:
    step = decimation_step(int(np.count_nonzero(mask)), maximum)
    if step == 1:
        return mask.copy()
    selected = np.zeros_like(mask, dtype=bool)
    selected[::step, ::step] = mask[::step, ::step]
    return selected


def sample_on_spacing(
    latitude: np.ndarray, longitude: np.ndarray, mask: np.ndarray, spacing_degrees: float
) -> np.ndarray:
    latitude_step, longitude_step = coordinate_steps(latitude, longitude)
    row_stride = max(int(round(spacing_degrees / latitude_step)), 1)
    column_stride = max(int(round(spacing_degrees / longitude_step)), 1)
    if row_stride == 1 and column_stride == 1:
        return mask.copy()

    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return mask.copy()


    columns_per_row = mask.shape[1] // column_stride + 1
    boxes = (rows // row_stride).astype(np.int64) * columns_per_row + (
        columns // column_stride
    )
    _, first = np.unique(boxes, return_index=True)

    thinned = np.zeros_like(mask, dtype=bool)
    thinned[rows[first], columns[first]] = True
    return thinned


MAXIMUM_SURFACE_DISTANCE_KM = math.pi * EARTH_RADIUS_KM


def _snap(value: float, upward: bool) -> float:
    exponent = math.floor(math.log10(value))
    base = 10.0**exponent
    steps = (1.0, 2.0, 5.0, 10.0)
    scaled = value / base
    if upward:
        return base * next(step for step in steps if step >= scaled - 1.0e-9)
    return base * max(step for step in steps if step <= scaled + 1.0e-9)


def decade_bounds(values: np.ndarray, floor: float = 10.0) -> tuple[float, float]:
    finite = np.asarray(values)[np.isfinite(values)]
    finite = finite[finite > 0]
    if finite.size == 0:
        return floor, floor * 10.0
    low = _snap(max(float(np.min(finite)), floor), upward=False)
    high = min(_snap(float(np.max(finite)), upward=True), MAXIMUM_SURFACE_DISTANCE_KM)
    return low, max(high, low * 10.0)


def truncated_cmap(name: str, low: float = 0.18, high: float = 1.0):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    source = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(
        f"{name}_trunc", source(np.linspace(low, high, 256))
    )


def log_norm(vmin: float, vmax: float):
    from matplotlib.colors import LogNorm

    return LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10.0))


def add_distance_colorbar(figure, mappable, axes, label: str, orientation="vertical"):
    from matplotlib.ticker import LogFormatterMathtext

    colorbar = figure.colorbar(
        mappable,
        ax=axes,
        orientation=orientation,
        pad=0.02,
        fraction=0.05,
        aspect=28,
        shrink=0.85,
        format=LogFormatterMathtext(10),
    )
    colorbar.ax.tick_params(labelsize=8)
    if orientation == "vertical":
        colorbar.ax.set_ylabel(label, fontsize=9)
    else:
        colorbar.ax.set_xlabel(label, fontsize=9)
    colorbar.outline.set_linewidth(0.4)
    return colorbar


def threshold_legend_handles(threshold: float, threshold_variable: str, extra=()):
    from matplotlib.patches import Patch

    name = "sigma" if threshold_variable == "sigma_dissimilarity" else "D"
    handles = [
        Patch(
            facecolor=ABOVE_THRESHOLD_COLOR,
            edgecolor="none",
            label=f"no analogue within {threshold:g} {name}",
        )
    ]
    handles.extend(extra)
    return handles


def save_figure(figure, destination: Path, dpi: int) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=dpi, bbox_inches="tight")
    return destination


def grid_shape(count: int, columns: int | None = None) -> tuple[int, int]:
    if columns is None:
        columns = 2 if count > 1 else 1
    rows = int(math.ceil(count / columns))
    return rows, columns
