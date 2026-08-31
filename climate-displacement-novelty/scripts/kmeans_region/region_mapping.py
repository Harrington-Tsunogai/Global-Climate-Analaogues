
"""Map helpers for the regional cluster figures."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "kmeans"))

import mapping
import regions as region_definitions


EXTENT_MODES = ("clip", "inside", "pad", "endpoints", "global")
MODE_DESCRIPTIONS = {
    "clip": "region only; arrows cut at the frame",
    "inside": "region only; arrows leaving the region omitted",
    "pad": "region plus {pad:.0%} of its span on each side",
    "endpoints": "extended to every arrow's destination",
    "global": "whole domain, other regions muted",
}
OTHER_LAND_COLOR = "#e6e6e6"
OTHER_LAND_EDGE = "#c8c8c8"
REGION_EDGE_COLOR = "#1a1a1a"
DEFAULT_PAD_FRACTION = 0.10
EDGE_MARGIN_FRACTION = 0.02


@dataclass
class RegionProduct:

    kmeans: mapping.KMeansProduct
    region_id: np.ndarray
    analogue_region_id: np.ndarray
    region_index: np.ndarray
    region_code: list[str]
    region_name: list[str]
    cluster_region: np.ndarray
    cluster_local_id: np.ndarray
    region_inertia: np.ndarray = field(default_factory=lambda: np.array([]))


    @property
    def path(self) -> Path:
        return self.kmeans.path

    @property
    def latitude(self) -> np.ndarray:
        return self.kmeans.latitude

    @property
    def longitude(self) -> np.ndarray:
        return self.kmeans.longitude

    @property
    def class_id(self) -> np.ndarray:
        return self.kmeans.class_id

    @property
    def summary(self) -> dict:
        return self.kmeans.summary

    @property
    def attributes(self) -> dict:
        return self.kmeans.attributes

    @property
    def cluster_count(self) -> int:
        return self.kmeans.cluster_count

    @property
    def threshold(self) -> float:
        return self.kmeans.threshold

    @property
    def threshold_variable(self) -> str:
        return self.kmeans.threshold_variable

    @property
    def label(self) -> str:
        return self.kmeans.label

    @property
    def scheme(self) -> str:
        return str(self.attributes.get("region_scheme", region_definitions.DEFAULT_SCHEME))

    def name_of(self, index: int) -> str:
        position = int(np.flatnonzero(self.region_index == index)[0])
        return self.region_name[position]

    def code_of(self, index: int) -> str:
        position = int(np.flatnonzero(self.region_index == index)[0])
        return self.region_code[position]

    def present_regions(self) -> list[int]:
        return [
            int(index)
            for index in self.region_index
            if np.any((self.region_id == index) & (self.class_id > 0))
        ]

    def clusters_of(self, index: int) -> np.ndarray:
        return np.flatnonzero(self.cluster_region == index).astype(int)


def read(path: Path) -> RegionProduct:
    import netCDF4

    product = mapping.read_kmeans(path)
    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        missing = [
            name
            for name in ("region_id", "analogue_region_id", "cluster_region")
            if name not in source.variables
        ]
        if missing:
            raise SystemExit(
                f"{Path(path).name} is not a regional k-means product "
                f"(missing {', '.join(missing)}); run r1_compute_kmeans_region.py"
            )
        return RegionProduct(
            kmeans=product,
            region_id=np.asarray(source["region_id"][:], dtype=np.int16),
            analogue_region_id=np.asarray(source["analogue_region_id"][:], dtype=np.int16),
            region_index=np.asarray(source["region"][:], dtype=np.int16),
            region_code=[str(value) for value in source["region_code"][:]],
            region_name=[str(value) for value in source["region_name"][:]],
            cluster_region=np.asarray(source["cluster_region"][:], dtype=np.int16),
            cluster_local_id=np.asarray(source["cluster_local_id"][:], dtype=np.int16),
            region_inertia=(
                np.asarray(source["region_inertia"][:], dtype=np.float64)
                if "region_inertia" in source.variables
                else np.array([])
            ),
        )


def discover(input_dir: Path, files=None) -> list[Path]:
    if files:
        return [Path(path).resolve() for path in files]
    if not input_dir.is_dir():
        raise SystemExit(f"input directory not found: {input_dir}")
    paths = sorted(input_dir.glob("kmeans_*.nc"), key=mapping.sort_key)
    if not paths:
        raise SystemExit(f"no kmeans_*.nc files in {input_dir}")
    return paths


def region_colors(product: RegionProduct) -> dict[int, str]:
    highest = int(product.region_index.max())
    assigned = mapping.cluster_colors(product.region_id, highest)
    return {index: assigned[index - 1] for index in range(1, highest + 1)}


@dataclass
class Frame:

    center: float
    west: float
    east: float
    south: float
    north: float
    projection_name: str
    center_lat: float = 0.0
    mode: str = "clip"

    @property
    def is_global(self) -> bool:
        return (self.east - self.west) >= 358.0

    @property
    def source_crs(self):
        import cartopy.crs as ccrs

        return ccrs.PlateCarree(central_longitude=self.center)

    def projection(self):
        import cartopy.crs as ccrs

        if self.projection_name == "laea":
            return ccrs.LambertAzimuthalEqualArea(
                central_longitude=self.center, central_latitude=self.center_lat
            )
        return ccrs.EckertIV(central_longitude=self.center)

    def shift(self, longitude):
        return mapping.wrap180(np.asarray(longitude, dtype=np.float64) - self.center)

    def aspect(self) -> float:
        import cartopy.crs as ccrs

        projection = self.projection()
        if self.is_global:
            low, high = projection.x_limits
            corners = projection.transform_points(
                ccrs.PlateCarree(),
                np.array([self.center, self.center]),
                np.array([self.south, self.north]),
            )
            height = float(corners[1, 1] - corners[0, 1])
            return height / float(high - low)

        longitudes = np.linspace(self.west, self.east, 25)
        latitudes = np.linspace(self.south, self.north, 25)
        grid_lon, grid_lat = np.meshgrid(longitudes, latitudes)
        points = projection.transform_points(
            self.source_crs, grid_lon.ravel(), grid_lat.ravel()
        )
        x, y = points[:, 0], points[:, 1]
        finite = np.isfinite(x) & np.isfinite(y)
        if not np.any(finite):
            return 1.0
        width = float(x[finite].max() - x[finite].min())
        height = float(y[finite].max() - y[finite].min())
        return height / width if width > 0 else 1.0


def _arrow_paths(product: "RegionProduct", index: int, samples: int = 64):
    _, arrows = cluster_arrows(product, index)
    if arrows.size == 0:
        return np.empty(0), np.empty(0)
    points = np.vstack([geodesic(*arrow, samples) for arrow in arrows])
    return points[:, 0], points[:, 1]


def _resolve_projection(name: str, west: float, east: float, south: float, north: float) -> str:
    if name != "auto":
        return name
    if (east - west) <= 140.0 and (north - south) <= 90.0:
        return "laea"
    return "eckert4"


def frame_for(
    product: RegionProduct,
    index: int,
    mode: str = "clip",
    pad_fraction: float = DEFAULT_PAD_FRACTION,
    projection: str = "auto",
) -> Frame:
    if mode not in EXTENT_MODES:
        raise SystemExit(f"unknown extent mode {mode!r}; choose from {', '.join(EXTENT_MODES)}")

    west, east, south, north = region_definitions.region_bounds(
        product.region_id, product.latitude, product.longitude, index
    )
    center = mapping.wrap180((west + east) / 2.0).item()
    center_lat = (south + north) / 2.0
    half_lon, half_span_lat = (east - west) / 2.0, (north - south) / 2.0

    if mode in ("global", "endpoints"):


        path_lon, path_lat = _arrow_paths(product, index)
        cell_lon = product.longitude[np.unique(np.nonzero(product.region_id == index)[1])]
        west, east, center = region_definitions.longitude_bounds(
            np.concatenate([cell_lon, path_lon]) if path_lon.size else cell_lon
        )
        if path_lat.size:
            south, north = min(south, float(path_lat.min())), max(north, float(path_lat.max()))
        half_lon, half_span_lat = (east - west) / 2.0, (north - south) / 2.0
        center = mapping.wrap180(center).item()
        center_lat = (south + north) / 2.0

    if mode == "global":
        step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
        data_south, data_north = mapping.data_latitude_bounds(product.latitude, step)
        return Frame(
            center=center,
            west=-180.0,
            east=180.0,
            south=data_south,
            north=data_north,
            projection_name="eckert4",
            center_lat=center_lat,
            mode=mode,
        )

    margin = EDGE_MARGIN_FRACTION
    if mode == "pad":
        margin = pad_fraction
    west_shift, east_shift = -half_lon - margin * 2 * half_lon, half_lon + margin * 2 * half_lon
    south_shift = south - margin * 2 * half_span_lat
    north_shift = north + margin * 2 * half_span_lat

    west_shift = max(west_shift, -180.0)
    east_shift = min(east_shift, 180.0)
    south_shift = max(south_shift, -90.0)
    north_shift = min(north_shift, 90.0)
    return Frame(
        center=center,
        west=west_shift,
        east=east_shift,
        south=south_shift,
        north=north_shift,
        projection_name=_resolve_projection(
            projection, west_shift, east_shift, south_shift, north_shift
        ),
        center_lat=(south_shift + north_shift) / 2.0,
        mode=mode,
    )


def hemisphere_frame(
    north: bool, south_limit: float, north_limit: float,
    overlap: float = 15.0, center: float = 0.0,
) -> Frame:
    if north:
        return Frame(
            center=center, west=-180.0, east=180.0,
            south=-overlap, north=north_limit,
            projection_name="laea", center_lat=90.0, mode="global",
        )
    return Frame(
        center=center, west=-180.0, east=180.0,
        south=south_limit, north=overlap,
        projection_name="laea", center_lat=-90.0, mode="global",
    )


def make_hemisphere_axes(figure, subplot_spec, frame: Frame):
    import cartopy.crs as ccrs
    import matplotlib.path as mpath

    projection = frame.projection()
    if isinstance(subplot_spec, tuple):
        axes = figure.add_subplot(*subplot_spec, projection=projection)
    else:
        axes = figure.add_subplot(subplot_spec, projection=projection)
    far_latitude = frame.south if frame.center_lat > 0 else frame.north
    edge = projection.transform_points(
        ccrs.PlateCarree(), np.array([frame.center]), np.array([far_latitude])
    )
    radius = float(np.hypot(edge[0, 0], edge[0, 1]))
    axes.set_xlim(-radius, radius)
    axes.set_ylim(-radius, radius)
    angles = np.linspace(0.0, 2.0 * np.pi, 361)
    axes.set_boundary(
        mpath.Path(
            np.column_stack(
                [0.5 + 0.5 * np.cos(angles), 0.5 + 0.5 * np.sin(angles)]
            )
        ),
        transform=axes.transAxes,
    )
    axes.spines["geo"].set_linewidth(0.4)
    axes.spines["geo"].set_edgecolor("#666666")
    return axes


def add_polar_graticule(axes, linewidth: float = 0.25) -> None:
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
    grid.xlocator = FixedLocator(np.arange(-180.0, 181.0, 30.0))
    grid.ylocator = FixedLocator(np.arange(-75.0, 90.0, 15.0))


def make_axes(figure, subplot_spec, frame: Frame):
    import cartopy.crs as ccrs

    projection = frame.projection()
    if isinstance(subplot_spec, tuple):
        axes = figure.add_subplot(*subplot_spec, projection=projection)
    else:
        axes = figure.add_subplot(subplot_spec, projection=projection)

    if frame.is_global:
        axes.set_global()
        corners = projection.transform_points(
            ccrs.PlateCarree(),
            np.array([frame.center, frame.center]),
            np.array([frame.south, frame.north]),
        )
        axes.set_ylim(float(corners[0, 1]), float(corners[1, 1]))
    else:
        axes.set_extent(
            [frame.west, frame.east, frame.south, frame.north], crs=frame.source_crs
        )
    axes.spines["geo"].set_linewidth(0.4)
    axes.spines["geo"].set_edgecolor("#666666")
    return axes


def crop(frame: Frame, latitude: np.ndarray, longitude: np.ndarray, fields: dict):
    latitude_step, longitude_step = mapping.coordinate_steps(latitude, longitude)
    shifted = frame.shift(longitude)
    order = np.argsort(shifted, kind="stable")
    shifted = shifted[order]

    columns = np.flatnonzero(
        (shifted >= frame.west - longitude_step) & (shifted <= frame.east + longitude_step)
    )
    rows = np.flatnonzero(
        (latitude >= frame.south - latitude_step) & (latitude <= frame.north + latitude_step)
    )
    if columns.size == 0 or rows.size == 0:
        raise SystemExit("the frame selects no grid cell")
    selection = np.ix_(rows, order[columns])
    return (
        latitude[rows],
        shifted[columns],
        {name: values[selection] for name, values in fields.items()},
    )


def draw_mask(axes, frame: Frame, longitude, latitude, mask, color, zorder=1.0):
    from matplotlib.colors import ListedColormap

    if not np.any(mask):
        return None
    return axes.pcolormesh(
        longitude,
        latitude,
        np.ma.masked_where(~mask, np.ones(mask.shape, dtype=float)),
        cmap=ListedColormap([color]),
        vmin=0.0,
        vmax=1.0,
        shading="auto",
        transform=frame.source_crs,
        zorder=zorder,
        rasterized=True,
    )


def draw_field(axes, frame: Frame, longitude, latitude, values, cmap, norm, zorder=2.0):
    return axes.pcolormesh(
        longitude,
        latitude,
        np.ma.masked_invalid(values),
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=frame.source_crs,
        zorder=zorder,
        rasterized=True,
    )


def add_graticule(axes, frame: Frame, linewidth: float = 0.25) -> None:
    from matplotlib.ticker import MultipleLocator

    span = max(frame.east - frame.west, frame.north - frame.south)
    step = next(
        (candidate for candidate in (5, 10, 15, 20, 30, 60) if span / candidate <= 8), 60
    )
    grid = axes.gridlines(
        crs=frame.source_crs,
        draw_labels=False,
        linewidth=linewidth,
        color="#8c8c8c",
        alpha=0.45,
        linestyle=":",
        zorder=3.2,
    )
    grid.xlocator = MultipleLocator(step)
    grid.ylocator = MultipleLocator(step)


def cluster_arrows(product: RegionProduct, index: int) -> tuple[np.ndarray, np.ndarray]:
    summary = product.summary
    core = ("core_focal_lon", "core_focal_lat",
            "core_analogue_lon", "core_analogue_lat")
    needed = (
        core
        if all(name in summary for name in core)
        else ("focal_lon", "focal_lat", "analogue_lon", "analogue_lat")
    )
    if any(name not in summary for name in needed):
        return np.empty(0, dtype=int), np.empty((0, 4))
    clusters = np.array(
        [
            cluster
            for cluster in product.clusters_of(index)
            if cluster < summary[needed[1]].size
            and np.isfinite(summary[needed[1]][cluster])
            and np.isfinite(summary[needed[3]][cluster])
        ],
        dtype=int,
    )
    if clusters.size == 0:
        return clusters, np.empty((0, 4))
    return clusters, np.stack([summary[name][clusters] for name in needed], axis=1)


def project(axes, frame: Frame, longitude, latitude):
    points = axes.projection.transform_points(
        frame.source_crs,
        np.asarray(longitude, dtype=np.float64),
        np.asarray(latitude, dtype=np.float64),
    )
    return points[:, 0], points[:, 1]


def clip_to_axes(axes, x0, y0, x1, y1):
    x_low, x_high = sorted(axes.get_xlim())
    y_low, y_high = sorted(axes.get_ylim())
    dx, dy = x1 - x0, y1 - y0
    enter = np.zeros_like(x0, dtype=float)
    leave = np.ones_like(x0, dtype=float)
    visible = np.isfinite(x0) & np.isfinite(y0) & np.isfinite(x1) & np.isfinite(y1)

    for delta, room in (
        (-dx, x0 - x_low),
        (dx, x_high - x0),
        (-dy, y0 - y_low),
        (dy, y_high - y0),
    ):
        parallel = delta == 0.0
        visible &= ~(parallel & (room < 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(parallel, 0.0, room / np.where(parallel, 1.0, delta))
        entering = (~parallel) & (delta < 0.0)
        leaving = (~parallel) & (delta > 0.0)
        enter = np.where(entering, np.maximum(enter, ratio), enter)
        leave = np.where(leaving, np.minimum(leave, ratio), leave)

    visible &= enter < leave
    return (
        x0 + enter * dx,
        y0 + enter * dy,
        x0 + leave * dx,
        y0 + leave * dy,
        visible,
        enter > 1.0e-9,
        leave < 1.0 - 1.0e-9,
    )


def geodesic(lon0: float, lat0: float, lon1: float, lat1: float, samples: int = 64):
    start = region_definitions.unit_vectors(np.array([lon0]), np.array([lat0]))[0]
    end = region_definitions.unit_vectors(np.array([lon1]), np.array([lat1]))[0]
    angle = float(np.arccos(np.clip(float(start @ end), -1.0, 1.0)))
    if angle < 1.0e-9 or angle > np.pi - 1.0e-6:

        return np.array([[lon0, lat0], [lon1, lat1]], dtype=np.float64)

    count = int(np.clip(np.degrees(angle) / 2.0 + 2.0, 2, samples))
    fraction = np.linspace(0.0, 1.0, count)[:, None]
    points = (
        np.sin((1.0 - fraction) * angle) * start + np.sin(fraction * angle) * end
    ) / np.sin(angle)
    latitudes = np.degrees(np.arcsin(np.clip(points[:, 2], -1.0, 1.0)))
    longitudes = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    return np.column_stack([longitudes, latitudes])


def path_runs(frame: Frame, arrow: np.ndarray, samples: int = 64) -> list[np.ndarray]:
    points = geodesic(arrow[0], arrow[1], arrow[2], arrow[3], samples)
    remaining = np.column_stack([frame.shift(points[:, 0]), points[:, 1]])

    runs = []
    while True:
        jumps = np.flatnonzero(np.abs(np.diff(remaining[:, 0])) > 180.0)
        if jumps.size == 0:
            runs.append(remaining)
            break
        jump = int(jumps[0])
        step = mapping.wrap180(remaining[jump + 1, 0] - remaining[jump, 0]).item()
        seam = 180.0 if step > 0 else -180.0
        share = (seam - remaining[jump, 0]) / step if step else 0.0
        crossing = remaining[jump, 1] + share * (remaining[jump + 1, 1] - remaining[jump, 1])
        runs.append(np.vstack([remaining[: jump + 1], [[seam, crossing]]]))
        remaining = np.vstack([[[-seam, crossing]], remaining[jump + 1 :]])
    return [run for run in runs if run.shape[0] > 1]


def clip_runs_to_latitude(
    runs: list[np.ndarray], south: float, north: float
) -> list[np.ndarray]:
    clipped: list[np.ndarray] = []
    for run in runs:
        inside = (run[:, 1] >= south) & (run[:, 1] <= north)
        if not np.any(inside):
            continue
        current: list = []
        for position in range(run.shape[0] - 1):
            start, end = run[position], run[position + 1]
            start_in, end_in = inside[position], inside[position + 1]
            if start_in and not current:
                current.append(start)
            if start_in and end_in:
                current.append(end)
            elif start_in:
                boundary = south if end[1] < south else north
                share = (boundary - start[1]) / (end[1] - start[1])
                current.append(
                    [start[0] + share * (end[0] - start[0]), boundary]
                )
                clipped.append(np.asarray(current))
                current = []
            elif end_in:
                boundary = south if start[1] < south else north
                share = (boundary - start[1]) / (end[1] - start[1])
                current = [
                    [start[0] + share * (end[0] - start[0]), boundary],
                    end,
                ]
        if len(current) > 1:
            clipped.append(np.asarray(current))
    return clipped


def inside_axes(axes, x: float, y: float) -> bool:
    x_low, x_high = sorted(axes.get_xlim())
    y_low, y_high = sorted(axes.get_ylim())
    return bool(
        np.isfinite(x) and np.isfinite(y) and x_low <= x <= x_high and y_low <= y <= y_high
    )


@dataclass
class ArrowReport:

    drawn: int = 0
    truncated: int = 0
    omitted: int = 0
    exits: list = field(default_factory=list)
    omitted_index: list = field(default_factory=list)

    @property
    def note(self) -> str:
        if self.omitted:
            return f"{self.omitted} of {self.omitted + self.drawn} arrows leave the frame"
        if self.truncated:
            return f"{self.truncated} of {self.drawn} arrows cut at the frame"
        return ""


def draw_arrows(
    axes,
    frame: Frame,
    arrows: np.ndarray,
    *,
    colors=None,
    color=mapping.ARROW_COLOR,
    width: float = 0.02,
    alpha: float = 1.0,
    halo: float = 0.0,
    halo_color=mapping.ARROW_HALO,
    zorder: float = 6.0,
    keep_outside: bool = True,
    samples: int = 64,
    lat_limits: tuple[float, float] | None = None,
) -> ArrowReport:
    import matplotlib.patheffects as pe
    from matplotlib.collections import LineCollection

    report = ArrowReport()
    if arrows.size == 0:
        return report

    segments: list[np.ndarray] = []
    segment_colors: list = []
    heads: list[tuple] = []

    for index, arrow in enumerate(arrows):
        point_runs = path_runs(frame, arrow, samples)
        in_band = True
        if lat_limits is not None:
            point_runs = clip_runs_to_latitude(point_runs, *lat_limits)
            in_band = lat_limits[0] <= arrow[3] <= lat_limits[1]
        runs = [
            np.column_stack(project(axes, frame, run[:, 0], run[:, 1]))
            for run in point_runs
        ]
        runs = [run for run in runs if run.shape[0] > 1]
        if not runs:
            continue
        destination = runs[-1][-1]
        arrives = in_band and inside_axes(axes, destination[0], destination[1])
        if not arrives and not keep_outside:
            report.omitted += 1
            report.omitted_index.append(index)
            continue

        tint = color if colors is None else colors[index]
        visible_any = False
        exit_point = None


        shaft_runs = runs
        if arrives:
            trimmed = runs[-1][:-1]
            shaft_runs = runs[:-1] + ([trimmed] if trimmed.shape[0] > 1 else [])
        for run in shaft_runs:
            x0, y0 = run[:-1, 0], run[:-1, 1]
            x1, y1 = run[1:, 0], run[1:, 1]
            cx0, cy0, cx1, cy1, visible, _, cut = clip_to_axes(axes, x0, y0, x1, y1)
            for position in np.flatnonzero(visible):
                segments.append(
                    [
                        (cx0[position], cy0[position]),
                        (cx1[position], cy1[position]),
                    ]
                )
                segment_colors.append(tint)
                visible_any = True
                if cut[position] and exit_point is None:
                    exit_point = (
                        cx1[position],
                        cy1[position],
                        cx1[position] - cx0[position],
                        cy1[position] - cy0[position],
                    )
        if not visible_any and not arrives:
            continue

        report.drawn += 1
        if arrives:
            tail = runs[-1][-2]
            heads.append((tail[0], tail[1], destination[0] - tail[0], destination[1] - tail[1], tint))
        else:
            report.truncated += 1
            if exit_point is not None:
                report.exits.append((index, *exit_point))

    if segments:
        lines = LineCollection(
            segments,
            colors=segment_colors,
            linewidths=width * 72.0,
            alpha=alpha,
            zorder=zorder,
            capstyle="round",
            joinstyle="round",
            rasterized=True,
        )
        if halo > 0:
            lines.set_path_effects([pe.Stroke(linewidth=halo + width * 72.0, foreground=halo_color), pe.Normal()])
        axes.add_collection(lines)

    if heads:
        x, y, u, v, tints = zip(*heads)
        quiver = axes.quiver(
            np.array(x),
            np.array(y),
            np.array(u),
            np.array(v),
            color=list(tints),
            units="inches",
            width=width,
            scale_units="xy",
            scale=1,
            pivot="tail",
            headwidth=3.0,
            headlength=3.2,
            headaxislength=2.6,
            alpha=alpha,
            zorder=zorder + 0.1,
        )
        if halo > 0:
            quiver.set_path_effects(
                [pe.Stroke(linewidth=halo, foreground=halo_color), pe.Normal()]
            )
        quiver.set_rasterized(True)


        if halo > 0:
            join_fraction = 0.08
            joins = [
                [
                    (x0 - join_fraction * du, y0 - join_fraction * dv),
                    (x0 + join_fraction * du, y0 + join_fraction * dv),
                ]
                for x0, y0, du, dv in zip(x, y, u, v)
            ]
            join_cover = LineCollection(
                joins,
                colors=list(tints),
                linewidths=width * 72.0,
                alpha=alpha,
                zorder=zorder + 0.2,
                capstyle="round",
                rasterized=True,
            )
            axes.add_collection(join_cover)
    return report


def mark_origins(axes, frame: Frame, arrows: np.ndarray, color="#111111", zorder=6.5) -> None:
    if arrows.size == 0:
        return
    x, y = project(axes, frame, frame.shift(arrows[:, 0]), arrows[:, 1])
    axes.scatter(
        x,
        y,
        s=14,
        facecolors="none",
        edgecolors=color,
        linewidths=0.7,
        zorder=zorder,
    )


def annotate_exits(
    axes,
    report: ArrowReport,
    distances_km,
    color="#222222",
    fontsize: float = 6.0,
    zorder: float = 7.0,
) -> int:
    import matplotlib.patheffects as pe

    x_low, x_high = sorted(axes.get_xlim())
    y_low, y_high = sorted(axes.get_ylim())
    inset = 0.06 * float(np.hypot(x_high - x_low, y_high - y_low))
    center_x, center_y = (x_low + x_high) / 2.0, (y_low + y_high) / 2.0

    labelled = 0
    for index, cut_x, cut_y, step_x, step_y in report.exits:
        value = float(np.asarray(distances_km)[index])
        if not np.isfinite(value):
            continue
        length = float(np.hypot(step_x, step_y)) or 1.0
        unit_x, unit_y = step_x / length, step_y / length

        side = 0.35 * inset
        toward_center = np.sign(
            -unit_y * (center_x - cut_x) + unit_x * (center_y - cut_y)
        ) or 1.0
        anchor = (
            cut_x - inset * unit_x - side * unit_y * toward_center,
            cut_y - inset * unit_y + side * unit_x * toward_center,
        )
        axes.text(
            *anchor,
            f"{value:,.0f} km",
            ha="center",
            va="center",
            fontsize=fontsize,
            color=color,
            zorder=zorder,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )
        labelled += 1
    return labelled


def draw_boundaries(
    axes,
    labels: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    crs,
    color=REGION_EDGE_COLOR,
    linewidth: float = 0.3,
    include_outer: bool = False,
    zorder: float = 4.0,
) -> bool:
    try:
        from affine import Affine
        from rasterio import features as rfeatures
        from shapely.geometry import shape
        from shapely.ops import unary_union
    except Exception:
        return False

    values = labels.astype(np.int16).copy()
    values[values <= 0] = 0
    if not np.any(values > 0):
        return False

    latitude_step, longitude_step = mapping.coordinate_steps(latitude, longitude)
    ascending = latitude.size > 1 and latitude[1] > latitude[0]
    if ascending:
        transform = Affine.translation(
            longitude.min() - longitude_step / 2.0, latitude.min() - latitude_step / 2.0
        ) * Affine.scale(longitude_step, latitude_step)
    else:
        transform = Affine.translation(
            longitude.min() - longitude_step / 2.0, latitude.max() + latitude_step / 2.0
        ) * Affine.scale(longitude_step, -latitude_step)

    try:
        polygons: dict[int, list] = {}
        for geometry, value in rfeatures.shapes(values, mask=(values > 0), transform=transform):
            if geometry is not None:
                polygons.setdefault(int(value), []).append(shape(geometry))
        merged = [unary_union(parts) for parts in polygons.values() if parts]
        merged = [item for item in merged if item is not None and not item.is_empty]
        if not merged:
            return False
        boundaries = unary_union([item.boundary for item in merged])
        if not include_outer:
            boundaries = boundaries.difference(unary_union(merged).boundary)
        if boundaries is None or boundaries.is_empty:
            return False
        axes.add_geometries(
            [boundaries],
            crs,
            facecolor="none",
            edgecolor=color,
            linewidth=linewidth,
            zorder=zorder,
        )
    except Exception:
        return False
    return True


def panel_note(axes, text: str, color="#333333", fontsize: float = 6.5) -> None:
    import matplotlib.patheffects as pe

    if not text:
        return
    axes.text(
        0.015,
        0.02,
        text,
        transform=axes.transAxes,
        ha="left",
        va="bottom",
        fontsize=fontsize,
        color=color,
        zorder=8.0,
        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
    )


def scheme_footnote(figure, product: RegionProduct, mode: str, pad_fraction: float) -> None:
    description = MODE_DESCRIPTIONS[mode].format(pad=pad_fraction)
    step, _ = mapping.coordinate_steps(product.latitude, product.longitude)
    south, north = mapping.data_latitude_bounds(product.latitude, step)
    figure.text(
        0.5,
        -0.008,
        f"Equal-area projections; W5E5 land domain {abs(south):.0f}S-{north:.0f}N "
        f"at {step:g}°. Region scheme {product.scheme}; K-Means fitted inside each region. "
        f"Framing: {description}.",
        ha="center",
        va="top",
        fontsize=7,
        color="#444444",
    )
