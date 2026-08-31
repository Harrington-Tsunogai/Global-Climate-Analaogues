
"""Shared helpers for the Mahony et al. (2017) mimic figures (c15-c18)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import mapping
import statistics_common as common


SCENARIO_COLORS = {
    "ssp126": "#0072B2",
    "ssp245": "#E69F00",
    "ssp370": "#D55E00",
    "ssp585": "#CC79A7",
}


POINT_COLOR = "#9ecae1"
CONTOUR_COLOR = "#1a1a1a"
DENSITY_CMAP = "Blues"


SHIFT_POLES = ("#000000", "#c8c8c8", "#f0d000")


def default_output_directory() -> Path:
    return common.script_directory() / "graphs" / "mahony"


def default_elevation_file() -> Path:
    return (
        common.script_directory().parent.parent
        / "data"
        / "elevation"
        / "orog_W5E5v2.0.nc"
    )


def shift_colormap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("mahony_shift", SHIFT_POLES)


def read_extra_variables(path: Path, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    import netCDF4

    values: dict[str, np.ndarray] = {}
    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        for name in names:
            if name not in source.variables:
                raise SystemExit(f"{path} does not provide required variable {name}")
            variable = source[name]

            if variable.dtype is str or getattr(variable.dtype, "kind", "") in "SU":
                values[name] = np.asarray(variable[:])
            else:
                values[name] = np.asarray(variable[:], dtype=np.float64)
    return values


def elevation_on_grid(path: Path, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    c5 = mapping.load_sibling("c5_elevation_dissimilarity.py")
    return c5.elevation_on_grid(path, latitude, longitude)


@dataclass
class ShiftData:

    product: mapping.AnalogueProduct
    searched: np.ndarray
    area_km2: np.ndarray
    focal_latitude: np.ndarray
    elevation: np.ndarray
    delta_elevation: np.ndarray
    delta_latitude: np.ndarray

    @property
    def novelty(self) -> np.ndarray:
        return self.product.dissimilarity

    @property
    def delta_poleward(self) -> np.ndarray:
        return np.where(
            self.focal_latitude >= 0.0, self.delta_latitude, -self.delta_latitude
        )


def load_shift_data(path: Path, elevation_file: Path) -> ShiftData:
    product = mapping.read_analogues(path)
    extra = read_extra_variables(path, ("analogue_lat_index", "analogue_lon_index"))
    elevation = elevation_on_grid(elevation_file, product.latitude, product.longitude)

    searched = (
        np.isfinite(product.dissimilarity)
        & np.isfinite(product.analogue_lat)
        & np.isfinite(extra["analogue_lat_index"])
        & np.isfinite(elevation)
    )
    focal_latitude = np.repeat(
        product.latitude[:, None], product.longitude.size, axis=1
    )

    delta_elevation = np.full(elevation.shape, np.nan)
    delta_latitude = np.full(elevation.shape, np.nan)
    rows = extra["analogue_lat_index"][searched].astype(np.int64)
    columns = extra["analogue_lon_index"][searched].astype(np.int64)
    analogue_elevation = elevation[rows, columns]
    delta_elevation[searched] = analogue_elevation - elevation[searched]
    delta_latitude[searched] = (
        product.analogue_lat[searched] - focal_latitude[searched]
    )
    searched = searched & np.isfinite(delta_elevation)

    return ShiftData(
        product=product,
        searched=searched,
        area_km2=mapping.area_weights(product.latitude, product.longitude),
        focal_latitude=focal_latitude,
        elevation=elevation,
        delta_elevation=delta_elevation,
        delta_latitude=delta_latitude,
    )


def local_base_elevation(
    elevation: np.ndarray, land: np.ndarray, window_degrees: float, step_degrees: float
) -> np.ndarray:
    from scipy.ndimage import minimum_filter

    cells = max(int(round(window_degrees / step_degrees)), 1)
    if cells % 2 == 0:
        cells += 1
    filled = np.where(land & np.isfinite(elevation), elevation, np.inf)
    base = minimum_filter(filled, size=(cells, cells), mode=("nearest", "wrap"))
    base[~np.isfinite(base)] = np.nan
    return base


def weighted_density_grid(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    bins: int = 256,
    smooth_bins: float = 3.0,
):
    from scipy.ndimage import gaussian_filter

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    histogram, x_edges, y_edges = np.histogram2d(
        x[valid], y[valid], bins=bins, range=(xlim, ylim), weights=weights[valid]
    )
    density = gaussian_filter(histogram.T, smooth_bins)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    return x_centers, y_centers, density


def mass_fraction_levels(density: np.ndarray, fractions: tuple[float, ...]):
    flattened = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(flattened)
    if cumulative[-1] <= 0:
        return [], []
    cumulative = cumulative / cumulative[-1]
    pairs = []
    for fraction in fractions:
        index = int(np.searchsorted(cumulative, fraction / 100.0))
        level = float(flattened[min(index, flattened.size - 1)])
        pairs.append((level, f"{fraction:g}%"))
    pairs.sort(key=lambda item: item[0])
    levels, labels = [], []
    for level, label in pairs:
        if levels and level <= levels[-1]:
            continue
        levels.append(level)
        labels.append(label)
    return levels, labels


def _draw_density_contours(axis, x_centers, y_centers, density, fractions):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    levels, labels = mass_fraction_levels(density, fractions)
    if not levels:
        return


    shading = plt.get_cmap(DENSITY_CMAP)
    fill_cmap = LinearSegmentedColormap.from_list(
        "density_fill", shading(np.linspace(0.25, 1.0, 256))
    )
    axis.contourf(
        x_centers,
        y_centers,
        density,
        levels=levels + [float(density.max()) * 1.001],
        cmap=fill_cmap,
        zorder=2.0,
    )
    contour = axis.contour(
        x_centers,
        y_centers,
        density,
        levels=levels,
        colors=CONTOUR_COLOR,
        linewidths=0.7,
        zorder=2.5,
    )
    axis.clabel(
        contour,
        fmt=dict(zip(levels, labels)),
        fontsize=7,
        inline=True,
        inline_spacing=2,
    )


def _scatter_cloud(axis, x, y, point_size):
    axis.scatter(
        x,
        y,
        s=point_size,
        color=POINT_COLOR,
        alpha=0.55,
        linewidths=0,
        rasterized=True,
    )


def density_scatter_panel(
    axis,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    fractions: tuple[float, ...] = (50.0, 75.0, 95.0, 99.0),
    bins: int = 256,
    smooth_bins: float = 3.0,
    point_size: float = 1.2,
):
    valid = np.isfinite(x) & np.isfinite(y)
    _scatter_cloud(axis, x[valid], y[valid], point_size)
    x_centers, y_centers, density = weighted_density_grid(
        x, y, weights, xlim, ylim, bins=bins, smooth_bins=smooth_bins
    )
    _draw_density_contours(axis, x_centers, y_centers, density, fractions)
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.grid(linestyle=":", linewidth=0.5, alpha=0.5)


def null_density_grid(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    bins: int = 256,
    smooth_bins: float = 3.0,
):
    from scipy.ndimage import gaussian_filter

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    x_histogram, x_edges = np.histogram(
        x[valid], bins=bins, range=xlim, weights=weights[valid]
    )
    y_histogram, y_edges = np.histogram(
        y[valid], bins=bins, range=ylim, weights=weights[valid]
    )
    total = float(weights[valid].sum())
    density = np.outer(y_histogram, x_histogram)
    if total > 0:
        density = density / total
    density = gaussian_filter(density, smooth_bins)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    return x_centers, y_centers, density


def null_scatter_panel(
    axis,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    fractions: tuple[float, ...] = (50.0, 75.0, 95.0, 99.0),
    bins: int = 256,
    smooth_bins: float = 3.0,
    point_size: float = 1.2,
    seed: int = 0,
):
    valid = np.isfinite(x) & np.isfinite(y)
    permuted = np.random.default_rng(seed).permutation(y[valid])
    _scatter_cloud(axis, x[valid], permuted, point_size)
    x_centers, y_centers, density = null_density_grid(
        x, y, weights, xlim, ylim, bins=bins, smooth_bins=smooth_bins
    )
    _draw_density_contours(axis, x_centers, y_centers, density, fractions)
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.grid(linestyle=":", linewidth=0.5, alpha=0.5)


def offscreen_share(values: np.ndarray, weights: np.ndarray, limit: float) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    total = float(weights[valid].sum())
    if total <= 0:
        return 0.0
    return 100.0 * float(weights[valid & (values > limit)].sum()) / total


def annotate_offscreen(axis, share: float, limit: float, unit: str) -> None:
    if share < 0.05:
        return
    axis.text(
        0.98,
        0.98,
        f"{share:.1f}% of area > {limit:g}{unit} →",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color="#555555",
    )


def robust_symmetric_limit(
    values: np.ndarray, weights: np.ndarray, percentile: float, snap: float
) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return snap
    magnitude = mapping.weighted_quantile(
        np.abs(values[valid]), weights[valid], percentile / 100.0
    )
    return float(np.ceil(magnitude / snap) * snap) if magnitude > 0 else snap
