
"""Shared definitions for Wasserstein component-attribution stages (n5-n7)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NOVELTY_DIR = Path(__file__).resolve().parent
STATISTICS_DIR = NOVELTY_DIR.parent / "statistics"
sys.path.insert(0, str(STATISTICS_DIR))
import statistics_common as statistics


MONTH_NAMES = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
VARIABLES = ("pr_ln", "tasmax", "tasmin")
EXPECTED_FEATURE_NAMES = tuple(
    f"{month}_{variable}" for month in MONTH_NAMES for variable in VARIABLES
)

CATEGORY_NAMES = (
    "warmer-dominated",
    "temperature-seasonal",
    "cooler-dominated",
    "wetter-dominated",
    "precipitation-seasonal",
    "drier-dominated",
)
CATEGORY_LABELS = (
    "Warmer-like",
    "Temperature-seasonal",
    "Cooler-like",
    "Wetter-like",
    "Precipitation-seasonal",
    "Drier-like",
)
CATEGORY_COLORS = (
    "#D55E00",
    "#E69F00",
    "#CC79A7",
    "#0072B2",
    "#56B4E9",
    "#009E73",
)
NON_NOVEL_COLOR = "#d9d9d9"


def data_directory() -> Path:
    return NOVELTY_DIR / "data" / "displacement_components"


def component_path(directory: Path, scenario: str, period: str) -> Path:
    period = statistics.period_filename(period)
    return directory / f"displacement_components_{scenario}_{period}.nc"


def discover_components(
    directory: Path,
    scenarios: list[str],
    periods: list[str],
    *,
    missing_ok: bool = False,
) -> list[Path]:
    paths: list[Path] = []
    for scenario in scenarios:
        for period in periods:
            path = component_path(directory, scenario, period)
            if path.is_file():
                paths.append(path)
            elif missing_ok:
                print(f"  missing, skipped: {path}")
            else:
                raise SystemExit(
                    f"required component product not found: {path}\n"
                    "run n5_displacement_components.py first"
                )
    if not paths:
        raise SystemExit(f"no component products found in {directory}")
    return paths


def read_strings(variable) -> tuple[str, ...]:
    values = variable[:]
    return tuple(
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    )


def validate_feature_names(names: tuple[str, ...]) -> None:
    if names != EXPECTED_FEATURE_NAMES:
        raise ValueError(
            "unexpected feature order; expected month-major "
            "pr_ln/tasmax/tasmin features"
        )


def feature_groups(names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    validate_feature_names(names)
    precipitation = np.array([name.endswith("_pr_ln") for name in names])
    temperature = np.array(
        [name.endswith("_tasmax") or name.endswith("_tasmin") for name in names]
    )
    months = np.repeat(np.arange(12, dtype=np.int8), len(VARIABLES))
    return temperature, precipitation, months


def searched_mask(distance: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    if np.any(np.isneginf(sigma)):
        raise ValueError("sigma_dissimilarity contains invalid -inf values")
    return np.isfinite(distance) & (np.isfinite(sigma) | np.isposinf(sigma))


def classify_novelty(
    residual: np.ndarray,
    contribution: np.ndarray,
    novel: np.ndarray,
    names: tuple[str, ...],
    dominance_fraction: float,
) -> np.ndarray:
    temperature, precipitation, _ = feature_groups(names)
    if residual.shape != contribution.shape or residual.shape[1:] != novel.shape:
        raise ValueError("component arrays and novelty mask have incompatible shapes")

    temperature_total = np.sum(contribution[temperature], axis=0, dtype=np.float64)
    precipitation_total = np.sum(
        contribution[precipitation], axis=0, dtype=np.float64
    )
    primary_temperature = temperature_total >= precipitation_total

    temperature_positive = np.sum(
        np.where(residual[temperature] > 0.0, contribution[temperature], 0.0),
        axis=0,
        dtype=np.float64,
    )
    temperature_negative = np.sum(
        np.where(residual[temperature] < 0.0, contribution[temperature], 0.0),
        axis=0,
        dtype=np.float64,
    )
    precipitation_positive = np.sum(
        np.where(residual[precipitation] > 0.0, contribution[precipitation], 0.0),
        axis=0,
        dtype=np.float64,
    )
    precipitation_negative = np.sum(
        np.where(residual[precipitation] < 0.0, contribution[precipitation], 0.0),
        axis=0,
        dtype=np.float64,
    )

    category = np.zeros(novel.shape, dtype=np.int8)
    temperature_novel = novel & primary_temperature
    precipitation_novel = novel & ~primary_temperature

    category[temperature_novel] = 2
    category[
        temperature_novel
        & (temperature_positive > dominance_fraction * temperature_total)
    ] = 1
    category[
        temperature_novel
        & (temperature_negative > dominance_fraction * temperature_total)
    ] = 3

    category[precipitation_novel] = 5
    category[
        precipitation_novel
        & (precipitation_positive > dominance_fraction * precipitation_total)
    ] = 4
    category[
        precipitation_novel
        & (precipitation_negative > dominance_fraction * precipitation_total)
    ] = 6
    return category


def prime_month(
    contribution: np.ndarray, novel: np.ndarray, names: tuple[str, ...]
) -> np.ndarray:
    _, _, months = feature_groups(names)
    monthly = np.stack(
        [np.sum(contribution[months == month], axis=0) for month in range(12)],
        axis=0,
    )
    result = np.zeros(novel.shape, dtype=np.int8)
    result[novel] = np.argmax(monthly[:, novel], axis=0).astype(np.int8) + 1
    return result


@dataclass(frozen=True)
class ComponentHeader:
    path: Path
    latitude: np.ndarray
    longitude: np.ndarray
    feature_names: tuple[str, ...]
    scenario: str
    period: str

    @property
    def label(self) -> str:
        return (
            f"{statistics.scenario_label(self.scenario)} "
            f"{statistics.period_label(self.period)}"
        )

    @property
    def scenario_label(self) -> str:
        return statistics.scenario_label(self.scenario)


def read_header(path: Path) -> ComponentHeader:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        required = {
            "lat", "lon", "feature_name", "standardized_residual",
            "displacement_contribution", "wasserstein_distance",
            "ensemble_distance", "sigma_dissimilarity",
        }
        missing = sorted(required - set(source.variables))
        if missing:
            raise ValueError(f"{path} is missing variables: {', '.join(missing)}")
        names = read_strings(source["feature_name"])
        validate_feature_names(names)
        return ComponentHeader(
            path=path,
            latitude=np.asarray(source["lat"][:], dtype=np.float64),
            longitude=np.asarray(source["lon"][:], dtype=np.float64),
            feature_names=names,
            scenario=str(getattr(source, "scenario", "")),
            period=str(getattr(source, "period", "")),
        )
