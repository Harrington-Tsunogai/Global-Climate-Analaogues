
"""Shared readers, indices, and envelope logic for the novelty_A suite."""

from __future__ import annotations

import calendar
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NOVELTY_DIR = Path(__file__).resolve().parent
CLIMATE_NEX_DIR = NOVELTY_DIR.parent
STATISTICS_DIR = CLIMATE_NEX_DIR / "statistics"


sys.path.insert(0, str(STATISTICS_DIR))
import mapping

import koppen

ANALOGUE_DIR = CLIMATE_NEX_DIR / "analogues" / "data" / "analogues_wasserstein"
HISTORICAL_FILE = (
    CLIMATE_NEX_DIR
    / "analogues"
    / "data"
    / "log_transformed"
    / "reference"
    / "REFERENCE_mean_1985.2014_land.nc"
)
ENSEMBLE_DIR = CLIMATE_NEX_DIR / "analogues" / "data" / "log_transformed" / "ensemble"
GRAPH_DIR = NOVELTY_DIR / "graphs"
TABLE_DIR = NOVELTY_DIR / "tables"

SCENARIOS = ("ssp126", "ssp245", "ssp370")
PERIODS = ("2071.2100",)
HISTORICAL_PERIOD = "1985.2014"
DEFAULT_THRESHOLD = 2.0

INK = "#1a1a1a"
MUTED_INK = "#5c5c5c"
GRID_COLOR = "#d9d9d9"
NON_NOVEL_COLOR = "#e4e4e4"
NO_DATA_COLOR = "#f2f2f2"


FEATURE_VARIABLES = ("pr_ln", "tasmax", "tasmin")


@dataclass
class MonthlyClimate:

    path: Path
    latitude: np.ndarray
    longitude: np.ndarray
    tasmax: np.ndarray
    tasmin: np.ndarray
    pr_ln: np.ndarray
    attributes: dict
    units: dict = field(default_factory=dict)

    @property
    def tas(self) -> np.ndarray:
        return 0.5 * (self.tasmax + self.tasmin)

    @property
    def tas_celsius(self) -> np.ndarray:
        unit = str(self.units.get("tasmax", "")).strip().lower()
        values = self.tas
        if unit in ("k", "kelvin", "degk", "degrees_k"):
            return values - 273.15
        if unit in ("c", "degc", "celsius", "degrees_c", "degree_celsius"):
            return values
        raise ValueError(f"unrecognised temperature unit {unit!r} in {self.path}")

    def precipitation_mm(self, period: str) -> np.ndarray:
        return np.expm1(self.pr_ln) * month_lengths(period)[:, None, None]


def read_monthly_climate(path: Path) -> MonthlyClimate:
    import netCDF4

    if not Path(path).is_file():
        raise SystemExit(f"climate input not found: {path}")
    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        fields = {}
        units = {}
        for name in FEATURE_VARIABLES:
            values = np.asarray(source[name][:], dtype=np.float64)
            fill = getattr(source[name], "_FillValue", None)
            if fill is not None:
                values = np.where(values == fill, np.nan, values)
            fields[name] = values
            units[name] = getattr(source[name], "units", "")
        return MonthlyClimate(
            path=Path(path),
            latitude=np.asarray(source["lat"][:], dtype=np.float64),
            longitude=np.asarray(source["lon"][:], dtype=np.float64),
            attributes={name: source.getncattr(name) for name in source.ncattrs()},
            units=units,
            **fields,
        )


def month_lengths(period: str) -> np.ndarray:
    start, end = (int(part) for part in str(period).replace("-", ".").split("."))
    counts = np.zeros(12, dtype=np.float64)
    for year in range(start, end + 1):
        counts += [calendar.monthrange(year, month)[1] for month in range(1, 13)]
    return counts / (end - start + 1)


def ensemble_path(scenario: str, period: str) -> Path:
    return ENSEMBLE_DIR / f"ensemble_{scenario}_{period_filename(period)}.nc"


def period_filename(value: str) -> str:
    return str(value).replace("-", ".")


def period_label(value: str) -> str:
    return str(value).replace(".", "-")


def product_label(scenario: str, period: str) -> str:
    scenario_name = mapping.SCENARIO_LABELS.get(scenario, scenario.upper())
    return f"{scenario_name} {period_label(period)}"


INDEX_NAMES = ("t_warm", "t_cold", "t_ann", "p_ann", "p_si")
INDEX_LABELS = {
    "t_warm": "warmest-month mean temperature",
    "t_cold": "coldest-month mean temperature",
    "t_ann": "annual mean temperature",
    "p_ann": "annual precipitation",
    "p_si": "precipitation seasonality index",
}
INDEX_SHORT = {
    "t_warm": "warmest month",
    "t_cold": "coldest month",
    "t_ann": "annual mean T",
    "p_ann": "annual precipitation",
    "p_si": "rainfall seasonality",
}
INDEX_UNITS = {
    "t_warm": "degC",
    "t_cold": "degC",
    "t_ann": "degC",
    "p_ann": "mm",
    "p_si": "1",
}


def climate_indices(climate: MonthlyClimate, period: str) -> dict[str, np.ndarray]:
    temperature = climate.tas_celsius
    precipitation = climate.precipitation_mm(period)
    with koppen._quiet_reductions():
        p_ann = np.nansum(precipitation, axis=0)
        p_ann = np.where(np.all(np.isnan(precipitation), axis=0), np.nan, p_ann)
        deviation = np.nansum(np.abs(precipitation - p_ann / 12.0), axis=0)
        return {
            "t_warm": np.nanmax(temperature, axis=0),
            "t_cold": np.nanmin(temperature, axis=0),
            "t_ann": np.nanmean(temperature, axis=0),
            "p_ann": p_ann,
            "p_si": np.where(p_ann > 0.0, deviation / p_ann, np.nan),
        }


@dataclass
class NovelProduct:

    path: Path
    scenario: str
    period: str
    latitude: np.ndarray
    longitude: np.ndarray
    sigma: np.ndarray
    land: np.ndarray
    area_km2: np.ndarray

    @property
    def label(self) -> str:
        return product_label(self.scenario, self.period)

    @property
    def scenario_label(self) -> str:
        return mapping.SCENARIO_LABELS.get(self.scenario, self.scenario.upper())

    def novel(self, threshold: float) -> np.ndarray:
        return self.land & (self.sigma > threshold)

    def accepted(self, threshold: float) -> np.ndarray:
        return self.land & (self.sigma <= threshold)


def read_analogues(path: Path) -> NovelProduct:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        latitude = np.asarray(source["lat"][:], dtype=np.float64)
        longitude = np.asarray(source["lon"][:], dtype=np.float64)
        sigma = np.asarray(source["sigma_dissimilarity"][:], dtype=np.float64)
        analogue_lat = np.asarray(source["analogue_lat"][:], dtype=np.float64)
        flat_index = np.asarray(source["analogue_flat_index"][:], dtype=np.int64)
        scenario = str(getattr(source, "scenario", ""))
        period = period_filename(getattr(source, "period", ""))


    land = np.isfinite(analogue_lat) & (flat_index >= 0)
    if np.any(np.isneginf(sigma)):
        raise ValueError(f"sigma_dissimilarity contains invalid -inf values in {path}")
    return NovelProduct(
        path=Path(path),
        scenario=scenario,
        period=period,
        latitude=latitude,
        longitude=longitude,
        sigma=sigma,
        land=land,
        area_km2=mapping.area_weights(latitude, longitude),
    )


def discover_products(
    scenarios, periods, directory: Path = ANALOGUE_DIR, *, missing_ok: bool = False
) -> list[Path]:
    paths: list[Path] = []
    for scenario in scenarios:
        for period in periods:
            candidate = directory / f"analogues_{scenario}_{period_filename(period)}.nc"
            if candidate.is_file():
                paths.append(candidate)
            elif missing_ok:
                print(f"  missing, skipped: {candidate}")
            else:
                raise SystemExit(f"required analogue product not found: {candidate}")
    if not paths:
        raise SystemExit(f"no analogue products found in {directory}")
    return paths


@dataclass
class Present:

    climate: MonthlyClimate
    koppen_class: np.ndarray
    family: np.ndarray
    group: np.ndarray
    indices: dict[str, np.ndarray]
    area_km2: np.ndarray

    @property
    def latitude(self) -> np.ndarray:
        return self.climate.latitude

    @property
    def longitude(self) -> np.ndarray:
        return self.climate.longitude


def load_present(path: Path = HISTORICAL_FILE) -> Present:
    print(f"  classifying the {period_label(HISTORICAL_PERIOD)} reference normals")
    climate = read_monthly_climate(path)
    koppen_class = koppen.koppen_classify(
        climate.tas_celsius,
        climate.precipitation_mm(HISTORICAL_PERIOD),
        climate.latitude,
    )
    return Present(
        climate=climate,
        koppen_class=koppen_class,
        family=koppen.koppen_family_index(koppen_class),
        group=koppen.koppen_group_index(koppen_class),
        indices=climate_indices(climate, HISTORICAL_PERIOD),
        area_km2=mapping.area_weights(climate.latitude, climate.longitude),
    )


@dataclass
class Future:

    scenario: str
    period: str
    climate: MonthlyClimate
    koppen_class: np.ndarray
    family: np.ndarray
    group: np.ndarray
    indices: dict[str, np.ndarray]

    @property
    def label(self) -> str:
        return product_label(self.scenario, self.period)


def load_future(scenario: str, period: str) -> Future:
    path = ensemble_path(scenario, period)
    print(f"  classifying {path.name}")
    climate = read_monthly_climate(path)
    koppen_class = koppen.koppen_classify(
        climate.tas_celsius, climate.precipitation_mm(period), climate.latitude
    )
    return Future(
        scenario=scenario,
        period=period_filename(period),
        climate=climate,
        koppen_class=koppen_class,
        family=koppen.koppen_family_index(koppen_class),
        group=koppen.koppen_group_index(koppen_class),
        indices=climate_indices(climate, period),
    )


def validate_same_grid(present: Present, product: NovelProduct) -> None:
    if not np.array_equal(present.latitude, product.latitude) or not np.array_equal(
        present.longitude, product.longitude
    ):
        raise SystemExit(
            f"the historical climatology is not on the grid of {product.path}"
        )


MINIMUM_REFERENCE_AREA_KM2 = 250_000.0
ENVELOPE_QUANTILES = (0.01, 0.25, 0.75, 0.99)


@dataclass(frozen=True)
class Envelope:

    level: str
    key: str
    index: str
    area_km2: float
    q01: float
    q25: float
    q75: float
    q99: float
    minimum: float
    maximum: float
    maximum_lat: float
    maximum_lon: float
    minimum_lat: float
    minimum_lon: float

    @property
    def spread(self) -> float:
        return max(self.q75 - self.q25, 1.0e-6)


def _envelope(
    values: np.ndarray,
    area: np.ndarray,
    mask: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    level: str,
    key: str,
    index: str,
) -> Envelope | None:
    selected = mask & np.isfinite(values)
    total = float(area[selected].sum())
    if total < MINIMUM_REFERENCE_AREA_KM2:
        return None
    sample, weights = values[selected], area[selected]
    rows, columns = np.nonzero(selected)
    high, low = int(np.argmax(sample)), int(np.argmin(sample))
    q01, q25, q75, q99 = (
        float(mapping.weighted_quantile(sample, weights, q)) for q in ENVELOPE_QUANTILES
    )
    return Envelope(
        level=level,
        key=key,
        index=index,
        area_km2=total,
        q01=q01,
        q25=q25,
        q75=q75,
        q99=q99,
        minimum=float(sample[low]),
        maximum=float(sample[high]),
        maximum_lat=float(latitude[rows[high]]),
        maximum_lon=float(mapping.wrap180(longitude[columns[high]])),
        minimum_lat=float(latitude[rows[low]]),
        minimum_lon=float(mapping.wrap180(longitude[columns[low]])),
    )


def build_envelopes(present: Present, land: np.ndarray) -> dict[tuple[int, str], Envelope]:
    group_of_family = koppen.family_group_index()
    envelopes: dict[tuple[int, str], Envelope] = {}
    for index_name in INDEX_NAMES:
        values = present.indices[index_name]
        group_cache: dict[int, Envelope | None] = {}
        for family_id, family in enumerate(koppen.KOPPEN_FAMILIES):
            found = _envelope(
                values,
                present.area_km2,
                land & (present.family == family_id),
                present.latitude,
                present.longitude,
                "family",
                family,
                index_name,
            )
            if found is None:
                group_id = int(group_of_family[family_id])
                if group_id not in group_cache:
                    group_cache[group_id] = _envelope(
                        values,
                        present.area_km2,
                        land & (present.group == group_id),
                        present.latitude,
                        present.longitude,
                        "group",
                        koppen.KOPPEN_GROUPS[group_id],
                        index_name,
                    )
                found = group_cache[group_id]
            if found is not None:
                envelopes[(family_id, index_name)] = found
    return envelopes


ENVELOPE_TESTS = (
    ("t_warm", +1, "hotter-warmest-month"),
    ("t_cold", +1, "milder-coldest-month"),
    ("p_ann", +1, "wetter-year"),
    ("p_ann", -1, "drier-year"),
    ("p_si", +1, "stronger-wet-dry-season"),
)
WITHIN_NAME = "within-type-envelope"
ARCHETYPE_NAMES = tuple(name for _, _, name in ENVELOPE_TESTS) + (WITHIN_NAME,)
ARCHETYPE_LABELS = (
    "Hotter warmest month",
    "Milder coldest month",
    "Wetter year",
    "Drier year",
    "Stronger wet/dry season",
    "Within the type envelope",
)
ARCHETYPE_DESCRIPTIONS = (
    "warmest month hotter than any present-day land of this climate type",
    "coldest month milder than any present-day land of this climate type",
    "annual precipitation above any present-day land of this climate type",
    "annual precipitation below any present-day land of this climate type",
    "rainfall more concentrated in season than any present-day land of this type",
    "every index inside the present-day range of the type; the novelty is in the"
    " combination, not in any single margin",
)


ARCHETYPE_COLORS = (
    "#D55E00",
    "#E69F00",
    "#0072B2",
    "#009E73",
    "#56B4E9",
    "#9e9e9e",
)


@dataclass
class Archetypes:

    category: np.ndarray
    score: np.ndarray
    vs_percentile: dict[str, np.ndarray]
    vs_extreme: dict[str, np.ndarray]
    used_group_reference: np.ndarray
    definitionally_capped: dict[str, np.ndarray]


def classify_archetypes(
    future: Future, novel: np.ndarray, envelopes: dict[tuple[int, str], Envelope]
) -> Archetypes:
    shape = novel.shape
    category = np.zeros(shape, dtype=np.int8)
    best = np.zeros(shape, dtype=np.float64)
    used_group = np.zeros(shape, dtype=bool)
    vs_percentile = {name: np.full(shape, np.nan) for _, _, name in ENVELOPE_TESTS}
    vs_extreme = {name: np.full(shape, np.nan) for _, _, name in ENVELOPE_TESTS}
    capped = {name: np.zeros(shape, dtype=bool) for _, _, name in ENVELOPE_TESTS}

    for family_id in range(len(koppen.KOPPEN_FAMILIES)):
        target = novel & (future.family == family_id)
        if not np.any(target):
            continue
        for order, (index_name, sign, test_name) in enumerate(ENVELOPE_TESTS, start=1):
            envelope = envelopes.get((family_id, index_name))
            if envelope is None:
                continue
            if envelope.level == "group":
                used_group[target] = True
            values = future.indices[index_name][target]
            if sign > 0:
                vs_percentile[test_name][target] = values - envelope.q99
                vs_extreme[test_name][target] = values - envelope.maximum
                scaled = np.maximum(values - envelope.q99, 0.0) / envelope.spread
            else:
                vs_percentile[test_name][target] = envelope.q01 - values
                vs_extreme[test_name][target] = envelope.minimum - values
                scaled = np.maximum(envelope.q01 - values, 0.0) / envelope.spread
            if _definitionally_capped(family_id, index_name, sign):
                capped[test_name][target] = True


                scaled = np.zeros_like(scaled)
            scaled = np.where(np.isfinite(scaled), scaled, 0.0)
            improved = scaled > best[target]
            slot = np.zeros(shape, dtype=bool)
            slot[target] = improved
            best[slot] = scaled[improved]
            category[slot] = order

    category[novel & (best <= 0.0)] = len(ENVELOPE_TESTS) + 1
    category[~novel] = 0
    return Archetypes(
        category=category,
        score=np.where(novel, best, np.nan),
        vs_percentile=vs_percentile,
        vs_extreme=vs_extreme,
        used_group_reference=used_group & novel,
        definitionally_capped=capped,
    )


_DEFINITIONAL_UPPER_CAPS = {
    ("E", "t_warm"), ("E", "t_cold"), ("E", "t_ann"),
    ("C", "t_cold"), ("D", "t_cold"),
}


def _definitionally_capped(family_id: int, index_name: str, sign: int) -> bool:
    if sign <= 0:
        return False
    return (koppen.KOPPEN_FAMILIES[family_id][0], index_name) in _DEFINITIONAL_UPPER_CAPS


def configure() -> None:
    mapping.configure_matplotlib()
    import matplotlib

    matplotlib.rcParams.update(
        {
            "axes.edgecolor": "#8c8c8c",
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED_INK,
            "ytick.color": MUTED_INK,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.5,
        }
    )


def recessive_axes(axes, *, grid_axis: str | None = "y") -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    if grid_axis:
        axes.grid(True, axis=grid_axis, zorder=0)
        axes.set_axisbelow(True)


def map_axes(figure, subplot_spec, latitude: np.ndarray, longitude: np.ndarray):
    step, _ = mapping.coordinate_steps(latitude, longitude)
    return mapping.make_map_axes(figure, subplot_spec, latitude, step)


def area_share(mask: np.ndarray, area: np.ndarray, reference: np.ndarray) -> float:
    total = float(area[reference].sum())
    if total <= 0.0:
        return float("nan")
    return 100.0 * float(area[mask & reference].sum()) / total


def save(figure, path: Path, dpi: int = 300) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  wrote {path}")
    return path


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> Path:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                {name: row.get(name, "") for name in fields} for row in rows
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"  wrote {path}")
    return path


def add_caveat(figure, text: str, y: float = 0.005) -> None:
    figure.text(0.5, y, text, ha="center", fontsize=7.2, color=MUTED_INK)


METHOD_NOTE = (
    "Koppen-Geiger classes follow Peel et al. (2007), applied identically to the 1985-2014 reference normals (the ensemble mean of the\n"
    "bias-adjusted historical climatologies, anchored to W5E5) and to the ensemble future. Monthly mean temperature is approximated\n"
    "by the mean of daily maximum and minimum."
)


def _self_test() -> None:
    koppen._self_test()

    lengths = month_lengths("1985.2014")
    if abs(float(lengths.sum()) - 365.2500) > 0.02:
        raise SystemExit(f"month lengths do not sum to a year: {lengths.sum()}")
    print("  ok  month lengths")


    latitude = np.array([10.0, 20.0])
    longitude = np.array([0.0, 300.0])
    ample = np.full((2, 2), MINIMUM_REFERENCE_AREA_KM2)
    values = np.array([[10.0, 12.0], [14.0, 16.0]])
    envelope = _envelope(
        values, ample, np.ones((2, 2), bool), latitude, longitude,
        "family", "Af", "t_warm",
    )
    if envelope is None:
        raise SystemExit("envelope should have been built")
    if envelope.maximum != 16.0 or envelope.maximum_lat != 20.0:
        raise SystemExit("envelope maximum or its location is wrong")
    if envelope.maximum_lon != -60.0:
        raise SystemExit("envelope longitudes must be wrapped into [-180, 180)")
    if envelope.minimum != 10.0 or envelope.minimum_lon != 0.0:
        raise SystemExit("envelope minimum or its location is wrong")
    if not envelope.q25 <= envelope.q75 <= envelope.q99 <= envelope.maximum:
        raise SystemExit("envelope quantiles are not ordered")
    print("  ok  envelope extremes and their locations")

    small = _envelope(
        values, np.ones((2, 2)), np.ones((2, 2), bool), latitude, longitude,
        "family", "Af", "t_warm",
    )
    if small is not None:
        raise SystemExit("a reference population below the minimum area must be refused")
    print("  ok  minimum reference area")

    capped = [
        ("ET", "t_warm", True), ("EF", "t_ann", True),
        ("Cf", "t_cold", True), ("Df", "t_cold", True), ("Dw", "t_cold", True),
        ("BW", "t_warm", False), ("Aw", "t_cold", False), ("Cs", "t_warm", False),
        ("BW", "p_ann", False), ("Af", "p_si", False),
    ]
    for family, index_name, expected in capped:
        got = _definitionally_capped(koppen.KOPPEN_FAMILY_INDEX[family], index_name, +1)
        if got != expected:
            raise SystemExit(
                f"definitional cap for {family}/{index_name}: got {got}, want {expected}"
            )

    if _definitionally_capped(koppen.KOPPEN_FAMILY_INDEX["Cf"], "t_cold", -1):
        raise SystemExit("only upper bounds can be definitionally capped")
    print("  ok  definitional caps")

    if len(ARCHETYPE_NAMES) != len(ARCHETYPE_LABELS) == len(ARCHETYPE_COLORS):
        raise SystemExit("archetype names, labels, and colours disagree")
    if len(set(ARCHETYPE_COLORS)) != len(ARCHETYPE_COLORS):
        raise SystemExit("two archetypes share a colour")
    print("  ok  archetype definitions")
    print("self-test passed")


if __name__ == "__main__":
    _self_test()
