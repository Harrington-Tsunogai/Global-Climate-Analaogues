
"""Shared logic for the agreement suite (stages d1 and d2)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AGREEMENT_DIR = Path(__file__).resolve().parent
CLIMATE_NEX_DIR = AGREEMENT_DIR.parent
ANALOGUE_DIR = CLIMATE_NEX_DIR / "analogues" / "data" / "analogues_wasserstein"
DATA_DIR = AGREEMENT_DIR / "data"
GRAPH_DIR = AGREEMENT_DIR / "graphs"
TABLE_DIR = AGREEMENT_DIR / "tables"

sys.path.insert(0, str(CLIMATE_NEX_DIR / "statistics"))
import mapping

SCENARIOS = ("ssp126", "ssp245", "ssp370")
PERIODS = ("2071.2100",)
DEFAULT_THRESHOLD = 2.0


ROBUST_FRACTION = 0.75
MINORITY_FRACTION = 0.25

CATEGORY_NAMES = {
    0: "unsearched",
    1: "agreed non-novel",
    2: "non-novel, models dissent",
    3: "novel, contested",
    4: "novel, robust",
}


INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
SURFACE = "#fcfcfb"
NON_NOVEL_COLOR = "#e4e4e4"
CATEGORY_COLORS = {
    1: NON_NOVEL_COLOR,
    2: "#eb6834",
    3: "#86b6ef",
    4: "#104281",
}
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
             "#0d366b"]


def period_filename(value: str) -> str:
    return str(value).replace("-", ".")


def period_label(value: str) -> str:
    return str(value).replace(".", "-")


@dataclass
class AgreementProduct:

    path: Path
    scenario: str
    period: str
    latitude: np.ndarray
    longitude: np.ndarray
    models: list[str]
    sigma: np.ndarray
    sigma_model_mean: np.ndarray
    model_sigma: np.ndarray
    model_distance: np.ndarray
    mean_distance: np.ndarray
    ensemble_distance: np.ndarray
    searched: np.ndarray
    area_km2: np.ndarray

    @property
    def label(self) -> str:
        return f"{self.scenario.upper()} {period_label(self.period)}"

    @property
    def model_count(self) -> int:
        return len(self.models)


def read_product(path: Path) -> AgreementProduct:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        latitude = np.asarray(source["lat"][:], dtype=np.float64)
        longitude = np.asarray(source["lon"][:], dtype=np.float64)
        sigma = np.asarray(source["sigma_dissimilarity"][:], dtype=np.float64)
        sigma_model_mean = np.asarray(
            source["sigma_dissimilarity_model_mean"][:], dtype=np.float64)
        model_sigma = np.asarray(source["model_sigma"][:], dtype=np.float64)
        model_distance = np.asarray(source["model_distance"][:], dtype=np.float64)
        mean_distance = np.asarray(
            source["wasserstein_distance"][:], dtype=np.float64)
        ensemble_distance = np.asarray(
            source["ensemble_distance"][:], dtype=np.float64)
        flat_index = np.asarray(
            source["analogue_flat_index"][:], dtype=np.int64)
        models = [str(name) for name in source["model"][:]]
        scenario = str(getattr(source, "scenario", ""))
        period = period_filename(getattr(source, "period", ""))

    searched = (flat_index >= 0) & np.isfinite(sigma)
    if np.any(np.isneginf(sigma)):
        raise ValueError(f"sigma_dissimilarity contains -inf in {path}")
    return AgreementProduct(
        path=Path(path), scenario=scenario, period=period,
        latitude=latitude, longitude=longitude, models=models,
        sigma=sigma, sigma_model_mean=sigma_model_mean,
        model_sigma=model_sigma, model_distance=model_distance,
        mean_distance=mean_distance,
        ensemble_distance=ensemble_distance, searched=searched,
        area_km2=mapping.area_weights(latitude, longitude),
    )


def discover_products(scenarios, periods, directory: Path = ANALOGUE_DIR,
                      missing_ok: bool = False) -> list[Path]:
    paths: list[Path] = []
    for scenario in scenarios:
        for period in periods:
            candidate = (directory /
                         f"analogues_{scenario}_{period_filename(period)}.nc")
            if candidate.is_file():
                paths.append(candidate)
            elif missing_ok:
                print(f"  missing, skipped: {candidate}")
            else:
                raise SystemExit(
                    f"required analogue product not found: {candidate}\n"
                    "(stage a5 has not produced it yet)"
                )
    if not paths:
        raise SystemExit(f"no analogue products found in {directory}")
    return paths


def novel_vote(product: AgreementProduct, threshold: float) -> np.ndarray:
    count = (product.model_sigma > threshold).sum(axis=0).astype(np.int16)
    return np.where(product.searched, count, np.int16(-1))


def categorize(product: AgreementProduct, threshold: float,
               robust_fraction: float = ROBUST_FRACTION,
               minority_fraction: float = MINORITY_FRACTION) -> np.ndarray:
    vote = novel_vote(product, threshold)
    fraction = vote / product.model_count
    consensus = product.searched & (product.sigma > threshold)
    category = np.zeros(product.sigma.shape, dtype=np.int8)
    searched = product.searched
    category[searched & ~consensus & (fraction <= minority_fraction)] = 1
    category[searched & ~consensus & (fraction > minority_fraction)] = 2
    category[consensus & (fraction < robust_fraction)] = 3
    category[consensus & (fraction >= robust_fraction)] = 4
    return category


def model_sigma_iqr(product: AgreementProduct) -> np.ndarray:
    finite = np.isfinite(product.model_sigma).all(axis=0)
    quartiles = np.full((2,) + product.sigma.shape, np.nan)
    if finite.any():
        quartiles[:, finite] = np.percentile(
            product.model_sigma[:, finite], [25.0, 75.0], axis=0)
    return np.where(product.searched, quartiles[1] - quartiles[0], np.nan)


def distance_disagreement(product: AgreementProduct) -> tuple[np.ndarray, np.ndarray]:
    spread = np.std(product.model_distance, axis=0, ddof=1)
    gap = np.where(product.searched, spread, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(
            product.searched & (product.mean_distance > 0),
            spread / product.mean_distance, np.nan)
    return gap, ratio


def area_percent(mask: np.ndarray, area: np.ndarray,
                 reference: np.ndarray) -> float:
    total = float(area[reference].sum())
    if total <= 0.0:
        return float("nan")
    return 100.0 * float(area[mask & reference].sum()) / total


def novel_percentages(product: AgreementProduct, threshold: float) -> dict:
    searched, area = product.searched, product.area_km2
    vote = novel_vote(product, threshold)
    majority = int(np.ceil(product.model_count / 2))
    per_model = {
        model: area_percent(
            searched & (product.model_sigma[index] > threshold), area, searched)
        for index, model in enumerate(product.models)
    }
    return {
        "consensus": area_percent(
            searched & (product.sigma > threshold), area, searched),
        "model_mean": area_percent(
            searched & (product.sigma_model_mean > threshold), area, searched),
        "majority": area_percent(
            searched & (vote >= majority), area, searched),
        "any_model": area_percent(searched & (vote >= 1), area, searched),
        "all_models": area_percent(
            searched & (vote >= product.model_count), area, searched),
        "per_model": per_model,
    }


def write_synthetic_product(path: Path, scenario: str = "ssp245",
                            period: str = "2071-2100", seed: int = 3) -> None:
    import netCDF4

    rng = np.random.default_rng(seed)
    latitude = np.arange(4) * 0.25 + 10.0
    longitude = np.arange(6) * 0.25 - 3.0
    models = ["AAA", "BBB", "CCC", "DDD"]
    shape = (len(latitude), len(longitude))

    model_sigma = rng.uniform(0.2, 1.2, size=(len(models),) + shape)
    sigma = np.full(shape, 0.8)

    sigma[0, 0], model_sigma[:, 0, 0] = 3.0, [3.2, 3.1, 2.8, 2.6]
    sigma[0, 1], model_sigma[:, 0, 1] = 2.5, [2.6, 1.0, 0.9, 0.8]
    sigma[0, 2], model_sigma[:, 0, 2] = 1.2, [2.9, 2.7, 0.4, 0.3]
    sigma[0, 3] = 0.3
    mean_distance = 4.0 + rng.uniform(0.0, 2.0, size=shape)
    ensemble_distance = mean_distance * rng.uniform(0.55, 0.95, size=shape)
    sigma_model_mean = sigma + rng.uniform(0.3, 1.2, size=shape)
    flat_index = np.arange(shape[0] * shape[1]).reshape(shape)
    flat_index[3, 5] = -1

    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as out:
        out.createDimension("lat", shape[0])
        out.createDimension("lon", shape[1])
        out.createDimension("model", len(models))
        lat = out.createVariable("lat", "f8", ("lat",)); lat[:] = latitude
        lon = out.createVariable("lon", "f8", ("lon",)); lon[:] = longitude
        names = out.createVariable("model", str, ("model",))
        names[:] = np.asarray(models, dtype=object)
        for name, values in (
            ("sigma_dissimilarity", sigma),
            ("sigma_dissimilarity_model_mean", sigma_model_mean),
            ("wasserstein_distance", mean_distance),
            ("ensemble_distance", ensemble_distance),
        ):
            variable = out.createVariable(name, "f4", ("lat", "lon"))
            variable[:] = np.where(flat_index >= 0, values, np.nan)
        ms = out.createVariable("model_sigma", "f4", ("model", "lat", "lon"))
        ms[:] = np.where(flat_index[None] >= 0, model_sigma, np.nan)
        model_distance = mean_distance[None] * rng.uniform(
            0.7, 1.3, size=(len(models),) + shape)
        md = out.createVariable("model_distance", "f4",
                                ("model", "lat", "lon"))
        md[:] = np.where(flat_index[None] >= 0, model_distance, np.nan)
        fi = out.createVariable("analogue_flat_index", "i4", ("lat", "lon"))
        fi[:] = flat_index
        out.scenario = scenario
        out.period = period
