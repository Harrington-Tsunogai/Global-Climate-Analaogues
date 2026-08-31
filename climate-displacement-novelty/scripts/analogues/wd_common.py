
"""Shared machinery of the Climate_WD Wasserstein analogue pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODELS = ("GFDL-ESM4", "MIROC6", "MPI-ESM1-2-HR", "MRI-ESM2-0")
MEMBER = "r1i1p1f1"
SCENARIOS = ("ssp126", "ssp245", "ssp370")
REFERENCE_YEARS = (1985, 2014)
FUTURE_YEARS = (2071, 2100)
REFERENCE_NAME = "ISIMIP3b historical ensemble"
SERIES_START_YEAR = 1985
YEAR_COUNT = REFERENCE_YEARS[1] - REFERENCE_YEARS[0] + 1
MONTH_COUNT = 12
VARIABLES = ("pr_ln", "tasmax", "tasmin")
FEATURE_COUNT = MONTH_COUNT * len(VARIABLES)
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


SD_FLOOR = 1.0e-6


SIGMA_EIGENVALUE_FLOOR = 1.0e-3

LANGE_REFERENCE = ("Lange, S. (2019): Trend-preserving bias adjustment "
                   "and statistical downscaling with ISIMIP3BASD, "
                   "Geosci. Model Dev. 12, 3055-3070, "
                   "https://doi.org/10.5194/gmd-12-3055-2019; data: "
                   "ISIMIP3b bias-adjusted atmospheric climate input, "
                   "https://doi.org/10.48364/ISIMIP.842396")
W5E5_REFERENCE = ("W5E5: WFDE5 over land merged with ERA5 over the "
                  "ocean, the ISIMIP3BASD adjustment target; Cucchi, "
                  "M., et al. (2020), Earth Syst. Sci. Data 12, "
                  "2097-2120, https://doi.org/10.5194/essd-12-2097-2020")
WD_REFERENCE = ("Bulut, B., Vrac, M., and de Noblet-Ducoudre, N. (2025), "
                "Earth's Future 13, e2024EF004972, "
                "https://doi.org/10.1029/2024EF004972")


def feature_names() -> list[str]:
    return [f"{month}_{variable}"
            for month in MONTH_NAMES for variable in VARIABLES]


def isimip_root() -> Path:
    return Path(os.environ.get("CLIMATE_WD_ISIMIP", str(Path(__file__).resolve().parents[2] / "isimip_archive")))


def analogue_data_root() -> Path:
    return Path(__file__).resolve().parent / "data"


def resolution_root(resolution: float) -> Path:
    root = analogue_data_root()
    if abs(resolution - 0.5) < 1e-9:
        return root
    return root / f"regridded_{resolution:.1f}deg"


def scenario_period(scenario: str) -> str:
    return "1985.2014" if scenario == "historical" else "2071.2100"


def model_series_path(resolution: float, model: str, scenario: str) -> Path:
    return (resolution_root(resolution) / "series"
            / f"{model}_{scenario}_{scenario_period(scenario)}.nc")


def reference_normals_path(resolution: float) -> Path:
    return (resolution_root(resolution) / "log_transformed" / "reference"
            / "REFERENCE_mean_1985.2014_land.nc")


def reference_physical_normals_path(resolution: float) -> Path:
    return (resolution_root(resolution) / "reference"
            / "REFERENCE_mean_1985.2014_land.nc")


def variability_path(resolution: float) -> Path:
    return (resolution_root(resolution) / "variability"
            / "HISTORICAL_1985.2014_monthly_stats.nc")


def product_directory(resolution: float) -> Path:
    return resolution_root(resolution) / "analogues_wasserstein"


@dataclass
class MonthlySeries:

    values: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def n_months(self) -> int:
        return self.values.shape[0]


def read_monthly_series(path: Path) -> MonthlySeries:
    import netCDF4

    with netCDF4.Dataset(path) as handle:
        lat = np.asarray(handle.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(handle.variables["lon"][:], dtype=np.float64)
        n_months = handle.dimensions["time"].size
        values = np.empty((n_months, len(VARIABLES), lat.size, lon.size),
                          dtype=np.float32)
        for index, variable in enumerate(VARIABLES):
            data = np.asarray(handle.variables[variable][:], dtype=np.float32)
            values[:, index] = np.where(
                np.isfinite(data), data, np.float32(np.nan))
    return MonthlySeries(values=values, lat=lat, lon=lon)


def monthly_to_yearly_features(monthly: np.ndarray) -> np.ndarray:
    n_months = monthly.shape[0]
    if n_months % MONTH_COUNT:
        raise ValueError(f"month count {n_months} is not a whole year count")
    n_years = n_months // MONTH_COUNT
    shaped = monthly.reshape(n_years, MONTH_COUNT, len(VARIABLES),
                             *monthly.shape[2:])

    return np.ascontiguousarray(
        shaped.reshape(n_years, FEATURE_COUNT, *monthly.shape[2:]))


def load_model_yearly_features(resolution: float, model: str,
                               scenario: str) -> np.ndarray:
    series = read_monthly_series(
        model_series_path(resolution, model, scenario))
    return monthly_to_yearly_features(series.values)


def load_grid(resolution: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import netCDF4

    with netCDF4.Dataset(reference_normals_path(resolution)) as handle:
        lat = np.asarray(handle.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(handle.variables["lon"][:], dtype=np.float64)
        land = np.isfinite(np.asarray(handle.variables["pr_ln"][:],
                                      dtype=np.float32)).all(axis=0)
    return lat, lon, land


def load_member(resolution: float, model: str) -> str:
    import netCDF4

    with netCDF4.Dataset(
            model_series_path(resolution, model, "historical")) as handle:
        return str(getattr(handle, "member", MEMBER))


@dataclass
class Variability:
    standard_deviation: np.ndarray
    correlation: np.ndarray
    lat: np.ndarray
    lon: np.ndarray


def load_variability(resolution: float,
                     with_correlation: bool = True) -> Variability:
    import netCDF4

    path = variability_path(resolution)
    with netCDF4.Dataset(path) as handle:
        names = [str(name) for name in handle.variables["feature_name"][:]]
        if names != feature_names():
            raise ValueError(f"feature order mismatch in {path}")
        sd = np.asarray(handle.variables["standard_deviation"][:],
                        dtype=np.float32)
        sd = np.where(np.isfinite(sd), sd, np.float32(np.nan))
        correlation = None
        if with_correlation:
            correlation = np.asarray(handle.variables["correlation"][:],
                                     dtype=np.float32)
        lat = np.asarray(handle.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(handle.variables["lon"][:], dtype=np.float64)
    return Variability(standard_deviation=sd, correlation=correlation,
                       lat=lat, lon=lon)


def wasserstein2_equal_samples(hist: np.ndarray, future: np.ndarray,
                               sd: np.ndarray,
                               return_assignment: bool = False):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    scale = np.maximum(np.asarray(sd, dtype=np.float64), SD_FLOOR)
    hist_z = np.asarray(hist, dtype=np.float64) / scale
    future_z = np.asarray(future, dtype=np.float64) / scale
    cost = cdist(hist_z, future_z, metric="sqeuclidean")
    rows, cols = linear_sum_assignment(cost)
    distance = float(np.sqrt(cost[rows, cols].mean()))
    if return_assignment:
        return distance, (rows, cols)
    return distance


def lap_cost_total(cost: np.ndarray) -> float:
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum())


def sigma_eigenvalues(correlation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.linalg.eigvalsh(np.asarray(correlation, dtype=np.float64))
    values = values[..., ::-1]
    keep = values > SIGMA_EIGENVALUE_FLOOR
    retained = keep.sum(axis=-1).astype(np.int16)
    return np.where(keep, values, 0.0), retained


def _imhof_survival(lambdas, x, xp, nodes: int = 4096):
    lam = xp.asarray(lambdas, dtype=xp.float64)
    xs = xp.asarray(x, dtype=xp.float64)
    n_cells = lam.shape[0]


    probe = xp.logspace(-3.0, 3.0, 481, dtype=xp.float64)
    lam_probe = lam[:, :, None] * probe[None, None, :]
    log_rho = 0.25 * xp.sum(xp.log1p(lam_probe * lam_probe), axis=1)
    envelope = -xp.log(probe)[None, :] - log_rho
    below = envelope < np.log(1e-13)
    first = xp.argmax(below, axis=1)
    found = below.any(axis=1)
    upper = xp.where(found, probe[xp.minimum(first, probe.size - 1)],
                     probe[-1])

    survival = xp.zeros(xs.shape, dtype=xp.float64)
    du = upper / nodes
    slab = 256
    for start in range(0, nodes, slab):
        count = min(slab, nodes - start)
        offsets = (xp.arange(start, start + count, dtype=xp.float64)
                   + 0.5)
        u = du[:, None] * offsets[None, :]
        lam_u = lam[:, :, None] * u[:, None, :]
        theta_base = 0.5 * xp.sum(xp.arctan(lam_u), axis=1)
        log_rho = 0.25 * xp.sum(xp.log1p(lam_u * lam_u), axis=1)
        damp = xp.exp(-log_rho) / u

        theta = theta_base[:, None, :] - 0.5 * u[:, None, :] * xs[:, :, None]
        survival += xp.sum(xp.sin(theta) * damp[:, None, :], axis=2) \
            * du[:, None]
        del u, lam_u, theta_base, log_rho, damp, theta
    survival = 0.5 + survival / np.pi
    return xp.clip(survival, 0.0, 1.0), n_cells


def _tail_survival(lambdas, x, xp):
    from scipy import special

    lam = xp.asarray(lambdas, dtype=xp.float64)
    xs = xp.asarray(x, dtype=xp.float64)
    lam1 = lam[:, :1]
    in_group = lam > lam1 * (1.0 - 1e-3)
    m = in_group.sum(axis=1)
    ratio = xp.where(in_group | (lam <= 0.0), 0.0, lam / lam1)
    log_c = -0.5 * xp.sum(xp.log1p(-ratio), axis=1)

    if xp is np:
        m_host, lam1_host, log_c_host, xs_host = m, lam1, log_c, xs
    else:
        m_host = xp.asnumpy(m)
        lam1_host = xp.asnumpy(lam1)
        log_c_host = xp.asnumpy(log_c)
        xs_host = xp.asnumpy(xs)
    tail = special.gammaincc(
        np.asarray(m_host, dtype=np.float64)[:, None] / 2.0,
        np.asarray(xs_host) / (2.0 * np.asarray(lam1_host)))
    result = np.exp(np.asarray(log_c_host))[:, None] * tail
    result = np.clip(result, 0.0, 1.0)
    return result if xp is np else xp.asarray(result)


def generalized_chi2_survival(lambdas: np.ndarray, x: np.ndarray,
                              use_gpu: bool | None = None,
                              cell_chunk: int = 2048) -> np.ndarray:
    xp = np
    if use_gpu is None or use_gpu:
        try:
            import cupy

            xp = cupy
        except Exception:
            if use_gpu:
                raise
    lambdas = np.ascontiguousarray(lambdas, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    result = np.full(x.shape, np.nan)
    for start in range(0, lambdas.shape[0], cell_chunk):
        stop = min(start + cell_chunk, lambdas.shape[0])
        lam_host = lambdas[start:stop]
        xs_host = x[start:stop]
        valid = np.isfinite(lam_host).all(axis=1) & (lam_host.max(axis=1) > 0)
        if not valid.any():
            continue
        lam = xp.asarray(lam_host[valid])
        xs = xp.asarray(xs_host[valid])
        finite = xp.isfinite(xs)
        xs_safe = xp.where(finite, xs, 0.0)
        imhof, _ = _imhof_survival(lam, xs_safe, xp)
        tail = _tail_survival(lam, xs_safe, xp)


        survival = xp.where(imhof >= 1e-8, imhof, xp.minimum(tail, 1e-8))
        survival = xp.where(finite, survival, xp.nan)
        block = survival if xp is np else xp.asnumpy(survival)
        chunk_out = result[start:stop]
        chunk_out[valid] = block
        result[start:stop] = chunk_out
    return result


def sigma_from_survival(survival: np.ndarray) -> np.ndarray:
    from scipy import special

    survival = np.asarray(survival, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sigma = np.sqrt(2.0) * special.erfcinv(survival)
    return np.where(np.isfinite(survival), sigma, np.nan).astype(np.float32)


def sigma_dissimilarity(lambdas: np.ndarray, squared_distance: np.ndarray,
                        use_gpu: bool | None = None) -> np.ndarray:
    survival = generalized_chi2_survival(lambdas, squared_distance,
                                         use_gpu=use_gpu)
    return sigma_from_survival(survival)
