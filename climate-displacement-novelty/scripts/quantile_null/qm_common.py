
"""Shared machinery of the quantile-matched sigma-null variant (Mahony S8)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ANALOGUES_DIR = Path(__file__).resolve().parent.parent / "analogues"
if str(_ANALOGUES_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALOGUES_DIR))

import wd_common as wd
from i3_prepare_products import detrended_residuals

STAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = STAGE_DIR / "data"
GRAPH_DIR = STAGE_DIR / "graphs"
TABLE_DIR = STAGE_DIR / "tables"


PR_FEATURES = np.arange(0, wd.FEATURE_COUNT, len(wd.VARIABLES))
TEMP_FEATURES = np.setdiff1d(np.arange(wd.FEATURE_COUNT), PR_FEATURES)


ZERO_MM = 1.0e-4

MIN_WET_SAMPLES = 15


MIN_LOG_SPREAD = 1.0e-10


Z_CAP = 8.21

POOLED_SAMPLES = len(wd.MODELS) * wd.YEAR_COUNT

POOLED_DOF = POOLED_SAMPLES - 2 * len(wd.MODELS)


def pr_feature_labels() -> list[str]:
    return [wd.MONTH_NAMES[k // len(wd.VARIABLES)] for k in PR_FEATURES]


def qm_product_path(scenario: str) -> Path:
    return DATA_DIR / f"qm_sigma_{scenario}_2071.2100.nc"


def prln_archive_directory(resolution: float) -> Path:
    return wd.resolution_root(resolution) / "analogues_wasserstein_prln_null"


@dataclass
class PooledHistorical:

    lat: np.ndarray
    lon: np.ndarray
    land: np.ndarray
    flat_index: np.ndarray
    residuals_ln: np.ndarray
    samples_raw: np.ndarray

    negative_fraction: np.ndarray
    mu_models_ln: np.ndarray
    mu_models_raw: np.ndarray

    @property
    def n_cells(self) -> int:
        return self.flat_index.size


def load_pooled_historical(resolution: float = 0.5) -> PooledHistorical:
    lat, lon, land = wd.load_grid(resolution)
    for model in wd.MODELS:
        yearly = wd.load_model_yearly_features(resolution, model, "historical")
        land &= np.isfinite(yearly).all(axis=(0, 1))
        del yearly
    flat_index = np.flatnonzero(land.ravel()).astype(np.int64)
    n_cells = flat_index.size
    n_models = len(wd.MODELS)
    n_pr = PR_FEATURES.size

    residuals_ln = np.empty((POOLED_SAMPLES, wd.FEATURE_COUNT, n_cells),
                            dtype=np.float32)
    raw_detrended = np.empty((POOLED_SAMPLES, n_pr, n_cells),
                             dtype=np.float32)
    mu_models_ln = np.empty((n_models, wd.FEATURE_COUNT, n_cells),
                            dtype=np.float64)
    mu_models_raw = np.empty((n_models, n_pr, n_cells), dtype=np.float64)

    for index, model in enumerate(wd.MODELS):
        yearly = wd.load_model_yearly_features(resolution, model, "historical")
        packed = np.asarray(yearly[:, :, land], dtype=np.float64)
        del yearly
        mu_models_ln[index] = packed.mean(axis=0)
        rows = slice(index * wd.YEAR_COUNT, (index + 1) * wd.YEAR_COUNT)
        residuals_ln[rows] = detrended_residuals(packed).astype(np.float32)
        raw = np.expm1(packed[:, PR_FEATURES, :])
        del packed
        mu_models_raw[index] = raw.mean(axis=0)
        raw_detrended[rows] = detrended_residuals(raw).astype(np.float32)
        del raw
        print(f"  pooled {model} historical", flush=True)

    grand_mean_raw = mu_models_raw.mean(axis=0).astype(np.float32)
    samples_raw = raw_detrended
    samples_raw += grand_mean_raw[None]
    negative_fraction = (samples_raw < 0.0).mean(axis=0)
    np.maximum(samples_raw, 0.0, out=samples_raw)

    return PooledHistorical(
        lat=lat, lon=lon, land=land, flat_index=flat_index,
        residuals_ln=residuals_ln, samples_raw=samples_raw,
        negative_fraction=negative_fraction,
        mu_models_ln=mu_models_ln, mu_models_raw=mu_models_raw)


def load_future_means(resolution: float, scenario: str,
                      land: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_cells = int(land.sum())
    mu_ln = np.empty((len(wd.MODELS), wd.FEATURE_COUNT, n_cells),
                     dtype=np.float64)
    mu_raw = np.empty((len(wd.MODELS), PR_FEATURES.size, n_cells),
                      dtype=np.float64)
    for index, model in enumerate(wd.MODELS):
        yearly = wd.load_model_yearly_features(resolution, model, scenario)
        packed = np.asarray(yearly[:, :, land], dtype=np.float64)
        del yearly
        if not np.isfinite(packed).all():
            raise SystemExit(f"{model} {scenario}: non-finite values over "
                             "the land mask")
        mu_ln[index] = packed.mean(axis=0)
        mu_raw[index] = np.expm1(packed[:, PR_FEATURES, :]).mean(axis=0)
        del packed
    return mu_ln, mu_raw


@dataclass
class StoredAnalogues:

    win: np.ndarray
    sigma: np.ndarray
    sigma_model_mean: np.ndarray
    ensemble_distance: np.ndarray


def read_stored_analogues(resolution: float, scenario: str,
                          land: np.ndarray, flat_index: np.ndarray,
                          directory: Path | None = None) -> StoredAnalogues:
    import netCDF4

    path = (directory or wd.product_directory(resolution)) \
        / f"analogues_{scenario}_2071.2100.nc"
    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        win_flat = np.asarray(source["analogue_flat_index"][:],
                              dtype=np.int64)[land]
        sigma = np.asarray(source["sigma_dissimilarity"][:],
                           dtype=np.float64)[land]
        sigma_model_mean = np.asarray(
            source["sigma_dissimilarity_model_mean"][:],
            dtype=np.float64)[land]
        ensemble_distance = np.asarray(source["ensemble_distance"][:],
                                       dtype=np.float64)[land]
    position = np.searchsorted(flat_index, win_flat)
    if not np.array_equal(flat_index[np.minimum(position,
                                                flat_index.size - 1)],
                          win_flat):
        raise SystemExit(f"analogue indices of {path} are not all inside "
                         "the rebuilt land mask")
    return StoredAnalogues(win=position, sigma=sigma,
                           sigma_model_mean=sigma_model_mean,
                           ensemble_distance=ensemble_distance)


@dataclass
class MixedGammaFit:

    alpha: np.ndarray
    beta: np.ndarray
    dry_fraction: np.ndarray
    wet_count: np.ndarray
    usable: np.ndarray


def fit_mixed_gamma(samples: np.ndarray) -> MixedGammaFit:
    x = np.asarray(samples, dtype=np.float64)
    wet = x > ZERO_MM
    wet_count = wet.sum(axis=0)
    dry_fraction = 1.0 - wet_count / x.shape[0]
    with np.errstate(all="ignore"):
        mean_wet = np.where(wet, x, 0.0).sum(axis=0) / wet_count
        mean_ln = np.where(wet, np.log(np.maximum(x, ZERO_MM)),
                           0.0).sum(axis=0) / wet_count
        log_spread = np.log(mean_wet) - mean_ln
        alpha = (1.0 + np.sqrt(1.0 + 4.0 * log_spread / 3.0)) \
            / (4.0 * log_spread)
        beta = mean_wet / alpha
    usable = ((wet_count >= MIN_WET_SAMPLES)
              & (log_spread > MIN_LOG_SPREAD)
              & np.isfinite(alpha) & np.isfinite(beta) & (beta > 0.0))
    return MixedGammaFit(alpha=alpha, beta=beta, dry_fraction=dry_fraction,
                         wet_count=wet_count, usable=usable)


def fill_unusable_from_neighbors(fit: MixedGammaFit, lat: np.ndarray,
                                 lon: np.ndarray,
                                 land: np.ndarray) -> np.ndarray:
    yy, xx = np.where(land)
    lat_cells = np.deg2rad(lat[yy])
    lon_cells = np.deg2rad(lon[xx])
    borrowed = np.zeros_like(fit.usable)
    for k in range(fit.usable.shape[0]):
        bad = np.flatnonzero(~fit.usable[k])
        if bad.size == 0:
            continue
        good = np.flatnonzero(fit.usable[k])
        if good.size == 0:
            raise SystemExit(f"feature {k}: no usable fit anywhere -- "
                             "cannot borrow")
        for cell in bad:

            dlat = lat_cells[good] - lat_cells[cell]
            dlon = lon_cells[good] - lon_cells[cell]
            h = (np.sin(0.5 * dlat) ** 2
                 + np.cos(lat_cells[cell]) * np.cos(lat_cells[good])
                 * np.sin(0.5 * dlon) ** 2)
            source = good[np.argmin(h)]
            for field in (fit.alpha, fit.beta, fit.dry_fraction,
                          fit.wet_count):
                field[k, cell] = field[k, source]
            fit.usable[k, cell] = True
            borrowed[k, cell] = True
    return borrowed


def normal_scores(values: np.ndarray, fit: MixedGammaFit) -> np.ndarray:
    from scipy import special

    x = np.asarray(values, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    with np.errstate(all="ignore"):
        scaled = np.maximum(x, 0.0) / np.maximum(fit.beta, tiny)
        cdf = fit.dry_fraction \
            + (1.0 - fit.dry_fraction) * special.gammainc(fit.alpha, scaled)
        survival = (1.0 - fit.dry_fraction) \
            * special.gammaincc(fit.alpha, scaled)
        dry = x <= ZERO_MM
        cdf = np.where(dry, 0.5 * fit.dry_fraction, cdf)
        survival = np.where(dry, 1.0 - 0.5 * fit.dry_fraction, survival)
        z = np.where(cdf <= 0.5,
                     special.ndtri(np.maximum(cdf, tiny)),
                     -special.ndtri(np.maximum(survival, tiny)))
    return np.clip(z, -Z_CAP, Z_CAP)


def transformed_pooled_samples(pooled: PooledHistorical, fit: MixedGammaFit,
                               sd_stored: np.ndarray) -> np.ndarray:
    sd_safe = np.maximum(sd_stored, wd.SD_FLOOR)
    z_hist = np.empty_like(pooled.residuals_ln)
    z_hist[:, TEMP_FEATURES, :] = (
        pooled.residuals_ln[:, TEMP_FEATURES, :]
        / sd_safe[TEMP_FEATURES].astype(np.float32))
    z_pr_qm = normal_scores(pooled.samples_raw, fit).astype(np.float32)
    z_pr_lin = (pooled.residuals_ln[:, PR_FEATURES, :]
                / sd_safe[PR_FEATURES].astype(np.float32))
    z_hist[:, PR_FEATURES, :] = np.where(fit.usable[None], z_pr_qm,
                                         z_pr_lin)
    return z_hist


def qm_displacement(pooled: PooledHistorical, fit: MixedGammaFit,
                    sd_stored: np.ndarray, mu_f_ln: np.ndarray,
                    mu_f_raw: np.ndarray,
                    win: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                              np.ndarray]:
    sd_safe = np.maximum(sd_stored, wd.SD_FLOOR)
    n_cells = win.size
    z_future = normal_scores(mu_f_raw, fit)
    z_analogue = normal_scores(pooled.mu_models_raw[:, :, win], fit)
    dz_pr = z_future - z_analogue
    dz_pr_lin = (mu_f_ln[:, PR_FEATURES, :]
                 - pooled.mu_models_ln[:, PR_FEATURES, :][:, :, win]
                 ) / sd_safe[PR_FEATURES]
    dz_pr = np.where(fit.usable[None], dz_pr, dz_pr_lin)
    dz_temp = (mu_f_ln[:, TEMP_FEATURES, :]
               - pooled.mu_models_ln[:, TEMP_FEATURES, :][:, :, win]
               ) / sd_safe[TEMP_FEATURES]

    z_models = np.empty((len(wd.MODELS), wd.FEATURE_COUNT, n_cells))
    z_models[:, PR_FEATURES, :] = dz_pr
    z_models[:, TEMP_FEATURES, :] = dz_temp
    z_cons = z_models.mean(axis=0)
    d2_models = np.einsum("mkn,mkn->mn", z_models, z_models)
    return z_cons, z_models, d2_models


def eigenvalues_from_matrices(matrices: np.ndarray,
                              chunk: int = 8192) -> tuple[np.ndarray,
                                                          np.ndarray]:
    n_cells, k = matrices.shape[0], matrices.shape[1]
    lams = np.full((n_cells, k), np.nan)
    retained = np.zeros(n_cells, dtype=np.int16)
    for start in range(0, n_cells, chunk):
        block = np.asarray(matrices[start:start + chunk], dtype=np.float64)
        bad = ~np.isfinite(block).all(axis=(1, 2))
        block[bad] = np.eye(k)
        block = 0.5 * (block + np.swapaxes(block, 1, 2))
        values, counts = wd.sigma_eigenvalues(block)
        values[bad] = np.nan
        counts[bad] = 0
        lams[start:start + chunk] = values
        retained[start:start + chunk] = counts
    return lams, retained


def correlation_eigenvalues(samples: np.ndarray,
                            chunk: int = 4096) -> tuple[np.ndarray,
                                                        np.ndarray]:
    n_cells = samples.shape[2]
    k = samples.shape[1]
    lams = np.full((n_cells, k), np.nan)
    retained = np.zeros(n_cells, dtype=np.int16)
    cells = np.moveaxis(samples, 2, 0)
    for start in range(0, n_cells, chunk):
        block = np.asarray(cells[start:start + chunk], dtype=np.float64)
        block -= block.mean(axis=1, keepdims=True)
        cov = np.einsum("nsj,nsk->njk", block, block)
        scale = np.sqrt(np.einsum("njj->nj", cov))
        scale = np.maximum(scale, wd.SD_FLOOR)
        corr = cov / (scale[:, :, None] * scale[:, None, :])
        values, counts = eigenvalues_from_matrices(corr, chunk=chunk)
        lams[start:start + chunk] = values
        retained[start:start + chunk] = counts
    return lams, retained


def stored_null(resolution: float,
                land: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                           np.ndarray]:
    variability = wd.load_variability(resolution, with_correlation=True)
    sd = np.asarray(variability.standard_deviation[:, land],
                    dtype=np.float64)
    matrices = np.moveaxis(variability.correlation[:, :, land], 2, 0)
    lams, retained = eigenvalues_from_matrices(matrices)
    return sd, lams, retained


def grid_field(values: np.ndarray, land: np.ndarray, fill=np.nan,
               dtype=np.float32) -> np.ndarray:
    field = np.full(land.shape, fill, dtype=dtype)
    field[land] = values
    return field


def write_rows(path: Path, rows: list[dict], fields: tuple[str, ...]) -> Path:
    import csv
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                {name: row.get(name, "") for name in fields} for row in rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
