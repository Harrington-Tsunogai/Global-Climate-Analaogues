
"""The original quantile-matched sensitivity experiment (pre-promotion)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qm_common as qm
import wd_common as wd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument("--scenarios", nargs="+",
                        default=list(wd.SCENARIOS))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def replication_deviation(recomputed: np.ndarray, stored: np.ndarray,
                          floor: float = 1.0e-6) -> float:
    material = np.isfinite(stored) & np.isfinite(recomputed) \
        & (np.abs(stored) > floor)
    if not material.any():
        return 0.0
    return float(np.max(np.abs(recomputed[material] - stored[material])
                        / np.abs(stored[material])))


def transformed_sample_check(z_pr: np.ndarray,
                             usable: np.ndarray) -> tuple[float, float]:
    centered = z_pr - z_pr.mean(axis=0)
    m2 = np.mean(centered * centered, axis=0)
    m3 = np.mean(centered ** 3, axis=0)
    with np.errstate(all="ignore"):
        skew = np.abs(m3 / m2 ** 1.5)[usable]
    return float(np.median(skew)), float(np.quantile(skew, 0.95))


def write_product(path: Path, resolution: float, scenario: str,
                  pooled, stored, fit, sigmas, ensemble_distance_qm,
                  sigma_linear_check, retained_qm, validation: dict) -> None:
    import netCDF4

    land = pooled.land
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with netCDF4.Dataset(temporary, "w") as out:
        out.createDimension("lat", pooled.lat.size)
        out.createDimension("lon", pooled.lon.size)
        out.createDimension("model", len(wd.MODELS))

        def var(name, dtype, dims, values, **attrs):
            kwargs = {"zlib": True, "complevel": 4}
            if dtype in ("f4", "f8"):
                kwargs["fill_value"] = np.nan
            handle = out.createVariable(name, dtype, dims, **kwargs)
            handle[:] = values
            for key, value in attrs.items():
                handle.setncattr(key, value)

        var("lat", "f8", ("lat",), pooled.lat, units="degrees_north")
        var("lon", "f8", ("lon",), pooled.lon, units="degrees_east")
        model_var = out.createVariable("model", str, ("model",))
        for index, model in enumerate(wd.MODELS):
            model_var[index] = model

        var("sigma_dissimilarity_qm", "f4", ("lat", "lon"),
            qm.grid_field(sigmas[:, 0], land), units="sigma",
            long_name=("sigma dissimilarity of the quantile-matched "
                       "consensus displacement under the generalized "
                       "chi-square null of the transformed-sample "
                       "correlation eigenvalues"))
        var("sigma_dissimilarity_qm_model_mean", "f4", ("lat", "lon"),
            qm.grid_field(sigmas[:, 1], land), units="sigma",
            long_name=("sigma of the model-averaged quantile-matched "
                       "displacement magnitude; upper-bounds "
                       "sigma_dissimilarity_qm"))
        model_sigma = np.stack([qm.grid_field(sigmas[:, 2 + m], land)
                                for m in range(len(wd.MODELS))])
        var("model_sigma_qm", "f4", ("model", "lat", "lon"), model_sigma,
            units="sigma",
            long_name="per-model quantile-matched displacement sigma")
        var("ensemble_distance_qm", "f4", ("lat", "lon"),
            qm.grid_field(ensemble_distance_qm, land),
            long_name=("quantile-matched consensus displacement magnitude "
                       "(the sigma input)"))
        var("sigma_dissimilarity_published", "f4", ("lat", "lon"),
            qm.grid_field(stored.sigma.astype(np.float32), land),
            units="sigma",
            long_name="published pr_ln-null sigma, copied for comparison")
        var("sigma_dissimilarity_linear_check", "f4", ("lat", "lon"),
            qm.grid_field(sigma_linear_check, land), units="sigma",
            long_name=("published null recomputed by this stage from the "
                       "series; equals sigma_dissimilarity_published up "
                       "to storage rounding (the machinery validation)"))
        var("retained_component_count_qm", "i2", ("lat", "lon"),
            qm.grid_field(retained_qm, land, fill=0, dtype=np.int16),
            long_name=("eigenvalues of the transformed-sample correlation "
                       "retained by the null"))
        var("qm_feature_count", "i2", ("lat", "lon"),
            qm.grid_field(fit.usable.sum(axis=0).astype(np.int16), land,
                          fill=0, dtype=np.int16),
            long_name=("precipitation features (of 12) whose gamma fit is "
                       "usable at the focal cell; the rest fall back to "
                       "the linear pr_ln z-score"))
        var("dry_fraction_max", "f4", ("lat", "lon"),
            qm.grid_field(fit.dry_fraction.max(axis=0).astype(np.float32),
                          land),
            long_name=("worst-month dry fraction of the pooled raw-pr "
                       "sample"))

        out.title = ("Quantile-matched (Mahony 2017 S8 / SPI) sigma "
                     "dissimilarity at the Wasserstein analogues")
        out.scenario = scenario
        out.period = "2071.2100"
        out.resolution_deg = resolution
        out.method = (
            "Per focal cell and precipitation feature, a dry-mass + gamma "
            "mixture is fitted (Thom 1958) to the 120 pooled detrended "
            "raw-pr yearly samples re-centered on the ensemble-mean "
            "climatology; displacements enter the null as "
            "z = Phi^-1(H(x)) differences of the per-model future and "
            "analogue-historical 30-year means through the focal fit, "
            "averaged over models. Temperature features keep the "
            "published linear standardization. The null is the Imhof "
            "generalized chi-square over the eigenvalues of the "
            "transformed pooled-sample correlation.")
        out.zero_mm = qm.ZERO_MM
        out.min_wet_samples = qm.MIN_WET_SAMPLES
        out.z_cap = qm.Z_CAP
        out.pooled_samples = qm.POOLED_SAMPLES
        out.pooled_dof = qm.POOLED_DOF
        for key, value in validation.items():
            out.setncattr(key, value)
        out.reference_mahony = ("Mahony, C. R., et al. (2017), GCB 23, "
                                "3934-3955, Appendix S8")
        out.reference_spi = ("Guttman, N. B. (1999), JAWRA 35, 311-322; "
                             "Thom, H. C. S. (1958), Mon. Wea. Rev. 86, "
                             "117-122")
    temporary.replace(path)
    print(f"  wrote {path}", flush=True)


def main() -> None:
    args = parse_args()
    t_start = time.time()
    todo = [ssp for ssp in args.scenarios
            if args.overwrite or not qm.qm_product_path(ssp).exists()]
    if not todo:
        print("all products exist; use --overwrite")
        return

    print("loading pooled historical sample", flush=True)
    pooled = qm.load_pooled_historical(args.resolution)
    n_cells = pooled.n_cells
    print(f"  {n_cells} cells", flush=True)

    sd_stored, lams_stored, _ = qm.stored_null(args.resolution, pooled.land)
    sd_safe = np.maximum(sd_stored, wd.SD_FLOOR)


    residuals = pooled.residuals_ln.astype(np.float64, copy=False)
    sd_recon = np.sqrt(
        np.einsum("skn,skn->kn", pooled.residuals_ln.astype(np.float64),
                  pooled.residuals_ln.astype(np.float64)) / qm.POOLED_DOF)
    sd_deviation = replication_deviation(sd_recon, sd_stored)
    print(f"  SD replication vs stored variability file: max rel dev "
          f"{sd_deviation:.2e}", flush=True)
    del residuals, sd_recon

    print("fitting the dry-mass + gamma mixtures", flush=True)
    fit = qm.fit_mixed_gamma(pooled.samples_raw)
    usable_share = float(fit.usable.mean())
    fallback_cells = int((~fit.usable).any(axis=0).sum())
    print(f"  usable fits: {100.0 * usable_share:.2f} % of cell-features; "
          f"{fallback_cells} cells have at least one linear fallback "
          f"({100.0 * fallback_cells / n_cells:.2f} %)", flush=True)

    print("transforming the pooled samples", flush=True)
    z_hist = np.empty_like(pooled.residuals_ln)
    z_hist[:, qm.TEMP_FEATURES, :] = (
        pooled.residuals_ln[:, qm.TEMP_FEATURES, :]
        / sd_safe[qm.TEMP_FEATURES].astype(np.float32))
    z_pr_qm = qm.normal_scores(pooled.samples_raw, fit).astype(np.float32)
    z_pr_lin = (pooled.residuals_ln[:, qm.PR_FEATURES, :]
                / sd_safe[qm.PR_FEATURES].astype(np.float32))
    z_hist[:, qm.PR_FEATURES, :] = np.where(fit.usable[None], z_pr_qm,
                                            z_pr_lin)
    skew_median, skew_p95 = transformed_sample_check(
        z_pr_qm.astype(np.float64), fit.usable)
    print(f"  transformed-sample |skewness|: median {skew_median:.3f}, "
          f"p95 {skew_p95:.3f} (usable cell-features)", flush=True)
    del z_pr_qm, z_pr_lin

    print("null eigenvalues of the transformed-sample correlation",
          flush=True)
    lams_qm, retained_qm = qm.correlation_eigenvalues(z_hist)
    del z_hist
    print(f"  median retained eigenvalues "
          f"{int(np.median(retained_qm[retained_qm > 0]))}", flush=True)

    mu_c_ln_cons = pooled.mu_models_ln.mean(axis=0)
    sd_pr = sd_safe[qm.PR_FEATURES]
    sd_temp = sd_safe[qm.TEMP_FEATURES]

    for ssp in todo:
        print(f"[{ssp}] loading future means", flush=True)
        mu_f_ln, mu_f_raw = qm.load_future_means(args.resolution, ssp,
                                                 pooled.land)
        archive = qm.prln_archive_directory(args.resolution)
        stored = qm.read_stored_analogues(
            args.resolution, ssp, pooled.land, pooled.flat_index,
            directory=archive if archive.exists() else None)
        win = stored.win


        z_lin_cons = (mu_f_ln.mean(axis=0)
                      - mu_c_ln_cons[:, win]) / sd_safe
        d2_lin = np.einsum("kn,kn->n", z_lin_cons, z_lin_cons)
        distance_deviation = replication_deviation(
            np.sqrt(d2_lin), stored.ensemble_distance)
        sigma_linear = wd.sigma_dissimilarity(
            lams_stored, d2_lin[:, None])[:, 0]
        sigma_deviation = replication_deviation(sigma_linear, stored.sigma,
                                                floor=1.0e-3)
        print(f"  [{ssp}] linear replication: distance max rel dev "
              f"{distance_deviation:.2e}, sigma max rel dev "
              f"{sigma_deviation:.2e}", flush=True)


        z_future = qm.normal_scores(mu_f_raw, fit)
        z_analogue = qm.normal_scores(
            pooled.mu_models_raw[:, :, win], fit)
        dz_pr = z_future - z_analogue
        dz_pr_lin = (mu_f_ln[:, qm.PR_FEATURES, :]
                     - pooled.mu_models_ln[:, qm.PR_FEATURES, :][:, :, win]
                     ) / sd_pr
        dz_pr = np.where(fit.usable[None], dz_pr, dz_pr_lin)
        dz_temp = (mu_f_ln[:, qm.TEMP_FEATURES, :]
                   - pooled.mu_models_ln[:, qm.TEMP_FEATURES, :][:, :, win]
                   ) / sd_temp

        z_cons = np.empty((wd.FEATURE_COUNT, n_cells))
        z_cons[qm.PR_FEATURES] = dz_pr.mean(axis=0)
        z_cons[qm.TEMP_FEATURES] = dz_temp.mean(axis=0)
        d2_qm = np.einsum("kn,kn->n", z_cons, z_cons)
        d2_models = (np.einsum("mkn,mkn->mn", dz_pr, dz_pr)
                     + np.einsum("mkn,mkn->mn", dz_temp, dz_temp))
        d2_model_mean = np.sqrt(d2_models).mean(axis=0) ** 2

        x_values = np.concatenate(
            [d2_qm[:, None], d2_model_mean[:, None], d2_models.T], axis=1)
        print(f"  [{ssp}] sigma: generalized chi-square at winners",
              flush=True)
        sigmas = wd.sigma_from_survival(
            wd.generalized_chi2_survival(lams_qm, x_values))

        validation = {
            "validation_sd_max_rel_dev": sd_deviation,
            "validation_distance_max_rel_dev": distance_deviation,
            "validation_sigma_max_rel_dev": sigma_deviation,
            "transformed_sample_abs_skew_median": skew_median,
            "transformed_sample_abs_skew_p95": skew_p95,
            "usable_fit_share": usable_share,
        }
        write_product(qm.qm_product_path(ssp), args.resolution, ssp,
                      pooled, stored, fit, sigmas, np.sqrt(d2_qm),
                      sigma_linear, retained_qm, validation)
        del mu_f_ln, mu_f_raw

    print(f"done in {(time.time() - t_start) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
