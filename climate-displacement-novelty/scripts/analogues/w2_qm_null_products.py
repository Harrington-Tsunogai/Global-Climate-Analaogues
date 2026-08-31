
"""Promote the quantile-matched sigma null into the analogue products."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "quantile_null"))
import qm_common as qm
import wd_common as wd

REPLACED = ("sigma_dissimilarity", "sigma_dissimilarity_model_mean",
            "model_sigma", "ensemble_distance", "retained_component_count")
VALIDATION_TOLERANCE = 5.0e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", nargs="+", type=float,
                        default=[0.5, 1.0, 2.0])
    parser.add_argument("--scenarios", nargs="+",
                        default=list(wd.SCENARIOS))
    parser.add_argument("--overwrite", action="store_true",
                        help="re-convert products already carrying the "
                             "quantile-matched null")
    return parser.parse_args()


def archive_directory(resolution: float) -> Path:
    return qm.prln_archive_directory(resolution)


def is_converted(path: Path) -> bool:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        return getattr(source, "null_method", "") == "quantile_matched"


def copy_variable(out, source_var, name=None, data=None, **attr_updates):
    name = name or source_var.name
    attrs = {key: source_var.getncattr(key)
             for key in source_var.ncattrs() if key != "_FillValue"}
    attrs.update(attr_updates)
    if source_var.dtype == str:
        handle = out.createVariable(name, str, source_var.dimensions)
        handle[:] = source_var[:]
    else:
        kwargs = {"zlib": True, "complevel": 4}
        if "_FillValue" in source_var.ncattrs():
            kwargs["fill_value"] = source_var.getncattr("_FillValue")
        handle = out.createVariable(name, source_var.dtype,
                                    source_var.dimensions, **kwargs)
        handle[:] = source_var[:] if data is None else data
    for key, value in attrs.items():
        handle.setncattr(key, value)
    return handle


def rewrite_product(standard: Path, archived: Path, land, pooled, fit,
                    borrowed, sigmas, ensemble_distance_qm, retained_qm,
                    validation: dict) -> None:
    import netCDF4

    temporary = standard.with_name(f".{standard.name}.tmp")
    with netCDF4.Dataset(archived) as source, \
            netCDF4.Dataset(temporary, "w") as out:
        source.set_auto_mask(False)
        for dimension in source.dimensions.values():
            out.createDimension(dimension.name, dimension.size)

        n_models = len(wd.MODELS)
        model_sigma_grid = np.stack(
            [qm.grid_field(sigmas[:, 2 + m], land) for m in range(n_models)])
        replacements = {
            "sigma_dissimilarity": (
                qm.grid_field(sigmas[:, 0], land),
                {"long_name": (
                    "sigma dissimilarity of the quantile-matched consensus "
                    "displacement under the generalized chi-square null of "
                    "the transformed-sample correlation eigenvalues "
                    "(Mahony 2017 S8 / SPI construction)")}),
            "sigma_dissimilarity_model_mean": (
                qm.grid_field(sigmas[:, 1], land),
                {"long_name": (
                    "sigma of the model-averaged quantile-matched "
                    "displacement magnitude; upper-bounds "
                    "sigma_dissimilarity")}),
            "model_sigma": (
                model_sigma_grid,
                {"long_name": (
                    "per-model quantile-matched displacement sigma; the "
                    "across-model spread is the inter-model uncertainty "
                    "of the novelty estimate")}),
            "ensemble_distance": (
                qm.grid_field(ensemble_distance_qm, land),
                {"long_name": (
                    "quantile-matched consensus displacement magnitude "
                    "(the sigma input; not a Wasserstein value)")}),
            "retained_component_count": (
                qm.grid_field(retained_qm, land, fill=0, dtype=np.int16),
                {"long_name": (
                    "eigenvalues of the transformed-sample correlation "
                    "retained by the sigma null")}),
        }

        for variable in source.variables.values():
            if variable.name in replacements:
                data, attr_updates = replacements[variable.name]
                copy_variable(out, variable, data=data, **attr_updates)
                copy_variable(
                    out, variable, name=f"{variable.name}_prln",
                    long_name=(variable.getncattr("long_name")
                               if "long_name" in variable.ncattrs()
                               else "") + " [pr_ln null, archived method]")
            else:
                copy_variable(out, variable)

        handle = out.createVariable("qm_borrowed_count", "i2",
                                    ("lat", "lon"), zlib=True, complevel=4)
        handle[:] = qm.grid_field(borrowed.sum(axis=0).astype(np.int16),
                                  land, fill=0, dtype=np.int16)
        handle.long_name = ("precipitation features (of 12) whose mixture "
                            "fit is borrowed from the nearest usable "
                            "same-month cell (hyperarid wet-sample "
                            "shortage)")
        handle = out.createVariable("dry_fraction_max", "f4",
                                    ("lat", "lon"), zlib=True, complevel=4,
                                    fill_value=np.nan)
        handle[:] = qm.grid_field(
            fit.dry_fraction.max(axis=0).astype(np.float32), land)
        handle.long_name = ("worst-month dry fraction of the pooled "
                            "raw-pr ICV sample")

        for key in source.ncattrs():
            out.setncattr(key, source.getncattr(key))
        out.setncattr("novelty_definition_prln",
                      source.getncattr("novelty_definition"))
        out.setncattr(
            "novelty_definition",
            "sigma_dissimilarity = Phi^-1((1 + F(ensemble_distance^2))/2) "
            "with F the generalized chi-square CDF sum_k lambda_k chi2_1 "
            "over the eigenvalues (> 0.001) of the focal correlation of "
            "the null-space pooled detrended historical samples. Null "
            "space: per cell and calendar month, precipitation ICV is "
            "quantile-matched to the standard normal through a dry-mass "
            "+ gamma mixture H(x) = q + (1-q) G(x; alpha, beta) fitted "
            "(Thom 1958) to the 120 pooled detrended raw-pr yearly "
            "samples re-centered on the ensemble-mean climatology "
            "(Mahony et al. 2017 Appendix S8; Guttman 1999 SPI); "
            "temperature features keep the linear ICV standardization. "
            "ensemble_distance is the consensus (across-model mean) of "
            "the per-model displacements z = T_j(future 30-yr mean) - "
            "T_j(analogue historical 30-yr mean) with T_j the focal "
            "transform, |z| capped at 8.21 (Mahony S10 detection "
            "ceiling). Hyperarid cell-features with < 15 wet samples "
            "borrow the nearest same-month usable fit "
            "(qm_borrowed_count). The pr_ln-null originals are kept as "
            "*_prln variables and in analogues_wasserstein_prln_null/.")
        out.setncattr("null_method", "quantile_matched")
        out.setncattr("null_reference",
                      "Mahony, C. R., et al. (2017), GCB 23, 3934-3955, "
                      "Appendix S8; Guttman, N. B. (1999), JAWRA 35, "
                      "311-322; Thom, H. C. S. (1958), Mon. Wea. Rev. "
                      "86, 117-122")
        out.setncattr("qm_zero_mm", qm.ZERO_MM)
        out.setncattr("qm_min_wet_samples", qm.MIN_WET_SAMPLES)
        out.setncattr("qm_z_cap", qm.Z_CAP)
        out.setncattr("qm_borrowed_cell_count",
                      np.int32(int(borrowed.any(axis=0).sum())))
        for key, value in validation.items():
            out.setncattr(key, value)
        out.setncattr("prln_archive", str(archived))
        out.setncattr(
            "history",
            source.getncattr("history") + "; "
            + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            + " sigma null converted to quantile matching by "
              "Climate_WD/analogues/w2_qm_null_products.py")
    temporary.replace(standard)
    print(f"  rewrote {standard}", flush=True)


def convert_resolution(resolution: float, scenarios, overwrite: bool) -> None:
    product_dir = wd.product_directory(resolution)
    archive_dir = archive_directory(resolution)
    todo = []
    for ssp in scenarios:
        standard = product_dir / f"analogues_{ssp}_2071.2100.nc"
        if not standard.exists():
            print(f"  [{resolution:.1f}] missing {standard.name}, skipped")
            continue
        if is_converted(standard) and not overwrite:
            print(f"  [{resolution:.1f}] {standard.name} already "
                  "quantile-matched, skipped")
            continue
        todo.append((ssp, standard))
    if not todo:
        return

    print(f"[{resolution:.1f} deg] pooled historical sample", flush=True)
    pooled = qm.load_pooled_historical(resolution)
    sd_stored, lams_stored, _ = qm.stored_null(resolution, pooled.land)
    fit = qm.fit_mixed_gamma(pooled.samples_raw)
    unusable_cells = int((~fit.usable).any(axis=0).sum())
    borrowed = qm.fill_unusable_from_neighbors(fit, pooled.lat, pooled.lon,
                                               pooled.land)
    print(f"  neighbor-borrowed fits: {int(borrowed.sum())} cell-features "
          f"in {unusable_cells} cells", flush=True)

    z_hist = qm.transformed_pooled_samples(pooled, fit, sd_stored)
    lams_qm, retained_qm = qm.correlation_eigenvalues(z_hist)
    del z_hist
    mu_c_ln_cons = pooled.mu_models_ln.mean(axis=0)
    sd_safe = np.maximum(sd_stored, wd.SD_FLOOR)

    for ssp, standard in todo:
        archived = archive_dir / standard.name
        if not archived.exists():
            archive_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(standard, archived)
            print(f"  archived pr_ln product -> {archived}", flush=True)

        mu_f_ln, mu_f_raw = qm.load_future_means(resolution, ssp,
                                                 pooled.land)
        stored = qm.read_stored_analogues(resolution, ssp, pooled.land,
                                          pooled.flat_index,
                                          directory=archive_dir)
        win = stored.win

        z_lin = (mu_f_ln.mean(axis=0) - mu_c_ln_cons[:, win]) / sd_safe
        d2_lin = np.einsum("kn,kn->n", z_lin, z_lin)
        distance_dev = float(np.max(np.abs(
            np.sqrt(d2_lin[np.isfinite(stored.ensemble_distance)])
            - stored.ensemble_distance[np.isfinite(
                stored.ensemble_distance)])
            / np.maximum(stored.ensemble_distance[np.isfinite(
                stored.ensemble_distance)], 1e-6)))
        if distance_dev > VALIDATION_TOLERANCE:
            raise SystemExit(
                f"{ssp} {resolution:.1f}: linear reconstruction deviates "
                f"{distance_dev:.2e} from the archived ensemble_distance "
                "-- refusing to rewrite")
        print(f"  [{ssp}] linear replication vs archive: max rel dev "
              f"{distance_dev:.2e}", flush=True)

        z_cons, _, d2_models = qm.qm_displacement(
            pooled, fit, sd_stored, mu_f_ln, mu_f_raw, win)
        d2_qm = np.einsum("kn,kn->n", z_cons, z_cons)
        d2_model_mean = np.sqrt(d2_models).mean(axis=0) ** 2
        x_values = np.concatenate(
            [d2_qm[:, None], d2_model_mean[:, None], d2_models.T], axis=1)
        sigmas = wd.sigma_from_survival(
            wd.generalized_chi2_survival(lams_qm, x_values))

        validation = {
            "validation_distance_max_rel_dev": distance_dev,
            "qm_conversion_date": time.strftime("%Y-%m-%d",
                                                time.gmtime()),
        }
        rewrite_product(standard, archived, pooled.land, pooled, fit,
                        borrowed, sigmas, np.sqrt(d2_qm), retained_qm,
                        validation)
        del mu_f_ln, mu_f_raw


def main() -> int:
    args = parse_args()
    t_start = time.time()
    for resolution in args.resolutions:
        convert_resolution(resolution, args.scenarios, args.overwrite)
    print(f"done in {(time.time() - t_start) / 60.0:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
