
"""Feature attribution of the ensemble displacement distance (stage n5)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np

NOVELTY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(NOVELTY_DIR))
sys.path.insert(0, str(NOVELTY_DIR.parent / "statistics"))
sys.path.insert(0, str(NOVELTY_DIR.parent / "analogues"))
sys.path.insert(0, str(NOVELTY_DIR.parent / "quantile_null"))

import attribution_common as attribution
import qm_common as qm
import statistics_common as common
import wd_common as wd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenarios", nargs="+", choices=common.SCENARIOS,
                        default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument("--identity-tolerance", type=float, default=2.0e-4)
    parser.add_argument("--compression-level", type=int, choices=range(10),
                        default=3, metavar="0..9")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    resolution = args.resolution

    print("loading pooled historical sample and mixture fits", flush=True)
    pooled = qm.load_pooled_historical(resolution)
    land = pooled.land
    lat, lon = pooled.lat, pooled.lon
    ny, nx = land.shape
    sd_stored, _, _ = qm.stored_null(resolution, land)
    fit = qm.fit_mixed_gamma(pooled.samples_raw)
    qm.fill_unusable_from_neighbors(fit, lat, lon, land)

    out_dir = attribution.data_directory()
    out_dir.mkdir(parents=True, exist_ok=True)

    for scenario in args.scenarios:
        for period in args.periods:
            period_name = common.period_filename(period)
            out_path = attribution.component_path(out_dir, scenario,
                                                  period_name)
            if out_path.exists() and not args.overwrite:
                print(f"  exists, skipped: {out_path.name}")
                continue
            product_path = common.product_path(
                common.analogue_directory(), scenario, period)
            if not product_path.is_file():
                print(f"  missing product, skipped: {product_path}")
                continue

            print(f"[{scenario} {period}] quantile-matched displacement",
                  flush=True)
            mu_f_ln, mu_f_raw = qm.load_future_means(resolution, scenario,
                                                     land)

            with netCDF4.Dataset(product_path) as product:
                product.set_auto_mask(False)
                if getattr(product, "null_method", "") != "quantile_matched":
                    raise SystemExit(
                        f"{product_path} does not carry the "
                        "quantile-matched null; run stage w2 first")
                analogue_flat = np.asarray(
                    product["analogue_flat_index"][:], dtype=np.int64)
                stored_ensemble = np.asarray(
                    product["ensemble_distance"][:], dtype=np.float64)
                stored_distance = np.asarray(
                    product["wasserstein_distance"][:], dtype=np.float32)
                stored_sigma = np.asarray(
                    product["sigma_dissimilarity"][:], dtype=np.float32)
                stored_retained = np.asarray(
                    product["retained_component_count"][:], dtype=np.int16)

            win = np.searchsorted(pooled.flat_index, analogue_flat[land])
            if not np.array_equal(
                    pooled.flat_index[np.minimum(
                        win, pooled.flat_index.size - 1)],
                    analogue_flat[land]):
                raise SystemExit(f"{product_path}: analogue indices are "
                                 "not all inside the rebuilt land mask")
            z_cons, _, _ = qm.qm_displacement(pooled, fit, sd_stored,
                                              mu_f_ln, mu_f_raw, win)
            del mu_f_ln, mu_f_raw

            residual = np.full((wd.FEATURE_COUNT, ny, nx), np.nan,
                               dtype=np.float64)
            residual[:, land] = z_cons
            contribution = residual * residual
            reconstructed = np.sqrt(np.nansum(contribution, axis=0))
            reconstructed[~land] = np.nan

            finite = land & np.isfinite(stored_ensemble)
            scale = np.maximum(stored_ensemble[finite], 1e-6)
            relative = np.abs(reconstructed[finite]
                              - stored_ensemble[finite]) / scale
            worst = float(relative.max()) if relative.size else 0.0
            print(f"  reconstruction max relative error {worst:.2e} over "
                  f"{int(finite.sum())} cells", flush=True)
            if worst > args.identity_tolerance:
                raise SystemExit(
                    f"{scenario} {period}: reconstruction error {worst:.2e} "
                    f"exceeds tolerance {args.identity_tolerance:g}")

            temporary = out_path.with_name(f".{out_path.name}.tmp")
            with netCDF4.Dataset(temporary, "w", format="NETCDF4") as out:
                out.createDimension("feature", wd.FEATURE_COUNT)
                out.createDimension("lat", ny)
                out.createDimension("lon", nx)
                feature = out.createVariable("feature_name", str,
                                             ("feature",))
                feature[:] = np.asarray(wd.feature_names(), dtype=object)
                out.createVariable("lat", "f8", ("lat",))[:] = lat
                out.createVariable("lon", "f8", ("lon",))[:] = lon
                options = dict(zlib=args.compression_level > 0,
                               complevel=args.compression_level,
                               shuffle=True,
                               fill_value=np.float32(np.nan))
                var = out.createVariable("standardized_residual", "f4",
                                         ("feature", "lat", "lon"),
                                         **options)
                var[:] = residual.astype(np.float32)
                var.long_name = ("consensus displacement per feature in "
                                 "the null space of the quantile-matched "
                                 "sigma null: across-model mean of "
                                 "T_j(future mean) - T_j(analogue "
                                 "historical mean); T_j = SPI quantile "
                                 "matching for precipitation, linear ICV "
                                 "standardization for temperature")
                var = out.createVariable("displacement_contribution", "f4",
                                         ("feature", "lat", "lon"),
                                         **options)
                var[:] = contribution.astype(np.float32)
                var.long_name = ("exact per-feature contribution to the "
                                 "squared ensemble displacement distance")
                var.formula = "contribution_k = standardized_residual_k^2"
                for name, values, kind in (
                        ("wasserstein_distance", stored_distance, "f4"),
                        ("ensemble_distance",
                         stored_ensemble.astype(np.float32), "f4"),
                        ("sigma_dissimilarity", stored_sigma, "f4")):
                    var = out.createVariable(name, kind, ("lat", "lon"),
                                             **options)
                    var[:] = values
                var = out.createVariable("retained_component_count", "i2",
                                         ("lat", "lon"),
                                         zlib=True, complevel=3,
                                         fill_value=np.int16(-1))
                var[:] = stored_retained
                out.title = ("Exact feature attribution of the ensemble "
                             "displacement distance at the selected "
                             "Wasserstein analogues")
                out.scenario = scenario
                out.period = common.period_label(period)
                out.model_list = ", ".join(wd.MODELS)
                out.null_method = "quantile_matched"
                out.attribution_method = (
                    "exact decomposition of the consensus displacement in "
                    "the quantile-matched null space; no whitening "
                    "involved, so the allocation is unique")
                out.reconstruction_max_relative_error = np.float64(worst)
                out.search_complete = np.int16(1)
                out.method_reference = wd.WD_REFERENCE
                out.null_reference = ("Mahony, C. R., et al. (2017), GCB "
                                      "23, 3934-3955, Appendix S8")
                out.history = (
                    f"{datetime.now(timezone.utc).isoformat()} created by "
                    "Climate_WD/novelty/n5_displacement_components.py")
            temporary.replace(out_path)
            print(f"  WROTE {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
