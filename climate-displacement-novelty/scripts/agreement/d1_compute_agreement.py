
"""Novel area, its agreement, and inter-model disagreement, per product."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

import agreement_common as common

SWEEP_THRESHOLDS = np.arange(0.5, 4.01, 0.25)
SUMMARY_FIELDS = (
    "scenario", "period", "definition", "novel_area_percent",
)
CATEGORY_FIELDS = (
    "scenario", "period", "category", "area_percent_of_searched",
)
MODEL_FIELDS = ("scenario", "period", "model", "novel_area_percent")
SWEEP_FIELDS = (
    "scenario", "period", "threshold", "consensus", "model_mean",
    "majority_vote", "most_sensitive_model", "least_sensitive_model",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--analogue-dir", type=Path, default=common.ANALOGUE_DIR)
    parser.add_argument("--output-dir", type=Path, default=common.DATA_DIR)
    parser.add_argument("--table-dir", type=Path, default=common.TABLE_DIR)
    parser.add_argument("--threshold", type=float,
                        default=common.DEFAULT_THRESHOLD)
    parser.add_argument("--robust-fraction", type=float,
                        default=common.ROBUST_FRACTION)
    parser.add_argument("--minority-fraction", type=float,
                        default=common.MINORITY_FRACTION)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}")


def write_product_netcdf(destination: Path, product, category, vote, iqr,
                         gap, ratio, arguments) -> None:
    import netCDF4

    if destination.exists() and not arguments.overwrite:
        print(f"  output exists, kept: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.nc")
    temporary.unlink(missing_ok=True)
    try:
        with netCDF4.Dataset(temporary, "w", format="NETCDF4") as out:
            out.createDimension("lat", len(product.latitude))
            out.createDimension("lon", len(product.longitude))
            out.createDimension("model", product.model_count)
            lat = out.createVariable("lat", "f8", ("lat",))
            lon = out.createVariable("lon", "f8", ("lon",))
            lat[:] = product.latitude; lon[:] = product.longitude
            lat.units = "degrees_north"; lon.units = "degrees_east"
            names = out.createVariable("model", str, ("model",))
            names[:] = np.asarray(product.models, dtype=object)

            cat = out.createVariable("category", "i1", ("lat", "lon"),
                                     zlib=True, complevel=1,
                                     fill_value=np.int8(0))
            cat[:] = category
            cat.flag_values = np.asarray(sorted(common.CATEGORY_NAMES),
                                         dtype=np.int8)
            cat.flag_meanings = " ".join(
                common.CATEGORY_NAMES[key].replace(" ", "_").replace(",", "")
                for key in sorted(common.CATEGORY_NAMES))
            count = out.createVariable("models_novel_count", "i2",
                                       ("lat", "lon"), zlib=True, complevel=1,
                                       fill_value=np.int16(-1))
            count[:] = vote
            count.long_name = (
                f"models whose own sigma exceeds {arguments.threshold:g}")
            for name, values, long_name, units in (
                ("model_sigma_iqr", iqr,
                 "inter-quartile range of per-model sigma", "sigma"),
                ("distance_disagreement", gap,
                 "inter-model SD of model_distance (ddof 1)", "1"),
                ("distance_disagreement_ratio", ratio,
                 "inter-model SD over wasserstein_distance", "1"),
            ):
                variable = out.createVariable(name, "f4", ("lat", "lon"),
                                              zlib=True, complevel=1,
                                              fill_value=np.float32(np.nan))
                variable[:] = values
                variable.long_name = long_name
                variable.units = units

            out.scenario = product.scenario
            out.period = product.period
            out.threshold_sigma = float(arguments.threshold)
            out.robust_fraction = float(arguments.robust_fraction)
            out.minority_fraction = float(arguments.minority_fraction)
            out.category_definitions = (
                "1: consensus non-novel, model vote <= minority_fraction; "
                "2: consensus non-novel, vote > minority_fraction; "
                "3: consensus novel, vote < robust_fraction; "
                "4: consensus novel, vote >= robust_fraction"
            )
            out.source_product = str(product.path)
            out.history = ("created by "
                           "Climate_ERA5_Analogues/agreement/d1_compute_agreement.py")
        os.replace(temporary, destination)
        print(f"  wrote {destination}")
    finally:
        temporary.unlink(missing_ok=True)


def process(paths: list[Path], arguments) -> None:
    summary_rows, category_rows, model_rows, sweep_rows = [], [], [], []
    for path in paths:
        product = common.read_product(path)
        print(f"{product.label}: {product.model_count} models, "
              f"{int(product.searched.sum()):,} searched cells")
        vote = common.novel_vote(product, arguments.threshold)
        category = common.categorize(
            product, arguments.threshold,
            arguments.robust_fraction, arguments.minority_fraction)
        iqr = common.model_sigma_iqr(product)
        gap, ratio = common.distance_disagreement(product)
        write_product_netcdf(
            arguments.output_dir /
            f"agreement_{product.scenario}_{common.period_filename(product.period)}.nc",
            product, category, vote, iqr, gap, ratio, arguments)

        base = {"scenario": product.scenario,
                "period": common.period_label(product.period)}
        shares = common.novel_percentages(product, arguments.threshold)
        for definition in ("consensus", "model_mean", "majority",
                           "any_model", "all_models"):
            summary_rows.append({**base, "definition": definition,
                                 "novel_area_percent":
                                     round(shares[definition], 3)})
        for model, value in shares["per_model"].items():
            model_rows.append({**base, "model": model,
                               "novel_area_percent": round(value, 3)})
        for code in sorted(common.CATEGORY_NAMES):
            if code == 0:
                continue
            category_rows.append({
                **base, "category": common.CATEGORY_NAMES[code],
                "area_percent_of_searched": round(common.area_percent(
                    category == code, product.area_km2, product.searched), 3),
            })
        for threshold in SWEEP_THRESHOLDS:
            sweep = common.novel_percentages(product, float(threshold))
            per_model = list(sweep["per_model"].values())
            sweep_rows.append({
                **base, "threshold": f"{threshold:.2f}",
                "consensus": round(sweep["consensus"], 3),
                "model_mean": round(sweep["model_mean"], 3),
                "majority_vote": round(sweep["majority"], 3),
                "most_sensitive_model": round(max(per_model), 3),
                "least_sensitive_model": round(min(per_model), 3),
            })

    write_csv(arguments.table_dir / "novel_area_summary.csv",
              summary_rows, SUMMARY_FIELDS)
    write_csv(arguments.table_dir / "agreement_categories.csv",
              category_rows, CATEGORY_FIELDS)
    write_csv(arguments.table_dir / "model_novel_area.csv",
              model_rows, MODEL_FIELDS)
    write_csv(arguments.table_dir / "threshold_sweep.csv",
              sweep_rows, SWEEP_FIELDS)


def self_test() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        product_path = root / "analogues_ssp245_2071.2100.nc"
        common.write_synthetic_product(product_path)
        product = common.read_product(product_path)
        assert product.models == ["AAA", "BBB", "CCC", "DDD"]
        assert int(product.searched.sum()) == 23

        category = common.categorize(product, 2.0)
        assert category[0, 0] == 4, "robust novel cell misclassified"
        assert category[0, 1] == 3, "contested novel cell misclassified"
        assert category[0, 2] == 2, "dissenting non-novel cell misclassified"
        assert category[0, 3] == 1, "agreed non-novel cell misclassified"
        assert category[3, 5] == 0, "ocean cell must stay unsearched"

        vote = common.novel_vote(product, 2.0)
        assert vote[0, 0] == 4 and vote[0, 1] == 1 and vote[0, 2] == 2
        assert vote[3, 5] == -1

        iqr = common.model_sigma_iqr(product)
        expected = np.subtract(*np.percentile(
            product.model_sigma[:, 0, 0], [75.0, 25.0]))
        assert abs(iqr[0, 0] - expected) < 1e-9
        gap, ratio = common.distance_disagreement(product)
        searched = product.searched
        assert np.all(gap[searched] > 0) and np.all(ratio[searched] > 0)
        assert np.isnan(gap[3, 5])

        shares = common.novel_percentages(product, 2.0)
        assert shares["all_models"] <= shares["majority"] <= shares["any_model"]
        assert 0.0 <= shares["consensus"] <= 100.0

        previous = None
        for threshold in SWEEP_THRESHOLDS:
            sweep = common.novel_percentages(product, float(threshold))
            if previous is not None:
                for key in ("consensus", "model_mean", "majority"):
                    assert sweep[key] <= previous[key] + 1e-9
            previous = sweep

        arguments = argparse.Namespace(
            threshold=2.0, robust_fraction=common.ROBUST_FRACTION,
            minority_fraction=common.MINORITY_FRACTION,
            output_dir=root / "data", table_dir=root / "tables",
            overwrite=True)
        process([product_path], arguments)
        assert (root / "data" / "agreement_ssp245_2071.2100.nc").is_file()
        for table in ("novel_area_summary", "agreement_categories",
                      "model_novel_area", "threshold_sweep"):
            assert (root / "tables" / f"{table}.csv").is_file()
    print("self-test passed")


def main() -> None:
    arguments = parse_arguments()
    if arguments.self_test:
        self_test()
        return
    paths = common.discover_products(
        arguments.scenarios, arguments.periods, arguments.analogue_dir,
        missing_ok=arguments.allow_missing)
    process(paths, arguments)


if __name__ == "__main__":
    main()
