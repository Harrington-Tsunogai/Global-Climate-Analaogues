
"""Per-model Köppen-Geiger classification of the novel-climate regions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

import koppen
import novelty_common as common
from novelty_common import mapping

MODEL_NC_VARIABLES = ("pr", "tasmax", "tasmin")
SUMMARY_FIELDS = (
    "scenario", "period", "koppen_family", "novel_area_percent",
    "mean_class_agreement", "mean_models_novel",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--analogue-dir", type=Path, default=common.ANALOGUE_DIR)
    parser.add_argument(
        "--models-dir", type=Path,
        default=common.CLIMATE_NEX_DIR / "analogues" / "data" / "mean",
        help="Per-model raw climatologies written by stage a1",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=common.NOVELTY_DIR / "data"
    )
    parser.add_argument(
        "--graph-dir", type=Path,
        default=common.GRAPH_DIR / "novel_koppen",
    )
    parser.add_argument("--table-dir", type=Path, default=common.TABLE_DIR)
    parser.add_argument("--threshold", type=float, default=common.DEFAULT_THRESHOLD)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def read_model_climatology(path: Path) -> dict[str, np.ndarray]:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        fields = {}
        for name in MODEL_NC_VARIABLES:
            values = np.asarray(source[name][:], dtype=np.float64)
            fill = getattr(source[name], "_FillValue", None)
            if fill is not None:
                values = np.where(values == fill, np.nan, values)
            fields[name] = values
        if getattr(source["pr"], "units", "") != "mm day-1":
            raise SystemExit(f"{path}: pr is not in mm day-1")
        fields["latitude"] = np.asarray(source["lat"][:], dtype=np.float64)
        fields["longitude"] = np.asarray(source["lon"][:], dtype=np.float64)
    return fields


def classify_fields(fields: dict[str, np.ndarray], period: str) -> np.ndarray:
    temperature_c = 0.5 * (fields["tasmax"] + fields["tasmin"]) - 273.15
    precipitation_mm = (
        fields["pr"] * common.month_lengths(period)[:, None, None]
    )
    return koppen.koppen_classify(
        temperature_c, precipitation_mm, fields["latitude"]
    )


def modal_class(classes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model_count, height, width = classes.shape
    counts = np.zeros((len(koppen.KOPPEN_CLASSES), height, width), dtype=np.int16)
    for index in range(len(koppen.KOPPEN_CLASSES)):
        counts[index] = (classes == index).sum(axis=0)
    valid = (classes >= 0).sum(axis=0).astype(np.int16)
    modal = counts.argmax(axis=0).astype(np.int16)
    agreement = counts.max(axis=0).astype(np.int16)
    modal[valid == 0] = -1
    agreement[valid == 0] = 0
    return modal, agreement, valid


def read_model_sigma(path: Path) -> tuple[list[str], np.ndarray]:
    import netCDF4

    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        models = [str(name) for name in source["model"][:]]
        sigma = np.asarray(source["model_sigma"][:], dtype=np.float64)
    return models, sigma


def process_product(product, present, arguments) -> dict | None:
    label = f"novel_koppen_{product.scenario}_{common.period_filename(product.period)}"
    destination = arguments.output_dir / f"{label}.nc"

    models, model_sigma = read_model_sigma(product.path)
    classes = []
    for model in models:
        path = (arguments.models_dir /
                f"{model}_{product.scenario}_{common.period_filename(product.period)}.nc")
        if not path.is_file():
            if arguments.allow_missing:
                print(f"  missing model climatology, skipped: {path}")
                continue
            raise SystemExit(f"model climatology not found: {path}")
        fields = read_model_climatology(path)
        if not (np.array_equal(fields["latitude"], present.latitude)
                and np.array_equal(fields["longitude"], present.longitude)):
            raise SystemExit(f"{path}: grid differs from the analogue grid")
        classes.append(classify_fields(fields, product.period))
        print(f"  classified {model}", flush=True)
    if len(classes) < 2:
        raise SystemExit(f"{label}: fewer than two model climatologies available")
    classes = np.stack(classes).astype(np.int16)

    modal, agreement, valid = modal_class(classes)
    with np.errstate(invalid="ignore"):
        agreement_fraction = np.where(
            valid > 0, agreement / np.maximum(valid, 1), np.nan
        )
    models_novel = np.where(
        product.land, (model_sigma > arguments.threshold).sum(axis=0), -1
    ).astype(np.int16)


    mean_fields = {
        name: np.nanmean(
            [read_model_climatology(
                arguments.models_dir /
                f"{model}_{product.scenario}_{common.period_filename(product.period)}.nc"
            )[name] for model in models], axis=0)
        for name in MODEL_NC_VARIABLES
    }
    mean_fields["latitude"] = present.latitude
    ensemble_class = classify_fields(mean_fields, product.period)

    novel = product.novel(arguments.threshold)
    write_product(destination, product, present, models, classes, modal,
                  agreement, valid, ensemble_class, models_novel, novel,
                  arguments)
    return {
        "product": product,
        "label": product.label,
        "novel": novel,
        "accepted": product.accepted(arguments.threshold),
        "modal_family": koppen.koppen_family_index(modal),
        "agreement_fraction": agreement_fraction,
        "models_novel": models_novel,
        "model_count": len(models),
    }


def write_product(destination, product, present, models, classes, modal,
                  agreement, valid, ensemble_class, models_novel, novel,
                  arguments) -> None:
    import netCDF4

    if destination.exists() and not arguments.overwrite:
        print(f"  output exists, kept: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.nc")
    temporary.unlink(missing_ok=True)
    try:
        with netCDF4.Dataset(temporary, "w", format="NETCDF4") as out:
            nlat, nlon = modal.shape
            out.createDimension("lat", nlat)
            out.createDimension("lon", nlon)
            out.createDimension("model", len(models))
            lat = out.createVariable("lat", "f8", ("lat",)); lat[:] = present.latitude
            lon = out.createVariable("lon", "f8", ("lon",)); lon[:] = present.longitude
            lat.units = "degrees_north"; lon.units = "degrees_east"
            names = out.createVariable("model", str, ("model",))
            names[:] = np.asarray(models, dtype=object)

            def grid(name, values, long_name, dims=("lat", "lon")):
                variable = out.createVariable(
                    name, "i2", dims, zlib=True, complevel=1,
                    fill_value=np.int16(-1),
                )
                variable[:] = values
                variable.long_name = long_name
                variable.classes = ", ".join(koppen.KOPPEN_CLASSES)
                return variable

            grid("present_class", present.koppen_class,
                 "Koppen class of the 1985-2014 reference normals (ensemble "
                 "mean of the bias-adjusted historical climatologies, "
                 "anchored to W5E5)")
            grid("model_class", classes,
                 "Koppen class of each model's future climatology",
                 ("model", "lat", "lon"))
            grid("modal_class", modal,
                 "most common class across models (ties: lowest class index)")
            grid("ensemble_class", ensemble_class,
                 "class of the physical multi-model-mean climatology")
            count = out.createVariable("model_agreement", "i2", ("lat", "lon"),
                                       zlib=True, complevel=1,
                                       fill_value=np.int16(0))
            count[:] = agreement
            count.long_name = "models matching the modal class"
            valid_variable = out.createVariable("valid_models", "i2",
                                                ("lat", "lon"), zlib=True,
                                                complevel=1,
                                                fill_value=np.int16(0))
            valid_variable[:] = valid
            valid_variable.long_name = "models with a valid classification"
            novel_count = out.createVariable("models_novel_count", "i2",
                                             ("lat", "lon"), zlib=True,
                                             complevel=1,
                                             fill_value=np.int16(-1))
            novel_count[:] = models_novel
            novel_count.long_name = (
                f"models whose own sigma exceeds {arguments.threshold:g}"
            )
            novel_variable = out.createVariable("novel_mask", "i1",
                                                ("lat", "lon"), zlib=True,
                                                complevel=1,
                                                fill_value=np.int8(-1))
            novel_variable[:] = np.where(product.land, novel.astype(np.int8), -1)
            novel_variable.long_name = (
                f"consensus sigma_dissimilarity > {arguments.threshold:g}"
            )

            out.scenario = product.scenario
            out.period = product.period
            out.threshold_sigma = float(arguments.threshold)
            out.koppen_method = (
                "Peel et al. (2007) thresholds; monthly mean temperature "
                "approximated by the mean of daily maximum and minimum; "
                "applied separately to each uncorrected model climatology"
            )
            out.novelty_source = (
                "sigma_dissimilarity (consensus) and model_sigma (per model) "
                "from the stage-a5 analogue product"
            )
            out.history = (
                "created by Climate_WD/novelty/novel_koppen_analysis.py "
                "(reimplemented from the Climate_ERA5_Analogues stage; "
                "the original was lost with novelty_B)"
            )
        os.replace(temporary, destination)
        print(f"  wrote {destination}")
    finally:
        temporary.unlink(missing_ok=True)


def draw_atlas(results, present, destination: Path, dpi: int,
               threshold: float) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    colors = koppen.family_colors()
    cmap = ListedColormap([colors[name] for name in koppen.KOPPEN_FAMILIES])
    norm = BoundaryNorm(np.arange(-0.5, len(koppen.KOPPEN_FAMILIES) + 0.5), cmap.N)

    rows, columns = mapping.grid_shape(len(results), columns=2 if len(results) > 1 else 1)
    figure = plt.figure(figsize=(6.7 * columns, 3.0 * rows + 1.5))
    grid = figure.add_gridspec(rows, columns, hspace=0.14, wspace=0.04)
    for index, result in enumerate(results):
        axes = common.map_axes(figure, grid[index], present.latitude,
                               present.longitude)
        mapping.draw_categorical_layer(
            axes, present.longitude, present.latitude, result["accepted"],
            common.NON_NOVEL_COLOR, zorder=1.0,
        )
        layer = np.where(result["novel"], result["modal_family"], -1).astype(float)
        layer[layer < 0] = np.nan
        mapping.draw_scalar_layer(
            axes, present.longitude, present.latitude, layer, cmap, norm,
            zorder=2.0,
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(
            f"({chr(ord('a') + index)}) {result['label']}  |  "
            f"{result['model_count']} models, modal type",
            fontsize=9.5, loc="left", pad=4,
        )
    for index in range(len(results), rows * columns):
        figure.add_subplot(grid[index]).axis("off")

    handles = [
        Patch(facecolor=colors[name], edgecolor="none",
              label=koppen.KOPPEN_FAMILY_LABELS[name])
        for name in koppen.KOPPEN_FAMILIES
    ]
    handles.append(Patch(facecolor=common.NON_NOVEL_COLOR, edgecolor="none",
                         label=f"analogue accepted (at or below {threshold:g} sigma)"))
    figure.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
                  bbox_to_anchor=(0.5, 0.028), columnspacing=1.2,
                  handlelength=1.3)
    figure.suptitle("The climate type most models give the novel regions",
                    fontsize=14, fontweight="bold", y=0.985)
    figure.text(0.5, 0.938,
                "Modal Koppen-Geiger family across the individually classified "
                "models, novel land only",
                ha="center", fontsize=9, color=common.MUTED_INK)
    common.add_caveat(figure, common.METHOD_NOTE, y=0.002)
    figure.subplots_adjust(bottom=0.13, top=0.90)
    common.save(figure, destination, dpi)
    plt.close(figure)


def draw_agreement(results, present, destination: Path, dpi: int,
                   threshold: float) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap


    steps = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#104281"]
    cmap = ListedColormap(steps)
    norm = BoundaryNorm(np.linspace(0.5, 1.0, len(steps) + 1), cmap.N)

    rows, columns = mapping.grid_shape(len(results), columns=2 if len(results) > 1 else 1)
    figure = plt.figure(figsize=(6.7 * columns, 3.0 * rows + 1.5))
    grid = figure.add_gridspec(rows, columns, hspace=0.14, wspace=0.04)
    for index, result in enumerate(results):
        axes = common.map_axes(figure, grid[index], present.latitude,
                               present.longitude)
        mapping.draw_categorical_layer(
            axes, present.longitude, present.latitude, result["accepted"],
            common.NON_NOVEL_COLOR, zorder=1.0,
        )
        layer = np.where(result["novel"], result["agreement_fraction"], np.nan)
        image = mapping.draw_scalar_layer(
            axes, present.longitude, present.latitude, layer, cmap, norm,
            zorder=2.0,
        )
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        novel_area = result["agreement_fraction"][result["novel"]]
        axes.set_title(
            f"({chr(ord('a') + index)}) {result['label']}  |  mean agreement "
            f"{np.nanmean(novel_area):.0%}",
            fontsize=9.5, loc="left", pad=4,
        )
    for index in range(len(results), rows * columns):
        figure.add_subplot(grid[index]).axis("off")

    bar = figure.colorbar(image, ax=figure.axes, fraction=0.025, pad=0.02)
    bar.set_label("fraction of models agreeing on the modal type", fontsize=9)
    bar.outline.set_visible(False)
    figure.suptitle("How firmly the models agree on what novel climates become",
                    fontsize=14, fontweight="bold", y=0.985)
    figure.text(0.5, 0.938,
                "Novel land only; grey cells keep an accepted analogue "
                f"(at or below {threshold:g} sigma)",
                ha="center", fontsize=9, color=common.MUTED_INK)
    common.add_caveat(figure, common.METHOD_NOTE, y=0.002)
    figure.subplots_adjust(bottom=0.10, top=0.90)
    common.save(figure, destination, dpi)
    plt.close(figure)


def write_summary(results, present, path: Path) -> None:
    rows = []
    for result in results:
        product = result["product"]
        novel = result["novel"]
        for family_id, family in enumerate(koppen.KOPPEN_FAMILIES):
            member = novel & (result["modal_family"] == family_id)
            if not member.any():
                continue
            rows.append({
                "scenario": product.scenario,
                "period": common.period_label(product.period),
                "koppen_family": koppen.KOPPEN_FAMILY_LABELS[family],
                "novel_area_percent": round(common.area_share(
                    member, product.area_km2, product.land), 3),
                "mean_class_agreement": round(float(np.nanmean(
                    result["agreement_fraction"][member])), 3),
                "mean_models_novel": round(float(np.mean(
                    result["models_novel"][member])), 2),
            })
    common.write_csv(path, rows, SUMMARY_FIELDS)


def self_test() -> None:
    classes = np.array([
        [[5, 7], [-1, 2]],
        [[5, 2], [-1, 2]],
        [[7, 2], [-1, 3]],
    ], dtype=np.int16)
    modal, agreement, valid = modal_class(classes)
    assert modal[0, 0] == 5 and agreement[0, 0] == 2 and valid[0, 0] == 3
    assert modal[0, 1] == 2 and agreement[0, 1] == 2
    assert modal[1, 0] == -1 and agreement[1, 0] == 0 and valid[1, 0] == 0
    assert modal[1, 1] == 2 and agreement[1, 1] == 2


    latitude = np.array([10.0])
    hot_wet = koppen.koppen_classify(
        np.full((12, 1, 1), 27.0), np.full((12, 1, 1), 250.0), latitude)
    hot_dry = koppen.koppen_classify(
        np.full((12, 1, 1), 30.0), np.full((12, 1, 1), 2.0), latitude)
    groups = koppen.koppen_group_index(np.array([hot_wet[0, 0], hot_dry[0, 0]]))
    assert list(groups) == [0, 1], groups
    print("self-test passed")


def main() -> None:
    arguments = parse_arguments()
    if arguments.self_test:
        self_test()
        return
    common.configure()
    present = common.load_present()
    paths = common.discover_products(
        arguments.scenarios, arguments.periods, arguments.analogue_dir,
        missing_ok=arguments.allow_missing,
    )
    results = []
    for path in paths:
        product = common.read_analogues(path)
        print(f"{product.label}")
        result = process_product(product, present, arguments)
        if result is not None:
            results.append(result)
    if not results:
        raise SystemExit("no products processed")
    draw_atlas(results, present,
               arguments.graph_dir / "novel_koppen_atlas.png",
               arguments.dpi, arguments.threshold)
    draw_agreement(results, present,
                   arguments.graph_dir / "novel_koppen_agreement.png",
                   arguments.dpi, arguments.threshold)
    write_summary(results, present,
                  arguments.table_dir / "novel_koppen_summary.csv")


if __name__ == "__main__":
    main()
