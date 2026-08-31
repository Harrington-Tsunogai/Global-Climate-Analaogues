
"""Average warming against average novelty per model and ensemble (Mahony Fig. 10)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common
import mahony_common as mahony


HISTORICAL_PERIOD = "1985.2014"
MODEL_MARKERS = ("o", "^", "D", "v", "s", "P")

FIELDS = (
    "scenario", "period", "projection", "delta_t_c",
    "mean_novelty_sigma", "median_novelty_sigma", "searched_area_km2",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument(
        "--mean-dir", type=Path,
        default=common.analogue_data_directory() / "mean",
        help="bias-adjusted per-model monthly climatologies, historical and future",
    )
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--output-dir", type=Path, default=mahony.default_output_directory())
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def annual_mean_temperature(path: Path, period: str) -> np.ndarray:
    import netCDF4

    if not path.is_file():
        raise SystemExit(f"required climatology not found: {path}")
    weights = common.month_lengths(period)
    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        tasmax = np.asarray(source["tasmax"][:], dtype=np.float64)
        tasmin = np.asarray(source["tasmin"][:], dtype=np.float64)
    monthly = 0.5 * (tasmax + tasmin)
    return np.tensordot(weights, monthly, axes=(0, 0)) / weights.sum()


def weighted_mean_median(values, weights) -> tuple[float, float]:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return np.nan, np.nan
    return (
        float(np.average(values[valid], weights=weights[valid])),
        float(mapping.weighted_quantile(values[valid], weights[valid], 0.5)),
    )


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)

    rows: list[dict] = []
    marker_by_model: dict[str, str] = {}
    historical_temperature: dict[str, np.ndarray] = {}
    for path in paths:
        product = mapping.read_analogues(path)
        extra = mahony.read_extra_variables(
            path, ("model", "model_sigma", "sigma_dissimilarity_model_mean")
        )
        masks = common.product_masks(product, threshold=2.0)
        areas = mapping.area_weights(product.latitude, product.longitude)
        searched_area = float(areas[masks.searched].sum())
        period = common.period_filename(product.period)

        model_deltas = []
        for index, model in enumerate(np.asarray(extra["model"], dtype=str)):
            marker_by_model.setdefault(model, MODEL_MARKERS[len(marker_by_model) % len(MODEL_MARKERS)])
            if model not in historical_temperature:
                historical_temperature[model] = annual_mean_temperature(
                    args.mean_dir / f"{model}_historical_{HISTORICAL_PERIOD}.nc",
                    HISTORICAL_PERIOD,
                )
            future = annual_mean_temperature(
                args.mean_dir / f"{model}_{product.scenario}_{period}.nc", period
            )
            delta = future - historical_temperature[model]
            delta_mean = float(
                np.average(delta[masks.searched], weights=areas[masks.searched])
            )
            model_deltas.append(delta_mean)
            mean_sigma, median_sigma = weighted_mean_median(
                extra["model_sigma"][index][masks.searched], areas[masks.searched]
            )
            rows.append({
                "scenario": product.scenario, "period": product.period,
                "projection": model, "delta_t_c": round(delta_mean, 4),
                "mean_novelty_sigma": round(mean_sigma, 4),
                "median_novelty_sigma": round(median_sigma, 4),
                "searched_area_km2": round(searched_area, 1),
            })


        ensemble_delta = float(np.mean(model_deltas))
        for projection, values in (
            ("ensemble mean projection", product.dissimilarity),
            ("mean of model projections", extra["sigma_dissimilarity_model_mean"]),
        ):
            mean_sigma, median_sigma = weighted_mean_median(
                values[masks.searched], areas[masks.searched]
            )
            rows.append({
                "scenario": product.scenario, "period": product.period,
                "projection": projection, "delta_t_c": round(ensemble_delta, 4),
                "mean_novelty_sigma": round(mean_sigma, 4),
                "median_novelty_sigma": round(median_sigma, 4),
                "searched_area_km2": round(searched_area, 1),
            })

    figure, axis = plt.subplots(figsize=(6.4, 5.2))
    for row in rows:
        color = mahony.SCENARIO_COLORS.get(row["scenario"], "#7F7F7F")
        if row["projection"] == "ensemble mean projection":
            axis.scatter(
                row["delta_t_c"], row["mean_novelty_sigma"], s=110, marker="s",
                facecolor=color, edgecolor="#1a1a1a", linewidth=0.8, zorder=4,
            )
        elif row["projection"] == "mean of model projections":
            axis.scatter(
                row["delta_t_c"], row["mean_novelty_sigma"], s=170, marker="o",
                facecolor="none", edgecolor=color, linewidth=1.6, zorder=3,
            )
        else:
            axis.scatter(
                row["delta_t_c"], row["mean_novelty_sigma"], s=45,
                marker=marker_by_model[row["projection"]],
                facecolor=color, edgecolor="#1a1a1a", linewidth=0.5, zorder=3,
            )

    for row in rows:
        if row["projection"] == "ensemble mean projection":
            axis.annotate(
                common.scenario_label(row["scenario"]),
                (row["delta_t_c"], row["mean_novelty_sigma"]),
                textcoords="offset points", xytext=(8, -3), fontsize=8,
                color=mahony.SCENARIO_COLORS.get(row["scenario"], "#7F7F7F"),
            )

    sigma_top = max(row["mean_novelty_sigma"] for row in rows)
    axis.set_ylim(0.0, np.ceil(sigma_top) + 0.3)
    axis.set_yticks(np.arange(0, np.ceil(sigma_top) + 1))
    axis.set_yticklabels(
        [""] + [f"{tick:g}σ" for tick in np.arange(1, np.ceil(sigma_top) + 1)]
    )
    axis.set_xlabel("Domain average ΔT (°C), 2071-2100 minus 1985-2014")
    axis.set_ylabel("Average novelty (σ dissimilarity)")
    axis.grid(linestyle=":", linewidth=0.5, alpha=0.5)

    marker_handles = [
        Line2D([], [], linestyle="none", marker=marker, markersize=6,
               markerfacecolor="#bdbdbd", markeredgecolor="#1a1a1a", label=model)
        for model, marker in marker_by_model.items()
    ]
    marker_handles.append(
        Line2D([], [], linestyle="none", marker="s", markersize=8,
               markerfacecolor="#bdbdbd", markeredgecolor="#1a1a1a",
               label="ensemble mean projection")
    )
    marker_handles.append(
        Line2D([], [], linestyle="none", marker="o", markersize=10,
               markerfacecolor="none", markeredgecolor="#4d4d4d",
               label="mean of model projections")
    )
    axis.legend(handles=marker_handles, loc="upper left", fontsize=8)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "fig10_dt_vs_novelty.png"
    mapping.save_figure(figure, figure_path, args.dpi)
    plt.close(figure)
    print(f"  {common.write_rows(args.output_dir / 'fig10_dt_vs_novelty.csv', rows, FIELDS)}")
    print(f"  {figure_path}")


if __name__ == "__main__":
    main()
