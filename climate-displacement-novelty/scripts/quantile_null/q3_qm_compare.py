
"""The sensitivity comparison: production quantile-matched null vs pr_ln."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "statistics"))
import qm_common as qm
import wd_common as wd
import mapping

THRESHOLDS = (2.0, 3.0, 4.0)
SIGMA_CEILING = 8.2
DRY_SPLIT = 0.5

FLIP_COLORS = {
    "novel under both": "#4d4d4d",
    "novel under QM only": "#D55E00",
    "novel under pr_ln only": "#0072B2",
    "not novel": "#e8e8e8",
}
AREA_FIELDS = ("scenario", "sigma_level", "qm_pct", "prln_pct",
               "delta_pp", "flip_to_novel_pct", "flip_to_analogue_pct")
DELTA_FIELDS = ("scenario", "regime", "area_pct_of_searched",
                "median_delta_sigma", "p05_delta_sigma", "p95_delta_sigma",
                "flip_2sigma_pct_of_regime")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument("--scenarios", nargs="+", default=list(wd.SCENARIOS))
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_pair(resolution: float, scenario: str):
    import netCDF4

    path = wd.product_directory(resolution) \
        / f"analogues_{scenario}_2071.2100.nc"
    with netCDF4.Dataset(path) as source:
        source.set_auto_mask(False)
        if getattr(source, "null_method", "") != "quantile_matched":
            raise SystemExit(f"{path} does not carry the quantile-matched "
                             "null; run stage w2 first")
        lat = np.asarray(source["lat"][:], dtype=np.float64)
        lon = np.asarray(source["lon"][:], dtype=np.float64)
        sigma_qm = np.asarray(source["sigma_dissimilarity"][:],
                              dtype=np.float64)
        sigma_prln = np.asarray(source["sigma_dissimilarity_prln"][:],
                                dtype=np.float64)
        land = np.asarray(source["analogue_flat_index"][:],
                          dtype=np.int64) >= 0
        dry_max = np.asarray(source["dry_fraction_max"][:],
                             dtype=np.float64)
        borrowed = np.asarray(source["qm_borrowed_count"][:],
                              dtype=np.int64)
        validation = {name: source.getncattr(name)
                      for name in source.ncattrs()
                      if name.startswith(("validation_", "qm_borrowed_"))}
    return lat, lon, land, sigma_prln, sigma_qm, dry_max, borrowed, \
        validation


def crosscheck_n8(scenario: str, threshold: float, qm_pct: float):
    table = qm.STAGE_DIR.parent / "novelty" / "tables" \
        / "n8_sigma_threshold_area.csv"
    if not table.exists():
        return
    with table.open() as handle:
        for row in csv.DictReader(handle):
            if (row.get("scenario") == scenario
                    and float(row.get("sigma_level", -1)) == threshold):
                recorded = float(row["percent_above"])
                flag = "" if abs(recorded - qm_pct) < 0.05 \
                    else "  << DISAGREES with n8"
                print(f"    n8 cross-check {scenario} {threshold:g} sigma: "
                      f"{recorded:.2f} % recorded vs {qm_pct:.2f} % "
                      f"here{flag}")
                return


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch

    area_rows, delta_rows = [], []
    panels = []
    for scenario in args.scenarios:
        lat, lon, land, sigma_prln, sigma_qm, dry_max, borrowed, \
            validation = read_pair(args.resolution, scenario)
        area = mapping.area_weights(lat, lon)
        searched = float(area[land].sum())
        label = mapping.SCENARIO_LABELS.get(scenario, scenario)
        print(f"[{scenario}] validation attrs: "
              + ", ".join(f"{k}={v:.3g}" if isinstance(v, float)
                          else f"{k}={v}" for k, v in validation.items()),
              flush=True)

        for threshold in THRESHOLDS:
            novel_prln = land & (sigma_prln > threshold)
            novel_qm = land & (sigma_qm > threshold)
            prln_pct = 100.0 * float(area[novel_prln].sum()) / searched
            qm_pct = 100.0 * float(area[novel_qm].sum()) / searched
            to_novel = 100.0 * float(
                area[novel_qm & ~novel_prln].sum()) / searched
            to_analogue = 100.0 * float(
                area[novel_prln & ~novel_qm].sum()) / searched
            area_rows.append({
                "scenario": scenario, "sigma_level": threshold,
                "qm_pct": round(qm_pct, 2),
                "prln_pct": round(prln_pct, 2),
                "delta_pp": round(qm_pct - prln_pct, 2),
                "flip_to_novel_pct": round(to_novel, 2),
                "flip_to_analogue_pct": round(to_analogue, 2),
            })
            print(f"  {threshold:g} sigma: QM {qm_pct:.2f} % vs pr_ln "
                  f"{prln_pct:.2f} % ({qm_pct - prln_pct:+.2f} pp; "
                  f"+{to_novel:.2f}/-{to_analogue:.2f} pp flips)")
            if threshold == 2.0:
                crosscheck_n8(scenario, threshold, qm_pct)

        clipped_prln = np.minimum(sigma_prln, SIGMA_CEILING)
        clipped_qm = np.minimum(sigma_qm, SIGMA_CEILING)
        delta = np.where(land, clipped_qm - clipped_prln, np.nan)
        flip_novel = land & (sigma_qm > 2.0) & ~(sigma_prln > 2.0)
        flip_analogue = land & (sigma_prln > 2.0) & ~(sigma_qm > 2.0)
        for regime, mask in (("all searched", land),
                             (f"dry (worst-month dry fraction > "
                              f"{DRY_SPLIT:g})", land & (dry_max > DRY_SPLIT)),
                             ("wet", land & ~(dry_max > DRY_SPLIT))):
            weights = area[mask]
            values = delta[mask]
            flips = float(area[(flip_novel | flip_analogue) & mask].sum())
            delta_rows.append({
                "scenario": scenario, "regime": regime,
                "area_pct_of_searched": round(
                    100.0 * float(weights.sum()) / searched, 2),
                "median_delta_sigma": round(float(
                    mapping.weighted_quantile(values, weights, 0.5)), 3),
                "p05_delta_sigma": round(float(
                    mapping.weighted_quantile(values, weights, 0.05)), 3),
                "p95_delta_sigma": round(float(
                    mapping.weighted_quantile(values, weights, 0.95)), 3),
                "flip_2sigma_pct_of_regime": round(
                    100.0 * flips / max(float(weights.sum()), 1.0), 2),
            })
        panels.append((scenario, label, lat, lon, land, delta,
                       flip_novel, flip_analogue, sigma_prln, sigma_qm,
                       dry_max))

    qm.write_rows(qm.TABLE_DIR / "q3_novel_area.csv", area_rows,
                  AREA_FIELDS)
    qm.write_rows(qm.TABLE_DIR / "q3_delta_stats.csv", delta_rows,
                  DELTA_FIELDS)
    print(f"wrote {qm.TABLE_DIR / 'q3_novel_area.csv'}")
    print(f"wrote {qm.TABLE_DIR / 'q3_delta_stats.csv'}")


    step_lat, _ = mapping.coordinate_steps(panels[0][2], panels[0][3])
    figure = plt.figure(figsize=(13.4, 11.2))
    grid = figure.add_gridspec(len(panels), 2, hspace=0.22, wspace=0.05)
    norm = TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=1.5)
    cmap = plt.get_cmap("RdBu_r")
    mesh = None
    for row, (scenario, label, lat, lon, land, delta, flip_novel,
              flip_analogue, sigma_prln, sigma_qm, _) in enumerate(panels):
        axes = mapping.make_map_axes(figure, grid[row, 0], lat, step_lat)
        mesh = mapping.draw_scalar_layer(
            axes, lon, lat, np.clip(delta, norm.vmin, norm.vmax),
            cmap, norm)
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(f"({chr(ord('a') + 2 * row)}) {label}: "
                       "sigma difference, quantile-matched minus pr_ln",
                       fontsize=9.5, loc="left", pad=4)

        axes = mapping.make_map_axes(figure, grid[row, 1], lat, step_lat)
        both = land & (sigma_prln > 2.0) & (sigma_qm > 2.0)
        neither = land & ~both & ~flip_novel & ~flip_analogue
        for mask, color in ((neither, FLIP_COLORS["not novel"]),
                            (both, FLIP_COLORS["novel under both"]),
                            (flip_novel,
                             FLIP_COLORS["novel under QM only"]),
                            (flip_analogue,
                             FLIP_COLORS["novel under pr_ln only"])):
            mapping.draw_categorical_layer(axes, lon, lat, mask, color)
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(f"({chr(ord('b') + 2 * row)}) {label}: "
                       "the 2-sigma novelty verdict", fontsize=9.5,
                       loc="left", pad=4)

    bar = figure.colorbar(mesh, ax=[figure.axes[2 * r]
                                    for r in range(len(panels))],
                          orientation="horizontal", fraction=0.04,
                          pad=0.04, aspect=36, shrink=0.9)
    bar.set_label("sigma difference (both nulls clipped at the "
                  f"{SIGMA_CEILING:g}-sigma detection ceiling)", fontsize=8.5)
    bar.ax.tick_params(labelsize=7.5)
    handles = [Patch(facecolor=color, edgecolor="none", label=name)
               for name, color in FLIP_COLORS.items()]
    figure.legend(handles=handles, loc="lower right", ncol=2, fontsize=8,
                  bbox_to_anchor=(0.98, 0.03), frameon=False)
    output = qm.GRAPH_DIR / "maps" / "q3_sigma_delta.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi, facecolor="white",
                   bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {output}")


    figure, axes_row = plt.subplots(
        1, len(panels), figsize=(4.3 * len(panels), 4.5), sharey=True)
    axes_row = np.atleast_1d(axes_row)
    for axes, (scenario, label, lat, lon, land, _, _, _, sigma_prln,
               sigma_qm, dry_max) in zip(axes_row, panels):
        x = np.minimum(sigma_prln[land], SIGMA_CEILING)
        y = np.minimum(sigma_qm[land], SIGMA_CEILING)
        dry = dry_max[land] > DRY_SPLIT
        axes.hexbin(x[~dry], y[~dry], gridsize=60, cmap="Greys",
                    bins="log", extent=(0, SIGMA_CEILING, 0, SIGMA_CEILING),
                    linewidths=0.0)
        axes.scatter(x[dry], y[dry], s=2.5, color="#D55E00", alpha=0.35,
                     linewidths=0.0, label=f"dry cells (worst-month dry "
                     f"fraction > {DRY_SPLIT:g})")
        axes.plot([0, SIGMA_CEILING], [0, SIGMA_CEILING],
                  color="#4d4d4d", linewidth=0.8, linestyle="--")
        axes.axvline(2.0, color="#8c8c8c", linewidth=0.6)
        axes.axhline(2.0, color="#8c8c8c", linewidth=0.6)
        axes.set_xlim(0, SIGMA_CEILING)
        axes.set_ylim(0, SIGMA_CEILING)
        axes.set_xlabel("pr_ln sigma (archived null)")
        axes.set_title(label, fontsize=10, loc="left")
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    axes_row[0].set_ylabel("quantile-matched sigma (production)")
    axes_row[0].legend(loc="upper left", fontsize=7.5, markerscale=3.0)
    figure.tight_layout()
    output = qm.GRAPH_DIR / "q3_sigma_scatter.png"
    figure.savefig(output, dpi=args.dpi, facecolor="white",
                   bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
