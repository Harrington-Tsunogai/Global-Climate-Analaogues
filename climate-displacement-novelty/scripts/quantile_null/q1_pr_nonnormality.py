
"""How non-normal is the ICV the published sigma null standardizes?"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "statistics"))
import qm_common as qm
import mapping

FIELDS = (
    "feature", "median_abs_skew", "p90_abs_skew",
    "pct_cells_abs_skew_gt_0.5", "pct_cells_abs_skew_gt_1.0",
    "pct_cells_any_dry_sample", "pct_cells_dry_fraction_gt_0.5",
    "pct_cells_jb_reject_1pct",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def sample_moments(samples: np.ndarray, chunk: int = 16384):
    n_cells = samples.shape[2]
    shape = samples.shape[1:]
    skew = np.empty(shape, dtype=np.float64)
    kurt = np.empty(shape, dtype=np.float64)
    for start in range(0, n_cells, chunk):
        block = np.asarray(samples[:, :, start:start + chunk],
                           dtype=np.float64)
        block -= block.mean(axis=0)
        m2 = np.mean(block * block, axis=0)
        m3 = np.mean(block ** 3, axis=0)
        m4 = np.mean(block ** 4, axis=0)
        with np.errstate(all="ignore"):
            skew[:, start:start + chunk] = m3 / m2 ** 1.5
            kurt[:, start:start + chunk] = m4 / (m2 * m2) - 3.0
    return skew, kurt


def jarque_bera_p(skew: np.ndarray, kurt: np.ndarray,
                  n_samples: int) -> np.ndarray:
    statistic = n_samples / 6.0 * (skew ** 2 + 0.25 * kurt ** 2)
    return np.exp(-0.5 * statistic)


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, Normalize

    print("loading pooled historical sample", flush=True)
    pooled = qm.load_pooled_historical(args.resolution)
    land = pooled.land
    area = mapping.area_weights(pooled.lat, pooled.lon)[land]

    print("moments of the pooled residuals", flush=True)
    pr_skew, pr_kurt = sample_moments(
        pooled.residuals_ln[:, qm.PR_FEATURES, :])
    temp_skew, _ = sample_moments(
        pooled.residuals_ln[:, qm.TEMP_FEATURES, :])
    dry = 1.0 - (pooled.samples_raw > qm.ZERO_MM).mean(axis=0)
    jb_p = jarque_bera_p(pr_skew, pr_kurt, qm.POOLED_SAMPLES)

    rows = []
    for month_index, month in enumerate(qm.pr_feature_labels()):
        abs_skew = np.abs(pr_skew[month_index])
        rows.append({
            "feature": f"{month}_pr_ln",
            "median_abs_skew": round(float(
                mapping.weighted_quantile(abs_skew, area, 0.5)), 3),
            "p90_abs_skew": round(float(
                mapping.weighted_quantile(abs_skew, area, 0.9)), 3),
            "pct_cells_abs_skew_gt_0.5": round(100.0 * float(
                area[abs_skew > 0.5].sum() / area.sum()), 2),
            "pct_cells_abs_skew_gt_1.0": round(100.0 * float(
                area[abs_skew > 1.0].sum() / area.sum()), 2),
            "pct_cells_any_dry_sample": round(100.0 * float(
                area[dry[month_index] > 0.0].sum() / area.sum()), 2),
            "pct_cells_dry_fraction_gt_0.5": round(100.0 * float(
                area[dry[month_index] > 0.5].sum() / area.sum()), 2),
            "pct_cells_jb_reject_1pct": round(100.0 * float(
                area[jb_p[month_index] < 0.01].sum() / area.sum()), 2),
        })
    abs_temp = np.abs(temp_skew)
    rows.append({
        "feature": "tasmax_tasmin_all_24",
        "median_abs_skew": round(float(mapping.weighted_quantile(
            abs_temp.max(axis=0), area, 0.5)), 3),
        "p90_abs_skew": round(float(mapping.weighted_quantile(
            abs_temp.max(axis=0), area, 0.9)), 3),
        "pct_cells_abs_skew_gt_0.5": round(100.0 * float(
            area[(abs_temp > 0.5).any(axis=0)].sum() / area.sum()), 2),
        "pct_cells_abs_skew_gt_1.0": round(100.0 * float(
            area[(abs_temp > 1.0).any(axis=0)].sum() / area.sum()), 2),
    })
    destination = qm.write_rows(
        qm.TABLE_DIR / "q1_pr_nonnormality.csv", rows, FIELDS)
    print(f"wrote {destination}")


    step_lat, _ = mapping.coordinate_steps(pooled.lat, pooled.lon)
    panels = (
        ("(a) worst-month |skewness| of pooled pr_ln residuals",
         qm.grid_field(np.abs(pr_skew).max(axis=0), land),
         Normalize(0.0, 2.0), "|skewness|, clipped at 2"),
        ("(b) months with |skewness| > 1 (pr_ln residuals)",
         qm.grid_field((np.abs(pr_skew) > 1.0).sum(axis=0).astype(
             np.float32), land),
         BoundaryNorm(np.arange(-0.5, 13.0), 256), "months of 12"),
        ("(c) worst-month dry sample fraction (raw pr)",
         qm.grid_field(dry.max(axis=0), land),
         Normalize(0.0, 1.0), "dry fraction of the 120 pooled samples"),
        ("(d) worst-feature |skewness| of temperature residuals",
         qm.grid_field(np.abs(temp_skew).max(axis=0), land),
         Normalize(0.0, 2.0), "|skewness|, clipped at 2"),
    )
    figure = plt.figure(figsize=(13.4, 8.6))
    grid = figure.add_gridspec(2, 2, hspace=0.34, wspace=0.05)
    cmap = plt.get_cmap("viridis")
    for index, (title, field, norm, label) in enumerate(panels):
        axes = mapping.make_map_axes(figure, grid[index], pooled.lat,
                                     step_lat)
        layer = np.where(land, np.clip(field, norm.vmin, norm.vmax), np.nan)
        mesh = mapping.draw_scalar_layer(axes, pooled.lon, pooled.lat,
                                         layer, cmap, norm)
        mapping.add_graticule(axes)
        mapping.add_coastlines(axes)
        axes.set_title(title, fontsize=9.5, loc="left", pad=4)
        bar = figure.colorbar(mesh, ax=axes, orientation="horizontal",
                              fraction=0.04, pad=0.02, aspect=34)
        if isinstance(norm, BoundaryNorm):
            bar.set_ticks(np.arange(0, 13, 2))
        bar.set_label(label, fontsize=8)
        bar.ax.tick_params(labelsize=7.5)
    output = qm.GRAPH_DIR / "maps" / "q1_pr_nonnormality.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi, facecolor="white",
                   bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {output}")

    worst = rows[:12]
    print("\nsummary (area-weighted):")
    print("  worst month by median |skew|: "
          + max(worst, key=lambda r: r["median_abs_skew"])["feature"])
    print(f"  cells with any dry sample, worst month: "
          f"{max(r['pct_cells_any_dry_sample'] for r in worst):.2f} %")
    print(f"  JB 1% rejection, worst month: "
          f"{max(r['pct_cells_jb_reject_1pct'] for r in worst):.2f} %")


if __name__ == "__main__":
    main()
