
"""Top-50 analogue agreement between models (stage d3, Bulut et al. 2025)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "statistics"))

import statistics_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input-dir", type=Path,
                        default=common.analogue_directory())
    parser.add_argument("--scenarios", nargs="+",
                        default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def rowwise_contains(sorted_rows: np.ndarray,
                     values: np.ndarray) -> np.ndarray:
    n, k = sorted_rows.shape
    span = np.int64(sorted_rows.max()) + 2
    offsets = np.arange(n, dtype=np.int64) * span
    flat = (sorted_rows.astype(np.int64) + offsets[:, None]).ravel()
    targets = values.astype(np.int64) + offsets
    idx = np.clip(np.searchsorted(flat, targets), 0, flat.size - 1)
    return flat[idx] == targets


def rowwise_intersection_fast(a_sorted: np.ndarray,
                              b_sorted: np.ndarray) -> np.ndarray:
    n, k = a_sorted.shape
    merged = np.concatenate([a_sorted, b_sorted], axis=1)
    merged.sort(axis=1)
    duplicated = merged[:, 1:] == merged[:, :-1]
    return duplicated.sum(axis=1).astype(np.int32)


def main() -> int:
    args = parse_args()
    graphs_dir = SCRIPT_DIR / "graphs" / "top50"
    tables_dir = SCRIPT_DIR / "tables"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    import mapping

    mapping.configure_matplotlib()
    import matplotlib.pyplot as plt
    import netCDF4

    rows = []
    for scenario in args.scenarios:
        for period in args.periods:
            period_name = common.period_filename(period)
            top_path = (args.input_dir
                        / f"analogues_{scenario}_{period_name}_top50.nc")
            product_path = common.product_path(args.input_dir, scenario,
                                               period)
            if not top_path.is_file() or not product_path.is_file():
                print(f"  missing, skipped: {top_path.name}")
                continue
            with netCDF4.Dataset(top_path) as source:
                source.set_auto_mask(False)
                top = np.asarray(source["top_flat_index"][:],
                                 dtype=np.int64)
                lat = np.asarray(source["lat"][:], dtype=np.float64)
                lon = np.asarray(source["lon"][:], dtype=np.float64)
                models = [str(name) for name in source["model"][:]]
            with netCDF4.Dataset(product_path) as source:
                source.set_auto_mask(False)
                winner = np.asarray(source["analogue_flat_index"][:],
                                    dtype=np.int64)

            n_models, top_k = top.shape[:2]
            land = top[0, 0] >= 0
            sets = top[:, :, land]
            sets = np.moveaxis(sets, 2, 0)
            sets_sorted = np.sort(sets, axis=2)
            n_cells = sets.shape[0]

            pair_total = np.zeros(n_cells, dtype=np.float64)
            pair_count = 0
            for a in range(n_models):
                for b in range(a + 1, n_models):
                    pair_total += rowwise_intersection_fast(
                        sets_sorted[:, a], sets_sorted[:, b])
                    pair_count += 1
            overlap_fraction = pair_total / (pair_count * top_k)

            union_size = np.empty(n_cells, dtype=np.int32)
            flat_sets = sets_sorted.reshape(n_cells, n_models * top_k)
            flat_sets = np.sort(flat_sets, axis=1)
            union_size = (np.diff(flat_sets, axis=1) != 0).sum(axis=1) + 1

            winner_land = winner[land]
            winner_hits = np.zeros(n_cells, dtype=np.int8)
            for a in range(n_models):
                winner_hits += rowwise_contains(
                    sets_sorted[:, a], winner_land).astype(np.int8)

            def to_grid(values, fill=np.nan):
                field = np.full(land.shape, fill, dtype=np.float64)
                field[land] = values
                return field

            weights = np.cos(np.deg2rad(lat))[:, None] * np.ones(land.shape)
            w_land = weights[land]

            def w_mean(values):
                return float(np.sum(values * w_land) / np.sum(w_land))

            rows.append({
                "scenario": scenario, "period": period,
                "mean_pairwise_top50_overlap_fraction":
                    round(w_mean(overlap_fraction), 4),
                "mean_union_size_of_200":
                    round(w_mean(union_size.astype(float)), 1),
                "mean_models_containing_ensemble_analogue":
                    round(w_mean(winner_hits.astype(float)), 3),
                "area_pct_all_models_contain_ensemble_analogue":
                    round(100.0 * w_mean(
                        (winner_hits == n_models).astype(float)), 2),
                "area_pct_no_model_contains_ensemble_analogue":
                    round(100.0 * w_mean(
                        (winner_hits == 0).astype(float)), 2),
            })


            from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize

            import mapping

            ylgnbu = plt.get_cmap("YlGnBu")
            count_steps = [
                ylgnbu(value) for value in np.linspace(0.0, 1.0, n_models + 1)
            ]
            panels = (
                (to_grid(overlap_fraction), "viridis",
                 Normalize(0.0, 1.0), None,
                 "overlap fraction of the models' top-50 sets"),
                (to_grid(union_size.astype(float)), "viridis_r",
                 Normalize(top_k, n_models * top_k), None,
                 "union size of the models' top-50 sets"),
                (to_grid(winner_hits.astype(float)),
                 ListedColormap(count_steps),
                 BoundaryNorm(np.arange(-0.5, n_models + 1.0),
                              n_models + 1),
                 list(range(n_models + 1)),
                 "models whose top-50 contains the ensemble analogue"),
            )
            step = mapping.coordinate_steps(lat, lon)[0]

            figure = plt.figure(figsize=(13.4, 6.8))
            grid = figure.add_gridspec(2, 2, hspace=0.16, wspace=0.16)
            for index, (field, cmap, norm, ticks, title) in enumerate(panels):
                axis = mapping.make_map_axes(
                    figure, grid[index // 2, index % 2], lat, step)
                mesh = mapping.draw_scalar_layer(
                    axis, lon, lat, field, cmap, norm, zorder=2.0)
                mapping.add_graticule(axis)
                mapping.add_coastlines(axis)
                letter = chr(ord("a") + index)
                axis.set_title(
                    rf"$\mathbf{{({letter})}}$ {title}",
                    fontsize=9.5, loc="left", pad=4)
                bar = figure.colorbar(mesh, ax=axis, fraction=0.028,
                                      pad=0.02, ticks=ticks)
                bar.ax.tick_params(labelsize=8)
                bar.outline.set_visible(False)


            figure.canvas.draw()
            anchor = figure.axes[0].get_position()
            figure.text(
                anchor.x0, anchor.y1 + 0.065,
                f"{common.scenario_label(scenario)} "
                f"{common.period_label(period)}",
                ha="left", va="bottom", fontsize=11, fontweight="bold")
            out_png = graphs_dir / f"top50_agreement_{scenario}.png"
            figure.savefig(out_png, dpi=args.dpi, bbox_inches="tight")
            plt.close(figure)
            print(f"  wrote {out_png}")

    if rows:
        table = tables_dir / "top50_agreement.csv"
        with open(table, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  wrote {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
