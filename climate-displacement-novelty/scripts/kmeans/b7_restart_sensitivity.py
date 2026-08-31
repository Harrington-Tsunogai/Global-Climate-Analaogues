
"""Sensitivity of the k-medoids partition to the number of random restarts."""

from __future__ import annotations

import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import b1_compute_kmeans as b1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=script_dir.parent / "analogues" / "data" / "analogues_wasserstein",
    )
    parser.add_argument(
        "--production-dir",
        type=Path,
        default=script_dir / "data" / "kmeans",
        help="stage-b1 production products used as the reference partition",
    )
    parser.add_argument("--scenarios", nargs="+", default=["ssp126", "ssp245", "ssp370"])
    parser.add_argument("--period", default="2071.2100")
    parser.add_argument("--n-clusters", type=int, default=b1.DEFAULT_CLUSTERS)
    parser.add_argument(
        "--n-init-levels",
        type=int,
        nargs="+",
        default=[1, 10, 100, 1000, 10000],
        help="restart counts to test (default: 1 10 100 1000 10000)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="random states per level (default: 1..5; production used 0)",
    )
    parser.add_argument(
        "--top-level-seeds",
        type=int,
        default=3,
        help=(
            "seed count for the largest n_init level only (default: 3) — "
            "the top level dominates the runtime, and three seeds already "
            "give three partition pairs for the ARI"
        ),
    )
    parser.add_argument("--threshold", type=float, default=b1.DEFAULT_THRESHOLD)
    parser.add_argument("--max-iter", type=int, default=b1.DEFAULT_MAX_ITER)
    parser.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--corridor-km", type=float, default=5000.0)
    parser.add_argument(
        "--table-dir", type=Path, default=script_dir / "graphs" / "tables"
    )
    parser.add_argument(
        "--figure", type=Path, default=script_dir / "graphs" / "restart_sensitivity.png"
    )
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def load_clustered(path: Path, threshold: float) -> dict:
    data = b1.read_analogues(path, "sigma_dissimilarity")
    focal_lat, focal_lon = np.meshgrid(data["lat"], data["lon"], indexing="ij")
    above, clustered = b1.classify(
        data["dissimilarity"], data["analogue_lat"], data["analogue_lon"], threshold
    )
    features = b1.build_features(
        focal_lat[clustered],
        focal_lon[clustered],
        data["analogue_lat"][clustered],
        data["analogue_lon"][clustered],
        "focal",
    )
    area = mapping.area_weights(data["lat"], data["lon"])[clustered]
    distance = b1.great_circle_km(
        focal_lat[clustered],
        focal_lon[clustered],
        data["analogue_lat"][clustered],
        data["analogue_lon"][clustered],
    )
    return {"features": features, "area": area, "distance": distance, "mask": clustered}


def production_labels(path: Path, mask: np.ndarray) -> np.ndarray | None:
    if not path.is_file():
        return None
    with netCDF4.Dataset(path) as product:
        product.set_auto_mask(False)
        class_id = np.asarray(product["class_id"][:])
    labels = class_id[mask]
    if labels.min() < 1:
        return None
    return labels.astype(np.int32) - 1


def corridor_count(
    labels: np.ndarray, distance: np.ndarray, area: np.ndarray, k: int, cutoff: float
) -> int:
    count = 0
    for cluster in range(k):
        members = labels == cluster
        if not members.any():
            continue
        if np.average(distance[members], weights=area[members]) > cutoff:
            count += 1
    return count


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def run_level(
    payload: dict, level: int, seed: int, backend: str, args: argparse.Namespace
) -> tuple[np.ndarray, float]:
    fit_args = argparse.Namespace(
        n_clusters=args.n_clusters,
        n_init=level,
        max_iter=args.max_iter,
        random_state=seed,
    )
    labels, centres, _ = b1.fit_kmeans(
        payload["features"], payload["area"], backend, fit_args
    )
    labels, _, inertia, _ = b1.refine_to_medoids(
        payload["features"], payload["area"], labels, centres, args.max_iter
    )
    return labels, inertia


def main() -> None:
    args = parse_args()
    backend = b1.choose_backend(args.backend)
    print(f"backend: {backend}; K = {args.n_clusters}; seeds {args.seeds}")
    args.table_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    summaries: list[dict] = []
    for scenario in args.scenarios:
        source = args.input_dir / f"analogues_{scenario}_{args.period}.nc"
        payload = load_clustered(source, args.threshold)
        reference = production_labels(
            args.production_dir / f"kmeans_{scenario}_{args.period}.nc",
            payload["mask"],
        )
        print(
            f"{scenario}: {payload['features'].shape[0]} clustered cells; "
            f"production reference {'found' if reference is not None else 'missing'}"
        )

        results: dict[int, list[tuple[int, np.ndarray, float]]] = {}
        top_level = max(args.n_init_levels)
        for level in args.n_init_levels:
            level_seeds = (
                args.seeds[: args.top_level_seeds]
                if level == top_level
                else args.seeds
            )
            for seed in level_seeds:
                labels, inertia = run_level(payload, level, seed, backend, args)
                results.setdefault(level, []).append((seed, labels, inertia))
                print(f"  n_init {level:5d} seed {seed}: inertia {inertia:,.1f}")

        best = min(
            inertia for runs in results.values() for _, _, inertia in runs
        )
        for level, runs in results.items():
            aris = [
                adjusted_rand(a, b)
                for (_, a, _), (_, b, _) in combinations(runs, 2)
            ]
            for seed, labels, inertia in runs:
                rows.append(
                    {
                        "scenario": scenario,
                        "n_init": level,
                        "seed": seed,
                        "inertia": round(inertia, 1),
                        "inertia_excess_percent": round(
                            100.0 * (inertia - best) / best, 4
                        ),
                        "ari_vs_production": (
                            round(adjusted_rand(labels, reference), 4)
                            if reference is not None
                            else ""
                        ),
                        "corridor_clusters": corridor_count(
                            labels,
                            payload["distance"],
                            payload["area"],
                            args.n_clusters,
                            args.corridor_km,
                        ),
                    }
                )
            level_rows = [row for row in rows
                          if row["scenario"] == scenario and row["n_init"] == level]
            summaries.append(
                {
                    "scenario": scenario,
                    "n_init": level,
                    "runs": len(runs),
                    "mean_pairwise_ari": round(float(np.mean(aris)), 4),
                    "min_pairwise_ari": round(float(np.min(aris)), 4),
                    "max_inertia_excess_percent": max(
                        row["inertia_excess_percent"] for row in level_rows
                    ),
                    "mean_ari_vs_production": (
                        round(
                            float(
                                np.mean(
                                    [row["ari_vs_production"] for row in level_rows]
                                )
                            ),
                            4,
                        )
                        if reference is not None
                        else ""
                    ),
                    "corridor_clusters_min": min(
                        row["corridor_clusters"] for row in level_rows
                    ),
                    "corridor_clusters_max": max(
                        row["corridor_clusters"] for row in level_rows
                    ),
                }
            )

    for name, content in (
        ("restart_sensitivity.csv", rows),
        ("restart_sensitivity_summary.csv", summaries),
    ):
        destination = args.table_dir / name
        with open(destination, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(content[0].keys()))
            writer.writeheader()
            writer.writerows(content)
        print(f"wrote {destination}")

    plot(rows, summaries, args)


def plot(rows: list[dict], summaries: list[dict], args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    mapping.configure_matplotlib()
    scenarios = sorted({row["scenario"] for row in rows})
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.0))

    for index, scenario in enumerate(scenarios):
        color = mapping.OKABE_ITO[index % len(mapping.OKABE_ITO)]
        offsets = (index - (len(scenarios) - 1) / 2.0) * 0.09
        for row in rows:
            if row["scenario"] != scenario:
                continue
            left.plot(
                np.log10(row["n_init"]) + offsets,
                row["inertia_excess_percent"],
                "o",
                markersize=4,
                alpha=0.75,
                color=color,
                markeredgewidth=0,
            )
        levels = sorted({row["n_init"] for row in rows})
        line = [
            next(
                s["mean_pairwise_ari"]
                for s in summaries
                if s["scenario"] == scenario and s["n_init"] == level
            )
            for level in levels
        ]
        right.plot(
            np.log10(levels),
            line,
            marker="o",
            markersize=4.5,
            linewidth=1.6,
            color=color,
            label=mapping.SCENARIO_LABELS.get(scenario, scenario.upper()),
        )

    for axis, label in ((left, "final inertia, % above best solution"),
                        (right, "mean pairwise adjusted Rand index")):
        levels = sorted({row["n_init"] for row in rows})
        axis.set_xticks([np.log10(level) for level in levels])
        axis.set_xticklabels([str(level) for level in levels])
        axis.set_xlabel("random restarts (n_init)")
        axis.set_ylabel(label)
        axis.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    right.set_ylim(top=1.001)
    right.legend(fontsize=8)
    left.set_title("(a)", fontsize=10, loc="left")
    right.set_title("(b)", fontsize=10, loc="left")

    figure.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    mapping.save_figure(figure, args.figure, args.dpi)
    plt.close(figure)
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
