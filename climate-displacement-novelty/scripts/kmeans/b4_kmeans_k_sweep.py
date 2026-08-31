
"""Recompute the clustering for several K values and compare them."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--analogue-dir",
        type=Path,
        default=script_dir.parent / "analogues" / "data" / "analogues_wasserstein",
    )
    parser.add_argument("--data-root", type=Path, default=script_dir / "data")
    parser.add_argument("--graph-root", type=Path, default=script_dir / "graphs")
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100],
        help="K values to compute (default: 5-30 by 5, then 40 50 60 80 100)",
    )
    parser.add_argument("--n-init", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument(
        "--skip-compute",
        action="store_true",
        help="Only redraw tables, maps, and the elbow from existing products",
    )
    parser.add_argument("--no-maps", action="store_true")
    parser.add_argument("--no-tables", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run(command: list[str]) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"    $ {printable}")
    result = subprocess.run([str(part) for part in command])
    if result.returncode != 0:
        raise SystemExit(f"command failed ({result.returncode}): {printable}")


def compute(k: int, output_dir: Path, args: argparse.Namespace) -> None:
    script_dir = Path(__file__).resolve().parent
    command = [
        sys.executable,
        script_dir / "b1_compute_kmeans.py",
        "--input-dir",
        args.analogue_dir,
        "--output-dir",
        output_dir,
        "--n-clusters",
        k,
        "--n-init",
        args.n_init,
        "--threshold",
        args.threshold,
        "--backend",
        args.backend,
        "--random-state",
        args.random_state,
    ]
    if args.overwrite:
        command.append("--overwrite")
    run(command)


def tables(k: int, output_dir: Path, args: argparse.Namespace) -> None:
    script_dir = Path(__file__).resolve().parent
    run(
        [
            sys.executable,
            script_dir / "b2_table_kmeans.py",
            "--input-dir",
            output_dir,
            "--table-dir",
            args.graph_root / "tables" / f"k{k}",
        ]
    )


def maps(k: int, output_dir: Path, args: argparse.Namespace) -> None:
    script_dir = Path(__file__).resolve().parent
    command = [
        sys.executable,
        script_dir / "b3_plot_kmeans.py",
        "--input-dir",
        output_dir,
        "--graph-dir",
        args.graph_root / "maps" / f"kmeans_k{k}",
        "--dpi",
        args.dpi,
    ]
    if args.overwrite:
        command.append("--overwrite")
    run(command)


def collect_inertia(args: argparse.Namespace) -> dict[str, dict[int, float]]:
    series: dict[str, dict[int, float]] = {}
    for k in args.k_values:
        directory = args.data_root / f"kmeans_k{k}"
        for path in sorted(directory.glob("kmeans_*.nc"), key=mapping.sort_key):
            product = mapping.read_kmeans(path)
            inertia = product.attributes.get("kmeans_inertia")
            if inertia is None:
                continue
            series.setdefault(product.label, {})[k] = float(inertia)
    return series


def plot_elbow(series: dict[str, dict[int, float]], args: argparse.Namespace) -> Path:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6.4, 4.4))
    for index, (label, points) in enumerate(sorted(series.items())):
        if not points:
            continue
        ks = sorted(points)
        color = mapping.OKABE_ITO[index % len(mapping.OKABE_ITO)]
        axes.plot(
            ks,
            [points[k] for k in ks],
            marker="o",
            markersize=4.5,
            linewidth=1.6,
            color=color,
            label=label,
        )

    axes.set_xlabel("Number of clusters K")
    axes.set_ylabel("K-Means inertia")


    axes.set_ylim(bottom=0.0)
    axes.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes.set_xticks(sorted(args.k_values))
    axes.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.legend(fontsize=8, ncol=2)
    figure.tight_layout()

    destination = args.graph_root / "kmeans_elbow.png"
    mapping.save_figure(figure, destination, args.dpi)
    plt.close(figure)
    return destination


def main() -> None:
    args = parse_args()
    mapping.configure_matplotlib()

    for k in args.k_values:
        output_dir = args.data_root / f"kmeans_k{k}"
        print(f"K = {k}")
        if not args.skip_compute:
            compute(k, output_dir, args)
        if not output_dir.is_dir():
            print(f"    no products in {output_dir}; skipped")
            continue
        if not args.no_tables:
            tables(k, output_dir, args)
        if not args.no_maps:
            maps(k, output_dir, args)

    series = collect_inertia(args)
    if not series:
        raise SystemExit("no k-means products found; nothing to compare")
    print(f"  {plot_elbow(series, args)}")

    for label, points in sorted(series.items()):
        ks = sorted(points)
        drops = [
            f"{previous}->{current}: {100 * (points[previous] - points[current]) / points[previous]:.1f}%"
            for previous, current in zip(ks, ks[1:])
        ]
        print(f"  {label} inertia reduction  " + "  ".join(drops))


if __name__ == "__main__":
    main()
