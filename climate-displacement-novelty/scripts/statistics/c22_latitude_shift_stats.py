
"""Area-weighted statistics of the latitudinal pull on the analogue field."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapping
import statistics_common as common


FIELDS = (
    "scenario", "period", "domain", "land_share_percent",
    "equatorward_percent", "same_latitude_percent", "poleward_percent",
    "median_shift_deg", "accepted_median_distance_km",
    "novel_median_distance_km",
)

TROPIC_DEG = 23.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--input-dir", type=Path, default=common.analogue_directory())
    parser.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS))
    parser.add_argument("--periods", nargs="+", default=list(common.PERIODS))
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument(
        "--table-dir", type=Path, default=script_dir / "graphs" / "tables"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = common.discover_products(args.input_dir, args.scenarios, args.periods)

    rows: list[dict] = []
    for path in paths:
        product = mapping.read_analogues(path)
        sigma = product.dissimilarity
        latitude, _ = common.coordinate_grid(product.latitude, product.longitude)
        step_lat, step_lon = mapping.coordinate_steps(
            product.latitude, product.longitude
        )
        area = np.repeat(
            mapping.cell_area_km2(product.latitude, step_lat, step_lon)[:, None],
            product.longitude.size, axis=1,
        )
        distance = product.distance_km()

        searched = np.isfinite(sigma) & np.isfinite(product.analogue_lat)
        accepted = searched & (sigma <= args.threshold)
        novel = searched & (sigma > args.threshold)

        shift = np.abs(latitude) - np.abs(product.analogue_lat)

        novel_median = mapping.weighted_quantile(distance[novel], area[novel], 0.5)

        for domain, selector in (
            ("extratropical", accepted & (np.abs(latitude) > TROPIC_DEG)),
            ("all", accepted),
        ):
            weight = area[selector]
            values = shift[selector]
            total = weight.sum()
            rows.append(
                {
                    "scenario": product.label,
                    "period": product.period,
                    "domain": domain,
                    "land_share_percent": round(
                        100.0 * total / area[searched].sum(), 2
                    ),
                    "equatorward_percent": round(
                        100.0 * weight[values > 0].sum() / total, 1
                    ),
                    "same_latitude_percent": round(
                        100.0 * weight[values == 0].sum() / total, 1
                    ),
                    "poleward_percent": round(
                        100.0 * weight[values < 0].sum() / total, 1
                    ),
                    "median_shift_deg": round(
                        float(mapping.weighted_quantile(values, weight, 0.5)), 2
                    ),
                    "accepted_median_distance_km": round(
                        float(
                            mapping.weighted_quantile(
                                distance[accepted], area[accepted], 0.5
                            )
                        ),
                        1,
                    ),
                    "novel_median_distance_km": round(float(novel_median), 1),
                }
            )
        print(
            f"  {product.label}: extratropical equatorward "
            f"{rows[-2]['equatorward_percent']}%, median shift "
            f"{rows[-2]['median_shift_deg']} deg; novel cells displace "
            f"{rows[-1]['novel_median_distance_km']} km (median)"
        )

    destination = common.write_rows(args.table_dir / "latitude_shift_stats.csv", rows, FIELDS)
    print(f"  wrote {destination}")


if __name__ == "__main__":
    main()
