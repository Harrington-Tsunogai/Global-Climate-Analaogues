
"""Supplementary Table S6 — the production global k-medoids partition, named."""

from __future__ import annotations

import csv
from pathlib import Path

import netCDF4
import numpy as np

TABLE_DIR = Path(__file__).resolve().parent
CLIMATE_WD = Path(__file__).resolve().parents[1]
SCENARIO_LABELS = {
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0",
}


NAMES = {
    "ssp126": {
        1: "Himalayan front",
        2: "Chihuahuan Desert",
        3: "Western Sahara (Mali–Algeria)",
        4: "North Australian savanna",
        5: "South-western United States → Anatolia–Arabia",
        6: "Brazilian cerrado",
        7: "West Greenland coast",
        8: "Boreal Alberta → Central Asian steppe",
        9: "Central Sahel",
        10: "Central Australia",
        11: "Central Amazonia",
        12: "Northern Great Plains",
        13: "North-west Pacific islands → western North Atlantic",
        14: "Congo Basin → Sumatra",
        15: "Central Australia → Namibia",
        16: "Tropical South America → New Guinea–northern Australia",
        17: "Central Amazonia → Borneo",
        18: "Central Congo → Amazon margins",
        19: "Baltic–east European plain",
        20: "East-central China",
        21: "Sudanian savanna belt",
        22: "North Siberian coast → Russian Far East and Arctic Canada",
        23: "Pampas",
        24: "Transbaikal–Amur margin",
        25: "Northern Urals → eastern Canada",
        26: "Zambezian plateau",
        27: "Boreal Canada (Hudson Bay)",
        28: "Iranian highlands",
        29: "Maritime Continent (Borneo)",
        30: "Central Siberian plateau",
    },
    "ssp245": {
        1: "Baltic–east European plain",
        2: "North-west Amazonia",
        3: "North Australian savanna",
        4: "Boreal Canada (Hudson Bay)",
        5: "Northern Urals → eastern Canada",
        6: "Himalayan front",
        7: "New Guinea → north-western South America",
        8: "Southern Amazon → northern Australia",
        9: "Zambezian plateau",
        10: "Central Amazonia → Borneo",
        11: "South-western United States → Anatolia–Arabia",
        12: "Congo Basin → Sumatra",
        13: "Brazilian cerrado",
        14: "Central Australia → Namibia",
        15: "Boreal western Canada → Central Asia and the Russian Far East",
        16: "Central Congo → Amazon margins",
        17: "North Siberian coast → Russian Far East and Arctic Canada",
        18: "Transbaikal–Amur margin",
        19: "West Greenland coast",
        20: "Sudanian savanna belt",
        21: "Pampas",
        22: "Chihuahuan Desert",
        23: "Brazilian cerrado → east Africa",
        24: "Central Siberian plateau",
        25: "Northern Great Plains",
        26: "Central Sahara",
        27: "Northern Patagonia → south-east Australia",
        28: "East-central China",
        29: "Central Australia",
        30: "Iranian highlands",
    },
    "ssp370": {
        1: "Eastern Anatolia",
        2: "Sudanian savanna belt",
        3: "Southern Great Plains",
        4: "Great Basin → Anatolia–Arabia",
        5: "Central Australia",
        6: "Boreal western Canada → Kazakh–Altai steppe",
        7: "Central Congo → Amazon margins",
        8: "Zambezi–Katanga plateau → northern Australia and Sumatra",
        9: "Pamir–Hindu Kush margin",
        10: "Gran Chaco–Paraná",
        11: "West Greenland coast",
        12: "North Australian savanna",
        13: "Central Australia → Namibia",
        14: "Eastern Brazil–Guianas → northern Australia",
        15: "Chiquitania–Pantanal → north-western Australia",
        16: "Brazilian cerrado → east Africa",
        17: "Southern Urals → eastern Canada",
        18: "Boreal Canada (Hudson Bay)",
        19: "Himalayan front",
        20: "Zambezian plateau",
        21: "Northern Sahara (Algeria)",
        22: "North Siberian coast → Russian Far East and Arctic Canada",
        23: "New Guinea → north-western South America",
        24: "Arctic Canada → Chukotka",
        25: "East-central China",
        26: "Boreal western Canada → Russian Far East",
        27: "North-west Amazonia",
        28: "Central Siberian plateau",
        29: "Baltic–east European plain",
        30: "Transbaikal–Amur margin",
    },
}


MANUSCRIPT_CHECKS = [
    ("ssp245", 1, "median_distance_km", 510),
    ("ssp245", 1, "area_percent", 6.4),
    ("ssp245", 26, "median_distance_km", 630),
    ("ssp245", 18, "median_distance_km", 243),
    ("ssp245", 24, "median_distance_km", 548),
    ("ssp245", 30, "median_distance_km", 290),
    ("ssp245", 10, "mean_distance_km", 18551),
    ("ssp245", 10, "area_percent", 0.58),
    ("ssp245", 8, "mean_distance_km", 16738),
    ("ssp245", 11, "mean_distance_km", 10296),
    ("ssp245", 12, "mean_distance_km", 9536),
    ("ssp245", 15, "mean_distance_km", 7141),
    ("ssp245", 7, "mean_distance_km", 15492),
]

CORRIDOR_KM = 5000.0


def coordinate(latitude: float, longitude: float) -> str:
    ns = "N" if latitude >= 0 else "S"
    ew = "E" if longitude >= 0 else "W"
    return f"{abs(latitude):.2f}° {ns}, {abs(longitude):.2f}° {ew}"


def main() -> None:
    summary = {}
    with open(CLIMATE_WD / "kmeans" / "graphs" / "tables" / "cluster_summary.csv") as handle:
        for row in csv.DictReader(handle):
            if row["cluster"] != "0":
                summary[(row["scenario"], int(row["cluster"]))] = row

    for scenario, cluster, column, quoted in MANUSCRIPT_CHECKS:
        actual = float(summary[(scenario, cluster)][column])
        if abs(actual - quoted) > max(1.0, 0.005 * quoted):
            raise SystemExit(
                f"manuscript check failed: {scenario} cluster {cluster} "
                f"{column} = {actual}, text quotes {quoted}"
            )

    lines = [
        "**Supplementary Table S6. The production global k-medoids partition "
        "(K = 30, 10,000 restarts): every cluster, named.**",
        "",
    ]
    for scenario in ("ssp126", "ssp245", "ssp370"):
        path = CLIMATE_WD / "kmeans" / "data" / "kmeans" / f"kmeans_{scenario}_2071.2100.nc"
        with netCDF4.Dataset(path) as source:
            source.set_auto_mask(False)
            if int(source.getncattr("n_init")) < 10000:
                raise SystemExit(f"{path} is not the 10,000-restart production fit")
            core = {
                name: np.asarray(source[name][:], dtype=np.float64)
                for name in (
                    "core_focal_lat", "core_focal_lon",
                    "core_analogue_lat", "core_analogue_lon",
                )
            }
            all_ids = np.asarray(source["cluster"][:], dtype=int)

        names = NAMES[scenario]
        cluster_ids = all_ids[all_ids > 0]
        if set(names) != set(int(c) for c in cluster_ids):
            raise SystemExit(f"{scenario}: name map does not cover the cluster ids")

        order = sorted(
            (int(c) for c in cluster_ids),
            key=lambda c: -float(summary[(scenario, c)]["area_percent"]),
        )
        lines += [
            f"*({chr(ord('a') + ('ssp126', 'ssp245', 'ssp370').index(scenario))}) "
            f"{SCENARIO_LABELS[scenario]} (2071–2100):*",
            "",
            "| Cluster | Core cell | Core analogue | Area (% of land) "
            "| Median distance (km) | Mean distance (km) |",
            "|---|---|---|---:|---:|---:|",
        ]
        for cluster in order:
            row = summary[(scenario, cluster)]
            index = int(np.nonzero(all_ids == cluster)[0][0])
            mean_km = float(row["mean_distance_km"])
            name = names[cluster]
            if (mean_km > CORRIDOR_KM) != ("→" in name):
                print(
                    f"  note: {scenario} cluster {cluster} ({name}) mean "
                    f"{mean_km:.0f} km sits on the other side of the corridor cut"
                )
            lines.append(
                f"| {name} "
                f"| {coordinate(core['core_focal_lat'][index], core['core_focal_lon'][index])} "
                f"| {coordinate(core['core_analogue_lat'][index], core['core_analogue_lon'][index])} "
                f"| {float(row['area_percent']):.2f} "
                f"| {float(row['median_distance_km']):,.0f} "
                f"| {mean_km:,.0f} |"
            )
        lines.append("")

    lines += [
        "Clusters of the production global partition (main-text Fig. 5), one sub-table "
        "per scenario, sorted by land-area share. The core is the cluster's "
        "real member cell that minimises the weighted distance to all members "
        "in the position-displacement feature space; \"core analogue\" is that "
        "cell's actual best-analogue location, i.e. the arrow drawn in main-text Fig. 5. "
        "Clusters whose displacement links two distinct regions are written "
        "focal region → analogue region; those with a mean "
        "member analogue distance above 5,000 km are the corridor clusters of "
        "the main text. Names describe the cluster's member geography; "
        "the core columns give one real "
        "member pair, which can sit toward the cluster's edge. Median and mean "
        "are member analogue distances; the novel class "
        "(σ > 2) is excluded. (Pipeline: `kmeans/b1_compute_kmeans.py`, "
        "`kmeans/b2_table_kmeans.py`; this table: "
        "`tables/make_tableS6_kmeans_clusters.py`.)",
        "",
    ]
    destination = TABLE_DIR / "tableS6_kmeans_clusters.md"
    destination.write_text("\n".join(lines))
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
