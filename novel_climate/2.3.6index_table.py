#!/usr/bin/env python3
"""
Create a summary CSV of the **six novel‑climate categories** for every
period × scenario pair.

Input files
~~~~~~~~~~~
``data/dissim_vectors_{scenario}_{period}.nc`` produced by
``1.dissimilarity.py``.  Each file provides

* ``dissimilarity_vector`` (lat × lon × 36)
* ``total_dissimilarity``   (lat × lon)

Category logic
~~~~~~~~~~~~~~
The function *compute_category* is copied verbatim from
*6index_graph.py* and follows the energy‑dominance method:

* Split the 36‑component vector into **Tas (0‑23)** and **Pr (24‑35)**.
* Choose the variable with the larger ΣSED² as *primary*.
* If > ⅔ of that energy is from positive (or negative) months → *plus* (or
  *minus*); else *variation*.

Threshold & denominators
~~~~~~~~~~~~~~~~~~~~~~~~
* **Novel mask** cells with ``total_dissimilarity > 8.8``.
* **Land mask** all finite cells (NaNs = sea).

For every category we compute two percentages:

* **land%**  = count / total_land
* **novel%** = count / total_novel

The table stores them as

    land% (novel%)

with one decimal place.

Output
~~~~~~
``tables/summary_table.csv`` with columns

Period, Scenario, tas_plus, tas_variation, tas_minus,
pr_plus, pr_variation, pr_minus, TotalLand, TotalNovel
"""

import os
import csv
import numpy as np
from netCDF4 import Dataset

THRESHOLD = 8.8

# ───────────────────────── category assignment ─────────────────────────

def compute_category(vec: np.ndarray) -> int:
    """Return category code 0‑5 (see 6index_graph.py)."""
    tas = vec[0:24]
    pr = vec[24:36]

    e_tas = np.sum(tas ** 2)
    e_pr = np.sum(pr ** 2)
    primary = 0 if e_tas >= e_pr else 1  # 0 = Tas, 1 = Pr
    monthly = tas if primary == 0 else pr
    e_tot = e_tas if primary == 0 else e_pr

    e_pos = np.sum((monthly[monthly > 0]) ** 2)
    e_neg = np.sum((monthly[monthly < 0]) ** 2)

    if e_pos > (2 / 3) * e_tot:
        sign = 0  # plus
    elif e_neg > (2 / 3) * e_tot:
        sign = 2  # minus
    else:
        sign = 1  # variation

    return primary * 3 + sign

CATEGORY_LABELS = [
    "tas_plus",
    "tas_variation",
    "tas_minus",
    "pr_plus",
    "pr_variation",
    "pr_minus",
]

# ───────────────────────── summarise one file ─────────────────────────

def summarise(scenario: str, period: str):
    path = f"data/dissim_vectors_{scenario}_{period}.nc"
    if not os.path.exists(path):
        print(f"[WARN] {path} not found – skipping.")
        return None

    with Dataset(path) as ds:
        vec = ds.variables["dissimilarity_vector"][:]
        total = ds.variables["total_dissimilarity"][:]

    land_mask = np.isfinite(total)
    novel_mask = land_mask & (total > THRESHOLD)

    total_land = int(np.count_nonzero(land_mask))
    total_novel = int(np.count_nonzero(novel_mask))

    counts = np.zeros(6, dtype=int)
    if total_novel:
        lat_idx, lon_idx = np.where(novel_mask)
        for i, j in zip(lat_idx, lon_idx):
            cat = compute_category(vec[i, j, :])
            counts[cat] += 1
    return total_land, total_novel, counts

# ───────────────────────── main routine ─────────────────────────

def main():
    periods = ["2041.2070", "2071.2100"]
    scenarios = ["ssp126", "ssp245", "ssp585"]

    headers = [
        "Period",
        "Scenario",
        *CATEGORY_LABELS,
        "TotalLand",
        "TotalNovel",
    ]
    rows = []

    for period in periods:
        for scenario in scenarios:
            res = summarise(scenario, period)
            if res is None:
                continue
            total_land, total_novel, counts = res

            # format percentages
            formatted = {}
            for label, cnt in zip(CATEGORY_LABELS, counts):
                land_pct = (cnt / total_land * 100) if total_land else 0.0
                novel_pct = (cnt / total_novel * 100) if total_novel else 0.0
                formatted[label] = f"{land_pct:.1f} ({novel_pct:.1f})"

            rows.append(
                {
                    "Period": period,
                    "Scenario": scenario,
                    **formatted,
                    "TotalLand": total_land,
                    "TotalNovel": total_novel,
                }
            )

    os.makedirs("tables", exist_ok=True)
    out_csv = "tables/summary_table.csv"
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    print(f"✓ Saved {out_csv}")


if __name__ == "__main__":
    main()