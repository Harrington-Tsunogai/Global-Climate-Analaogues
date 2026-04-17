#!/usr/bin/env python3
"""
Resolution comparison (0.25°, 0.5°, 1.0°, 2.0°) for SSP2-4.5.

* One CSV:  graphs/resolution_compare/ssp245_resolution_stats.csv
* One PNG:  graphs/resolution_compare/ssp245_boxplot.png
* One PNG:  graphs/resolution_compare/ssp245_novel_area.png

All analogue-distance statistics are area-weighted (cos lat) exactly as in
MeanAnaloguebar.py, and the “novel climate” threshold is 8.8.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from netCDF4 import Dataset

# ───────────────────── settings ──────────────────────────────────────────
RES_PATH = {  # folder for each resolution
    "0.25°": "../climate_0.25/data/analogues",
    "0.5°": "../climate_0.25/data/regridded_0.5deg",
    "1.0°": "../climate_0.25/data/regridded_1.0deg",
    "2.0°": "../climate_0.25/data/regridded_2.0deg",
}
PERIODS = ["2041.2070", "2071.2100"]
SCENARIO = "ssp245"
THR = 8.8

OUT_DIR = "graphs/resolution_compare"
os.makedirs(OUT_DIR, exist_ok=True)

# palette / styling aligned with 4.2.MeanAnaloguebar.py
COLORS = {
    "0.25°": "tab:red",
    "0.5°": "tab:orange",
    "1.0°": "tab:blue",
    "2.0°": "tab:green",
}
BOXPROPS = dict(linewidth=1.2)
MEDPROPS = dict(linewidth=1.6, color="black")
MEANPROPS = dict(
    marker="o",
    markerfacecolor="black",
    markeredgecolor="black",
    markersize=6,
)
BOX_W = 0.35
OFFSETS = {-1: -BOX_W / 2, +1: BOX_W / 2}

PERIOD_LABELS = {p: p.replace(".", "-") for p in PERIODS}
GLOBAL_FONTSIZE = 8
plt.rcParams.update({"font.size": GLOBAL_FONTSIZE})


def weighted_quantile(values, weights, q):
    """Compute weighted quantiles."""
    sorter = np.argsort(values)
    vals, wts = values[sorter], weights[sorter]
    cumw = np.cumsum(wts)
    cumw /= cumw[-1]
    return np.interp(q, cumw, vals)


# ──────────────────── collect data ──────────────────────────────────────
stats_rows, dist_dict, weight_dict, area_dict = [], {}, {}, {}
for period in PERIODS:
    dist_dict[period], weight_dict[period], area_dict[period] = [], [], []
    for res, folder in RES_PATH.items():
        f = os.path.join(folder, f"analogues_{SCENARIO}_{period}.nc")
        if not os.path.exists(f):
            raise FileNotFoundError(f)

        with Dataset(f) as nc:
            sim = np.ma.masked_invalid(nc["dissimilarity"][:])
            res_lat = np.ma.masked_invalid(nc["result_lat"][:])
            res_lon = np.ma.masked_invalid(nc["result_lon"][:])

            lat, lon = nc["lat"][:], nc["lon"][:]
            lon_g, lat_g = np.meshgrid(lon, lat)

            # great-circle distance (km)
            R = 6_371.0
            lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon_g, lat_g, res_lon, res_lat))
            dlon, dlat = lon2 - lon1, lat2 - lat1
            a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
            dist = R * 2 * np.arcsin(np.sqrt(a))

            sea = dist.mask

            # area weights
            w = np.cos(np.deg2rad(lat_g))
            land = ~sea
            over = (sim > THR) & land
            valid = land & ~over

            d_flat = dist[valid].compressed()
            w_flat = w[valid].compressed()

            mean_w = np.sum(d_flat * w_flat) / np.sum(w_flat)
            q1 = weighted_quantile(d_flat, w_flat, 0.25)
            med = weighted_quantile(d_flat, w_flat, 0.5)
            q3 = weighted_quantile(d_flat, w_flat, 0.75)

            # for plotting
            dist_dict[period].append(d_flat)
            weight_dict[period].append(w_flat)
            pct_area = 100.0 * w[over].sum() / w[land].sum()
            area_dict[period].append(pct_area)

            stats_rows.append(
                {
                    "Period": period,
                    "Resolution": res,
                    "N": d_flat.size,
                    "Mean": round(mean_w, 2),
                    "Median": round(med, 2),
                    "Q1": round(q1, 2),
                    "Q3": round(q3, 2),
                    "NovelArea(%)": round(pct_area, 2),
                }
            )

# ───────────────────── save CSV ─────────────────────────────────────────
df = pd.DataFrame(stats_rows)
csv_file = os.path.join(OUT_DIR, "ssp245_resolution_stats.csv")
df.to_csv(csv_file, index=False)
print(f"✓ CSV saved → {csv_file}")

# ───────────────────── boxplot (MeanAnaloguebar-like) ───────────────────
pos_base = np.arange(len(RES_PATH))
fig_bx, ax_bx = plt.subplots(figsize=(8, 5))

for i_per, period in enumerate(PERIODS):
    sign = -1 if i_per == 0 else +1
    x_shift = OFFSETS[sign]

    stats_list = []
    for d_flat, w_flat in zip(dist_dict[period], weight_dict[period]):
        mean_w = np.sum(d_flat * w_flat) / np.sum(w_flat)
        q1 = weighted_quantile(d_flat, w_flat, 0.25)
        med = weighted_quantile(d_flat, w_flat, 0.5)
        q3 = weighted_quantile(d_flat, w_flat, 0.75)
        iqr = q3 - q1
        whis_lo = max(d_flat.min(), q1 - 1.5 * iqr)
        whis_hi = min(d_flat.max(), q3 + 1.5 * iqr)
        fliers = d_flat[(d_flat < whis_lo) | (d_flat > whis_hi)]
        stats_list.append(
            {
                "mean": mean_w,
                "med": med,
                "q1": q1,
                "q3": q3,
                "whislo": whis_lo,
                "whishi": whis_hi,
                "fliers": fliers,
            }
        )

    positions = pos_base + x_shift
    bxp = ax_bx.bxp(
        stats_list,
        positions=positions,
        widths=BOX_W,
        boxprops=BOXPROPS,
        medianprops=MEDPROPS,
        meanprops=MEANPROPS,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
    )

    for patch, res in zip(bxp["boxes"], RES_PATH.keys()):
        patch.set_facecolor(COLORS[res])
        patch.set_alpha(0.4 if i_per == 0 else 0.8)

    # period label on top of each grouped box
    label = PERIOD_LABELS[period]
    for pos, stat in zip(positions, stats_list):
        ax_bx.annotate(
            label,
            xy=(pos, stat["whishi"]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=GLOBAL_FONTSIZE,
        )

ax_bx.set_xticks(pos_base)
ax_bx.set_xticklabels(list(RES_PATH.keys()))
ax_bx.set_ylabel("Geographic analogue distance (km)")
ax_bx.grid(axis="y", linestyle="--", alpha=0.6)
ax_bx.tick_params(labelsize=GLOBAL_FONTSIZE)

fig_path = os.path.join(OUT_DIR, "ssp245_boxplot.png")
fig_bx.savefig(fig_path, dpi=1200)
print(f"✓ Boxplot saved → {fig_path}")

# ─────────────────── novel climate area bar (MeanAnaloguebar-like) ──────
fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
for i_per, period in enumerate(PERIODS):
    sign = -1 if i_per == 0 else +1
    x_shift = OFFSETS[sign]
    positions = pos_base + x_shift

    bars = ax_bar.bar(
        positions,
        area_dict[period],
        width=BOX_W,
        color=[COLORS[r] for r in RES_PATH.keys()],
        alpha=0.4 if i_per == 0 else 0.8,
        edgecolor="none",
    )

    label = PERIOD_LABELS[period]
    for bar in bars:
        height = bar.get_height()
        ax_bar.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=GLOBAL_FONTSIZE,
        )

ax_bar.set_xticks(pos_base)
ax_bar.set_xticklabels(list(RES_PATH.keys()))
ax_bar.set_ylabel("% of land area")
ax_bar.grid(axis="y", linestyle="--", alpha=0.6)
ax_bar.tick_params(labelsize=GLOBAL_FONTSIZE)

area_path = os.path.join(OUT_DIR, "ssp245_novel_area.png")
fig_bar.savefig(area_path, dpi=1200)
print(f"✓ Novel-area plot saved → {area_path}")
