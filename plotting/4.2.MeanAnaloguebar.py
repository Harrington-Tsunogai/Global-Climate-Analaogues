#!/usr/bin/env python
"""
Analogue-distance summary – weighted figures for mean analogue distance and novel climate area
-------------------------------------------------------------------------------
* One PNG for weighted mean analogue distance → graphs/compare/mean_analogue_distance.png
* One PNG for novel climate area → graphs/compare/novel_climate_area.png (area-weighted)
* Two CSVs with multi-index (Period, Scenario) exactly as before.
* All distance statistics (mean, median, quartiles, whiskers) are computed with area weights (cos(latitude)).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from netCDF4 import Dataset

# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
DATA_DIR   = "../climate_0.25/data/analogues"
SCENARIOS  = ["ssp126", "ssp245", "ssp585"]
PERIODS    = ["2041.2070", "2071.2100"]
THRESHOLD  = 8.8

FIG_MEAN   = "graphs/compare/mean_analogue_distance.png"
FIG_AREA   = "graphs/compare/novel_climate_area.png"
CSV_DIST   = "graphs/compare/analogue_distance_summary.csv"
CSV_PCT    = "graphs/compare/percentage_over_threshold.csv"
os.makedirs("graphs/compare",  exist_ok=True)


COLORS     = {"ssp126": "tab:green", "ssp245": "tab:blue",
              "ssp370": "tab:orange", "ssp585": "tab:red"}
BOXPROPS   = dict(linewidth=1.2)
MEDPROPS   = dict(linewidth=1.6, color="black")
MEANPROPS  = dict(
    marker='o',
    markerfacecolor='black',
    markeredgecolor='black',
    markersize=6
)
BOX_W      = 0.35
OFFSETS    = {-1: -BOX_W/2, +1: BOX_W/2}

PERIOD_LABELS = {p: p.replace(".", "-") for p in PERIODS}
GLOBAL_FONTSIZE = 8
PANEL_LABEL_FONTSIZE = 18
# ---------------------------------------------------------------------
plt.rcParams.update({
    "font.size": GLOBAL_FONTSIZE
})

def weighted_quantile(values, weights, quantiles):
    """
    Compute weighted quantiles. `quantiles` can be a scalar or array in [0,1].
    """
    sorter = np.argsort(values)
    vals = values[sorter]
    wts  = weights[sorter]
    cumw = np.cumsum(wts)
    cumw /= cumw[-1]
    return np.interp(quantiles, cumw, vals)

# ---------------------------------------------------------------------
# COLLECT DATA
# ---------------------------------------------------------------------
dist_data    = {}
weight_data  = {}
percent_data = {}
for period in PERIODS:
    for scen in SCENARIOS:
        fpath = os.path.join(DATA_DIR, f"analogues_{scen}_{period}.nc")
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing file: {fpath}")
        with Dataset(fpath) as nc:
            sim      = np.ma.masked_invalid(nc["dissimilarity"][:])
            sea      = sim.mask
            lat, lon = nc["lat"][:], nc["lon"][:]
            res_lat  = np.ma.masked_invalid(nc["result_lat"][:])
            res_lon  = np.ma.masked_invalid(nc["result_lon"][:])
            lon_g, lat_g = np.meshgrid(lon, lat)

            # haversine calc
            lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon_g, lat_g, res_lon, res_lat))
            dlon = lon2 - lon1; dlat = lat2 - lat1
            a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
            dist = 6371.0 * 2.0 * np.arcsin(np.sqrt(a))

            # area weights
            weights = np.cos(np.deg2rad(lat_g))
            land    = ~sea
            over    = (sim > THRESHOLD) & land
            valid   = land & ~over

            # flatten
            d_flat = dist[valid].compressed()
            w_flat = weights[valid].compressed()

            dist_data[(period, scen)]   = d_flat
            weight_data[(period, scen)] = w_flat

            pct_area = 100.0 * weights[over].sum() / weights[land].sum()
            percent_data[(period, scen)] = pct_area

            print(f"{scen} {period}: {d_flat.size} cells, area pct={pct_area:.2f}%")

# ---------------------------------------------------------------------
# SUMMARY TABLES (WEIGHTED DISTANCE)
# ---------------------------------------------------------------------
rows_dist, rows_pct = [], []
for period in PERIODS:
    for scen in SCENARIOS:
        d = dist_data[(period, scen)]
        w = weight_data[(period, scen)]
        mean_w = np.sum(d * w) / np.sum(w)
        q1 = weighted_quantile(d, w, 0.25)
        med = weighted_quantile(d, w, 0.5)
        q3 = weighted_quantile(d, w, 0.75)
        rows_dist.append({
            "Period":   period,
            "Scenario": scen.upper(),
            "N":        d.size,
            "Mean":     round(mean_w, 2),
            "Median":   round(med, 2),
            "Q1":       round(q1, 2),
            "Q3":       round(q3, 2),
            "novel area": round(percent_data[(period, scen)], 2)
        })

table_dist = pd.DataFrame(rows_dist).set_index(["Period", "Scenario"])
table_dist.to_csv(CSV_DIST)
print("Saved CSVs: distance summary & percentage summary.")

# ---------------------------------------------------------------------
# PLOTTING
# ---------------------------------------------------------------------
pos_base = np.arange(len(SCENARIOS))

# 1) WEIGHTED BOXPLOT FOR MEAN ANALOGUE DISTANCE
fig_mean, ax_mean = plt.subplots(figsize=(8, 5))
for i_per, period in enumerate(PERIODS):
    sign    = -1 if i_per == 0 else +1
    x_shift = OFFSETS[sign]
    stats_list = []
    for scen in SCENARIOS:
        d = dist_data[(period, scen)]
        w = weight_data[(period, scen)]
        mean_w = np.sum(d * w) / np.sum(w)
        q1 = weighted_quantile(d, w, 0.25)
        med = weighted_quantile(d, w, 0.5)
        q3 = weighted_quantile(d, w, 0.75)
        iqr = q3 - q1
        whis_lo = max(d.min(), q1 - 1.5 * iqr)
        whis_hi = min(d.max(), q3 + 1.5 * iqr)
        fliers = d[(d < whis_lo) | (d > whis_hi)]
        stats_list.append({
            'mean':   mean_w,
            'med':    med,
            'q1':     q1,
            'q3':     q3,
            'whislo': whis_lo,
            'whishi': whis_hi,
            'fliers': fliers
        })
    positions = pos_base + x_shift
    bxp = ax_mean.bxp(stats_list, positions=positions, widths=BOX_W,
                      boxprops=BOXPROPS, medianprops=MEDPROPS,
                      meanprops=MEANPROPS, patch_artist=True,
                      showfliers=False, showmeans=True)
    for patch, scen in zip(bxp['boxes'], SCENARIOS):
        patch.set_facecolor(COLORS[scen])
        patch.set_alpha(0.4 if i_per == 0 else 0.8)
    label = PERIOD_LABELS[period]
    for pos, stat in zip(positions, stats_list):
        ax_mean.annotate(
            label,
            xy=(pos, stat["whishi"]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=GLOBAL_FONTSIZE,
        )

ax_mean.set_xticks(pos_base)
ax_mean.set_xticklabels([s.upper() for s in SCENARIOS])
ax_mean.set_ylabel("Geographic analogue distance (km)")
#ax_mean.set_title("Weighted distribution of analogue distance", loc="left")
ax_mean.grid(axis="y", linestyle="--", alpha=0.6)
ax_mean.tick_params(labelsize=GLOBAL_FONTSIZE)
ax_mean.text(-0.12, 1.05, "a", transform=ax_mean.transAxes,
             ha="left", va="top", fontweight="bold",
             fontsize=PANEL_LABEL_FONTSIZE)
fig_mean.savefig(FIG_MEAN, dpi=1200)
print(f"Saved weighted boxplot → {FIG_MEAN}")

# 2) NOVEL CLIMATE AREA FIGURE (AREA-WEIGHTED)
fig_area, ax_area = plt.subplots(figsize=(8, 5))
for i_per, period in enumerate(PERIODS):
    sign    = -1 if i_per == 0 else +1
    x_shift = OFFSETS[sign]
    bar_vals  = [percent_data[(period, s)] for s in SCENARIOS]
    positions = pos_base + x_shift
    bars = ax_area.bar(positions, bar_vals, width=BOX_W,
                       color=[COLORS[s] for s in SCENARIOS],
                       alpha=0.4 if i_per == 0 else 0.8, edgecolor='none')
    label = PERIOD_LABELS[period]
    for bar in bars:
        height = bar.get_height()
        ax_area.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=GLOBAL_FONTSIZE,
        )

ax_area.set_xticks(pos_base)
ax_area.set_xticklabels([s.upper() for s in SCENARIOS])
ax_area.set_ylabel("% of land area")
#ax_area.set_title("Percentage of Novel Climate Area", loc="left")
ax_area.grid(axis="y", linestyle="--", alpha=0.6)
ax_area.tick_params(labelsize=GLOBAL_FONTSIZE)
ax_area.text(-0.12, 1.05, "b", transform=ax_area.transAxes,
             ha="left", va="top", fontweight="bold",
             fontsize=PANEL_LABEL_FONTSIZE)
fig_area.savefig(FIG_AREA, dpi=1200)
print(f"Saved novel climate area figure → {FIG_AREA}")
