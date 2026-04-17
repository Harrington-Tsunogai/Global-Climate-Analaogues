#!/usr/bin/env python
"""
analogue_hyther.py – single‑panel hythergraph & CSV exporter
===========================================================
* Plot **one** overlaid hythergraph per location (present, future, analogue).
* "Nature" style visualization:
    - Vivid colors (Dark Grey, Vivid Red, Vivid Blue).
    - Solid lines for all temperature ranges (no dotted).
    - Clean, sans-serif fonts and minimalist layout.

Output
------
PNG →  graphs/plots/hyther/<scenario>_<period>_<loc>.png
CSV →  graphs/plots/hyther/csv/<scenario>_<period>_<loc>_climate_table.csv
"""
import os
import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def find_nearest(array, value):
    return (np.abs(array - value)).argmin()


def adjust_longitude(lon, lon_array):
    lo_min, lo_max = lon_array.min(), lon_array.max()
    if 0 <= lo_min and lo_max <= 360 and lon < 0:
        lon += 360
    elif -180 <= lo_min and lo_max <= 180 and lon > 180:
        lon -= 360
    return lon

# ---------------------------------------------------------------------
# USER CONFIG & STYLE
# ---------------------------------------------------------------------
GLOBAL_FONTSIZE = 10         # Uniform size
PANEL_LABEL_FONTSIZE = 10

plt.rcParams.update({
    "font.size": GLOBAL_FONTSIZE,
    "axes.titlesize": GLOBAL_FONTSIZE,
    "axes.labelsize": GLOBAL_FONTSIZE,
    "legend.fontsize": GLOBAL_FONTSIZE,
    "xtick.labelsize": GLOBAL_FONTSIZE,
    "ytick.labelsize": GLOBAL_FONTSIZE,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})

locations = [
    # {"name": "Pucallpa_Peru", "lat": -8.5, "lon": -74.5},
    {"name": "Moscow_Russia", "lat": 59.25, "lon": 46.25},
#     {"name": "Iquitos_Peru", "lat": -3.8, "lon": -73.3},
]
scenario = "ssp245"
period   = "2071.2100"

FILE_ANA = f"../climate_0.25/data/analogues/analogues_{scenario}_{period}.nc"
FILE_PAST = "../climate_0.25/data/mean/ERA5_mean_1995.2024.nc"
FILE_FUT  = f"../climate_0.25/data/ensemble/ensemble_{scenario}_{period}.nc"

OUT_DIR_FIG = "graphs/plots/hyther"; os.makedirs(OUT_DIR_FIG, exist_ok=True)
OUT_DIR_CSV = os.path.join(OUT_DIR_FIG, "csv"); os.makedirs(OUT_DIR_CSV, exist_ok=True)

# ---------------------------------------------------------------------
# OPEN DATASETS
# ---------------------------------------------------------------------
with nc.Dataset(FILE_ANA) as ds_ana, nc.Dataset(FILE_PAST) as ds_pas, nc.Dataset(FILE_FUT) as ds_fut:
    latitudes  = ds_ana["lat"][:]
    longitudes = ds_ana["lon"][:]

    # vars
    pr_pas     = ds_pas["pr"]           # 12,lat,lon (mm/day) averaged –> *30 below
    tasmax_pas = ds_pas["tasmax"]
    tasmin_pas = ds_pas["tasmin"]

    pr_fut     = ds_fut["pr"]           # (mm/day)
    tasmax_fut = ds_fut["tasmax"]
    tasmin_fut = ds_fut["tasmin"]

    # -----------------------------------------------------------------
    months  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    x_ind   = np.arange(12)
    # Thinner bars to fit 3 per month
    width   = 0.25                                 

    for loc in locations:
        tgt_name = loc["name"].replace(" ", "_")
        lat_base = loc["lat"]
        lon_in   = loc["lon"]
        lon_base = adjust_longitude(lon_in, longitudes)

        lat_idx = find_nearest(latitudes,  lat_base)
        lon_idx = find_nearest(longitudes, lon_base)

        most_lat = ds_ana["result_lat"][lat_idx, lon_idx]
        most_lon = adjust_longitude(ds_ana["result_lon"][lat_idx, lon_idx], longitudes)
        sed      = ds_ana["dissimilarity"][lat_idx, lon_idx]
        if np.isnan(sed):
            print(f"No analogue for {tgt_name}")
            continue
        most_lat_idx = find_nearest(latitudes,  most_lat)
        most_lon_idx = find_nearest(longitudes, most_lon)

        # ---------------- EXTRACT SERIES ----------------
        # multiply pr (mm/day) by 30 for monthly mm
        pr_present     = pr_pas[:, lat_idx,      lon_idx     ] * 30
        pr_future      = pr_fut[:, lat_idx,      lon_idx     ] * 30
        pr_analogue    = pr_pas[:, most_lat_idx, most_lon_idx] * 30

        tasmax_present = tasmax_pas[:, lat_idx,      lon_idx     ] - 273.15
        tasmin_present = tasmin_pas[:, lat_idx,      lon_idx     ] - 273.15
        tasmax_future  = tasmax_fut[:, lat_idx,      lon_idx     ] - 273.15
        tasmin_future  = tasmin_fut[:, lat_idx,      lon_idx     ] - 273.15
        tasmax_analogue= tasmax_pas[:, most_lat_idx, most_lon_idx] - 273.15
        tasmin_analogue= tasmin_pas[:, most_lat_idx, most_lon_idx] - 273.15

        # ----------------------- FIGURE -----------------------
        # Colors from copy version:
        c_pr_pres = "cyan"
        c_pr_fut  = "mediumblue"
        c_pr_ana  = "deepskyblue"

        c_t_pres = "orange"
        c_t_fut  = "red"
        c_t_ana  = "lawngreen"

        fig, axP = plt.subplots(figsize=(7, 5), dpi=300) 
        axT = axP.twinx()

        # 1. Precipitation bars
        axP.bar(x_ind - width, pr_present,  width, color=c_pr_pres, alpha=0.6, label="Present P", zorder=1)
        axP.bar(x_ind,         pr_future,   width, color=c_pr_fut,  alpha=0.6, label="Future P",  zorder=1)
        axP.bar(x_ind + width, pr_analogue, width, color=c_pr_ana,  alpha=0.6, label="Analogue P",zorder=1)

        # 2. Temperature ranges
        # Present
        #axT.fill_between(x_ind, tasmin_present, tasmax_present, color=c_t_pres, alpha=0.2, linewidth=0, zorder=2)
        axT.plot(x_ind, tasmin_present, color=c_t_pres, lw=1.5, ls="-", alpha=0.8, zorder=2)
        axT.plot(x_ind, tasmax_present, color=c_t_pres, lw=1.5, ls="-", alpha=0.8, zorder=2)

        # Future
        axT.plot(x_ind, tasmin_future, color=c_t_fut, lw=2.0, ls="-", alpha=0.9, zorder=3)
        axT.plot(x_ind, tasmax_future, color=c_t_fut, lw=2.0, ls="-", alpha=0.9, zorder=3)

        # Analogue
        axT.plot(x_ind, tasmin_analogue, color=c_t_ana, lw=2.0, ls="-", alpha=0.9, zorder=3)
        axT.plot(x_ind, tasmax_analogue, color=c_t_ana, lw=2.0, ls="-", alpha=0.9, zorder=3)

        # Axis styling
        axP.set_xticks(x_ind)
        axP.set_xticklabels(months, rotation=0)
        
        axP.set_ylabel("Precipitation (mm/month)", fontsize=GLOBAL_FONTSIZE, color="black")
        axT.set_ylabel("Temperature (°C)", fontsize=GLOBAL_FONTSIZE, color="black")
        
        # Grid lines
        axP.grid(axis="y", linestyle=":", color="black", alpha=0.2, zorder=0)
        axP.set_axisbelow(True)

        # Clean Spines (black)
        for ax in [axP, axT]:
            ax.spines["top"].set_visible(False)
            ax.spines["left"].set_color("black")
            ax.spines["right"].set_color("black")
            ax.spines["bottom"].set_color("black")
            ax.tick_params(axis='both', colors="black")

        # Smart Limits
        # Precip
        max_pr = max(pr_present.max(), pr_future.max(), pr_analogue.max())
        axP.set_ylim(0, max_pr * 1.45) 

        # Temp
        tmin_val = min(tasmin_present.min(), tasmin_future.min(), tasmin_analogue.min())
        tmax_val = max(tasmax_present.max(), tasmax_future.max(), tasmax_analogue.max())
        trange   = tmax_val - tmin_val
        if trange == 0: trange = 5
        axT.set_ylim(tmin_val - trange*0.15, tmax_val + trange*0.3)

        # Combined Legend
        # Using colors from the copy
        legend_elements = [
            # Present (Cyan/Orange)
            Patch(facecolor=c_pr_pres, alpha=0.6, label='Present (Pr)'),
            Line2D([0], [0], color=c_t_pres, lw=2, label='Present (Tem)'),
            
            # Future (Blue/Red)
            Patch(facecolor=c_pr_fut, alpha=0.6, label='Future (Pr)'),
            Line2D([0], [0], color=c_t_fut,  lw=2, label='Future (Tem)'),
            
            # Analogue (SkyBlue/Green)
            Patch(facecolor=c_pr_ana,  alpha=0.6, label='Analogue (Pr)'),
            Line2D([0], [0], color=c_t_ana,  lw=2, label='Analogue (Tem)'),
        ]
        
        axP.legend(handles=legend_elements, loc="upper center", ncol=3, 
                   frameon=False, bbox_to_anchor=(0.5, 1.08),
                   fontsize=GLOBAL_FONTSIZE)

        # Title / Metadata
        def fmt_coord(lat, lon):
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            return f"{abs(lat):.1f}°{ns}, {abs(lon):.1f}°{ew}"

        loc_coord = fmt_coord(lat_base, lon_in)
        ana_coord = fmt_coord(most_lat, most_lon)

        # Removed the "vs Analogue" title
        # Just showing the location info and stats in uniform text size
        title_text = (f"Target: {loc_coord} $\\rightarrow$ Analogue: {ana_coord}\n"
                      f"Scenario: {scenario.upper()} ({period}) | SED: {sed:.2f}")
        
        # Left aligned title above plot, uniform size, no bold, black
        axP.text(0, 1.08, title_text, transform=axP.transAxes, 
                 fontsize=GLOBAL_FONTSIZE, color="black", ha="left", va="bottom")

        plt.tight_layout()

        out_png = f"{scenario}_{period}_{tgt_name}.png"
        fig.savefig(os.path.join(OUT_DIR_FIG, out_png), dpi=300)
        plt.close(fig)
        print(f"Saved plot → {out_png}")

        # ------------------- CSV TABLE -------------------
        data = {
            "Present_pr":        pr_present,
            "Present_tasmin":    tasmin_present,
            "Present_tasmax":    tasmax_present,
            "Future_pr":         pr_future,
            "Future_tasmin":     tasmin_future,
            "Future_tasmax":     tasmax_future,
            "Analogue_pr":       pr_analogue,
            "Analogue_tasmin":   tasmin_analogue,
            "Analogue_tasmax":   tasmax_analogue,
        }
        df = pd.DataFrame(data, index=months).T
        df.insert(0, "Variable", df.index)
        df.reset_index(drop=True, inplace=True)

        csv_path = os.path.join(OUT_DIR_CSV, f"{scenario}_{period}_{tgt_name}_climate_table.csv")
        meta = [
            f"Name={tgt_name}", f"Lat={lat_base:.2f}", f"Lon={lon_in:.2f}",
            f"Analogue_Lat={most_lat:.2f}", f"Analogue_Lon={most_lon:.2f}", f"SED={sed:.2f}"
        ]
        with open(csv_path, "w", newline="") as fh:
            fh.write(",".join(meta)+"\n")
            df.to_csv(fh, index=False)
        print(f"Saved CSV  → {os.path.basename(csv_path)}")

print("Done: single‑panel hythergraphs & CSVs created.")
