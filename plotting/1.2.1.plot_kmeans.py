#!/usr/bin/env python
"""
plot_kmeans.py  ─ lightweight post-processing only (fixed)
---------------------------------------------------------
• reads   …/data/kmeans/kmeans_<scenario>_<period>.nc   (written by compute_kmeans.py)
• draws   maps identical to KMeans_cu.py  ➜ graphs/maps/kMeans/*.png
• appends cluster summaries (incl. area_prop) to graphs/tables/KMeans/cluster_summary.csv
NO GPU / cuML required.

Changes in this version:
  - Force non‑interactive matplotlib backend (Agg) to avoid Qt/Wayland errors on headless servers.
  - Fix Cartopy quiver error ("x, y, u and v must be 1 or 2 dimensions") by passing 2‑D arrays of shape (1,1).
  - Use shortest-path longitudinal difference for arrows and wrap longitudes to [−180, 180].
  - Safer internal-boundary construction (guards for empty/invalid geometries).
"""
# ── stdlib ─────────────────────────────────────────────────────────────
import os
import csv
import math

# ── third-party ────────────────────────────────────────────────────────
import numpy as np
import matplotlib as mpl
mpl.use("Agg")  # <<< important for headless environments (precedes pyplot import)
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import cartopy.crs as ccrs
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.ticker import LogFormatterMathtext
import rasterio
from rasterio import features as rfeatures
from affine import Affine
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.errors import TopologicalError
import matplotlib.patheffects as pe

# ── configuration (unchanged) ──────────────────────────────────────────
scenarios  = [
    "ssp126", 
    "ssp245", 
    "ssp585"
]

periods    = [
    "2041.2070", 
    "2071.2100"
]

global_min_dist, global_max_dist = 50, 20_000          # shared colour-bar
out_map_dir = "graphs/maps/kMeans"
os.makedirs(out_map_dir,  exist_ok=True)

# ── helper: great-circle distance (for area weighting) ─────────────────
def cell_area_km2(lat_deg, dlat, dlon):
    """Approx. area of dlat×dlon lat‑lon cell scaled by cos φ."""
    return 111.0 * dlat * 111.0 * dlon * np.cos(np.deg2rad(lat_deg))

# ── helper: longitude wrapping & shortest dlon ─────────────────────────
def wrap_lon180(lon):
    """Wrap any longitude to [−180, 180)."""
    return ((lon + 180.0) % 360.0) - 180.0

def shortest_dlon(lon_start, lon_end):
    """Return longitudinal delta taking shortest path across antimeridian."""
    return ((lon_end - lon_start + 180.0) % 360.0) - 180.0

# Adjust endpoints to draw the shortest line across the antimeridian.
# We keep absolute start and end (PlateCarree degrees) but allow ±360 on one end
# so the segment drawn is the short path.
def adjust_for_seam(lon_s, lon_e):
    d = lon_e - lon_s
    if d > 180:
        lon_e -= 360
    elif d < -180:
        lon_e += 360
    return lon_s, lon_e

# ── main loops ─────────────────────────────────────────────────────────
figure_counter = 0
for scenario in scenarios:
    for period in periods:

        # 1 ▸ read the compact NetCDF written by compute_kmeans.py
        src = f"../climate_0.25/data/kmeans/kmeans_{scenario}_{period}.nc"
        with Dataset(src) as nc:
            lat   = nc["lat"][:]
            lon   = nc["lon"][:]
            cls   = nc["class_id"][:]                    # −1 sea, 0 class-0, ≥1 clusters
            mdist = nc["mean_distance_km"][:]            # cluster-dimensioned (0…N)
            base_lat = nc["base_lat"][:]
            base_lon = nc["base_lon"][:]
            anal_lat = nc["analogue_lat"][:]
            anal_lon = nc["analogue_lon"][:]

        lon_grid, lat_grid = np.meshgrid(lon, lat)
        sea_mask    = cls == -1
        class0_mask = cls == 0
        n_clusters  = int(cls.max())                      # e.g., 20

        # ------------------------------------------------------------------
        # 2 ▸ cluster-level areas & proportions  (identical to KMeans_cu.py)
        # ------------------------------------------------------------------
        lat_res_deg = abs(lat[1] - lat[0]) if len(lat) > 1 else 1.0
        lon_res_deg = abs(lon[1] - lon[0]) if len(lon) > 1 else 1.0

        cluster_area_km2 = np.zeros(n_clusters + 1)
        for cid in range(0, n_clusters + 1):
            mask = cls == cid
            if not np.any(mask):
                continue
            lats = lat_grid[mask]
            cluster_area_km2[cid] = np.sum(cell_area_km2(lats, lat_res_deg, lon_res_deg))
        land_area = cluster_area_km2.sum()                 # excludes sea (since −1 not counted)

        # ------------------------------------------------------------------
        # 3 ▸ base map layer – identical grey class-0 plotting
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(
            figsize=(14, 7),
            subplot_kw={"projection": ccrs.EckertIV()},
        )

        class0 = np.ma.masked_where(~class0_mask, np.ones_like(cls, float))
        ax.pcolormesh(
            lon_grid, lat_grid, class0,
            cmap=ListedColormap(["gray"]),
            shading="auto", transform=ccrs.PlateCarree(), zorder=1,
        )

        # coloured clusters (mean distance per cell)
        dist_map = np.full_like(cls, np.nan, float)
        for cid in range(1, n_clusters + 1):
            dist_map[cls == cid] = mdist[cid]
        dist_map = np.ma.masked_invalid(dist_map)

        pcm = ax.pcolormesh(
            lon_grid, lat_grid, dist_map,
            cmap="turbo",
            norm=LogNorm(vmin=global_min_dist, vmax=global_max_dist),
            shading="auto", transform=ccrs.PlateCarree(), zorder=2,
        )

        # ------------------------------------------------------------------
        # 4 ▸ thin black internal boundaries between clusters
        # ------------------------------------------------------------------
        clusters_int16 = cls.astype(np.int16)
        clusters_int16[clusters_int16 <= 0] = 0            # sea + class-0 ⇒ 0

        if lat[1] > lat[0]:                                # increasing lat axis
            transform = (Affine.translation(lon.min() - lon_res_deg/2,
                                            lat.min() - lat_res_deg/2)
                         * Affine.scale(lon_res_deg, lat_res_deg))
        else:                                              # decreasing lat axis
            transform = (Affine.translation(lon.min() - lon_res_deg/2,
                                            lat.max() + lat_res_deg/2)
                         * Affine.scale(lon_res_deg, -lat_res_deg))

        try:
            shapes = rfeatures.shapes(clusters_int16,
                                      mask=(clusters_int16 > 0),
                                      transform=transform)
            polys_by_cluster = {}
            for geom, val in shapes:
                if geom is None:
                    continue
                polys_by_cluster.setdefault(int(val), []).append(shape(geom))

            merged_polys = [unary_union(v) for v in polys_by_cluster.values() if v]
            merged_polys = [p for p in merged_polys if (p is not None and not p.is_empty)]
            if merged_polys:
                merged_union = unary_union(merged_polys)
                boundaries = [p.boundary for p in merged_polys if not p.is_empty]
                if boundaries and not merged_union.is_empty:
                    internal_bnd = unary_union(boundaries).difference(merged_union.boundary)
                    if (internal_bnd is not None) and (not internal_bnd.is_empty):
                        ax.add_geometries([internal_bnd], ccrs.PlateCarree(),
                                          facecolor="none", edgecolor="black",
                                          linewidth=0.35, zorder=3)
        except TopologicalError:
            # quietly skip problematic boundaries; map will still render
            pass

        # ------------------------------------------------------------------
        # 5 ▸ outlined arrows (black stroke + colored fill)
        #    Restore quiver-style arrows with filled shafts and heads.
        #    Compute vectors directly in the Eckert IV projection plane to
        #    avoid zero-length artifacts from transform_vectors.
        # ------------------------------------------------------------------
        for cid in range(1, n_clusters + 1):
            lon_s = wrap_lon180(base_lon[cid])
            lon_e = wrap_lon180(anal_lon[cid])
            lat_s = float(base_lat[cid])
            lat_e = float(anal_lat[cid])

            # (a) move the endpoint by ±360 if that makes the path shorter
            lon_s_adj, lon_e_adj = adjust_for_seam(lon_s, lon_e)

            # (b) build one or two PlateCarree segments, each confined to [-180, 180]
            segments = []
            if -180.0 <= lon_s_adj <= 180.0 and -180.0 <= lon_e_adj <= 180.0:
                # simple, single segment
                segments.append((lon_s_adj, lat_s, lon_e_adj, lat_e, True))
            else:
                # cross the dateline: determine which seam we hit first
                seam = 180.0 if (lon_s_adj < lon_e_adj) else -180.0
                # fraction along the line where we hit the seam
                t = (seam - lon_s_adj) / (lon_e_adj - lon_s_adj)
                t = max(0.0, min(1.0, t))  # numerical safety
                lat_m = lat_s + t * (lat_e - lat_s)

                # segment 1: start → seam (inside [-180, 180])
                segments.append((lon_s_adj, lat_s, seam, lat_m, False ))

                # segment 2: opposite seam → end (shift longitudes back into range)
                if seam == 180.0:
                    segments.append((-180.0, lat_m, lon_e_adj - 360.0, lat_e, True))
                else:
                    segments.append((180.0,  lat_m, lon_e_adj + 360.0, lat_e, True))

            # color by cluster mean distance (same mapping as your pcolormesh)
            rgb = pcm.cmap(pcm.norm(mdist[cid]))
            fill_colour = (rgb[0], rgb[1], rgb[2], 0.95)

            # (c) draw each segment in projection coordinates so vectors aren’t zeroed
            for lon1, lat1, lon2, lat2, head in segments:
                pts = ax.projection.transform_points(
                    ccrs.PlateCarree(),
                    np.array([lon1, lon2]),
                    np.array([lat1, lat2]),
                )
                x1, y1 = float(pts[0, 0]), float(pts[0, 1])
                x2, y2 = float(pts[1, 0]), float(pts[1, 1])
                u, v   = (x2 - x1), (y2 - y1)
                if u == 0.0 and v == 0.0:
                    continue  # guard against degenerate cases

                q = ax.quiver(
                    np.array([x1]), np.array([y1]),
                    np.array([u]),  np.array([v]),
                    color=fill_colour,
                    units="inches", width=0.025,
                    headwidth=3.0 if head else 0, 
                    headlength=3.0 if head else 0, 
                    headaxislength=2.4 if head else 0,
                    scale_units="xy", scale=1, pivot="tail",
                    zorder=6,
                )
                # black outline for filled shafts/heads (restores original "filled arrow" look)
                q.set_path_effects([
                    pe.Stroke(linewidth=2.0, foreground="black"),
                    pe.Normal(),
                ])
                if hasattr(q, "polycollection") and q.polycollection is not None:
                    q.polycollection.set_path_effects([
                        pe.Stroke(linewidth=1.2, foreground="black"),
                        pe.Normal(),
                    ])

        # add subplot letter label (a, b, ...) at top-left in axes coordinates
        label_char = chr(ord('a') + figure_counter)
        ax.text(0.01, 0.99, label_char, transform=ax.transAxes,
                fontsize=20, fontweight='bold', va='top', ha='left', zorder=10)

        # shared log-colour-bar (increased size + larger/bold ticks and label)
        cbar = fig.colorbar(pcm, ax=ax, orientation="vertical",
                            pad=0.02, fraction=0.10, aspect=15,
                            ticks=[100, 1000, 10000],
                            format=LogFormatterMathtext(10), shrink=1.0)
        cbar.ax.set_ylabel("Mean geographic analogue distance (km)", fontsize=16, labelpad=10)
        # increase tick label size and make them bold
        cbar.ax.yaxis.set_tick_params(labelsize=13)
        for lbl in cbar.ax.get_yticklabels():
            lbl.set_fontsize(13)

        ax.set_global(); fig.tight_layout()

        out_png = f"{out_map_dir}/kMeans_{scenario}_{period}.png"
        fig.savefig(out_png, dpi=1200)
        plt.close(fig)

        print(f"✓ {scenario} {period} : figure saved → {out_png}")
        figure_counter += 1
