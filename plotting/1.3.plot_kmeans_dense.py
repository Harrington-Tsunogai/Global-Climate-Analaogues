#!/usr/bin/env python
"""
plot_kmeans.py  ─ lightweight post-processing only
--------------------------------------------------
• reads   …/data/kmeans/kmeans_<scenario>_<period>.nc   (written by compute_kmeans.py)
• draws   maps identical to KMeans_cu.py  ➜ graphs/maps/kMeans/*.png
• appends cluster summaries (incl. area_prop) to graphs/tables/KMeans/cluster_summary.csv
NO GPU / cuML required.
"""
# ── stdlib ─────────────────────────────────────────────────────────────
import os, csv, math
# ── third-party ────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")  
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
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch

# ── configuration ──────────────────────────────────────────────────────
scenarios  = [
    "ssp126", 
    "ssp245", 
    "ssp585"
    ]

periods    = [
    "2041.2070", 
    "2071.2100"
    ]

global_min_dist, global_max_dist = 50, 20_000
out_map_dir = "graphs/maps/kMeansDense"
os.makedirs(out_map_dir,  exist_ok=True)

# ── helper: great-circle distance (for area weighting) ─────────────────
def cell_area_km2(lat_deg, dlat, dlon):
    """Approx. area of 1°×1° lat-lon cell scaled by cos φ."""
    return 111.0 * dlat * 111.0 * dlon * np.cos(np.deg2rad(lat_deg))

# ── helper: draw dense arrows ──────────────────────────────────────────
def draw_dense_arrows(ax, lon_grid, lat_grid, anal_lon_2d, anal_lat_2d, sea_mask,
                      sed2d=None, sed_threshold=8.8,
                      max_arrows=80000,
                      shaft_width_in=0.010,
                      head_w=2.2, head_l=2.2, head_axl=1.8,
                      color_rgba=(0.1, 0.1, 0.1, 0.14),
                      zorder=2.8):
    """Draw per-cell arrows in Eckert IV projection coordinates.
    - Uses shortest-path Δlon in [-180, 180).
    - If path crosses the anti-meridian, split into two segments:
      seg1: start → seam (no head), seg2: opposite seam → end (with head).
    """

    def wrap180(a):
        return ((a + 180.0) % 360.0) - 180.0

    EPS = 1e-9

    # validity mask
    valid = np.isfinite(anal_lon_2d) & np.isfinite(anal_lat_2d)
    if sea_mask is not None:
        valid &= (~sea_mask.astype(bool))
    if sed2d is not None:
        valid &= np.isfinite(sed2d) & (sed2d <= sed_threshold)

    if not np.any(valid):
        print("  ↳ no valid dense arrows (mask empty).")
        return 0

    # decimate to cap total
    ny, nx = lat_grid.shape
    approx_total = int(valid.sum())
    step = 1
    if approx_total > max_arrows:
        step = int(math.sqrt(approx_total / max_arrows)) + 1
    I = np.arange(0, ny, step)
    J = np.arange(0, nx, step)
    II, JJ = np.meshgrid(I, J, indexing="ij")
    maskS = valid[II, JJ]
    if not np.any(maskS):
        print("  ↳ no valid dense arrows after decimation.")
        return 0

    # gather tails & heads (PlateCarree degrees)
    x0 = lon_grid[II, JJ][maskS]
    y0 = lat_grid[II, JJ][maskS]
    xe = anal_lon_2d[II, JJ][maskS]
    ye = anal_lat_2d[II, JJ][maskS]

    # wrap to [-180, 180) and compute shortest-path Δlon
    x0w = wrap180(x0)
    xew = wrap180(xe)
    dlon_short = ((xew - x0w + 180.0) % 360.0) - 180.0
    dlat       = (ye - y0)

    # who crosses the seam?
    crosses = np.abs(xew - x0w) > (180.0 - EPS)
    noncross = ~crosses

    # ---- non-crossing arrows: one call, with heads ----
    if np.any(noncross):
        lon1 = x0w[noncross]
        lat1 = y0[noncross]
        lon2 = x0w[noncross] + dlon_short[noncross]
        lat2 = y0[noncross] + dlat[noncross]

        pts1 = ax.projection.transform_points(ccrs.PlateCarree(), lon1, lat1)
        pts2 = ax.projection.transform_points(ccrs.PlateCarree(), lon2, lat2)

        xs, ys = pts1[:, 0], pts1[:, 1]
        us, vs = pts2[:, 0] - xs, pts2[:, 1] - ys
        nz = (np.abs(us) + np.abs(vs)) > EPS
        if np.any(nz):
            ax.quiver(
                xs[nz], ys[nz], us[nz], vs[nz],
                color=color_rgba, units="inches", width=shaft_width_in,
                headwidth=head_w, headlength=head_l, headaxislength=head_axl,
                scale_units="xy", scale=1, pivot="tail",
                zorder=zorder
            )

    # ---- crossing arrows: split into two segments ----
    if np.any(crosses):
        x0c = x0w[crosses];  y0c = y0[crosses]
        dsc = dlon_short[crosses];  dvc = dlat[crosses]
        yec = ye[crosses]

        seam = np.where(dsc >= 0.0, 180.0, -180.0)
        # param where we hit the seam
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (seam - x0c) / dsc
        t = np.clip(t, 0.0, 1.0)
        ymid = y0c + t * dvc

        # seg1: start → seam (no head)
        lon1a, lat1a = x0c, y0c
        lon2a, lat2a = seam, ymid
        pts1a = ax.projection.transform_points(ccrs.PlateCarree(), lon1a, lat1a)
        pts2a = ax.projection.transform_points(ccrs.PlateCarree(), lon2a, lat2a)
        xsa, ysa = pts1a[:, 0], pts1a[:, 1]
        u1, v1 = pts2a[:, 0] - xsa, pts2a[:, 1] - ysa
        nz1 = (np.abs(u1) + np.abs(v1)) > EPS
        if np.any(nz1):
            ax.quiver(
                xsa[nz1], ysa[nz1], u1[nz1], v1[nz1],
                color=color_rgba, units="inches", width=shaft_width_in,
                headwidth=0.0, headlength=0.0, headaxislength=0.0,
                scale_units="xy", scale=1, pivot="tail",
                zorder=zorder
            )

        # seg2: opposite seam → end (with head)
        end_wrapped = (x0c + dsc) - np.sign(dsc) * 360.0
        start2 = np.where(seam == 180.0, -180.0, 180.0)
        lon1b, lat1b = start2, ymid
        lon2b, lat2b = end_wrapped, yec
        pts1b = ax.projection.transform_points(ccrs.PlateCarree(), lon1b, lat1b)
        pts2b = ax.projection.transform_points(ccrs.PlateCarree(), lon2b, lat2b)
        xsb, ysb = pts1b[:, 0], pts1b[:, 1]
        u2, v2 = pts2b[:, 0] - xsb, pts2b[:, 1] - ysb
        nz2 = (np.abs(u2) + np.abs(v2)) > EPS
        if np.any(nz2):
            ax.quiver(
                xsb[nz2], ysb[nz2], u2[nz2], v2[nz2],
                color=color_rgba, units="inches", width=shaft_width_in,
                headwidth=head_w, headlength=head_l, headaxislength=head_axl,
                scale_units="xy", scale=1, pivot="tail",
                zorder=zorder
            )

    # try rasterize
    try:
        for coll in ax.collections[-3:]:
            coll.set_rasterized(True)
    except Exception:
        pass

    count = int(maskS.sum())
    print(f"  ↳ dense per-cell arrows (EckertIV + seam split): {count} (step={step})")
    return count


# ── main loops ─────────────────────────────────────────────────────────
for period in periods:
    for scenario in scenarios:

        # 1 ▸ read cluster-level NetCDF
        src = f"../climate_0.25/data/kmeans/kmeans_{scenario}_{period}.nc"
        with Dataset(src) as nc:
            lat  = nc["lat"][:]
            lon  = nc["lon"][:]
            cls  = nc["class_id"][:]   # −1 sea, 0 class-0, ≥1 clusters
            mdist = nc["mean_distance_km"][:]
            base_lat  = nc["base_lat"][:]
            base_lon  = nc["base_lon"][:]
            anal_lat  = nc["analogue_lat"][:]
            anal_lon  = nc["analogue_lon"][:]

        lon_grid, lat_grid = np.meshgrid(lon, lat)
        sea_mask    = cls == -1
        class0_mask = cls == 0
        n_clusters  = int(cls.max())

        # 2 ▸ cluster-level areas
        lat_res_deg = abs(lat[1] - lat[0]) if len(lat) > 1 else 1.0
        lon_res_deg = abs(lon[1] - lon[0]) if len(lon) > 1 else 1.0
        cluster_area_km2 = np.zeros(n_clusters + 1)
        for cid in range(0, n_clusters + 1):
            mask = cls == cid
            if not np.any(mask): continue
            lats = lat_grid[mask]
            cluster_area_km2[cid] = np.sum(cell_area_km2(lats, lat_res_deg, lon_res_deg))
        land_area = cluster_area_km2.sum()

        # 3 ▸ base map
        fig, ax = plt.subplots(
            figsize=(14, 7),
            subplot_kw={"projection": ccrs.EckertIV()},
        )


        class0 = np.ma.masked_where(~class0_mask, np.ones_like(cls, float))
        ax.pcolormesh(lon_grid, lat_grid, class0,
                      cmap=ListedColormap(["gray"]),
                      shading="auto", transform=ccrs.PlateCarree(), zorder=1)

        dist_map = np.full_like(cls, np.nan, float)
        for cid in range(1, n_clusters + 1):
            dist_map[cls == cid] = mdist[cid]
        dist_map = np.ma.masked_invalid(dist_map)

        pcm = ax.pcolormesh(lon_grid, lat_grid, dist_map,
                            cmap="turbo",
                            norm=LogNorm(vmin=global_min_dist, vmax=global_max_dist),
                            shading="auto", transform=ccrs.PlateCarree(), zorder=2)

        # 4 ▸ internal boundaries
        clusters_int16 = cls.astype(np.int16)
        clusters_int16[clusters_int16 <= 0] = 0
        if lat[1] > lat[0]:
            transform = (Affine.translation(lon.min() - lon_res_deg/2,
                                            lat.min() - lat_res_deg/2)
                        * Affine.scale(lon_res_deg, lat_res_deg))
        else:
            transform = (Affine.translation(lon.min() - lon_res_deg/2,
                                            lat.max() + lat_res_deg/2)
                        * Affine.scale(lon_res_deg, -lat_res_deg))
        shapes = rfeatures.shapes(clusters_int16,
                                  mask=(clusters_int16 > 0),
                                  transform=transform)
        polys_by_cluster = {}
        for geom, val in shapes:
            polys_by_cluster.setdefault(int(val), []).append(shape(geom))
        merged_polys  = [unary_union(v) for v in polys_by_cluster.values()]
        internal_bnd  = (unary_union([p.boundary for p in merged_polys])
                         .difference(unary_union(merged_polys).boundary))
        ax.add_geometries([internal_bnd], ccrs.PlateCarree(),
                          facecolor="none", edgecolor="black",
                          linewidth=0.35, zorder=3)

        # 4.5 ▸ dense per-cell arrows from analogue file
        try:
            dense_path = f"../climate_0.25/data/analogues/analogues_{scenario}_{period}.nc"
            if os.path.exists(dense_path):
                with Dataset(dense_path) as nc2:
                    anal_lat_2d = np.ma.masked_invalid(nc2["result_lat"][:]).filled(np.nan)
                    anal_lon_2d = np.ma.masked_invalid(nc2["result_lon"][:]).filled(np.nan)
                    sed2d       = np.ma.masked_invalid(nc2["dissimilarity"][:]).filled(np.nan)
                _ = draw_dense_arrows(
                    ax, lon_grid, lat_grid, anal_lon_2d, anal_lat_2d, sea_mask,
                    sed2d=sed2d, sed_threshold=8.8,
                    max_arrows=80000, shaft_width_in=0.005,
                    head_w=2.2, head_l=2.2, head_axl=1.8,
                    color_rgba=(0.1, 0.1, 0.1, 0.14), zorder=2.8
                )
            else:
                print(f"  ↳ analogue file not found: {dense_path}")
        except Exception as e:
            print(f"  ↳ dense per-cell arrows failed: {e}")

        # 5 ▸ outlined arrows (cluster-level, Eckert IV plane, seam-split)
        def wrap_lon180(lon):
            return ((lon + 180.0) % 360.0) - 180.0

        def adjust_for_seam(lon_s, lon_e):
            d = lon_e - lon_s
            if d > 180:
                lon_e -= 360
            elif d < -180:
                lon_e += 360
            return lon_s, lon_e

        for cid in range(1, n_clusters + 1):
            lon_s = wrap_lon180(base_lon[cid])
            lon_e = wrap_lon180(anal_lon[cid])
            lat_s = float(base_lat[cid])
            lat_e = float(anal_lat[cid])

            # (a) move endpoint by ±360 if that makes path shorter
            lon_s_adj, lon_e_adj = adjust_for_seam(lon_s, lon_e)

            # (b) one or two PlateCarree segments confined to [-180, 180]
            segments = []
            if -180.0 <= lon_s_adj <= 180.0 and -180.0 <= lon_e_adj <= 180.0:
                segments.append((lon_s_adj, lat_s, lon_e_adj, lat_e, True))
            else:
                seam = 180.0 if (lon_s_adj < lon_e_adj) else -180.0
                t = (seam - lon_s_adj) / (lon_e_adj - lon_s_adj)
                t = max(0.0, min(1.0, t))
                lat_m = lat_s + t * (lat_e - lat_s)
                # seg1: start → seam (no head)
                segments.append((lon_s_adj, lat_s, seam, lat_m, False))
                # seg2: opposite seam → end (with head)
                if seam == 180.0:
                    segments.append((-180.0, lat_m, lon_e_adj - 360.0, lat_e, True))
                else:
                    segments.append((180.0,  lat_m, lon_e_adj + 360.0, lat_e, True))

            # color by cluster mean distance (same mapping as the pcolormesh)
            rgb = pcm.cmap(pcm.norm(mdist[cid]))
            fill_colour = (rgb[0], rgb[1], rgb[2], 0.95)

            # (c) draw in Eckert IV projection coordinates (no transform=…)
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
                    continue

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
                q.set_path_effects([
                    pe.Stroke(linewidth=2.0, foreground="black"),
                    pe.Normal(),
                ])
                if hasattr(q, "polycollection") and q.polycollection is not None:
                    q.polycollection.set_path_effects([
                        pe.Stroke(linewidth=1.2, foreground="black"),
                        pe.Normal(),
                    ])

        # shared log-colour-bar
        cbar = fig.colorbar(pcm, ax=ax, orientation="vertical",
                            pad=0.02, fraction=0.10, aspect=15,
                            ticks=[100, 1000, 10000],
                            format=LogFormatterMathtext(10), shrink=1.0)
        cbar.ax.set_ylabel("Mean analogue distance (km)", fontsize=16, labelpad=10)
        cbar.ax.yaxis.set_tick_params(labelsize=16)
        for lbl in cbar.ax.get_yticklabels():
            lbl.set_fontsize(16)

        ax.set_global(); fig.tight_layout()

        fig.savefig(f"{out_map_dir}/kMeans_{scenario}_{period}.png", dpi=1200)
        plt.close(fig)

        print(f"✓ {scenario} {period} : figure appended")
