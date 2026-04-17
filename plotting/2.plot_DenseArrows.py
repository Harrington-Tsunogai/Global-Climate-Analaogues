#!/usr/bin/env python
"""
• reads   …/data/kmeans/kmeans_<scenario>_<period>.nc        (lat/lon + land/sea)
• reads   …/data/analogues/analogues_<scenario>_<period>.nc  (per-cell analogue targets + dissimilarity)
• draws   a light base map, gray overlay where dissimilarity > 8.8 (novel climate),
          and dense arrows coloured by great-circle distance (km, log scale)
• saves   graphs/maps/kMeans2/denseArrows_<scenario>_<period>.png

Changes:
- Projection switched to ccrs.EckertIV().
- Dense arrows are split at ±180° when the shortest path crosses the dateline.
- Arrows are drawn in Eckert IV projection coordinates for robust vector geometry.
"""
# ── stdlib ─────────────────────────────────────────────────────────────
import os, math
# ── third-party ────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import cartopy.crs as ccrs
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.ticker import LogFormatterMathtext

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


# colouring range (km), same as before
global_min_dist, global_max_dist = 50, 20_000

# transparency for arrows (high transparency = small alpha)
arrow_alpha = 0.2

# output
out_map_dir = "graphs/maps/DenseArrows"
os.makedirs(out_map_dir, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────
def wrap180(a):
    """Wrap longitude(s) to [-180, 180)."""
    return ((a + 180.0) % 360.0) - 180.0

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance on a sphere (vectorized)."""
    dlon = (lon2 - lon1 + 180.0) % 360.0 - 180.0
    dlat = lat2 - lat1
    rlat1 = np.deg2rad(lat1); rlat2 = np.deg2rad(lat2)
    rdlon = np.deg2rad(dlon); rdlat = np.deg2rad(dlat)
    a = np.sin(rdlat/2.0)**2 + np.cos(rlat1)*np.cos(rlat2)*np.sin(rdlon/2.0)**2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def draw_dense_arrows_coloured(ax, lon_grid, lat_grid,
                               anal_lon_2d, anal_lat_2d,
                               sea_mask=None,
                               max_arrows=80000,
                               shaft_width_in=0.005,
                               head_w=2.2, head_l=2.2, head_axl=1.8,
                               zorder=3.0,
                               cmap="turbo",
                               vmin=50, vmax=20000,
                               alpha=0.5):
    """
    Draw dense arrows from each (lon,lat) to (analogue_lon, analogue_lat),
    coloured by great-circle distance (km) on a log scale.

    Projection-aware version:
    - Shortest-path Δlon in [-180, 180).
    - If that path crosses ±180°, split into two segments:
        seg1: start → seam (no head)
        seg2: opposite seam → end (with head)
    - All vectors are drawn in Eckert IV projection coordinates (no transform=...).
    Returns (mappable_quiver_handle_for_colorbar, n_drawn).
    """
    EPS = 1e-9
    q_handle = None

    # validity
    valid = np.isfinite(anal_lon_2d) & np.isfinite(anal_lat_2d)
    if sea_mask is not None:
        valid &= (~sea_mask.astype(bool))
    if not np.any(valid):
        print("  ↳ no valid dense arrows (mask empty).")
        return None, 0

    # decimate to cap total arrows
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
        return None, 0

    # tails (x0,y0) and heads (xe,ye) in degrees (PlateCarree)
    x0 = lon_grid[II, JJ][maskS]
    y0 = lat_grid[II, JJ][maskS]
    xe = anal_lon_2d[II, JJ][maskS]
    ye = anal_lat_2d[II, JJ][maskS]

    # wrap endpoints to [-180, 180) and compute shortest Δlon
    x0w = wrap180(x0)
    xew = wrap180(xe)
    dlon_short = ((xew - x0w + 180.0) % 360.0) - 180.0
    dlat       = (ye - y0)

    # colour values (great-circle distance, clipped to [vmin, vmax] for LogNorm)
    dist_km = haversine_km(y0, x0, ye, xe).astype(float)
    dist_for_color = np.clip(dist_km, vmin, vmax)

    # masks: crossers vs non-crossers (based on raw wrapped endpoint gap)
    crosses = np.abs(xew - x0w) > (180.0 - EPS)
    noncross = ~crosses

    # helper: project lon/lat arrays to Eckert IV plane
    def proj(lon_deg, lat_deg):
        pts = ax.projection.transform_points(ccrs.PlateCarree(), lon_deg, lat_deg)
        return pts[:, 0], pts[:, 1]  # x, y


    # ---- Non-crossing arrows: single segment with heads ----
    if np.any(noncross):
        lon1 = x0w[noncross]
        lat1 = y0[noncross]
        lon2 = x0w[noncross] + dlon_short[noncross]
        lat2 = y0[noncross] + dlat[noncross]

        xs, ys = proj(lon1, lat1)
        xe_, ye_ = proj(lon2, lat2)
        us, vs = (xe_ - xs), (ye_ - ys)
        nz = (np.abs(us) + np.abs(vs)) > EPS
        if np.any(nz):
            q_nc = ax.quiver(
                xs[nz], ys[nz], us[nz], vs[nz], dist_for_color[noncross][nz],
                cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax),
                units="inches", width=shaft_width_in,
                headwidth=head_w, headlength=head_l, headaxislength=head_axl,
                scale_units="xy", scale=1, pivot="tail",
                zorder=zorder, alpha=alpha
            )
            q_handle = q_nc

    # ---- Crossing arrows: split into two segments ----
    if np.any(crosses):
        x0c = x0w[crosses];  y0c = y0[crosses]
        dsc = dlon_short[crosses];  dvc = dlat[crosses]
        yec = ye[crosses]
        color_c = dist_for_color[crosses]

        # seam to hit first based on shortest-path direction
        seam = np.where(dsc >= 0.0, 180.0, -180.0)

        # param of intersection with the seam in lon space
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (seam - x0c) / dsc
        t = np.clip(t, 0.0, 1.0)
        ymid = y0c + t * dvc

        # segment 1: start → seam (no head)
        lon1a, lat1a = x0c, y0c
        lon2a, lat2a = seam, ymid
        xsa, ysa = proj(lon1a, lat1a)
        xea, yea = proj(lon2a, lat2a)
        u1, v1 = (xea - xsa), (yea - ysa)
        nz1 = (np.abs(u1) + np.abs(v1)) > EPS
        if np.any(nz1):
            ax.quiver(
                xsa[nz1], ysa[nz1], u1[nz1], v1[nz1], color_c[nz1],
                cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax),
                units="inches", width=shaft_width_in,
                headwidth=0.0, headlength=0.0, headaxislength=0.0,  # no head
                scale_units="xy", scale=1, pivot="tail",
                zorder=zorder, alpha=alpha
            )

        # segment 2: opposite seam → end (with head)
        end_wrapped = (x0c + dsc) - np.sign(dsc) * 360.0
        start2 = np.where(seam == 180.0, -180.0, 180.0)
        lon1b, lat1b = start2, ymid
        lon2b, lat2b = end_wrapped, yec
        xsb, ysb = proj(lon1b, lat1b)
        xeb, yeb = proj(lon2b, lat2b)
        u2, v2 = (xeb - xsb), (yeb - ysb)
        nz2 = (np.abs(u2) + np.abs(v2)) > EPS
        if np.any(nz2):
            q_c2 = ax.quiver(
                xsb[nz2], ysb[nz2], u2[nz2], v2[nz2], color_c[nz2],
                cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax),
                units="inches", width=shaft_width_in,
                headwidth=head_w, headlength=head_l, headaxislength=head_axl,
                scale_units="xy", scale=1, pivot="tail",
                zorder=zorder, alpha=alpha
            )
            # Use this handle for colorbar if we didn't have one yet
            if q_handle is None:
                q_handle = q_c2

    # rasterize (best-effort)
    try:
        for coll in ax.collections[-3:]:
            coll.set_rasterized(True)
    except Exception:
        pass

    n = int(maskS.sum())
    print(f"  ↳ dense per-cell arrows (EckertIV + seam split): {n} (step={step})")
    return q_handle, n

# ── main ───────────────────────────────────────────────────────────────
for period in periods:
    for scenario in scenarios:

        # 1) read grid + land/sea mask
        kmeans_src = f"../climate_0.25/data/kmeans/kmeans_{scenario}_{period}.nc"
        with Dataset(kmeans_src) as nc:
            lat  = nc["lat"][:]
            lon  = nc["lon"][:]
            cls  = nc["class_id"][:]   # −1 sea, ≥0 land clusters

        lon_grid, lat_grid = np.meshgrid(lon, lat)
        sea_mask = (cls == -1)

        # 2) read analogue fields (and dissimilarity for novel climate shading)
        analog_src = f"../climate_0.25/data/analogues/analogues_{scenario}_{period}.nc"
        if not os.path.exists(analog_src):
            print(f"  ↳ analogue file not found: {analog_src}")
            continue

        with Dataset(analog_src) as nc2:
            anal_lat_2d = np.ma.masked_invalid(nc2["result_lat"][:]).filled(np.nan)
            anal_lon_2d = np.ma.masked_invalid(nc2["result_lon"][:]).filled(np.nan)
            sed2d       = np.ma.masked_invalid(nc2["dissimilarity"][:]).filled(np.nan)

        # 3) figure + base map (Eckert IV projection)
        fig, ax = plt.subplots(
            figsize=(14, 7),
            subplot_kw={"projection": ccrs.EckertIV()}
        )

        # light land base (very light grey) for context
        land = np.ma.masked_where(sea_mask, np.ones_like(cls, dtype=float))
        ax.pcolormesh(lon_grid, lat_grid, land,
                      cmap=ListedColormap(["#3e3e3e3e"]), vmin=0, vmax=1,
                      shading="auto", transform=ccrs.PlateCarree(), zorder=1.0)

        # novel climate overlay (gray) where dissimilarity > 8.8 on land
        novel_mask = (~sea_mask) & np.isfinite(sed2d) & (sed2d > 8.8)
        if np.any(novel_mask):
            novel = np.ma.masked_where(~novel_mask, np.ones_like(sed2d, dtype=float))
            ax.pcolormesh(lon_grid, lat_grid, novel,
                          cmap=ListedColormap(["#9e9e9e"]), vmin=0, vmax=1,
                          shading="auto", transform=ccrs.PlateCarree(), zorder=1.5)

        # 4) dense arrows coloured by great-circle distance (km) — Eckert IV + seam split
        q, n_arrows = draw_dense_arrows_coloured(
            ax, lon_grid, lat_grid,
            anal_lon_2d, anal_lat_2d,
            sea_mask=sea_mask,
            max_arrows=120000, shaft_width_in=0.005,
            head_w=2.2, head_l=2.2, head_axl=1.8,
            zorder=3.0,
            cmap="turbo", vmin=global_min_dist, vmax=global_max_dist,
            alpha=arrow_alpha
        )

        # 5) log colour bar for arrow distances
        # shared log-colour-bar (increased size + larger/bold ticks and label)
        if q is not None:
            cbar = fig.colorbar(q, ax=ax, orientation="vertical",
                            pad=0.02, fraction=0.10, aspect=15,
                            ticks=[100, 1000, 10000],
                            format=LogFormatterMathtext(10), shrink=1.0)
            cbar.ax.set_ylabel("Mean geographic analogue distance (km)", fontsize=16, labelpad=10)
            # increase tick label size and make them bold
            cbar.ax.yaxis.set_tick_params(labelsize=13)
            for lbl in cbar.ax.get_yticklabels():
                lbl.set_fontsize(13)
        else:
            print("  ↳ no quiver handle for colorbar; skipping colorbar.")

        ax.set_global()
        fig.tight_layout()
        out_png = f"{out_map_dir}/denseArrows_{scenario}_{period}.png"
        fig.savefig(out_png, dpi=600)
        plt.close(fig)
        print(f"✓ {scenario} {period} : saved → {out_png}")
