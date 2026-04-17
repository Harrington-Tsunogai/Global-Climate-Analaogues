
# To activate this environment, use                                                                                                                                               
#                                                                                                                                                                                 
#     $ conda activate rapids-25.06 


# ──────────────────────────────
# Standard library imports
# ──────────────────────────────
import os, math
from typing import List, Dict

# Third‑party imports
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import cartopy.crs as ccrs
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.ticker import LogFormatter
from matplotlib.ticker import LogFormatterMathtext
import matplotlib.patheffects as pe

# — GPU-only K-Means (cuML) — #
from cuml.cluster import KMeans as cuKMeans      # raises ImportError if cuML absent
import cupy as cp                               # cuML relies on CuPy



# Raster → vector conversion for clean cluster outlines
import rasterio
from rasterio import features as rfeatures
from affine import Affine
from shapely.geometry import shape
from shapely.ops import unary_union# ──────────────────────────────
# Helper: great‑circle (Haversine) distance in kilometres
# ──────────────────────────────

def haversine(lon1: np.ndarray, lat1: np.ndarray, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    """Vectorised Haversine distance (km) between two lon/lat arrays."""
    # Convert degrees → radians once only
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))  # Earth radius ≈ 6 371 km

# ── helper: draw dense arrows ──────────────────────────────────────────
def draw_dense_arrows(ax, lon_grid, lat_grid, anal_lon_2d, anal_lat_2d, sea_mask,
                      sed2d=None, sed_threshold=8.8,
                      max_arrows=80000,
                      shaft_width_in=0.010,
                      head_w=2.2, head_l=2.2, head_axl=1.8,
                      color_rgba=(0.1, 0.1, 0.1, 0.14),
                      zorder=2.8):
    """Draw thin, semi-transparent dark-grey arrows from each cell to its analogue.
    Uses shortest-path longitudinal deltas; explicit anti-meridian splitting not needed.
    """
    # valid mask
    valid = np.isfinite(anal_lon_2d) & np.isfinite(anal_lat_2d)
    if sea_mask is not None:
        valid &= (~sea_mask.astype(bool))
    if sed2d is not None:
        valid &= np.isfinite(sed2d) & (sed2d <= sed_threshold)

    if not np.any(valid):
        print("  ↳ no valid dense arrows (mask empty).")
        return 0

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

    # tails (x0,y0) and heads (xe,ye)
    x0 = lon_grid[II, JJ][maskS]
    y0 = lat_grid[II, JJ][maskS]
    xe = anal_lon_2d[II, JJ][maskS]
    ye = anal_lat_2d[II, JJ][maskS]

    # shortest-path Δlon in [-180,180), normal Δlat
#    du = (xe - x0 + 180.0) % 360.0 - 180.0  # u = Δlon
    du = (xe - x0)   # u = Δlon
    dv = (ye - y0)                           # v = Δlat

    q = ax.quiver(
        x0, y0, du, dv,
        color=color_rgba, units="inches", width=shaft_width_in,
        headwidth=head_w, headlength=head_l, headaxislength=head_axl,
        scale_units="xy", scale=1, pivot="tail",
        transform=ccrs.PlateCarree(), zorder=zorder
    )
    try:
        q.set_rasterized(True)
    except Exception:
        pass

    count = int(maskS.sum())
    print(f"  ↳ dense per-cell arrows drawn: {count} (step={step})")
    return count


# ──────────────────────────────
# Configuration
# ──────────────────────────────
scenarios: List[str] = [
    "ssp126", 
     "ssp245", 
     "ssp585"
     ]

periods:    List[str] = [
    "2041.2070", 
    "2071.2100"
    ]

threshold: float = 8.8            # Analogue similarity threshold
n_clusters: int = 50             # K‑Means clusters per period/scenario
n_init: int = 10                # K‑Means random starts

# Output folders – created if missing
out_map_dir = "graphs/maps/kMeans2_k50"
os.makedirs(out_map_dir,  exist_ok=True)


# Colour scale bounds for *all* maps so they share one legend range
global_min_dist = 50      #  50 km  ≈ very local analogue
global_max_dist = 20_000  # 20 000 km – roughly antipodal

# ──────────────────────────────
# Main processing loops
# ──────────────────────────────
for period in periods:
    for scenario in scenarios:

        # ------------------------------------------------------------------
        # 1. Read analogue NetCDF and build masks
        # ------------------------------------------------------------------
        nc_file_path = f"../climate_0.25/data/analogues/analogues_{scenario}_{period}.nc"
        with Dataset(nc_file_path, mode="r") as nc:
            lat = nc.variables["lat"][:]                # 1‑D latitude array
            lon = nc.variables["lon"][:]                # 1‑D longitude array
            res_lat = np.ma.masked_invalid(nc.variables["result_lat"][:])
            res_lon = np.ma.masked_invalid(nc.variables["result_lon"][:])
            dissimilarity = np.ma.masked_invalid(nc.variables["dissimilarity"][:])

        # Build full 2‑D grids of base lon/lat matching the NetCDF layout
        lon_grid, lat_grid = np.meshgrid(lon, lat)

        # Mask the grids wherever the analogue result was missing (i.e. sea)
        lat_grid = np.ma.masked_where(res_lat.mask, lat_grid)
        lon_grid = np.ma.masked_where(res_lon.mask, lon_grid)

        # Great‑circle distance between each base cell and its best analogue
        distance = haversine(lon_grid, lat_grid, res_lon, res_lat)

        # Masks for plotting / clustering
        class0_mask = dissimilarity > threshold   # Above threshold ⇒ grey cell
        sea_mask   = dissimilarity.mask           # Sea cells (already masked)
        cluster_mask = (~class0_mask) & (~sea_mask)  # Cells to feed K‑Means

        # ------------------------------------------------------------------
        # 2. Prepare feature matrix and run K‑Means
        # ------------------------------------------------------------------
        cluster_idx = np.where(cluster_mask)          # Indices of valid cells
        lat_base = lat_grid[cluster_idx]
        lon_base = lon_grid[cluster_idx]
        lat_res  = res_lat[cluster_idx]
        lon_res  = res_lon[cluster_idx]

        # Adjust longitudes by cos φ so Euclidean distance ≈ great‑circle
        lat_base_rad = np.deg2rad(lat_base)
        lat_res_rad  = np.deg2rad(lat_res)
        lon_base_adj = lon_base * np.cos(lat_base_rad)
        lon_res_adj  = lon_res  * np.cos(lat_res_rad)

        # Feature vector for K-Means  (lat_b, lon_b_adj, Δlat, Δlon_adj)
        # Keep everything in float32 to save GPU VRAM / PCIe bandwidth
        features = np.stack(
            (
                lat_base,
                lon_base_adj,
                lat_res - lat_base,
                lon_res_adj - lon_base_adj,
        ),
        axis=1,
    ).astype(np.float32, copy=False)

        # ---------------- GPU K-Means (cuML) ---------------- #
        features_gpu = cp.asarray(features)          # host → device

        kmeans = cuKMeans(
            n_clusters=n_clusters,
            random_state=0,
            n_init=n_init,
            init="scalable-k-means++",
        )
        kmeans.fit(features_gpu)
        labels = cp.asnumpy(kmeans.labels_)          # device → host

        # Create full-size classification array: −1 sea, 0 class-0, ≥1 clusters
        classification = np.full(dissimilarity.shape, -1, dtype=int)
        classification[class0_mask] = 0
        classification[cluster_idx] = labels + 1  # Offset by +1 so 0 == class-0

        # ------------------------------------------------------------------
        # 3. Cluster‑level metrics (mean distance, area, cos φ, …)
        # ------------------------------------------------------------------
        cluster_summaries: List[Dict] = []
        cluster_mean_dist = np.full(n_clusters + 1, np.nan)

        # Resolution (deg) – needed for approximate grid‑cell area
        lat_res_deg = abs(lat[1] - lat[0]) if len(lat) > 1 else 1.0
        lon_res_deg = abs(lon[1] - lon[0]) if len(lon) > 1 else 1.0

        for cid in range(0, n_clusters + 1):
            mask_c = classification == cid
            if not np.any(mask_c):
                continue  # Skip empty clusters

            # Mean analogue distance (km) within the cluster
            mean_dist = distance[mask_c].mean()
            cluster_mean_dist[cid] = mean_dist

            # Approximate area of every cell: 111 km × 111 km × cos φ × dlon × dlat
            cell_lats = lat_grid[mask_c]
            cell_areas = (
                111.0 * lat_res_deg
            ) * (
                111.0 * lon_res_deg
            ) * np.cos(np.deg2rad(cell_lats))
            cluster_area_km2 = float(np.sum(cell_areas))

            # Mean base & analogue coordinates
            base_lat_mean = float(lat_grid[mask_c].mean())
            base_lon_mean = float(lon_grid[mask_c].mean())
            anal_lat_mean = float(res_lat[mask_c].mean())
            anal_lon_mean = float(res_lon[mask_c].mean())

            # Mean cos φ (φ = latitude)
            mean_cos_lat = float(np.cos(np.deg2rad(cell_lats)).mean())

            cluster_summaries.append({
                "cluster": cid,
                "mean_distance_km": mean_dist,
                "cluster_area_km2": cluster_area_km2,
                "base_lat": base_lat_mean,
                "base_lon": base_lon_mean,
                "analogue_lat": anal_lat_mean,
                "analogue_lon": anal_lon_mean,
            })

        # Fill “area_prop” now we know total land‑area in this block
        total_area = sum(d["cluster_area_km2"] for d in cluster_summaries)
        for d in cluster_summaries:
            d["area_prop"] = d["cluster_area_km2"] / total_area if total_area > 0 else np.nan
            del d["cluster_area_km2"]  # Drop raw area to keep CSV lean

        # ------------------------------------------------------------------
        # 4. Figure: coloured map + arrows
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(
            figsize=(14, 7),
            subplot_kw={"projection": ccrs.PlateCarree()},
        )

        # (a) Grey cells above the dissimilarity threshold (class‑0)
        class0_data = np.ones_like(dissimilarity, dtype=float)
        class0_data = np.ma.masked_where((~class0_mask) | sea_mask, class0_data)
        ax.pcolormesh(
            lon_grid,
            lat_grid,
            class0_data,
            cmap=ListedColormap(["gray"]),
            shading="auto",
            transform=ccrs.PlateCarree(),
            zorder=1,
        )

        # (b) Map cluster mean distances with a logarithmic colour scale
        dist_map = np.full_like(dissimilarity, np.nan, dtype=float)
        for cid in range(1, n_clusters + 1):
            dist_map[classification == cid] = cluster_mean_dist[cid]
        dist_map = np.ma.masked_invalid(dist_map)

        pcm = ax.pcolormesh(
            lon_grid,
            lat_grid,
            dist_map,
            cmap="turbo",
            norm=LogNorm(vmin=global_min_dist, vmax=global_max_dist),
            shading="auto",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

        # (c) Optional: draw thin black internal boundaries between clusters
        clusters_int16 = classification.astype(np.int16)
        clusters_int16[clusters_int16 <= 0] = 0  # Sea + class‑0 ⇒ 0

        # Affine transform for rasterio → geographic polygons
        if lat[1] > lat[0]:  # Increasing latitude array
            transform = (
                Affine.translation(lon.min() - lon_res_deg/2, lat.min() - lat_res_deg/2)
                * Affine.scale(lon_res_deg, lat_res_deg)
            )
        else:  # Decreasing latitude array (rare for climate data)
            transform = (
                Affine.translation(lon.min() - lon_res_deg/2, lat.max() + lat_res_deg/2)
                * Affine.scale(lon_res_deg, -lat_res_deg)
            )

        # Extract polygons per cluster then combine boundaries
        shapes = rfeatures.shapes(clusters_int16, mask=(clusters_int16 > 0), transform=transform)
        polys_by_cluster = {}
        for geom, val in shapes:
            cid = int(val)
            polys_by_cluster.setdefault(cid, []).append(shape(geom))
        merged_polys = [unary_union(plist) for plist in polys_by_cluster.values()]
        internal_borders = unary_union([p.boundary for p in merged_polys])
        outer_outline = unary_union(merged_polys).boundary
        only_internal = internal_borders.difference(outer_outline)
        ax.add_geometries([only_internal], ccrs.PlateCarree(), facecolor="none", edgecolor="black", linewidth=0.25, zorder=3)

        # dense per-cell arrows from analogue file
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


        widths = np.full(n_clusters + 1, 0.05)  # Fixed width for all arrows

        for d, w in zip(cluster_summaries, widths):
            # Use the colour of the cluster’s mean distance for the arrow
            rgb = pcm.cmap(pcm.norm(d["mean_distance_km"]))
            fill_color = (*rgb[:3], 0.7)  # Add alpha

            lon_start = ((d["base_lon"] + 180) % 360) - 180  # Wrap into −180…180
            lon_end   = ((d["analogue_lon"] + 180) % 360) - 180
            lat_start, lat_end = d["base_lat"], d["analogue_lat"]
            dlon, dlat = lon_end - lon_start, lat_end - lat_start

            # If the direct arrow crosses the 180° meridian, split into two
            if abs(dlon) > 180:
                edge = 180 if dlon < 0 else -180
                u1 = edge - lon_start
                u2 = lon_end - (-edge)
                frac = abs(u1) / (abs(u1) + abs(u2))
                lat_mid = lat_start + dlat * frac
                segments = [
                    (lon_start, lat_start, u1,  lat_mid - lat_start, False),
                    (-edge,     lat_mid,  u2,  lat_end - lat_mid,   True),
                ]
            else:
                segments = [(lon_start, lat_start, dlon, dlat, True)]

            # Draw each segment (two‑layer style: coloured + thin black border)
            for x0, y0, u, v, head in segments:
                        # 1) black outline (underlay)

                        q = ax.quiver(
                            x0, y0, u, v,
                            color=fill_color,              # cluster fill
                            units="inches", width=0.025,
                            headwidth=3.0 if head else 0,
                            headlength=3.0 if head else 0,
                            headaxislength=3.0*0.8 if head else 0,
                            scale_units="xy", scale=1, pivot="tail",
                            transform=ccrs.PlateCarree(), zorder=6
                        )

                        # Black outline (true stroke) around shafts & heads
                        q.set_path_effects([
                            pe.Stroke(linewidth=2.0, foreground="black"),
                            pe.Normal()
                        ])

        # Colour‑bar – logarithmic ticks at orders of magnitude
        cbar = fig.colorbar(pcm, ax=ax, orientation="vertical", pad=0.01, fraction=0.05, aspect=32,
                             ticks=[100, 1000, 10000], format=LogFormatterMathtext(10),  shrink=0.8)
        cbar.ax.set_ylabel("Mean analogue distance (km)")

        # Cosmetic map settings
        ax.set_global()
        fig.tight_layout()

        # Save figure
        png_path = os.path.join(out_map_dir, f"kMeans_{scenario}_{period}.png")
        fig.savefig(png_path, dpi=600)
        plt.close(fig)


        print(f"Completed: {scenario} {period}")
