# ──────────────────────────────
# Standard library imports
# ──────────────────────────────
import os
import csv
from typing import List, Dict

# Third‑party imports
import numpy as np
import matplotlib as mpl
mpl.use("Agg")  # headless-safe; must precede pyplot import
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import cartopy.crs as ccrs
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.ticker import LogFormatterMathtext
from sklearn.cluster import KMeans

# Raster → vector conversion for clean cluster outlines
from rasterio import features as rfeatures
from affine import Affine
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.errors import TopologicalError
import matplotlib.patheffects as pe

# ──────────────────────────────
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

# Helper: longitude wrapping & shortest-path longitudinal difference
# (kept consistent with 1.2.1.plot_kmeans.py)
def wrap_lon180(lon: float) -> float:
    """Wrap any longitude to [−180, 180)."""
    return ((lon + 180.0) % 360.0) - 180.0


def adjust_for_seam(lon_s: float, lon_e: float):
    """Shift endpoint by ±360 so the drawn path is the short path."""
    d = lon_e - lon_s
    if d > 180:
        lon_e -= 360
    elif d < -180:
        lon_e += 360
    return lon_s, lon_e


def cell_area_km2(lat_deg: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    """Approx. area of dlat×dlon lat‑lon cell scaled by cos φ."""
    return 111.0 * dlat * 111.0 * dlon * np.cos(np.deg2rad(lat_deg))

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
n_clusters: int = 10             # K‑Means clusters per period/scenario
n_init: int = 100                # K‑Means random starts

# Output folders – created if missing
out_map_dir = f"graphs/maps/kMeans_k{n_clusters}"
out_tbl_dir = f"graphs/tables/KMeans_k{n_clusters}"
os.makedirs(out_map_dir,  exist_ok=True)
os.makedirs(out_tbl_dir, exist_ok=True)

csv_path = os.path.join(out_tbl_dir, "cluster_summary.csv")
first_block = True  # Tracks whether we need a blank separator row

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

        # Feature vector for K‑Means: (lat_b, lon_b_adj, Δlat, Δlon_adj)
        features = np.stack(
            (
                lat_base,
                lon_base_adj,
                lat_res - lat_base,
                lon_res_adj - lon_base_adj,
            ),
            axis=1,
        )

        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=n_init)
        kmeans.fit(features)
        labels = kmeans.labels_  # 0 … n_clusters‑1 for clusterable cells

        # Create full‑size classification array: −1 sea, 0 class‑0, ≥1 clusters
        classification = np.full(dissimilarity.shape, -1, dtype=int)
        classification[class0_mask] = 0
        classification[cluster_idx] = labels + 1  # Offset by +1 so 0 == class‑0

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

            mean_dist = float(distance[mask_c].mean())
            cluster_mean_dist[cid] = mean_dist

            cell_lats = lat_grid[mask_c]
            cluster_area_km2 = float(np.sum(cell_area_km2(cell_lats, lat_res_deg, lon_res_deg)))

            base_lat_mean = float(lat_grid[mask_c].mean())
            base_lon_mean = float(lon_grid[mask_c].mean())
            anal_lat_mean = float(res_lat[mask_c].mean())
            anal_lon_mean = float(res_lon[mask_c].mean())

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
            subplot_kw={"projection": ccrs.EckertIV()},
        )

        # (a) Grey cells above the dissimilarity threshold (class‑0)
        class0_data = np.ma.masked_where((~class0_mask) | sea_mask, np.ones_like(dissimilarity, dtype=float))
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

        # (c) Thin black internal boundaries between clusters (robust)
        clusters_int16 = classification.astype(np.int16)
        clusters_int16[clusters_int16 <= 0] = 0  # Sea + class‑0 ⇒ 0

        if len(lat) > 1 and lat[1] > lat[0]:  # Increasing latitude array
            transform = (
                Affine.translation(lon.min() - lon_res_deg / 2, lat.min() - lat_res_deg / 2)
                * Affine.scale(lon_res_deg, lat_res_deg)
            )
        else:  # Decreasing latitude array
            transform = (
                Affine.translation(lon.min() - lon_res_deg / 2, lat.max() + lat_res_deg / 2)
                * Affine.scale(lon_res_deg, -lat_res_deg)
            )

        try:
            shapes_iter = rfeatures.shapes(
                clusters_int16,
                mask=(clusters_int16 > 0),
                transform=transform,
            )
            polys_by_cluster: Dict[int, list] = {}
            for geom, val in shapes_iter:
                if geom is None:
                    continue
                polys_by_cluster.setdefault(int(val), []).append(shape(geom))

            merged_polys = [unary_union(v) for v in polys_by_cluster.values() if v]
            merged_polys = [p for p in merged_polys if (p is not None and (not p.is_empty))]
            if merged_polys:
                merged_union = unary_union(merged_polys)
                boundaries = [p.boundary for p in merged_polys if not p.is_empty]
                if boundaries and (merged_union is not None) and (not merged_union.is_empty):
                    internal_bnd = unary_union(boundaries).difference(merged_union.boundary)
                    if (internal_bnd is not None) and (not internal_bnd.is_empty):
                        ax.add_geometries(
                            [internal_bnd],
                            ccrs.PlateCarree(),
                            facecolor="none",
                            edgecolor="black",
                            linewidth=0.35,
                            zorder=3,
                        )
        except TopologicalError:
            pass

        # (d) Outlined quiver arrows in projection coordinates (matches 1.2.1.plot_kmeans.py)
        for d in cluster_summaries:
            cid = int(d["cluster"])
            if cid == 0:
                continue  # skip class-0

            lon_s = wrap_lon180(float(d["base_lon"]))
            lon_e = wrap_lon180(float(d["analogue_lon"]))
            lat_s = float(d["base_lat"])
            lat_e = float(d["analogue_lat"])

            lon_s_adj, lon_e_adj = adjust_for_seam(lon_s, lon_e)

            segments = []
            if -180.0 <= lon_s_adj <= 180.0 and -180.0 <= lon_e_adj <= 180.0:
                segments.append((lon_s_adj, lat_s, lon_e_adj, lat_e, True))
            else:
                seam = 180.0 if (lon_s_adj < lon_e_adj) else -180.0
                t = (seam - lon_s_adj) / (lon_e_adj - lon_s_adj)
                t = max(0.0, min(1.0, t))
                lat_m = lat_s + t * (lat_e - lat_s)
                segments.append((lon_s_adj, lat_s, seam, lat_m, False))
                if seam == 180.0:
                    segments.append((-180.0, lat_m, lon_e_adj - 360.0, lat_e, True))
                else:
                    segments.append((180.0, lat_m, lon_e_adj + 360.0, lat_e, True))

            rgb = pcm.cmap(pcm.norm(cluster_mean_dist[cid]))
            fill_colour = (rgb[0], rgb[1], rgb[2], 0.95)

            for lon1, lat1, lon2, lat2, head in segments:
                pts = ax.projection.transform_points(
                    ccrs.PlateCarree(),
                    np.array([lon1, lon2]),
                    np.array([lat1, lat2]),
                )
                x1, y1 = float(pts[0, 0]), float(pts[0, 1])
                x2, y2 = float(pts[1, 0]), float(pts[1, 1])
                u, v = (x2 - x1), (y2 - y1)
                if u == 0.0 and v == 0.0:
                    continue

                q = ax.quiver(
                    np.array([x1]),
                    np.array([y1]),
                    np.array([u]),
                    np.array([v]),
                    color=fill_colour,
                    units="inches",
                    width=0.025,
                    headwidth=3.0 if head else 0,
                    headlength=3.0 if head else 0,
                    headaxislength=2.4 if head else 0,
                    scale_units="xy",
                    scale=1,
                    pivot="tail",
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

        # Colour‑bar – match 1.2.1.plot_kmeans.py sizing and formatting
        cbar = fig.colorbar(
            pcm,
            ax=ax,
            orientation="vertical",
            pad=0.02,
            fraction=0.10,
            aspect=15,
            ticks=[100, 1000, 10000],
            format=LogFormatterMathtext(10),
            shrink=1.0,
        )
        cbar.ax.set_ylabel("Mean geographic analogue distance (km)", fontsize=16, labelpad=10)
        cbar.ax.yaxis.set_tick_params(labelsize=13)
        for lbl in cbar.ax.get_yticklabels():
            lbl.set_fontsize(13)

        # Cosmetic map settings
        ax.set_global()
     #   ax.set_title(f"K‑Means analogue clusters – {scenario.upper()} {period}")
        fig.tight_layout()

        # Save figure
        png_path = os.path.join(out_map_dir, f"kMeans_{scenario}_{period}.png")
        fig.savefig(png_path, dpi=600)
        plt.close(fig)

        # ------------------------------------------------------------------
        # 5. Append this block to the CSV summary (custom layout)
        # ------------------------------------------------------------------
        with open(csv_path, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            if not first_block:
                writer.writerow([])  # Blank line between blocks
            first_block = False

            # Two heading rows + blank spacer
            writer.writerow(["Period", period])
            writer.writerow(["Scenario", scenario])

            # Column headers for the cluster table
            writer.writerow([
                "cluster", "mean_distance (km)", "area_prop (%)",
                "base_lat", "base_lon", "analogue_lat", "analogue_lon",
            ])

            # Write each cluster’s metrics (rounded where sensible)
            for d in cluster_summaries:
                writer.writerow([
                    d["cluster"],
                    round(d["mean_distance_km"], 2),
                    round(d["area_prop"] * 100, 2),
                    round(d["base_lat"], 2),
                    round(d["base_lon"], 2),
                    round(d["analogue_lat"], 2),
                    round(d["analogue_lon"], 2),
                ])

        print(f"Completed: {scenario} {period}")
