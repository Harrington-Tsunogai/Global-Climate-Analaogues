import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os

# ── I/O setup ────────────────────────────────────────────────────────
os.makedirs('graphs/maps/SEDmin', exist_ok=True)

periods = [
    
#    '2041.2070', 
      '2071.2100'
      ]

scenarios = [
    'ssp126', 
    'ssp245',
      'ssp585'
      ]

# ── plotting parameters ──────────────────────────────────────────────
vmin, vmax = 0.0, 25.6
sigma_ticks = [0.0, 6.0, 8.8, 11.6, 14.4, 17.2, 20.0, 22.8]
tick_labels = [
  '0.0', '6.0 (0σ)', '8.8 (4σ)', '11.6 (8σ)', '14.4 (12σ)',
    '17.2 (16σ)', '20.0 (20σ)', '22.8 (24σ)', '25.6+ (28σ)'
]

# ── main loop ────────────────────────────────────────────────────────
figure_counter = 0
for scenario in scenarios:
    for period in periods:
        # load data
        fpath = f'../climate_0.25/data/analogues/analogues_{scenario}_{period}.nc'
        with nc.Dataset(fpath) as ds:
            lat = ds.variables['lat'][:]
            lon = ds.variables['lon'][:]
            sim = ds.variables['dissimilarity'][:]

        # make mesh
        lon_grid, lat_grid = np.meshgrid(lon, lat)

        # figure & Eckert IV map
        plt.figure(figsize=(18, 9))
        ax = plt.axes(projection=ccrs.EckertIV())

        # pcolormesh plot
        pm = ax.pcolormesh(
            lon_grid, lat_grid, sim,
            transform=ccrs.PlateCarree(),
            cmap='turbo',
            vmin=vmin, vmax=vmax,
            shading='auto'
        )

        # colour bar
        cbar = plt.colorbar(pm, orientation='vertical', pad=0.05, aspect=50, shrink=0.8, extend='max')
        cbar.set_label('SEDmin', fontsize=13)
        cbar.set_ticks(sigma_ticks + [vmax])
        cbar.set_ticklabels(tick_labels)
        cbar.ax.tick_params(labelsize=13)

        ax.set_global()  # ensure full-world view
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

        label_char = chr(ord('a') + figure_counter)
        ax.text(0.01, 0.99, label_char, transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='top', ha='left', zorder=10)

        # save
        out = f'graphs/maps/SEDmin/{scenario}_{period}.png'
        plt.savefig(out, dpi=1200, bbox_inches='tight')
        plt.close()

        print(f"✓ {scenario} {period} : figure saved → {out}")
        figure_counter += 1
