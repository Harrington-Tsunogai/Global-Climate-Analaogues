import xarray as xr
import numpy as np
import os

# Create directories if they do not exist
os.makedirs('data/corrected', exist_ok=True)

# List of models to process
models = [
    "MRI-ESM2-0",
    "MPI-ESM1-2-LR",
    "MIROC6",
    "MIROC-ES2L",
    "INM-CM5-0",
    "INM-CM4-8",
    "GFDL-ESM4",
    "FGOALS-g3",
    "CNRM-ESM2-1",
    "CNRM-CM6-1-HR",
    "CNRM-CM6-1",
    "AWI-CM-1-1-MR",
    "ACCESS-CM2"
]

# List of periods to process
periods = [
    "2041.2070",
    "2071.2100"
]

# List of scenarios to process
scenarios = [
             'ssp126', 
             'ssp245', 
             'ssp370', 
             'ssp585'
]

era5 = xr.open_dataset(f'data/mean/ERA5_mean_1995.2024.nc')

# Loop through each scenario
for scenario in scenarios:
    print(f"Processing scenario: {scenario}")

    # Loop through each model
    for model in models:

        # Load offset dataset
        offset = xr.open_dataset(f'data/offset/{model}_{scenario}_offsets.nc')

        # Loop through each periods
        for period in periods:
        
            # Load CMIP6 datasets
            original = xr.open_dataset(f'data/mean/{model}_{scenario}_{period}.nc')

            # Calculate bias corrected values
            tasmax = original['tasmax'] + offset['tasmax_offset']
            tasmin = original['tasmin'] + offset['tasmin_offset']
            pr = original['pr'] * offset['pr_factor']

            # Handle NaNs (optional, depending on your preference)
            tasmax = tasmax.fillna(np.nan)
            tasmin = tasmin.fillna(np.nan)
            pr = pr.fillna(np.nan)

            # Create a new xarray Dataset to store all results
            result_dataset = xr.Dataset(
                {
                    'tasmax': tasmax,
                    'tasmin': tasmin,
                    'pr': pr
                },
                coords={
                    'month': original['month'],
                    'lat': original['lat'],
                    'lon': original['lon']
                }
            )

            # Save the dataset to a  NetCDF file
            result_dataset.to_netcdf(f'data/corrected/{model}_{scenario}_{period}.nc')
            
            # Close the CMIP6 dataset
            original.close()
            
            print(f"Bias corrected NetCDF file save to: {model}_{scenario}_{period}")
            
        # Close offsets dataset
        offset.close()

print("Calculation complete for all models.")
