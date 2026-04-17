import xarray as xr
import numpy as np
import os

# Create directories if they do not exist
os.makedirs('data/offset', exist_ok=True)

# List of models to process
models = [
    'MRI-ESM2-0',
    'MPI-ESM1-2-LR',
    'MIROC6',
    'MIROC-ES2L',
    'INM-CM5-0',
    'INM-CM4-8',
    'GFDL-ESM4',
    'FGOALS-g3',
    'CNRM-ESM2-1',
    'CNRM-CM6-1-HR',
    'CNRM-CM6-1',
    'AWI-CM-1-1-MR',
    'ACCESS-CM2'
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
        # Construct file paths based on model name
        access_cm2 = xr.open_dataset(f'data/mean/{model}_{scenario}_1995.2024.nc')

        # Calculate offsets for tasmax and tasmin
        tasmax_offset = era5['tasmax'] - access_cm2['tasmax']
        tasmin_offset = era5['tasmin'] - access_cm2['tasmin']

        # Calculate factors for pr (precipitation)
        pr_factor = np.divide(era5['pr'], access_cm2['pr'])

        # Handle NaNs (optional, depending on your preference)
        tasmax_offset = tasmax_offset.fillna(np.nan)
        tasmin_offset = tasmin_offset.fillna(np.nan)
        pr_factor = pr_factor.fillna(np.nan)

        # Create a new xarray Dataset to store all results
        result_dataset = xr.Dataset(
            {
                'tasmax_offset': tasmax_offset,
                'tasmin_offset': tasmin_offset,
                'pr_factor': pr_factor
            },
            coords={
                'month': access_cm2['month'],
                'lat': access_cm2['lat'],
                'lon': access_cm2['lon']
            }
        )

        # Save the combined dataset to a single NetCDF file
        result_dataset.to_netcdf(f'data/offset/{model}_{scenario}_offsets.nc')
    
    #    close the original dataset
        access_cm2.close()
        
        print(f"Calculated offsets of {model}")
    
print("Calculation complete.")
