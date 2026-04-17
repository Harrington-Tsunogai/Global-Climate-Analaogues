import xarray as xr
import numpy as np
import os

# Create directories if they do not exist
os.makedirs('data/ensemble', exist_ok=True)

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

# Path to the directory where the NetCDF files are stored
data_dir = "data/corrected/"

# Loop through each scenario
for scenario in scenarios:
    print(f"Processing scenario: {scenario}")

    # Loop through each periods
    for period in periods:

        # Initialize lists to store the data arrays for each variable across models
        tasmax_list = []
        tasmin_list = []
        pr_list = []

        # Load data for each model and append to the respective list
        for model in models:
            file_path = os.path.join(data_dir, f"{model}_{scenario}_{period}.nc")
            ds = xr.open_dataset(file_path)
            
            # Append data for each variable
            tasmax_list.append(ds['tasmax'])
            tasmin_list.append(ds['tasmin'])
            pr_list.append(ds['pr'])

        # Stack along a new dimension (model) to combine the data
        tasmax_combined = xr.concat(tasmax_list, dim='model')
        tasmin_combined = xr.concat(tasmin_list, dim='model')
        pr_combined = xr.concat(pr_list, dim='model')

        # Compute the ensemble mean (average) and standard deviation for each variable
        tasmax_mean = tasmax_combined.mean(dim='model')
        tasmax_std = tasmax_combined.std(dim='model', ddof=0)  # Set ddof=0 to avoid degrees of freedom warnings

        tasmin_mean = tasmin_combined.mean(dim='model')
        tasmin_std = tasmin_combined.std(dim='model', ddof=0)  # Set ddof=0

        # Apply cube root to precipitation data before calculating the mean and std
    #  pr_combined = np.cbrt(pr_combined)
    #    pr_combined = np.sqrt(pr_combined)
        pr_mean = pr_combined.mean(dim='model')
        pr_std = pr_combined.std(dim='model', ddof=0)  # Set ddof=0

        # Create a new Xarray Dataset to store all results
        result_dataset = xr.Dataset(
            {
                'tasmax': tasmax_mean,
                'tasmax_std' : tasmax_std,
                'tasmin' : tasmin_mean,
                'tasmin_std' : tasmin_std,
                'pr' : pr_mean,
                'pr_std' : pr_std
            },
            coords={
                'month': tasmax_combined['month'],
                'lat': tasmax_combined['lat'],
                'lon': tasmax_combined['lon']
            }
        )

        # Save the results into new NetCDF files
        result_dataset.to_netcdf(f'data/ensemble/ensemble_{scenario}_{period}.nc')

print("Ensemble mean and standard deviation computed and saved.")
