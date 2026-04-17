import xarray as xr
import numpy as np
import os

# Create directories if they do not exist
os.makedirs('data/ensemble', exist_ok=True)

# List of scenarios to process
scenarios = [
             'ssp126', 
             'ssp245', 
             'ssp585'
]

# Initialize variables to accumulate standard deviations
tasmax_std_accum = None
tasmin_std_accum = None
pr_std_accum = None

# Loop through each scenario
for scenario in scenarios:
    print(f"Processing scenario: {scenario}")

    # Load the NetCDF data files for both periods
    file_2041_2070 = f'data/ensemble/ensemble_{scenario}_2041.2070.nc'
    file_2071_2100 = f'data/ensemble/ensemble_{scenario}_2071.2100.nc'

    # Open the datasets using xarray
    ds_2041_2070 = xr.open_dataset(file_2041_2070)
    ds_2071_2100 = xr.open_dataset(file_2071_2100)

    # Extract the standard deviation variables (tasmax_std, tasmin_std, pr_std) for both periods
    tasmax_std_2041_2070 = ds_2041_2070['tasmax_std']
    tasmin_std_2041_2070 = ds_2041_2070['tasmin_std']
    pr_std_2041_2070 = ds_2041_2070['pr_std']

    tasmax_std_2071_2100 = ds_2071_2100['tasmax_std']
    tasmin_std_2071_2100 = ds_2071_2100['tasmin_std']
    pr_std_2071_2100 = ds_2071_2100['pr_std']

    # Calculate the average of standard deviations for each variable across both periods
    tasmax_std = (tasmax_std_2041_2070 + tasmax_std_2071_2100) / 2
    tasmin_std = (tasmin_std_2041_2070 + tasmin_std_2071_2100) / 2
    pr_std = (pr_std_2041_2070 + pr_std_2071_2100) / 2

    # Accumulate the standard deviations across scenarios
    if tasmax_std_accum is None:
        tasmax_std_accum = tasmax_std
        tasmin_std_accum = tasmin_std
        pr_std_accum = pr_std
    else:
        tasmax_std_accum += tasmax_std
        tasmin_std_accum += tasmin_std
        pr_std_accum += pr_std

# After processing all scenarios, compute the average across scenarios
num_scenarios = len(scenarios)
tasmax_std_avg = tasmax_std_accum / num_scenarios
tasmin_std_avg = tasmin_std_accum / num_scenarios
pr_std_avg = pr_std_accum / num_scenarios

# Create a new xarray dataset to store the averaged standard deviations across all scenarios
ds_avg_std = xr.Dataset({
    'tasmax_std': tasmax_std_avg,
    'tasmin_std': tasmin_std_avg,
    'pr_std': pr_std_avg
})

# Save the new dataset to a NetCDF file
output_file = 'data/ensemble/std.nc'
ds_avg_std.to_netcdf(output_file)

print(f"Averaged standard deviations across all scenarios saved to {output_file}")
