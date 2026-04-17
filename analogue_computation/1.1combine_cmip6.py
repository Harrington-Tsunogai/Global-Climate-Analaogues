import xarray as xr
import numpy as np
import os
import glob

# List of variables to include
variables = ['pr', 'tasmax', 'tasmin']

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

# List of SSP scenarios to process
scenarios = [
#    'ssp126', 
#    'ssp245', 
    'ssp370', 
#    'ssp585'
]

# Base directory containing the NetCDF files
base_dir = '../data/cmip6'
base_dir2 = 'data/combined'

# Create directories if they do not exist
os.makedirs(base_dir2, exist_ok=True)

# Loop through each scenario
for scenario in scenarios:
    print(f"Processing scenario: {scenario}")
    
    # Loop through each model
    for model in models:
        print(f"  Processing model: {model}")
        
        # Initialize an empty list to hold datasets for the current model
        datasets = []

        # Loop through each variable
        for variable in variables:
            # Define the base path for the current model
            base_path = os.path.join(base_dir, model)
            
            # Search for the historical and scenario files matching the pattern
            historical_pattern = os.path.join(base_path, f"{variable}_Amon_{model}_historical_*.nc")
            scenario_pattern = os.path.join(base_path, f"{variable}_Amon_{model}_{scenario}_*.nc")
            
            # Use glob to find files matching the pattern
            historical_files = glob.glob(historical_pattern)
            scenario_files = glob.glob(scenario_pattern)
            
            # Check if the files exist before attempting to open them
            if not historical_files:
                print(f"    Warning: No historical file found for pattern {historical_pattern}")
                continue
            if not scenario_files:
                print(f"    Warning: No {scenario} file found for pattern {scenario_pattern}")
                continue
            
            # Use the first matching file
            historical_file = historical_files[0]
            scenario_file = scenario_files[0]

            # Open the datasets
            ds_historical = xr.open_dataset(historical_file)
            ds_scenario = xr.open_dataset(scenario_file)
            
            ds_historical = ds_historical.sel(time=slice('1995-01', '2014-12'))
            

            keep_vars = ['time', 'lat', 'lon', variable]
            
            # Select only the specified variables and dimensions
            ds_historical_selected = ds_historical[keep_vars]
            ds_scenario_selected = ds_scenario[keep_vars]
            
            
            # Create a 'year_month' coordinate using .strftime('%Y-%m')
            year_month_historical = ds_historical_selected['time'].dt.strftime('%Y-%m').values
            year_month_scenario = ds_scenario_selected['time'].dt.strftime('%Y-%m').values
            
            # Drop the 'time' dimension and concatenate along 'year_month'
            ds_historical_selected = ds_historical_selected.drop_vars('time')
            ds_scenario_selected = ds_scenario_selected.drop_vars('time')
            
            # Extract data and concatenate manually
            combined_data_array = np.concatenate([ds_historical_selected[variable].values, ds_scenario_selected[variable].values], axis=0)
            combined_year_month = np.concatenate([year_month_historical, year_month_scenario], axis=0)
            combined_lat = ds_historical_selected['lat'].values
            combined_lon = ds_historical_selected['lon'].values
            
            # Create a new Dataset manually combining the data arrays and coordinates
            combined_data = xr.Dataset(
                {
                    variable: (('year_month', 'lat', 'lon'), combined_data_array)
                },
                coords={
                    'year_month': combined_year_month,
                    'lat': combined_lat,
                    'lon': combined_lon
                }
            )
            
            # Append the combined dataset to the list
            datasets.append(combined_data)
            
            # Close individual datasets to free up resources
            ds_historical.close()
            ds_scenario.close()
        
        if datasets:
            # Merge all datasets into one, along their non-overlapping variables
            ds_merged = xr.merge(datasets)
            
            # Save the merged dataset to a new NetCDF file, including the scenario name in the filename
            output_file = os.path.join(base_dir2, f"{model}_{scenario}_1993-2100.nc")
            ds_merged.to_netcdf(output_file)
            
            # Close the merged dataset to free up resources
            ds_merged.close()
            
            print(f"    All variables combined and saved for model {model} in: {output_file}")
        else:
            print(f"    No datasets were processed for model {model}.")

