import xarray as xr
import numpy as np

# Define file paths
tn_file_path = '../data/era5/tn_ERA5_mon_194001-202412_v02.nc'
tx_file_path = '../data/era5/tx_ERA5_mon_194001-202412_v02.nc'
pr_file_path = '../data/era5/r_ERA5_mon_194001-202412_v02.nc'

# Load the NetCDF files
ds_tn = xr.open_dataset(tn_file_path, engine='netcdf4')
ds_tx = xr.open_dataset(tx_file_path, engine='netcdf4')
ds_pr = xr.open_dataset(pr_file_path, engine='netcdf4')

# Function to replace all fill, missing values, and NaN with 1e+20
def replace_fill_and_missing_values(ds, new_fill_value=1e+20):
    for var in ds.variables:
        if ds[var].dtype.kind in 'f':  # Apply only to float variables
            # Get all fill values in the variable
            fill_values = set()
            if '_FillValue' in ds[var].attrs:
                fill_values.add(ds[var].attrs['_FillValue'])
            if 'missing_value' in ds[var].attrs:
                fill_values.add(ds[var].attrs['missing_value'])
            
            # Replace all defined fill values with the new fill value
            for fv in fill_values:
                ds[var] = ds[var].where(ds[var] != fv, new_fill_value)
            
            # Ensure all NaNs are replaced with the new fill value
            ds[var] = ds[var].fillna(new_fill_value)
            
            # Set the new fill value in the attributes
            ds[var].attrs['_FillValue'] = new_fill_value
            ds[var].attrs['missing_value'] = new_fill_value

    return ds

# Subset data to the time range 1995-2024
ds_tn = ds_tn.sel(time=slice('1995-01-01', '2024-12-31'))
ds_tx = ds_tx.sel(time=slice('1995-01-01', '2024-12-31'))
ds_pr = ds_pr.sel(time=slice('1995-01-01', '2024-12-31'))

# Replace fill and missing values for both datasets
ds_tn = replace_fill_and_missing_values(ds_tn)
ds_tx = replace_fill_and_missing_values(ds_tx)
ds_pr = replace_fill_and_missing_values(ds_pr)

# Extract year and month from the time variable and add them as new coordinates
ds_tn = ds_tn.assign_coords(year=("time", ds_tn['time'].dt.year.values))
ds_tn = ds_tn.assign_coords(month=("time", ds_tn['time'].dt.month.values))
ds_tx = ds_tx.assign_coords(year=("time", ds_tx['time'].dt.year.values))
ds_tx = ds_tx.assign_coords(month=("time", ds_tx['time'].dt.month.values))
ds_pr = ds_pr.assign_coords(year=("time", ds_pr['time'].dt.year.values))
ds_pr = ds_pr.assign_coords(month=("time", ds_pr['time'].dt.month.values))

# Create a combined 'year_month' coordinate
ds_tn = ds_tn.assign_coords(year_month=("time", ds_tn['time'].dt.strftime('%Y-%m').values))
ds_tx = ds_tx.assign_coords(year_month=("time", ds_tx['time'].dt.strftime('%Y-%m').values))
ds_pr = ds_pr.assign_coords(year_month=("time", ds_pr['time'].dt.strftime('%Y-%m').values))

# Drop the 'time' dimension and group by 'year_month'
ds_tn = ds_tn.drop_vars('time').groupby('year_month').mean()
ds_tx = ds_tx.drop_vars('time').groupby('year_month').mean()
ds_pr = ds_pr.drop_vars('time').groupby('year_month').mean()

# Align the datasets on the new dimensions
ds_tn, ds_tx, ds_pr = xr.align(ds_tn, ds_tx, ds_pr, join='inner')

# Combine the datasets along the 'year' and 'month' dimensions
ds_combined = xr.Dataset({
    'tasmin': ds_tn['tn'],
    'tasmax': ds_tx['tx'],
    'pr': ds_pr['r']
})

# Close individual datasets to free up resources
ds_tn.close()
ds_tx.close()
ds_pr.close()

# Save the combined dataset to a new NetCDF file
output_file_path = 'data/combined/ERA5_1995-2024.nc'
ds_combined.to_netcdf(output_file_path)

print(f"Combined NetCDF file saved to {output_file_path}")
