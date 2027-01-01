"""Time coordinates of ROMS output."""

import numpy as np
import xarray as xr


def make_ocean_time_dim(ds: xr.Dataset) -> xr.Dataset:
    """Make ``ocean_time`` the time dimension.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with a ``time`` dimension and an ``ocean_time`` variable
        along it.

    Returns
    -------
    xarray.Dataset
        A new dataset with ``ocean_time`` as the dimension in place of
        ``time``.
    """
    return ds.swap_dims(time="ocean_time")


def add_time_coordinate(ds: xr.Dataset, origin: np.datetime64) -> xr.Dataset:
    """Add a datetime coordinate computed from ``ocean_time``.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with an ``ocean_time`` dimension holding seconds since
        ``origin``. It must not already be decoded to datetimes by xarray.
    origin : numpy.datetime64
        Model time origin, i.e. the date at which ``ocean_time`` is zero.

    Returns
    -------
    xarray.Dataset
        A new dataset with a ``time`` coordinate of ``datetime64[ns]`` values
        along ``ocean_time``.
    """
    nanoseconds = ds["ocean_time"].values * 1e9
    time_since_origin = nanoseconds.astype("int64").astype("timedelta64[ns]")
    time = origin + time_since_origin
    time = xr.DataArray(data=time, dims="ocean_time")
    return ds.assign_coords(time=time)
