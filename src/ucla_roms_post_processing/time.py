"""Time coordinates of ROMS output."""

from typing import Literal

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


TIME_UNITS = ("s", "ms", "us", "ns")
"""numpy datetime units accepted by :func:`add_time_coordinate`.

These are the resolutions that pandas and xarray support for datetimes.
"""


def add_time_coordinate(
    ds: xr.Dataset,
    origin: np.datetime64 | str,
    units: Literal["s", "ms", "us", "ns"] = "ms",
) -> xr.Dataset:
    """Add a datetime coordinate computed from ``ocean_time``.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with an ``ocean_time`` dimension holding seconds since
        ``origin``. It must not already be decoded to datetimes by xarray.
    origin : numpy.datetime64 or str
        Model time origin, i.e. the date at which ``ocean_time`` is zero, as a
        ``numpy.datetime64`` or a string it accepts such as ``"2000-01-01"``.
    units : {"s", "ms", "us", "ns"}, default "ms"
        numpy datetime unit of the result. Times are rounded to the nearest
        multiple of this unit.

    Returns
    -------
    xarray.Dataset
        A new dataset with a ``time`` coordinate of ``datetime64[units]``
        values along ``ocean_time``. Missing (NaN) times become ``NaT``. The
        input is not modified.

    Raises
    ------
    ValueError
        If ``units`` is not one of the accepted units, or ``origin`` is not a
        whole number of ``units``.

    Notes
    -----
    ``ocean_time`` is a floating-point number of seconds. UCLA ROMS computes
    it from the step count, ``start_time + dt * n``, in double precision. A
    time that is a whole number of seconds almost always comes out exactly,
    but one with a fractional part usually has no exact binary
    representation. For example, after three 1.2 s steps the stored value is
    3.5999999999999996 s rather than 3.6 s. Truncating that to a datetime
    gives 00:00:03.599999999, so selecting, plotting or merging on the exact
    time would miss it. The times are therefore rounded rather than
    truncated, to a unit coarse enough to absorb the floating-point error but
    fine enough to keep every real output time.

    Milliseconds is the default. The error in ``ocean_time`` is a few units
    in the last place of a double, under 1e-6 s even a century into a run,
    which is far below half a millisecond. No model writes output more often
    than every millisecond. Nanoseconds would keep the raw error, and seconds
    would shift output at fractional-second times (e.g. every 7.5 s).
    ``datetime64[ms]`` also covers far more than any model run, whereas
    ``datetime64[ns]`` only spans the years 1678 to 2262.
    """
    if units not in TIME_UNITS:
        raise ValueError(f"units must be one of {TIME_UNITS}, got {units!r}")
    origin = np.datetime64(origin)
    if np.datetime64(origin, units) != origin:
        raise ValueError(f"origin {origin} is not a whole number of {units!r}")

    seconds = np.asarray(ds["ocean_time"].values, dtype=np.float64)
    per_second = np.timedelta64(1, "s") / np.timedelta64(1, units)
    counts = np.rint(seconds * per_second)
    missing = np.isnan(counts)
    offsets = np.where(missing, 0, counts).astype(np.int64)
    offsets = offsets.astype(f"timedelta64[{units}]")
    offsets[missing] = np.timedelta64("NaT", units)
    time = np.datetime64(origin, units) + offsets
    return ds.assign_coords(time=("ocean_time", time))
