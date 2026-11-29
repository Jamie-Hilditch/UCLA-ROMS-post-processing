"""Dask-chunk-safe finite-difference and interpolation stencils for staggered grids.

These replace the xgcm.Grid diff/interp calls previously used in potential_vorticity.py.
xgcm 0.9.0 cannot apply its dask map_overlap stencil machinery to a chunked "inner" or
"outer" axis position at all (raises NotImplementedError) -- see xgcm/xgcm#518 and #522.
The operations below are plain xarray/dask array ops (diff, pad, slicing) which dask
handles natively across chunk boundaries, with no special overlap machinery required.

Where a stencil would need to extend past the edge of the domain -- interpolating an
inner/outer-positioned field back to center, or differencing a center field out to an
outer position -- the new boundary points are filled with NaN rather than extrapolated
or zero-filled: there isn't enough data to compute a value there.
"""

import numpy as np
import xarray as xr


def _relabel(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None
) -> xr.DataArray:
    """Rename a dimension and attach its real coordinate values, if any."""
    da = da.rename({dim: new_dim})
    da = da.drop_vars(new_dim, errors="ignore")
    if new_coord is not None:
        da = da.assign_coords({new_dim: new_coord})
    return da


def diff_reduce(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Adjacent difference along `dim`, reducing its length by one.

    Used for center -> inner (X/Y) and outer -> center (Z) differences: every
    output point is the difference of two real neighbors, so no boundary
    condition is needed.
    """
    diffed = da.diff(dim)
    return _relabel(diffed, dim, new_dim, new_coord)


def diff_expand_nan(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Adjacent difference along `dim`, expanding its length by one.

    Used for center -> outer (Z) differences. The two new boundary points each
    have only one real neighbor, so they are filled with NaN rather than
    extrapolated.
    """
    padded = da.pad({dim: (1, 1)}, mode="constant", constant_values=np.nan)
    diffed = padded.diff(dim)
    return _relabel(diffed, dim, new_dim, new_coord)


def interp_reduce(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Average of adjacent pairs along `dim`, reducing its length by one.

    Used for outer -> center (Z) interpolation; no boundary condition needed.
    """
    lo = da.isel({dim: slice(None, -1)})
    hi = da.isel({dim: slice(1, None)}).variable
    averaged = 0.5 * (lo + hi)
    return _relabel(averaged, dim, new_dim, new_coord)


def interp_expand_nan(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Average of adjacent pairs along `dim`, expanding its length by one.

    Used for inner -> center (X/Y) interpolation. The two new boundary points
    each have only one real neighbor, so they are filled with NaN.
    """
    padded = da.pad({dim: (1, 1)}, mode="constant", constant_values=np.nan)
    lo = padded.isel({dim: slice(None, -1)})
    hi = padded.isel({dim: slice(1, None)}).variable
    averaged = 0.5 * (lo + hi)
    return _relabel(averaged, dim, new_dim, new_coord)
