"""Dask-chunk-safe finite-difference and interpolation stencils for staggered grids.

These replace the xgcm.Grid diff/interp calls previously used in potential_vorticity.py.
xgcm 0.9.0 cannot apply its dask map_overlap stencil machinery to a chunked "inner" or
"outer" axis position at all (raises NotImplementedError) -- see xgcm/xgcm#518 and #522.

Where a stencil would need to extend past the edge of the domain -- interpolating an
inner/outer-positioned field back to center, or differencing a center field out to an
outer position -- the new boundary points are filled with NaN rather than extrapolated
or zero-filled: there isn't enough data to compute a value there.

Dask graphs: when the stencil dimension is a single chunk (the usual case for s, and
often for eta and xi) each stencil is one numpy call per block, with no padding, slicing
or rechunking in the graph. When that dimension is split into several chunks the
stencil needs neighbouring values across chunk boundaries and is built from xarray
operations, then rechunked to the input's chunk layout so the chunks stay aligned for
later operations. Either way the output keeps the input's dimension order, with the
stencil dimension renamed in place.
"""

from collections.abc import Callable
from functools import partial

import numpy as np
import xarray as xr


def _along(axis: int, ndim: int, index: slice) -> tuple:
    """Index tuple selecting ``index`` along one axis.

    Parameters
    ----------
    axis : int
        Axis to index.
    ndim : int
        Number of dimensions of the array.
    index : slice
        Selection along ``axis``.

    Returns
    -------
    tuple
        Index selecting everything on the other axes.
    """
    return (slice(None),) * axis + (index,) + (slice(None),) * (ndim - axis - 1)


def _np_diff(x: np.ndarray, axis: int) -> np.ndarray:
    """Adjacent differences, one point shorter.

    Parameters
    ----------
    x : numpy.ndarray
        Input block.
    axis : int
        Stencil axis.

    Returns
    -------
    numpy.ndarray
        ``x[k+1] - x[k]``.
    """
    return np.diff(x, axis=axis)


def _np_mean(x: np.ndarray, axis: int) -> np.ndarray:
    """Adjacent averages, one point shorter.

    Parameters
    ----------
    x : numpy.ndarray
        Input block.
    axis : int
        Stencil axis.

    Returns
    -------
    numpy.ndarray
        ``(x[k] + x[k+1]) / 2``.
    """
    lo = x[_along(axis, x.ndim, slice(None, -1))]
    hi = x[_along(axis, x.ndim, slice(1, None))]
    return 0.5 * (lo + hi)


def _np_nan_expand(x: np.ndarray, axis: int, reduce: Callable) -> np.ndarray:
    """Apply a one-shorter stencil and pad the result with NaN at both ends.

    Parameters
    ----------
    x : numpy.ndarray
        Input block.
    axis : int
        Stencil axis.
    reduce : callable
        Stencil ``f(x, axis)`` returning one point fewer along ``axis``.

    Returns
    -------
    numpy.ndarray
        One point longer than ``x`` along ``axis``: NaN at both ends and
        ``reduce(x, axis)`` in between.
    """
    shape = list(x.shape)
    shape[axis] += 1
    out = np.full(shape, np.nan, dtype=np.result_type(x.dtype, np.float64))
    out[_along(axis, x.ndim, slice(1, -1))] = reduce(x, axis)
    return out


def _xr_pad_nan(x: xr.DataArray, dim: str) -> xr.DataArray:
    """Pad one NaN at each end of a dimension.

    Parameters
    ----------
    x : xarray.DataArray
        Field to pad.
    dim : str
        Dimension to pad.

    Returns
    -------
    xarray.DataArray
        ``x`` two points longer along ``dim``.
    """
    return x.pad({dim: (1, 1)}, mode="constant", constant_values=np.nan)


def _xr_diff(x: xr.DataArray, dim: str) -> xr.DataArray:
    """Adjacent differences with xarray operations.

    Parameters
    ----------
    x : xarray.DataArray
        Field to operate on.
    dim : str
        Stencil dimension.

    Returns
    -------
    xarray.DataArray
        ``x[k+1] - x[k]`` along ``dim``.
    """
    return x.diff(dim)


def _xr_mean(x: xr.DataArray, dim: str) -> xr.DataArray:
    """Adjacent averages with xarray operations.

    Parameters
    ----------
    x : xarray.DataArray
        Field to operate on.
    dim : str
        Stencil dimension.

    Returns
    -------
    xarray.DataArray
        ``(x[k] + x[k+1]) / 2`` along ``dim``.
    """
    lo = x.isel({dim: slice(None, -1)})
    hi = x.isel({dim: slice(1, None)}).variable
    return 0.5 * (lo + hi)


def _xr_diff_expand(x: xr.DataArray, dim: str) -> xr.DataArray:
    """Adjacent differences with NaN ends, with xarray operations.

    Parameters
    ----------
    x : xarray.DataArray
        Field to operate on.
    dim : str
        Stencil dimension.

    Returns
    -------
    xarray.DataArray
        Differences one point longer than ``x`` along ``dim``.
    """
    return _xr_diff(_xr_pad_nan(x, dim), dim)


def _xr_mean_expand(x: xr.DataArray, dim: str) -> xr.DataArray:
    """Adjacent averages with NaN ends, with xarray operations.

    Parameters
    ----------
    x : xarray.DataArray
        Field to operate on.
    dim : str
        Stencil dimension.

    Returns
    -------
    xarray.DataArray
        Averages one point longer than ``x`` along ``dim``.
    """
    return _xr_mean(_xr_pad_nan(x, dim), dim)


def _relabel(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None
) -> xr.DataArray:
    """Rename a dimension and attach its real coordinate values, if any.

    Parameters
    ----------
    da : xarray.DataArray
        Field to relabel.
    dim : str
        Dimension to rename.
    new_dim : str
        New name for ``dim``.
    new_coord : xarray.DataArray or None
        Coordinate values to attach to ``new_dim``.

    Returns
    -------
    xarray.DataArray
        ``da`` with ``dim`` renamed to ``new_dim``.
    """
    da = da.rename({dim: new_dim})
    da = da.drop_vars(new_dim, errors="ignore")
    if new_coord is not None:
        da = da.assign_coords({new_dim: new_coord})
    return da


def _apply(
    da: xr.DataArray,
    dim: str,
    new_dim: str,
    new_coord: xr.DataArray | None,
    stencil: Callable,
    delta: int,
    xarray_fallback: Callable,
) -> xr.DataArray:
    """Apply a stencil along ``dim``, choosing the cheapest graph.

    Parameters
    ----------
    da : xarray.DataArray
        Field to operate on.
    dim : str
        Dimension to operate along.
    new_dim : str
        Name of the output dimension replacing ``dim``.
    new_coord : xarray.DataArray or None
        Coordinate values to attach to ``new_dim``.
    stencil : callable
        Numpy stencil ``f(x, axis)``.
    delta : int
        Change in length along ``dim`` (+1 or -1).
    xarray_fallback : callable
        Equivalent ``f(da, dim)`` built from xarray operations, used when
        ``dim`` is split into several dask chunks.

    Returns
    -------
    xarray.DataArray
        The stencil applied along ``dim``, relabelled to ``new_dim``.
    """
    # Coordinates along ``dim`` no longer line up with the output points.
    da = da.drop_vars([name for name, c in da.coords.items() if dim in c.dims])
    axis = da.get_axis_num(dim)
    chunks = da.chunks
    if chunks is not None and len(chunks[axis]) > 1:
        # Rechunk to the input layout (with the last chunk adjusted for the
        # length change) so later operations see aligned chunks.
        target = list(chunks[axis])
        target[-1] += delta
        out = xarray_fallback(da, dim).chunk({dim: tuple(target)})
    else:
        if chunks is None:
            data = stencil(da.data, axis)
        else:
            new_chunks = list(chunks)
            new_chunks[axis] = (da.shape[axis] + delta,)
            data = da.data.map_blocks(
                stencil,
                axis=axis,
                chunks=tuple(new_chunks),
                dtype=np.result_type(da.dtype, np.float64),
            )
        out = xr.DataArray(data, dims=da.dims, coords=da.coords, name=da.name)
    return _relabel(out, dim, new_dim, new_coord)


def diff_reduce(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Take the adjacent difference along a dimension, shortening it by one.

    Used for center -> inner (X/Y) and outer -> center (Z) differences:
    every output point is the difference of two real neighbors, so no
    boundary condition is needed.

    Parameters
    ----------
    da : xarray.DataArray
        Field to operate on.
    dim : str
        Dimension to operate along.
    new_dim : str
        Name of the output dimension replacing ``dim``.
    new_coord : xarray.DataArray, optional
        Coordinate values to attach to ``new_dim``. If None, ``new_dim`` has
        no coordinate.

    Returns
    -------
    xarray.DataArray
        ``da[k+1] - da[k]`` along ``new_dim``, one point shorter than ``dim``.
    """
    return _apply(da, dim, new_dim, new_coord, _np_diff, -1, _xr_diff)


def diff_expand_nan(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Take the adjacent difference along a dimension, lengthening it by one.

    Used for center -> outer (Z) differences. The two new boundary points
    each have only one real neighbor, so they are filled with NaN rather
    than extrapolated.

    Parameters
    ----------
    da : xarray.DataArray
        Field to operate on.
    dim : str
        Dimension to operate along.
    new_dim : str
        Name of the output dimension replacing ``dim``.
    new_coord : xarray.DataArray, optional
        Coordinate values to attach to ``new_dim``. If None, ``new_dim`` has
        no coordinate.

    Returns
    -------
    xarray.DataArray
        Differences along ``new_dim``, one point longer than ``dim``, NaN at
        both ends.
    """
    return _apply(
        da,
        dim,
        new_dim,
        new_coord,
        partial(_np_nan_expand, reduce=_np_diff),
        +1,
        _xr_diff_expand,
    )


def interp_reduce(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Average adjacent pairs along a dimension, shortening it by one.

    Used for outer -> center (Z) interpolation; no boundary condition
    is needed.

    Parameters
    ----------
    da : xarray.DataArray
        Field to operate on.
    dim : str
        Dimension to operate along.
    new_dim : str
        Name of the output dimension replacing ``dim``.
    new_coord : xarray.DataArray, optional
        Coordinate values to attach to ``new_dim``. If None, ``new_dim`` has
        no coordinate.

    Returns
    -------
    xarray.DataArray
        ``(da[k] + da[k+1]) / 2`` along ``new_dim``, one point shorter than
        ``dim``.
    """
    return _apply(da, dim, new_dim, new_coord, _np_mean, -1, _xr_mean)


def interp_expand_nan(
    da: xr.DataArray, dim: str, new_dim: str, new_coord: xr.DataArray | None = None
) -> xr.DataArray:
    """Average adjacent pairs along a dimension, lengthening it by one.

    Used for inner -> center (X/Y) interpolation. The two new boundary
    points each have only one real neighbor, so they are filled with NaN.

    Parameters
    ----------
    da : xarray.DataArray
        Field to operate on.
    dim : str
        Dimension to operate along.
    new_dim : str
        Name of the output dimension replacing ``dim``.
    new_coord : xarray.DataArray, optional
        Coordinate values to attach to ``new_dim``. If None, ``new_dim`` has
        no coordinate.

    Returns
    -------
    xarray.DataArray
        Averages along ``new_dim``, one point longer than ``dim``, NaN at
        both ends.
    """
    return _apply(
        da,
        dim,
        new_dim,
        new_coord,
        partial(_np_nan_expand, reduce=_np_mean),
        +1,
        _xr_mean_expand,
    )
