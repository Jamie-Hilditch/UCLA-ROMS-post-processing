"""Vertical grid of ROMS output: s-coordinates, stretching and level heights.

Heights z are positive upwards, measured from the resting sea level z = 0.
The water column extends from the bottom at z = -h to the free surface at
z = zeta.
"""

from typing import Literal

import numpy as np
import xarray as xr

from ._dims import to_roms_order


def add_s_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """Add the s-coordinate values as coordinates.

    ROMS s-levels are evenly spaced in s on [-1, 0]: w-levels at the cell
    interfaces and rho-levels at the midpoints between them.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with an ``s_w`` dimension of length N + 1.

    Returns
    -------
    xarray.Dataset
        A new dataset with ``s_w`` (N + 1 values) and ``s_rho`` (N values)
        coordinates. The input is not modified.
    """
    s_w = np.linspace(-1, 0, ds.s_w.size, endpoint=True)
    s_rho = s_w[:-1] + np.diff(s_w) / 2
    return ds.assign_coords(s_w=s_w, s_rho=s_rho)


def _validate_vtransform(Vtransform) -> int:
    """Check a Vtransform value.

    Parameters
    ----------
    Vtransform : int-like
        Candidate value.

    Returns
    -------
    int
        ``Vtransform`` as an int.

    Raises
    ------
    ValueError
        If ``Vtransform`` is not 1 or 2.
    """
    value = int(Vtransform)
    if value not in (1, 2):
        raise ValueError(f"Vtransform must be 1 or 2, got {Vtransform!r}")
    return value


def get_vtransform(ds: xr.Dataset) -> int:
    """Determine the ROMS vertical transformation used by a dataset.

    Looks for a ``Vtransform`` variable (as written by
    :func:`add_grid_stretching` and by Rutgers ROMS), then a ``Vtransform``
    global attribute, and otherwise defaults to 2, the only transformation used
    by UCLA ROMS.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output.

    Returns
    -------
    int
        The vertical transformation, 1 or 2.

    Raises
    ------
    ValueError
        If the dataset specifies a value other than 1 or 2.
    """
    if "Vtransform" in ds:
        return _validate_vtransform(ds["Vtransform"].item())
    return _validate_vtransform(ds.attrs.get("Vtransform", 2))


def add_grid_stretching(ds: xr.Dataset, Vtransform: Literal[1, 2] = 2) -> xr.Dataset:
    """Move the vertical stretching from global attributes to variables.

    UCLA ROMS stores the stretching curves ``Cs_r`` and ``Cs_w`` as global
    attributes. This adds them as variables on ``s_rho`` and ``s_w``, removes
    them from the attributes of the returned dataset, and records the vertical
    transformation in a ``Vtransform`` variable, which :func:`compute_z_rho` and
    :func:`compute_z_w` use. Calling this again on its own output is a no-op
    apart from ``Vtransform``.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``Cs_r`` and ``Cs_w`` as global attributes or
        variables, and ``s_rho`` and ``s_w`` dimensions.
    Vtransform : {1, 2}, default 2
        ROMS vertical transformation. 2 is the only one used by UCLA ROMS. See
        :func:`compute_z_rho` for the formulas.

    Returns
    -------
    xarray.Dataset
        A new dataset with ``Cs_r``, ``Cs_w`` and ``Vtransform`` variables. The
        input is not modified.

    Raises
    ------
    KeyError
        If ``Cs_r`` or ``Cs_w`` is in neither the attributes nor the variables.
    ValueError
        If ``Vtransform`` is not 1 or 2.
    """
    attrs = dict(ds.attrs)
    new_vars: dict = {"Vtransform": _validate_vtransform(Vtransform)}
    for name, dim in (("Cs_r", "s_rho"), ("Cs_w", "s_w")):
        if name in attrs:
            new_vars[name] = (dim, attrs.pop(name))
        elif name not in ds:
            raise KeyError(f"{name!r} not found in dataset attributes or variables")
    out = ds.assign(new_vars)
    out.attrs = attrs
    return out


def _compute_z(
    ds: xr.Dataset, s: xr.DataArray, Cs: xr.DataArray, Vtransform: int | None
) -> xr.DataArray:
    """Compute the height z of a set of s-levels for either transformation.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``h``, ``zeta`` and the ``hc`` attribute.
    s : xarray.DataArray
        The s-coordinate of the levels (``s_rho`` or ``s_w``).
    Cs : xarray.DataArray
        Stretching curve of the levels (``Cs_r`` or ``Cs_w``).
    Vtransform : {1, 2} or None
        Transformation to use; if None it is taken from ``ds``.

    Returns
    -------
    xarray.DataArray
        Height z [m], positive upwards from the resting sea level, with
        dimensions ordered (time, s, eta, xi) as in ROMS output.

    Raises
    ------
    ValueError
        If ``zeta`` does not end with the horizontal dimensions of ``h``.
    """
    Vtransform = (
        get_vtransform(ds) if Vtransform is None else _validate_vtransform(Vtransform)
    )
    hc = ds.attrs["hc"]
    h = to_roms_order(ds["h"])
    zeta = to_roms_order(ds["zeta"])
    leading = zeta.dims[: zeta.ndim - h.ndim]
    if zeta.dims[len(leading) :] != h.dims:
        raise ValueError(
            f"zeta {zeta.dims} and h {h.dims} have different horizontal dimensions"
        )

    # No input has both the time and the s dimension, so xarray would have to
    # transpose to produce (time, s, eta, xi). Broadcast numpy-style instead:
    # the s-profiles get trailing singleton axes and zeta a singleton s axis,
    # so the result comes out in ROMS order with no transpose in the graph.
    column = (slice(None),) + (None,) * h.ndim
    s_ = s.data[column]
    Cs_ = Cs.transpose(*s.dims).data[column]
    h_ = h.data
    zeta_ = zeta.data[(slice(None),) * len(leading) + (None, ...)]
    if Vtransform == 1:
        z0 = hc * s_ + (h_ - hc) * Cs_
        z = z0 + zeta_ * (1 + z0 / h_)
    else:
        z0 = (hc * s_ + h_ * Cs_) / (hc + h_)
        z = zeta_ + (zeta_ + h_) * z0

    dims = (*leading, *s.dims, *h.dims)
    coords = {}
    for source in (zeta, h, s):
        for name, coord in source.coords.items():
            if set(coord.dims) <= set(dims):
                coords.setdefault(name, coord.variable)
    return xr.DataArray(z, dims=dims, coords=coords)


def compute_z_rho(
    ds: xr.Dataset, Vtransform: Literal[1, 2] | None = None
) -> xr.DataArray:
    """Compute the height z of the rho-levels.

    If ``z_rho`` is already in the dataset it is returned, in ROMS dimension
    order. Otherwise
    it is computed with the ROMS vertical transformation:

    * Vtransform = 1 (Song & Haidvogel 1994)::

          z0 = hc * s + (h - hc) * Cs
          z  = z0 + zeta * (1 + z0 / h)

    * Vtransform = 2 (Shchepetkin 2005; UCLA ROMS)::

          z0 = (hc * s + h * Cs) / (hc + h)
          z  = zeta + (zeta + h) * z0

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``s_rho``, ``Cs_r``, ``h``, ``zeta`` and the ``hc``
        attribute (see :func:`add_s_coordinates` and
        :func:`add_grid_stretching`), or an existing ``z_rho``.
    Vtransform : {1, 2}, optional
        Transformation to use. By default it is taken from the dataset, see
        :func:`get_vtransform`.

    Returns
    -------
    xarray.DataArray
        Height z of the rho-levels [m], positive upwards from the resting
        sea level z = 0, lying between -h and zeta, with dimensions
        (time, s_rho, eta_rho, xi_rho).
    """
    if "z_rho" in ds:
        return to_roms_order(ds["z_rho"])
    return _compute_z(ds, ds["s_rho"], ds["Cs_r"], Vtransform)


def compute_z_w(
    ds: xr.Dataset, Vtransform: Literal[1, 2] | None = None
) -> xr.DataArray:
    """Compute the height z of the w-levels.

    If ``z_w`` is already in the dataset it is returned, in ROMS dimension
    order. Otherwise it
    is computed as in :func:`compute_z_rho`, using ``s_w`` and ``Cs_w``.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``s_w``, ``Cs_w``, ``h``, ``zeta`` and the ``hc``
        attribute, or an existing ``z_w``.
    Vtransform : {1, 2}, optional
        Transformation to use. By default it is taken from the dataset, see
        :func:`get_vtransform`.

    Returns
    -------
    xarray.DataArray
        Height z of the w-levels [m], positive upwards from the resting sea
        level z = 0, running from -h at the bottom to zeta at the free
        surface, with dimensions (time, s_w, eta_rho, xi_rho).
    """
    if "z_w" in ds:
        return to_roms_order(ds["z_w"])
    return _compute_z(ds, ds["s_w"], ds["Cs_w"], Vtransform)


def add_z_coordinates(
    ds: xr.Dataset, Vtransform: Literal[1, 2] | None = None
) -> xr.Dataset:
    """Add the heights z of the rho- and w-levels.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with the variables needed by :func:`compute_z_rho` and
        :func:`compute_z_w`.
    Vtransform : {1, 2}, optional
        Transformation to use. By default it is taken from the dataset, see
        :func:`get_vtransform`.

    Returns
    -------
    xarray.Dataset
        A new dataset with ``z_rho`` and ``z_w`` variables. The input is not
        modified.
    """
    return ds.assign(
        z_rho=compute_z_rho(ds, Vtransform), z_w=compute_z_w(ds, Vtransform)
    )
