"""Process ROMS grid files and add grid variables to output files."""

from typing import Literal

import numpy as np
import xarray as xr


def add_s_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """Return a new dataset with the s_rho and s_w coordinates added."""
    s_w = np.linspace(-1, 0, ds.s_w.size, endpoint=True)
    s_rho = s_w[:-1] + np.diff(s_w) / 2
    return ds.assign_coords(s_w=s_w, s_rho=s_rho)


def _validate_vtransform(Vtransform) -> int:
    """Return Vtransform as an int, raising if it is not 1 or 2."""
    value = int(Vtransform)
    if value not in (1, 2):
        raise ValueError(f"Vtransform must be 1 or 2, got {Vtransform!r}")
    return value


def get_vtransform(ds: xr.Dataset) -> int:
    """Return the vertical transformation used by ``ds``.

    Looks for a ``Vtransform`` variable (as written by :func:`add_grid_stretching` and
    by Rutgers ROMS), then a ``Vtransform`` global attribute, and otherwise defaults
    to 2, the only transformation used by UCLA ROMS.
    """
    if "Vtransform" in ds:
        return _validate_vtransform(ds["Vtransform"].item())
    return _validate_vtransform(ds.attrs.get("Vtransform", 2))


def add_grid_stretching(ds: xr.Dataset, Vtransform: Literal[1, 2] = 2) -> xr.Dataset:
    """Return a new dataset with the grid stretching moved from attrs to variables.

    ``Cs_r`` and ``Cs_w`` are removed from the global attributes of the returned
    dataset and added as variables on ``s_rho`` and ``s_w``, and a ``Vtransform``
    variable is added, which :func:`compute_z_rho` and :func:`compute_z_w` use to
    choose the transformation. The input dataset is not modified. Calling this again
    on its own output is a no-op apart from ``Vtransform``.

    Parameters
    ----------
    Vtransform: {1, 2}, optional
        ROMS vertical transformation (Default: 2, as used by UCLA ROMS). See
        :func:`compute_z_rho` for the formulas.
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
    """Depth of the s-levels ``s`` with stretching ``Cs`` for either transformation."""
    Vtransform = (
        get_vtransform(ds) if Vtransform is None else _validate_vtransform(Vtransform)
    )
    hc = ds.attrs["hc"]
    h = ds["h"]
    zeta = ds["zeta"]
    if Vtransform == 1:
        z0 = hc * s + (h - hc) * Cs
        z = z0 + zeta * (1 + z0 / h)
    else:
        z0 = (hc * s + h * Cs) / (hc + h)
        z = zeta + (zeta + h) * z0
    # same dimension order for both transformations, following ROMS output:
    # (time, s, eta, xi), with any other dimensions last
    leading = [d for d in zeta.dims if d not in h.dims]
    return z.transpose(*leading, *s.dims, *h.dims, ...)


def compute_z_rho(
    ds: xr.Dataset, Vtransform: Literal[1, 2] | None = None
) -> xr.DataArray:
    """Compute the depth of the rho-levels, z_rho [m].

    If ``z_rho`` is already in the dataset it is returned unchanged. Otherwise it is
    computed from ``s_rho``, ``Cs_r``, ``h``, ``zeta`` and the ``hc`` attribute using
    the ROMS vertical transformation

    * Vtransform = 1 (Song & Haidvogel 1994)::

          z0 = hc * s + (h - hc) * Cs
          z  = z0 + zeta * (1 + z0 / h)

    * Vtransform = 2 (Shchepetkin 2005; UCLA ROMS)::

          z0 = (hc * s + h * Cs) / (hc + h)
          z  = zeta + (zeta + h) * z0

    Parameters
    ----------
    Vtransform: {1, 2}, optional
        Transformation to use. By default it is taken from the dataset, see
        :func:`get_vtransform`.
    """
    if "z_rho" in ds:
        return ds["z_rho"]
    return _compute_z(ds, ds["s_rho"], ds["Cs_r"], Vtransform)


def compute_z_w(
    ds: xr.Dataset, Vtransform: Literal[1, 2] | None = None
) -> xr.DataArray:
    """Compute the depth of the w-levels, z_w [m].

    Same as :func:`compute_z_rho` but using ``s_w`` and ``Cs_w``.
    """
    if "z_w" in ds:
        return ds["z_w"]
    return _compute_z(ds, ds["s_w"], ds["Cs_w"], Vtransform)


def add_z_coordinates(
    ds: xr.Dataset, Vtransform: Literal[1, 2] | None = None
) -> xr.Dataset:
    """Return a new dataset with z_rho and z_w variables added.

    See :func:`compute_z_rho` for how ``Vtransform`` is chosen.
    """
    return ds.assign(
        z_rho=compute_z_rho(ds, Vtransform), z_w=compute_z_w(ds, Vtransform)
    )
