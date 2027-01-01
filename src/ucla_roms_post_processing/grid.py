"""Process ROMS grid files and add grid variables to output files."""

from typing import Literal

import numpy as np
import xarray as xr


def add_s_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """Return a new dataset with the s_rho and s_w coordinates added."""
    s_w = np.linspace(-1, 0, ds.s_w.size, endpoint=True)
    s_rho = s_w[:-1] + np.diff(s_w) / 2
    return ds.assign_coords(s_w=s_w, s_rho=s_rho)


def add_grid_stretching(ds: xr.Dataset, Vtransform: Literal[1, 2] = 2) -> xr.Dataset:
    """Return a new dataset with the grid stretching moved from attrs to variables.

    ``Cs_r`` and ``Cs_w`` are removed from the global attributes of the returned
    dataset and added as variables on ``s_rho`` and ``s_w``. The input dataset is not
    modified. Calling this again on its own output is a no-op apart from ``Vtransform``.
    """
    attrs = dict(ds.attrs)
    new_vars: dict = {"Vtransform": Vtransform}
    for name, dim in (("Cs_r", "s_rho"), ("Cs_w", "s_w")):
        if name in attrs:
            new_vars[name] = (dim, attrs.pop(name))
        elif name not in ds:
            raise KeyError(f"{name!r} not found in dataset attributes or variables")
    out = ds.assign(new_vars)
    out.attrs = attrs
    return out


def compute_z_rho(ds: xr.Dataset) -> xr.DataArray:
    """Compute z_rho from s-coordinates and grid stretching."""
    if "z_rho" in ds:
        return ds["z_rho"]
    hc = ds.attrs["hc"]
    S = (ds["s_rho"] * hc + ds["Cs_r"] * ds["h"]) / (hc + ds["h"])
    return ds["zeta"] + S * (ds["zeta"] + ds["h"])


def compute_z_w(ds: xr.Dataset) -> xr.DataArray:
    """Compute z_w from s-coordinates and grid stretching."""
    if "z_w" in ds:
        return ds["z_w"]
    hc = ds.attrs["hc"]
    S = (ds["s_w"] * hc + ds["Cs_w"] * ds["h"]) / (hc + ds["h"])
    return ds["zeta"] + S * (ds["zeta"] + ds["h"])


def add_z_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """Return a new dataset with z_rho and z_w variables added."""
    return ds.assign(z_rho=compute_z_rho(ds), z_w=compute_z_w(ds))
