"""Compute the potential vorticity from the velocity and density fields."""

import xarray as xr

from .grid import compute_z_w
from .stencils import diff_expand_nan, diff_reduce, interp_expand_nan, interp_reduce


def _compute_dv_dxi(ds: xr.Dataset) -> xr.DataArray:
    """Compute the derivative of v with respect to xi."""
    dv_dxi = diff_reduce(ds.v, "xi_rho", "xi_u")
    dv_dxi = interp_expand_nan(dv_dxi, "xi_u", "xi_rho")
    dv_dxi = interp_expand_nan(dv_dxi, "eta_v", "eta_rho")
    return dv_dxi


def _compute_du_deta(ds: xr.Dataset) -> xr.DataArray:
    """Compute the derivative of u with respect to eta."""
    du_deta = diff_reduce(ds.u, "eta_rho", "eta_v")
    du_deta = interp_expand_nan(du_deta, "eta_v", "eta_rho")
    du_deta = interp_expand_nan(du_deta, "xi_u", "xi_rho")
    return du_deta


def _compute_dv_dpi(ds: xr.Dataset) -> xr.DataArray:
    """Compute the derivative of v with respect to pi."""
    dv_dpi = diff_expand_nan(ds.v, "s_rho", "s_w", ds["s_w"])
    dv_dpi = interp_reduce(dv_dpi, "s_w", "s_rho", ds["s_rho"])
    dv_dpi = interp_expand_nan(dv_dpi, "eta_v", "eta_rho")
    return dv_dpi


def _compute_du_dpi(ds: xr.Dataset) -> xr.DataArray:
    """Compute the derivative of u with respect to pi."""
    du_dpi = diff_expand_nan(ds.u, "s_rho", "s_w", ds["s_w"])
    du_dpi = interp_reduce(du_dpi, "s_w", "s_rho", ds["s_rho"])
    du_dpi = interp_expand_nan(du_dpi, "xi_u", "xi_rho")
    return du_dpi


def _compute_dtracer_dxi(ds: xr.Dataset, tracer: str = "b") -> xr.DataArray:
    """Compute the derivative of a tracer with respect to xi."""
    dtracer_dxi = diff_reduce(ds[tracer], "xi_rho", "xi_u")
    return interp_expand_nan(dtracer_dxi, "xi_u", "xi_rho")


def _compute_dtracer_deta(ds: xr.Dataset, tracer: str = "b") -> xr.DataArray:
    """Compute the derivative of a tracer with respect to eta."""
    dtracer_deta = diff_reduce(ds[tracer], "eta_rho", "eta_v")
    return interp_expand_nan(dtracer_deta, "eta_v", "eta_rho")


def _compute_dtracer_dpi(ds: xr.Dataset, tracer: str = "b") -> xr.DataArray:
    """Compute the derivative of a tracer with respect to pi."""
    dtracer_dpi = diff_expand_nan(ds[tracer], "s_rho", "s_w", ds["s_w"])
    return interp_reduce(dtracer_dpi, "s_w", "s_rho", ds["s_rho"])


def _compute_dz(ds: xr.Dataset) -> xr.DataArray:
    """Compute the vertical grid spacing."""
    z = compute_z_w(ds)
    return diff_reduce(z, "s_w", "s_rho", ds["s_rho"])


def compute_potential_vorticity(
    ds: xr.Dataset,
    *,
    tracer: str = "b",
    dz: xr.DataArray | None = None,
    scaling: float = 1.0,
) -> xr.DataArray:
    """Compute the potential vorticity."""
    if dz is None:
        dz = _compute_dz(ds)

    # Start by constructing the vertical vorticity contribution
    dtracer_dpi = _compute_dtracer_dpi(ds, tracer)
    pv = ds["f"] * dtracer_dpi

    dv_dxi = _compute_dv_dxi(ds)
    pv += ds["pm"] * dv_dxi * dtracer_dpi

    du_deta = _compute_du_deta(ds)
    pv -= ds["pn"] * du_deta * dtracer_dpi

    # then add the baroclinic term from zonal shear and meridional tracer gradient
    du_dpi = _compute_du_dpi(ds)
    dtracer_deta = _compute_dtracer_deta(ds, tracer)
    pv += ds["pn"] * du_dpi * dtracer_deta

    # finally subtract the baroclinic term from meridional shear and zonal tracer gradient
    dv_dpi = _compute_dv_dpi(ds)
    dtracer_dxi = _compute_dtracer_dxi(ds, tracer)
    pv -= ds["pm"] * dv_dpi * dtracer_dxi

    # divide by vertical grid spacing to get potential vorticity
    return scaling * pv / dz


def add_potential_vorticity(
    ds: xr.Dataset,
    tracer: str = "b",
    dz: xr.DataArray | None = None,
    scaling: float = 1.0,
) -> xr.Dataset:
    """Add potential vorticity variable to the dataset."""
    ds["potential_vorticity"] = compute_potential_vorticity(
        ds,
        tracer=tracer,
        dz=dz,
        scaling=scaling,
    )
    return ds
