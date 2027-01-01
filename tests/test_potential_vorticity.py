"""Analytic tests for the potential vorticity calculation on synthetic ROMS grids."""

import numpy as np
import pytest
import xarray as xr

from ucla_roms_post_processing import (
    add_buoyancy,
    add_potential_vorticity,
    compute_potential_vorticity,
    compute_z_rho,
)
from ucla_roms_post_processing.potential_vorticity import _compute_relative_vorticity
from ucla_roms_post_processing.stencils import diff_reduce, interp_expand_nan

F = 1e-4
N2 = 1e-5


def _stretching(sc: np.ndarray, theta_s: float, theta_b: float) -> np.ndarray:
    """UCLA ROMS vertical stretching function."""
    cs = (1 - np.cosh(theta_s * sc)) / (np.cosh(theta_s) - 1)
    return (np.exp(theta_b * cs) - 1) / (1 - np.exp(-theta_b))


def make_grid(
    pm: np.ndarray,
    pn: np.ndarray,
    *,
    n_levels: int = 20,
    theta_s: float = 7.0,
    theta_b: float = 4.0,
    h: float = 1000.0,
    hc: float = 100.0,
) -> xr.Dataset:
    """Flat-bottomed grid with constant f and the given horizontal metrics."""
    s_w = np.linspace(-1, 0, n_levels + 1)
    s_rho = s_w[:-1] + np.diff(s_w) / 2
    hdims = ("eta_rho", "xi_rho")
    return xr.Dataset(
        {
            "pm": (hdims, pm),
            "pn": (hdims, pn),
            "h": (hdims, np.full(pm.shape, h)),
            "zeta": (hdims, np.zeros(pm.shape)),
            "f": (hdims, np.full(pm.shape, F)),
            "Cs_r": ("s_rho", _stretching(s_rho, theta_s, theta_b)),
            "Cs_w": ("s_w", _stretching(s_w, theta_s, theta_b)),
        },
        coords={"s_rho": s_rho, "s_w": s_w},
        attrs={"hc": hc},
    )


def uniform_grid(neta: int = 8, nxi: int = 9, dx: float = 1e3, dy: float = 1.5e3):
    return make_grid(np.full((neta, nxi), 1 / dx), np.full((neta, nxi), 1 / dy))


def ones(ds: xr.Dataset, *dims: str) -> xr.DataArray:
    """Array of ones on the given horizontal dims (xi_u / eta_v are one shorter)."""
    sizes = {
        "eta_rho": ds.sizes["eta_rho"],
        "xi_rho": ds.sizes["xi_rho"],
        "eta_v": ds.sizes["eta_rho"] - 1,
        "xi_u": ds.sizes["xi_rho"] - 1,
    }
    return xr.DataArray(np.ones([sizes[d] for d in dims]), dims=dims)


def z_column(ds: xr.Dataset) -> xr.DataArray:
    """z_rho profile; the same everywhere because the bottom is flat."""
    return compute_z_rho(ds).isel(eta_rho=0, xi_rho=0, drop=True)


def interior(da: xr.DataArray) -> np.ndarray:
    values = np.asarray(da).ravel()
    finite = values[np.isfinite(values)]
    assert finite.size > 0
    return finite


def _old_relative_vorticity(ds: xr.Dataset) -> xr.DataArray:
    """Previous implementation: pm * dv/dxi - pn * du/deta, no metric terms."""
    dv_dxi = diff_reduce(ds.v, "xi_rho", "xi_u")
    dv_dxi = interp_expand_nan(
        interp_expand_nan(dv_dxi, "xi_u", "xi_rho"), "eta_v", "eta_rho"
    )
    du_deta = diff_reduce(ds.u, "eta_rho", "eta_v")
    du_deta = interp_expand_nan(
        interp_expand_nan(du_deta, "eta_v", "eta_rho"), "xi_u", "xi_rho"
    )
    return ds.pm * dv_dxi - ds.pn * du_deta


def at_rest_stratified(ds: xr.Dataset) -> xr.Dataset:
    z = z_column(ds)
    return ds.assign(
        buoyancy=N2 * z * ones(ds, "eta_rho", "xi_rho"),
        u=0 * z * ones(ds, "eta_rho", "xi_u"),
        v=0 * z * ones(ds, "eta_v", "xi_rho"),
    )


def test_linear_stratification_exact_on_stretched_grid():
    ds = at_rest_stratified(uniform_grid())
    pv = compute_potential_vorticity(ds)
    np.testing.assert_allclose(interior(pv), F * N2, rtol=1e-12)


def test_uniform_shear_and_lateral_gradients_exact():
    ds = uniform_grid()
    z = z_column(ds)
    x = np.arange(ds.sizes["xi_rho"]) / ds.pm.values[0, 0]
    y = np.arange(ds.sizes["eta_rho"]) / ds.pn.values[0, 0]
    shear_u, shear_v, m2x, m2y = 2e-3, -1e-3, 3e-8, 5e-8
    b = (
        N2 * z
        + m2x * xr.DataArray(x, dims="xi_rho")
        + m2y * xr.DataArray(y, dims="eta_rho")
    )
    ds = ds.assign(
        buoyancy=b,
        u=shear_u * z * ones(ds, "eta_rho", "xi_u"),
        v=shear_v * z * ones(ds, "eta_v", "xi_rho"),
    )
    pv = compute_potential_vorticity(ds)
    expected = F * N2 - shear_v * m2x + shear_u * m2y
    np.testing.assert_allclose(interior(pv), expected, rtol=1e-10)


def test_metric_terms_reduce_to_simple_form_on_uniform_grid():
    ds = uniform_grid()
    rng = np.random.default_rng(0)
    nz = ds.sizes["s_rho"]
    ds = ds.assign(
        u=(("s_rho", "eta_rho", "xi_u"), rng.normal(size=(nz, 8, 8))),
        v=(("s_rho", "eta_v", "xi_rho"), rng.normal(size=(nz, 7, 9))),
    )
    new = _compute_relative_vorticity(ds)
    old = _old_relative_vorticity(ds)
    xr.testing.assert_allclose(new, old.transpose(*new.dims), rtol=1e-12)


def test_solid_body_rotation_on_polar_grid():
    """xi radial, eta azimuthal: v = omega * r has vorticity 2 * omega.

    Without the metric term pn * v * d(1/pn)/dxi the vorticity would be omega.
    """
    r0, dr, dtheta, omega = 20e3, 200.0, 0.01, 1e-5
    neta, nxi = 6, 30
    r = r0 + dr * np.arange(nxi)
    pm = np.full((neta, nxi), 1 / dr)
    pn = np.broadcast_to(1 / (r * dtheta), (neta, nxi)).copy()
    ds = at_rest_stratified(make_grid(pm, pn))
    ds["v"] = omega * xr.DataArray(r, dims="xi_rho") * xr.ones_like(ds.v)

    zeta = interior(_compute_relative_vorticity(ds))
    np.testing.assert_allclose(zeta, 2 * omega, rtol=1e-3)
    np.testing.assert_allclose(interior(_old_relative_vorticity(ds)), omega, rtol=1e-2)

    pv = compute_potential_vorticity(ds)
    np.testing.assert_allclose(interior(pv), (F + 2 * omega) * N2, rtol=1e-3)


def test_dask_chunked_matches_eager():
    pytest.importorskip("dask")
    ds = at_rest_stratified(uniform_grid())
    ds["u"] = ds.u + 1e-3 * xr.DataArray(
        np.sin(np.arange(ds.sizes["xi_u"])), dims="xi_u"
    )
    eager = compute_potential_vorticity(ds)
    chunked = compute_potential_vorticity(ds.chunk({"s_rho": 5, "eta_rho": 3}))
    assert chunked.chunks is not None
    xr.testing.assert_allclose(chunked.compute(), eager)


def test_buoyancy_to_pv_pipeline():
    """add_buoyancy output feeds add_potential_vorticity with default arguments."""
    ds = at_rest_stratified(uniform_grid()).drop_vars("buoyancy")
    z = z_column(ds) * ones(ds, "eta_rho", "xi_rho")
    ds = ds.assign(temp=20 + 0.01 * z, salt=35 + 0 * z)
    ds = add_potential_vorticity(add_buoyancy(ds))
    assert np.all(interior(ds["potential_vorticity"]) > 0)
