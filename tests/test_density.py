"""Tests for the equation of state and the derived density variables."""

import numpy as np
import pytest
import xarray as xr

import ucla_roms_post_processing as urpp
from ucla_roms_post_processing.density import DEFAULT_RHO0

G = 9.81

# ROMS rho_eos.F check value: T = 3 degC, S = 35.5 PSU, z = -5000 m
CHECK_T, CHECK_S, CHECK_Z = 3.0, 35.5, -5000.0
CHECK_RHO = 1050.3639165364


def test_roms_check_value():
    rho = urpp.compute_density(CHECK_T, CHECK_S, CHECK_Z)
    np.testing.assert_allclose(rho, CHECK_RHO, rtol=1e-12)


def test_physical_trends():
    """Density rises with salinity and with depth, and falls with warming."""
    rho = urpp.compute_density
    assert rho(10.0, 35.0) < rho(10.0, 36.0)
    assert rho(10.0, 35.0) > rho(20.0, 35.0)
    assert rho(10.0, 35.0, 0.0) < rho(10.0, 35.0, -1000.0) < rho(10.0, 35.0, -4000.0)


def test_ndarray_in_ndarray_out():
    temp = np.array([CHECK_T, 10.0])
    salt = np.array([CHECK_S, 35.0])
    for result in (
        urpp.compute_density(temp, salt, CHECK_Z),
        urpp.compute_potential_density(temp, salt),
        urpp.compute_buoyancy(temp, salt),
    ):
        assert type(result) is np.ndarray
        assert result.shape == temp.shape


def test_dataarray_in_dataarray_out():
    coords = {"s_rho": [-0.75, -0.25]}
    temp = xr.DataArray([CHECK_T, 10.0], dims="s_rho", coords=coords)
    salt = xr.DataArray([CHECK_S, 35.0], dims="s_rho", coords=coords)
    rho = urpp.compute_density(temp, salt, CHECK_Z)
    assert isinstance(rho, xr.DataArray)
    xr.testing.assert_equal(rho.s_rho, temp.s_rho)
    np.testing.assert_allclose(rho[0], CHECK_RHO, rtol=1e-12)


@pytest.mark.parametrize("zref", [0.0, -2000.0])
def test_potential_density_is_density_at_zref_minus_1000(zref):
    temp, salt = np.array([2.0, 15.0]), np.array([34.5, 35.5])
    np.testing.assert_allclose(
        urpp.compute_potential_density(temp, salt, zref=zref),
        urpp.compute_density(temp, salt, zref) - 1000.0,
        rtol=1e-14,
    )


@pytest.mark.parametrize("rho0", [1000.0, 1025.0])
def test_buoyancy_from_potential_density(rho0):
    temp, salt = np.array([2.0, 15.0]), np.array([34.5, 35.5])
    sigma = urpp.compute_potential_density(temp, salt, zref=-500.0)
    np.testing.assert_allclose(
        urpp.compute_buoyancy(temp, salt, zref=-500.0, rho0=rho0),
        -G * sigma / rho0,
        rtol=1e-14,
    )


def column_dataset() -> xr.Dataset:
    """Single-column ROMS-like dataset, 500 m deep, with some stratification."""
    n_levels = 5
    s_w = np.linspace(-1, 0, n_levels + 1)
    s_rho = s_w[:-1] + np.diff(s_w) / 2
    r3 = ("s_rho", "eta_rho", "xi_rho")
    ds = xr.Dataset(
        {
            "temp": (r3, np.linspace(4.0, 18.0, n_levels).reshape(-1, 1, 1)),
            "salt": (r3, np.linspace(34.9, 35.6, n_levels).reshape(-1, 1, 1)),
            "h": (("eta_rho", "xi_rho"), [[500.0]]),
            "zeta": (("eta_rho", "xi_rho"), [[0.2]]),
        },
        coords={"s_rho": s_rho, "s_w": s_w},
        attrs={"hc": 50.0, "Cs_r": s_rho.tolist(), "Cs_w": s_w.tolist()},
    )
    return urpp.add_grid_stretching(ds)


def test_add_insitu_density_uses_z_rho():
    ds = column_dataset()
    out = urpp.add_insitu_density(ds)
    expected = urpp.compute_density(ds.temp, ds.salt, urpp.compute_z_rho(ds))
    xr.testing.assert_allclose(
        out.insitu_density.transpose(*expected.dims), expected, rtol=1e-14
    )
    assert out.insitu_density.attrs["units"] == "kg m-3"
    assert out.insitu_density.attrs["standard_name"] == "sea_water_density"


def test_add_potential_density_attrs_depend_on_zref():
    ds = column_dataset()
    surface = urpp.add_potential_density(ds).potential_density
    assert surface.attrs["standard_name"] == "sea_water_sigma_theta"
    assert surface.attrs["units"] == "kg m-3"
    assert surface.attrs["zref"] == 0.0

    deep = urpp.add_potential_density(ds, zref=-2000.0).potential_density
    assert "standard_name" not in deep.attrs
    assert "zref=-2000.0" in deep.attrs["comment"]
    assert deep.attrs["zref"] == -2000.0
    np.testing.assert_allclose(
        deep, urpp.compute_potential_density(ds.temp, ds.salt, zref=-2000.0)
    )


def test_add_buoyancy_rho0_resolution():
    ds = column_dataset()
    sigma = urpp.compute_potential_density(ds.temp, ds.salt)

    default = urpp.add_buoyancy(ds).buoyancy
    np.testing.assert_allclose(default, -G * sigma / DEFAULT_RHO0, rtol=1e-14)
    assert default.attrs["units"] == "m s-2"
    # CF has no standard name for buoyancy
    assert "standard_name" not in default.attrs
    assert default.attrs["rho0"] == DEFAULT_RHO0 and default.attrs["zref"] == 0.0

    from_attrs = urpp.add_buoyancy(ds.assign_attrs(rho0=1000.0)).buoyancy
    np.testing.assert_allclose(from_attrs, -G * sigma / 1000.0, rtol=1e-14)
    assert from_attrs.attrs["rho0"] == 1000.0

    explicit = urpp.add_buoyancy(ds.assign_attrs(rho0=1000.0), rho0=1030.0).buoyancy
    np.testing.assert_allclose(explicit, -G * sigma / 1030.0, rtol=1e-14)
    assert explicit.attrs["rho0"] == 1030.0


def test_stable_column_has_increasing_density_with_depth():
    """The test column is stably stratified, so buoyancy decreases downwards."""
    b = urpp.add_buoyancy(column_dataset()).buoyancy.squeeze()
    assert np.all(np.diff(b.values) > 0)  # s_rho runs bottom to top


def test_dask_chunked_matches_eager():
    pytest.importorskip("dask")
    ds = column_dataset()
    eager = urpp.add_insitu_density(ds).insitu_density
    chunked = urpp.add_insitu_density(ds.chunk({"s_rho": 2})).insitu_density
    assert chunked.chunks is not None
    xr.testing.assert_allclose(chunked.compute(), eager)
