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


def _reference_density(temp, salt, z):
    """ROMS rho_eos.F written term by term, as the package did before Horner form."""
    A00, A01, A02, A03, A04 = 19092.56, 209.8925, -3.041638, -1.852732e-3, -1.361629e-5
    B00, B01, B02, B03 = 104.4077, -6.500517, 0.1553190, 2.326469e-4
    D00, D01, D02 = -5.587545, 0.7390729, -1.909078e-2
    E00, E01, E02, E03 = 4.721788e-1, 1.028859e-2, -2.512549e-4, -5.939910e-7
    F00, F01, F02 = -1.571896e-2, -2.598241e-4, 7.267926e-6
    G00, G01, G02, G03 = 2.042967e-3, 1.045941e-5, -5.782165e-10, 1.296821e-7
    H00, H01, H02 = -2.595994e-7, -1.248266e-9, -3.508914e-9
    Q00, Q01, Q02, Q03 = 999.842594, 6.793952e-2, -9.095290e-3, 1.001685e-4
    Q04, Q05 = -1.120083e-6, 6.536332e-9
    U00, U01, U02, U03, U04 = 0.824493, -4.08990e-3, 7.64380e-5, -8.24670e-7, 5.38750e-9
    V00, V01, V02 = -5.72466e-3, 1.02270e-4, -1.65460e-6
    W00 = 4.8314e-4
    T, S, sqrtS = temp, salt, np.sqrt(salt)
    den1 = (
        Q00 + Q01 * T + Q02 * T**2 + Q03 * T**3 + Q04 * T**4 + Q05 * T**5
        + U00 * S + U01 * S * T + U02 * S * T**2 + U03 * S * T**3 + U04 * S * T**4
        + V00 * S * sqrtS + V01 * S * sqrtS * T + V02 * S * sqrtS * T**2
        + W00 * S**2
    )  # fmt: skip
    K0 = (
        A00 + A01 * T + A02 * T**2 + A03 * T**3 + A04 * T**4
        + B00 * S + B01 * S * T + B02 * S * T**2 + B03 * S * T**3
        + D00 * S * sqrtS + D01 * S * sqrtS * T + D02 * S * sqrtS * T**2
    )  # fmt: skip
    K1 = (
        E00 + E01 * T + E02 * T**2 + E03 * T**3
        + F00 * S + F01 * S * T + F02 * S * T**2
        + G00 * S * sqrtS
    )  # fmt: skip
    K2 = G01 + G02 * T + G03 * T**2 + H00 * S + H01 * S * T + H02 * S * T**2
    bulk = K0 - K1 * z + K2 * z**2
    return (den1 * bulk) / (bulk + 0.1 * z)


def oceanic_range():
    """Temperature, salinity and height covering (and exceeding) the ocean."""
    temp, salt, z = np.meshgrid(
        np.linspace(-2.0, 40.0, 43),
        np.linspace(0.0, 42.0, 43),
        np.linspace(-6000.0, 0.0, 25),
        indexing="ij",
    )
    return temp, salt, z


def test_matches_term_by_term_formula():
    temp, salt, z = oceanic_range()
    np.testing.assert_allclose(
        urpp.compute_density(temp, salt, z),
        _reference_density(temp, salt, z),
        rtol=1e-13,
    )


def test_surface_shortcut_matches_general_formula():
    """zref = 0 skips the bulk modulus, which cancels exactly."""
    temp, salt, _ = oceanic_range()
    np.testing.assert_allclose(
        urpp.compute_density(temp, salt),
        urpp.compute_density(temp, salt, np.zeros_like(temp)),
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        urpp.compute_density(temp, salt),
        _reference_density(temp, salt, 0.0),
        rtol=1e-13,
    )


def test_broadcasts_inputs():
    temp, salt, z = oceanic_range()
    expected = _reference_density(temp, salt, z)
    # a column of heights, and a salinity constant in temperature
    np.testing.assert_allclose(
        urpp.compute_density(temp, salt[:1], z[0, 0]),
        _reference_density(temp, salt[:1], z[0, 0]),
        rtol=1e-13,
    )
    # non-contiguous input
    np.testing.assert_allclose(
        urpp.compute_density(temp[::2], salt[::2], z[::2]), expected[::2], rtol=1e-13
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_floating_dtype_is_kept(dtype):
    temp, salt = np.array([2.0, 15.0], dtype), np.array([34.5, 35.5], dtype)
    assert urpp.compute_density(temp, salt).dtype == dtype
    assert urpp.compute_density(temp, salt, dtype(-100.0)).dtype == dtype
    assert urpp.compute_buoyancy(temp, salt).dtype == dtype


def test_integer_input_gives_float():
    rho = urpp.compute_density(
        np.array([10, 20]), np.array([35, 35]), np.array([0, -1000])
    )
    assert rho.dtype == np.float64
    np.testing.assert_allclose(
        rho, _reference_density(np.array([10.0, 20.0]), 35.0, np.array([0.0, -1000.0]))
    )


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


@pytest.mark.parametrize("z", ["array", "column", 0.0, -500.0])
def test_dask_keeps_chunks_and_matches_eager(z):
    pytest.importorskip("dask")
    temp, salt, height = (
        xr.DataArray(x, dims=("time", "s_rho", "xi_rho")) for x in oceanic_range()
    )
    z = {"array": height, "column": height.isel(time=0, xi_rho=0)}.get(z, z)
    eager = urpp.compute_density(temp, salt, z)
    chunks = {"time": 10, "s_rho": 20, "xi_rho": 5}
    lazy = urpp.compute_density(temp.chunk(chunks), salt.chunk(chunks), z)
    assert lazy.chunks == temp.chunk(chunks).chunks
    xr.testing.assert_allclose(lazy.compute(), eager, rtol=1e-14)
