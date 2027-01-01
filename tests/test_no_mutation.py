"""The add_* functions follow the xarray convention: return a new object, never
modify the input."""

import numpy as np
import pytest
import xarray as xr

import ucla_roms_post_processing as urpp


def raw_dataset() -> xr.Dataset:
    """Tiny ROMS-like dataset with the stretching still in the global attributes."""
    rng = np.random.default_rng(0)
    nz, neta, nxi = 4, 4, 5
    s_w = np.linspace(-1, 0, nz + 1)
    s_rho = s_w[:-1] + np.diff(s_w) / 2
    r3 = ("s_rho", "eta_rho", "xi_rho")
    h2 = ("eta_rho", "xi_rho")
    return xr.Dataset(
        {
            "temp": (r3, 15 + rng.normal(size=(nz, neta, nxi))),
            "salt": (r3, 35 + 0.1 * rng.normal(size=(nz, neta, nxi))),
            "u": (("s_rho", "eta_rho", "xi_u"), rng.normal(size=(nz, neta, nxi - 1))),
            "v": (("s_rho", "eta_v", "xi_rho"), rng.normal(size=(nz, neta - 1, nxi))),
            "zeta": (h2, np.zeros((neta, nxi))),
            "h": (h2, np.full((neta, nxi), 500.0)),
            "pm": (h2, np.full((neta, nxi), 1e-3)),
            "pn": (h2, np.full((neta, nxi), 1e-3)),
            "f": (h2, np.full((neta, nxi), 1e-4)),
        },
        coords={
            "s_rho": s_rho,
            "s_w": s_w,
            "ocean_time": ("ocean_time", [0.0, 3600.0]),
        },
        attrs={"hc": 50.0, "Cs_r": s_rho.tolist(), "Cs_w": s_w.tolist()},
    )


def prepared_dataset() -> xr.Dataset:
    return urpp.add_grid_stretching(raw_dataset())


CASES = {
    "add_grid_stretching": (raw_dataset, urpp.add_grid_stretching),
    "add_s_coordinates": (prepared_dataset, urpp.add_s_coordinates),
    "add_z_coordinates": (prepared_dataset, urpp.add_z_coordinates),
    "add_insitu_density": (prepared_dataset, urpp.add_insitu_density),
    "add_potential_density": (prepared_dataset, urpp.add_potential_density),
    "add_buoyancy": (prepared_dataset, urpp.add_buoyancy),
    "add_time_coordinate": (
        prepared_dataset,
        lambda ds: urpp.add_time_coordinate(ds, np.datetime64("2000-01-01")),
    ),
    "add_potential_vorticity": (
        lambda: urpp.add_buoyancy(prepared_dataset()),
        urpp.add_potential_vorticity,
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_input_not_modified(name):
    make, func = CASES[name]
    ds = make()
    before = ds.copy(deep=True)
    out = func(ds)
    assert out is not ds
    xr.testing.assert_identical(ds, before)


def test_add_grid_stretching_moves_attrs_and_is_idempotent():
    once = urpp.add_grid_stretching(raw_dataset())
    assert "Cs_r" not in once.attrs and "Cs_w" not in once.attrs
    assert once["Cs_r"].dims == ("s_rho",) and once["Cs_w"].dims == ("s_w",)
    xr.testing.assert_identical(urpp.add_grid_stretching(once), once)


def test_add_grid_stretching_missing_stretching_raises():
    ds = raw_dataset()
    ds.attrs = {"hc": ds.attrs["hc"]}
    with pytest.raises(KeyError, match="Cs_r"):
        urpp.add_grid_stretching(ds)


OUTPUT_ATTRS = {
    "add_insitu_density": ("insitu_density", {"standard_name", "long_name", "units"}),
    "add_potential_density": (
        "potential_density",
        {"standard_name", "long_name", "units", "zref"},
    ),
    "add_buoyancy": ("buoyancy", {"long_name", "units", "zref", "rho0"}),
    "add_potential_vorticity": (
        "potential_vorticity",
        {"long_name", "units", "tracer", "scaling"},
    ),
}


@pytest.mark.parametrize("name", OUTPUT_ATTRS)
def test_new_variables_do_not_inherit_input_attrs(name):
    # ROMS output attaches attributes such as these to every field; arithmetic
    # can carry them over, so the new variable must replace them outright.
    make, func = CASES[name]
    ds = make()
    for var in ("temp", "salt", "u", "v", "buoyancy"):
        if var in ds:
            ds[var].attrs = {"units": "input units", "field": f"{var}, scalar"}
    variable, expected = OUTPUT_ATTRS[name]
    attrs = func(ds)[variable].attrs
    assert set(attrs) == expected
    assert attrs["units"] != "input units"
