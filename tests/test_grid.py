"""Tests for the vertical coordinate transformations."""

import numpy as np
import pytest
import xarray as xr

import ucla_roms_post_processing as urpp


def _stretching(sc, theta_s=6.0, theta_b=2.0):
    cs = (1 - np.cosh(theta_s * sc)) / (np.cosh(theta_s) - 1)
    return (np.exp(theta_b * cs) - 1) / (1 - np.exp(-theta_b))


def make_dataset(hc: float = 50.0, n_levels: int = 10) -> xr.Dataset:
    """Dataset with varying h and non-zero zeta, stretching still in attrs."""
    s_w = np.linspace(-1, 0, n_levels + 1)
    s_rho = s_w[:-1] + np.diff(s_w) / 2
    h = np.array([[20.0, 200.0, 2000.0], [40.0, 400.0, 4000.0]])
    zeta = np.array([[0.5, -0.3, 1.2], [-0.8, 0.1, 0.0]])
    return xr.Dataset(
        {"h": (("eta_rho", "xi_rho"), h), "zeta": (("eta_rho", "xi_rho"), zeta)},
        coords={"s_rho": s_rho, "s_w": s_w},
        attrs={
            "hc": hc,
            "Cs_r": _stretching(s_rho).tolist(),
            "Cs_w": _stretching(s_w).tolist(),
        },
    )


def reference_z(ds, s, Cs, Vtransform):
    """Point-by-point evaluation of the ROMS formulas."""
    hc = ds.attrs["hc"]
    out = np.empty((s.size,) + ds.h.shape)
    for k in range(s.size):
        for j in range(ds.h.shape[0]):
            for i in range(ds.h.shape[1]):
                h = float(ds.h[j, i])
                zeta = float(ds.zeta[j, i])
                if Vtransform == 1:
                    z0 = hc * s[k] + (h - hc) * Cs[k]
                    out[k, j, i] = z0 + zeta * (1 + z0 / h)
                else:
                    z0 = (hc * s[k] + h * Cs[k]) / (hc + h)
                    out[k, j, i] = zeta + (zeta + h) * z0
    return out


@pytest.mark.parametrize("Vtransform", [1, 2])
def test_z_matches_roms_formulas(Vtransform):
    ds = urpp.add_grid_stretching(make_dataset(), Vtransform=Vtransform)
    z_rho = urpp.compute_z_rho(ds).transpose("s_rho", "eta_rho", "xi_rho")
    z_w = urpp.compute_z_w(ds).transpose("s_w", "eta_rho", "xi_rho")
    np.testing.assert_allclose(
        z_rho, reference_z(ds, ds.s_rho.values, ds.Cs_r.values, Vtransform)
    )
    np.testing.assert_allclose(
        z_w, reference_z(ds, ds.s_w.values, ds.Cs_w.values, Vtransform)
    )


@pytest.mark.parametrize("Vtransform", [1, 2])
def test_z_w_spans_bottom_to_free_surface(Vtransform):
    ds = urpp.add_grid_stretching(make_dataset(), Vtransform=Vtransform)
    z_w = urpp.compute_z_w(ds)
    np.testing.assert_allclose(z_w.isel(s_w=0), -ds.h)
    np.testing.assert_allclose(z_w.isel(s_w=-1), ds.zeta)


def test_transforms_differ_but_coincide_when_hc_is_zero():
    one = urpp.add_grid_stretching(make_dataset(), Vtransform=1)
    two = urpp.add_grid_stretching(make_dataset(), Vtransform=2)
    assert not np.allclose(urpp.compute_z_rho(one), urpp.compute_z_rho(two))

    one = urpp.add_grid_stretching(make_dataset(hc=0.0), Vtransform=1)
    two = urpp.add_grid_stretching(make_dataset(hc=0.0), Vtransform=2)
    xr.testing.assert_allclose(urpp.compute_z_rho(one), urpp.compute_z_rho(two))


def test_vtransform_resolution_order():
    ds = urpp.add_grid_stretching(make_dataset())
    bare = ds.drop_vars("Vtransform")
    assert urpp.get_vtransform(bare) == 2  # UCLA ROMS default
    assert urpp.get_vtransform(bare.assign_attrs(Vtransform=1)) == 1
    assert urpp.get_vtransform(bare.assign(Vtransform=1)) == 1

    # an explicit argument overrides what the dataset says
    ds1 = bare.assign(Vtransform=1)
    xr.testing.assert_identical(
        urpp.compute_z_rho(ds1, Vtransform=2), urpp.compute_z_rho(bare)
    )


def test_add_z_coordinates_uses_vtransform():
    ds = urpp.add_grid_stretching(make_dataset(), Vtransform=1)
    out = urpp.add_z_coordinates(ds)
    xr.testing.assert_allclose(out.z_rho, urpp.compute_z_rho(ds, Vtransform=1))
    xr.testing.assert_allclose(out.z_w, urpp.compute_z_w(ds, Vtransform=1))


@pytest.mark.parametrize("bad", [0, 3])
def test_invalid_vtransform_raises(bad):
    with pytest.raises(ValueError, match="Vtransform"):
        urpp.add_grid_stretching(make_dataset(), Vtransform=bad)
    ds = urpp.add_grid_stretching(make_dataset())
    with pytest.raises(ValueError, match="Vtransform"):
        urpp.compute_z_rho(ds, Vtransform=bad)
    with pytest.raises(ValueError, match="Vtransform"):
        urpp.compute_z_rho(ds.assign(Vtransform=bad))


@pytest.mark.parametrize("Vtransform", [1, 2])
def test_dimension_order_follows_roms(Vtransform):
    ds = urpp.add_grid_stretching(make_dataset(), Vtransform=Vtransform)
    ds = ds.assign(zeta=ds.zeta.expand_dims(ocean_time=2))
    assert urpp.compute_z_rho(ds).dims == ("ocean_time", "s_rho", "eta_rho", "xi_rho")
    assert urpp.compute_z_w(ds).dims == ("ocean_time", "s_w", "eta_rho", "xi_rho")
