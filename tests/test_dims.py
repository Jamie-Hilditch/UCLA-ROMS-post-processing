"""Dimension order of results and the structure of their dask graphs.

Every function returns variables ordered (time, s, eta, xi), as ROMS writes
them. For inputs already in that order the result is built in that order, so
no transpose appears in the dask graph, and the stencils keep the input's
chunk layout rather than fragmenting it.
"""

import numpy as np
import pytest
import xarray as xr

import ucla_roms_post_processing as urpp
from ucla_roms_post_processing import stencils

N, NY, NX, NT = 6, 5, 7, 3


def roms_dataset() -> xr.Dataset:
    """Small dataset with every variable in ROMS order (time, s, eta, xi)."""
    sw = np.linspace(-1, 0, N + 1)
    sr = 0.5 * (sw[1:] + sw[:-1])
    rng = np.random.default_rng(1)
    t4 = ("time", "s_rho", "eta_rho", "xi_rho")
    h2 = ("eta_rho", "xi_rho")
    ds = xr.Dataset(
        {
            "temp": (t4, 10 + rng.random((NT, N, NY, NX))),
            "salt": (t4, 35 + rng.random((NT, N, NY, NX))),
            "u": (
                ("time", "s_rho", "eta_rho", "xi_u"),
                rng.random((NT, N, NY, NX - 1)),
            ),
            "v": (
                ("time", "s_rho", "eta_v", "xi_rho"),
                rng.random((NT, N, NY - 1, NX)),
            ),
            "zeta": (("time", *h2), 0.1 * rng.random((NT, NY, NX))),
            "h": (h2, 400 + 10 * rng.random((NY, NX))),
            "pm": (h2, 1e-3 * (1 + 0.1 * rng.random((NY, NX)))),
            "pn": (h2, 1e-3 * (1 + 0.1 * rng.random((NY, NX)))),
            "f": (h2, np.full((NY, NX), 1e-4)),
        },
        coords={"s_rho": sr, "s_w": sw},
        attrs={"hc": 20.0, "Cs_r": sr**3, "Cs_w": sw**3},
    )
    return urpp.add_buoyancy(urpp.add_grid_stretching(ds))


def outputs(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """Every variable the package computes, keyed by name."""
    z_rho = urpp.compute_z_rho(ds)
    return {
        "z_rho": z_rho,
        "z_w": urpp.compute_z_w(ds),
        "density": urpp.compute_density(ds["temp"], ds["salt"], z_rho),
        "insitu_density": urpp.add_insitu_density(ds)["insitu_density"],
        "potential_density": urpp.add_potential_density(ds)["potential_density"],
        "buoyancy": urpp.add_buoyancy(ds)["buoyancy"],
        "potential_vorticity": urpp.compute_potential_vorticity(ds),
    }


EXPECTED = {
    "z_rho": ("time", "s_rho", "eta_rho", "xi_rho"),
    "z_w": ("time", "s_w", "eta_rho", "xi_rho"),
    "density": ("time", "s_rho", "eta_rho", "xi_rho"),
    "insitu_density": ("time", "s_rho", "eta_rho", "xi_rho"),
    "potential_density": ("time", "s_rho", "eta_rho", "xi_rho"),
    "buoyancy": ("time", "s_rho", "eta_rho", "xi_rho"),
    "potential_vorticity": ("time", "s_rho", "eta_rho", "xi_rho"),
}

CHUNKINGS = {
    "eager": None,
    "time chunks": {"time": 1},
    # Chunk each staggered dimension like its rho counterpart, as a user chunking
    # by size would.
    "time and horizontal chunks": {
        "time": 1,
        "eta_rho": 3,
        "eta_v": 3,
        "xi_rho": 4,
        "xi_u": 4,
    },
}


def transpose_layers(da: xr.DataArray) -> list[str]:
    return [name for name in da.data.dask.layers if "transpose" in name]


@pytest.mark.parametrize("chunks", CHUNKINGS.values(), ids=CHUNKINGS.keys())
def test_results_in_roms_order_without_transposes(chunks):
    ds = roms_dataset()
    if chunks is not None:
        ds = ds.chunk(chunks)
    for name, da in outputs(ds).items():
        assert da.dims == EXPECTED[name], name
        if chunks is not None:
            assert transpose_layers(da) == [], name


def test_input_in_other_order_gives_roms_order_and_same_values():
    ds = roms_dataset()
    reordered = ds.transpose(*reversed(list(ds.dims)))
    assert reordered["temp"].dims == ("xi_rho", "eta_rho", "s_rho", "time")
    expected = outputs(ds)
    for name, da in outputs(reordered).items():
        assert da.dims == EXPECTED[name], name
        xr.testing.assert_allclose(da, expected[name])


def test_add_functions_leave_other_variables_in_their_order():
    reordered = roms_dataset().transpose(*reversed(list(roms_dataset().dims)))
    out = urpp.add_potential_vorticity(urpp.add_insitu_density(reordered))
    for name in reordered.data_vars:
        assert out[name].dims == reordered[name].dims, name
    assert out["potential_vorticity"].dims == EXPECTED["potential_vorticity"]


def test_z_without_time_dimension():
    snapshot = roms_dataset().isel(time=0)
    for Vtransform in (1, 2):
        z = urpp.compute_z_rho(snapshot, Vtransform=Vtransform)
        assert z.dims == ("s_rho", "eta_rho", "xi_rho")


def test_stored_z_returned_in_roms_order():
    ds = urpp.add_z_coordinates(roms_dataset())
    ds["z_rho"] = ds["z_rho"].transpose("xi_rho", "eta_rho", "time", "s_rho")
    assert urpp.compute_z_rho(ds).dims == EXPECTED["z_rho"]


# -- stencils ---------------------------------------------------------------

STENCILS = [
    (stencils.diff_reduce, -1),
    (stencils.diff_expand_nan, +1),
    (stencils.interp_reduce, -1),
    (stencils.interp_expand_nan, +1),
]


@pytest.mark.parametrize(
    "stencil, delta", STENCILS, ids=lambda s: getattr(s, "__name__", "")
)
@pytest.mark.parametrize("dim", ["s_rho", "eta_rho", "xi_rho"])
def test_stencils_agree_across_chunkings(stencil, delta, dim):
    temp = roms_dataset()["temp"]
    expected = stencil(temp, dim, "new")
    assert expected.sizes["new"] == temp.sizes[dim] + delta
    for chunks in ({"time": 1}, {"time": 1, dim: 2}):
        result = stencil(temp.chunk(chunks), dim, "new")
        xr.testing.assert_allclose(result.compute(), expected)


@pytest.mark.parametrize(
    "stencil, delta", STENCILS, ids=lambda s: getattr(s, "__name__", "")
)
def test_stencil_on_single_chunk_dim_is_one_task_per_block(stencil, delta):
    temp = roms_dataset()["temp"].chunk({"time": 1})
    result = stencil(temp, "s_rho", "s_w")
    # Same chunks as the input apart from the stencil dimension's length...
    assert result.chunks == ((1,) * NT, (N + delta,), (NY,), (NX,))
    # ...and a single new layer with one task per block.
    new = set(result.data.dask.layers) - set(temp.data.dask.layers)
    assert len(new) == 1
    assert len(result.data.dask.layers[new.pop()]) == NT


@pytest.mark.parametrize(
    "stencil, delta", STENCILS, ids=lambda s: getattr(s, "__name__", "")
)
def test_stencil_on_chunked_dim_keeps_chunk_layout(stencil, delta):
    temp = roms_dataset()["temp"].chunk({"time": 1, "eta_rho": 2})
    result = stencil(temp, "eta_rho", "eta_v")
    expected = list(temp.chunks[2])
    expected[-1] += delta
    assert result.chunks[2] == tuple(expected)


@pytest.mark.parametrize(
    "chunks", list(CHUNKINGS.values())[1:], ids=list(CHUNKINGS)[1:]
)
def test_potential_vorticity_keeps_input_chunks(chunks):
    ds = roms_dataset().chunk(chunks)
    pv = urpp.compute_potential_vorticity(ds)
    assert pv.chunks == ds["buoyancy"].chunks
