"""Compute the potential vorticity from the velocity and density fields.

The hydrostatic Ertel potential vorticity (vertical velocity terms neglected),

    q = (f + zeta) b_z - v_z b_x + u_z b_y,

is evaluated directly in ROMS's terrain-following, orthogonal curvilinear coordinates
(xi, eta, s). Using the Jacobian identity

    v_x b_z - v_z b_x = [v_xi b_s - v_s b_xi]_eta / z_s   (and similarly for u),

all horizontal derivatives are taken along s-surfaces and every term is divided once by
the vertical metric z_s, so no explicit slope corrections are needed.

Throughout this module "pi" denotes the s-index (vertical computational) direction, so
e.g. ``_compute_dv_dpi`` is the difference of v between adjacent s-levels.

Notes
-----
Discretisation:

* Vertical derivatives use a centred two-cell stencil on rho levels: a quantity is
  differenced out to w-levels and averaged back, i.e. (q[k+1] - q[k-1]) / 2. The vertical
  metric ``dz`` is computed with the *same* stencil applied to z_rho, so fields that are
  linear in z are differentiated exactly on any stretched grid. Note this differs from
  ROMS's own N^2 (``bvf``), which uses compact one-cell differences at w-points, and that
  the centred stencil cannot see level-to-level (2 dz) oscillations.
* The relative vorticity includes the curvilinear metric terms,
  zeta = mn [d(v/n)/dxi - d(u/m)/deta], computed in circulation form at psi-points using
  the ROMS staggered metrics (dn_v = 2/(pn_j + pn_{j-1}), dm_u = 2/(pm_i + pm_{i-1}) and
  4-point averages of pm, pn at psi-points) and then averaged to rho-points.
* Points where a stencil runs off the domain (the top and bottom s-levels and the outer
  ring of horizontal points) are NaN.
"""

import xarray as xr

from ._dims import to_roms_order
from .grid import compute_z_rho
from .stencils import diff_expand_nan, diff_reduce, interp_expand_nan, interp_reduce


def _compute_relative_vorticity(ds: xr.Dataset) -> xr.DataArray:
    """Compute the relative vorticity, including curvilinear metric terms.

    zeta = pm * pn * [d(v / pn)/dxi - d(u / pm)/deta], evaluated in circulation
    form at psi-points (circulation around a psi-cell divided by its area) and
    averaged to rho-points. On a uniform grid this reduces exactly to
    pm * dv/dxi - pn * du/deta.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with ``u``, ``v``, ``pm`` and ``pn``.

    Returns
    -------
    xarray.DataArray
        Relative vorticity [s-1] at rho-points on each s-level, NaN on the
        outer ring of horizontal points.
    """
    dn_v = 1 / interp_reduce(ds["pn"], "eta_rho", "eta_v")
    dm_u = 1 / interp_reduce(ds["pm"], "xi_rho", "xi_u")

    circulation = diff_reduce(ds["v"] * dn_v, "xi_rho", "xi_u") - diff_reduce(
        ds["u"] * dm_u, "eta_rho", "eta_v"
    )

    pm_psi = interp_reduce(
        interp_reduce(ds["pm"], "xi_rho", "xi_u"), "eta_rho", "eta_v"
    )
    pn_psi = interp_reduce(
        interp_reduce(ds["pn"], "xi_rho", "xi_u"), "eta_rho", "eta_v"
    )
    # circulation first so the result keeps its (time, s, eta, xi) order
    zeta = circulation * (pm_psi * pn_psi)

    zeta = interp_expand_nan(zeta, "xi_u", "xi_rho")
    return interp_expand_nan(zeta, "eta_v", "eta_rho")


def _compute_dv_dpi(ds: xr.Dataset) -> xr.DataArray:
    """Compute the s-index difference of v at rho-points.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset passed to :func:`compute_potential_vorticity`.

    Returns
    -------
    xarray.DataArray
        Centred two-cell difference of v in s, averaged to rho-points.
    """
    dv_dpi = diff_expand_nan(ds.v, "s_rho", "s_w", ds["s_w"])
    dv_dpi = interp_reduce(dv_dpi, "s_w", "s_rho", ds["s_rho"])
    dv_dpi = interp_expand_nan(dv_dpi, "eta_v", "eta_rho")
    return dv_dpi


def _compute_du_dpi(ds: xr.Dataset) -> xr.DataArray:
    """Compute the s-index difference of u at rho-points.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset passed to :func:`compute_potential_vorticity`.

    Returns
    -------
    xarray.DataArray
        Centred two-cell difference of u in s, averaged to rho-points.
    """
    du_dpi = diff_expand_nan(ds.u, "s_rho", "s_w", ds["s_w"])
    du_dpi = interp_reduce(du_dpi, "s_w", "s_rho", ds["s_rho"])
    du_dpi = interp_expand_nan(du_dpi, "xi_u", "xi_rho")
    return du_dpi


def _compute_dtracer_dxi(ds: xr.Dataset, tracer: str = "buoyancy") -> xr.DataArray:
    """Compute the xi-index difference of a tracer at rho-points.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset passed to :func:`compute_potential_vorticity`.
    tracer : str, default "buoyancy"
        Name of the tracer variable.

    Returns
    -------
    xarray.DataArray
        Centred two-cell difference of the tracer in xi.
    """
    dtracer_dxi = diff_reduce(ds[tracer], "xi_rho", "xi_u")
    return interp_expand_nan(dtracer_dxi, "xi_u", "xi_rho")


def _compute_dtracer_deta(ds: xr.Dataset, tracer: str = "buoyancy") -> xr.DataArray:
    """Compute the eta-index difference of a tracer at rho-points.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset passed to :func:`compute_potential_vorticity`.
    tracer : str, default "buoyancy"
        Name of the tracer variable.

    Returns
    -------
    xarray.DataArray
        Centred two-cell difference of the tracer in eta.
    """
    dtracer_deta = diff_reduce(ds[tracer], "eta_rho", "eta_v")
    return interp_expand_nan(dtracer_deta, "eta_v", "eta_rho")


def _compute_dtracer_dpi(ds: xr.Dataset, tracer: str = "buoyancy") -> xr.DataArray:
    """Compute the s-index difference of a tracer at rho-points.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset passed to :func:`compute_potential_vorticity`.
    tracer : str, default "buoyancy"
        Name of the tracer variable.

    Returns
    -------
    xarray.DataArray
        Centred two-cell difference of the tracer in s.
    """
    dtracer_dpi = diff_expand_nan(ds[tracer], "s_rho", "s_w", ds["s_w"])
    return interp_reduce(dtracer_dpi, "s_w", "s_rho", ds["s_rho"])


def _compute_dz(ds: xr.Dataset) -> xr.DataArray:
    """Compute the vertical metric dz/ds (per s-index step) at rho-points.

    Uses the same centred two-cell stencil as the s-differences of u, v and
    the tracer, (z_rho[k+1] - z_rho[k-1]) / 2, so that b_s / dz is exact for b
    linear in z.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset passed to :func:`compute_potential_vorticity`.

    Returns
    -------
    xarray.DataArray
        Vertical metric [m] at rho-points, NaN on the top and bottom levels.
    """
    z = compute_z_rho(ds)
    dz = diff_expand_nan(z, "s_rho", "s_w", ds["s_w"])
    return interp_reduce(dz, "s_w", "s_rho", ds["s_rho"])


def compute_potential_vorticity(
    ds: xr.Dataset,
    *,
    tracer: str = "buoyancy",
    dz: xr.DataArray | None = None,
    scaling: float = 1.0,
) -> xr.DataArray:
    """Compute the hydrostatic Ertel potential vorticity at rho-points.

    ``q = (f + zeta) b_z - v_z b_x + u_z b_y``, where b is ``ds[tracer]``.
    Vertical velocity contributions are neglected; curvilinear metric terms are
    included in zeta. See the module docstring for details of the
    discretisation.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``u``, ``v``, the tracer, ``f``, ``pm``, ``pn``, the
        ``s_w`` coordinate, and either ``z_rho`` or the variables needed by
        :func:`~ucla_roms_post_processing.compute_z_rho` (``zeta``, ``h``,
        ``s_rho``, ``Cs_r`` and the ``hc`` attribute).
    tracer : str, default "buoyancy"
        Name of the buoyancy (or other tracer) variable. The default matches
        the variable written by :func:`~ucla_roms_post_processing.add_buoyancy`.
    dz : xarray.DataArray, optional
        Vertical metric at rho-points. If given it must use the same centred
        stencil as the default, (z_rho[k+1] - z_rho[k-1]) / 2; passing the
        cell thickness Hz instead introduces an O(ds^2) bias on stretched
        grids.
    scaling : float, default 1.0
        Constant factor applied to the result.

    Returns
    -------
    xarray.DataArray
        Potential vorticity on (time, s_rho, eta_rho, xi_rho), in units of
        [tracer] m-1 s-1 times ``scaling`` (s-3 for buoyancy). The top and
        bottom s-levels and the outer ring of horizontal points are NaN.
    """
    # Work in ROMS order (time, s, eta, xi); free if the input already is. In
    # every product below the 4-D operand comes first and the 2-D grid fields
    # (eta, xi) broadcast as trailing dimensions, so no transposes are needed.
    ds = to_roms_order(ds)
    dz = _compute_dz(ds) if dz is None else to_roms_order(dz)

    # vertical vorticity contribution: (f + zeta) * b_s
    dtracer_dpi = _compute_dtracer_dpi(ds, tracer)
    pv = dtracer_dpi * (_compute_relative_vorticity(ds) + ds["f"])

    # add the baroclinic term from zonal shear and meridional tracer gradient
    du_dpi = _compute_du_dpi(ds)
    dtracer_deta = _compute_dtracer_deta(ds, tracer)
    pv = pv + du_dpi * ds["pn"] * dtracer_deta

    # subtract the baroclinic term from meridional shear and zonal tracer gradient
    dv_dpi = _compute_dv_dpi(ds)
    dtracer_dxi = _compute_dtracer_dxi(ds, tracer)
    pv = pv - dv_dpi * ds["pm"] * dtracer_dxi

    # divide by the vertical metric to convert s-differences to z-derivatives
    return pv / dz * scaling


def add_potential_vorticity(
    ds: xr.Dataset,
    tracer: str = "buoyancy",
    dz: xr.DataArray | None = None,
    scaling: float = 1.0,
) -> xr.Dataset:
    """Add the hydrostatic Ertel potential vorticity.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with the variables needed by
        :func:`compute_potential_vorticity`.
    tracer : str, default "buoyancy"
        Name of the buoyancy (or other tracer) variable.
    dz : xarray.DataArray, optional
        Vertical metric at rho-points; see
        :func:`compute_potential_vorticity`.
    scaling : float, default 1.0
        Constant factor applied to the result.

    Returns
    -------
    xarray.Dataset
        A new dataset with a ``potential_vorticity`` variable, with ``units``,
        ``long_name``, ``tracer`` and ``scaling`` attributes. The input is not
        modified.

    See Also
    --------
    compute_potential_vorticity : The calculation used.
    """
    pv = compute_potential_vorticity(
        ds,
        tracer=tracer,
        dz=dz,
        scaling=scaling,
    )
    # replace, not merge: arithmetic can carry over the inputs' attributes
    pv.attrs = {
        "long_name": "Hydrostatic Ertel potential vorticity",
        "units": f"({ds[tracer].attrs.get('units', tracer)}) m-1 s-1",
        "tracer": tracer,
        "scaling": scaling,
    }
    return ds.assign(potential_vorticity=pv)
