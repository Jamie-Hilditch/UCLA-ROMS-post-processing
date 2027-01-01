"""Density, potential density and buoyancy from temperature and salinity.

Uses the ROMS nonlinear equation of state (``rho_eos.F``). Based on the
implementation in xroms,
https://github.com/xoceanmodel/xroms/blob/main/xroms/roms_seawater.py.
"""

import numpy as np
import numpy.typing as npt
import xarray as xr

from ._dims import to_roms_order
from .grid import compute_z_rho

DEFAULT_RHO0 = 1025.0
"""Default Boussinesq reference density [kg m-3]."""

ArrayLike = npt.NDArray[np.floating] | xr.DataArray


def _roms_order(x):
    """Put a DataArray into ROMS dimension order; leave anything else alone.

    Parameters
    ----------
    x : xarray.DataArray, numpy.ndarray or float
        Input.

    Returns
    -------
    xarray.DataArray, numpy.ndarray or float
        ``x``, transposed to (time, s, eta, xi) if it is a DataArray.
    """
    return to_roms_order(x) if isinstance(x, xr.DataArray) else x


def compute_density(
    temp: ArrayLike,
    salt: ArrayLike,
    z: ArrayLike | float = 0.0,
) -> ArrayLike:
    """Compute in-situ density with the ROMS equation of state.

    Parameters
    ----------
    temp : xarray.DataArray or numpy.ndarray
        Potential temperature [degC].
    salt : xarray.DataArray or numpy.ndarray
        Salinity [PSU].
    z : xarray.DataArray, numpy.ndarray or float, default 0.0
        Height z [m], positive upwards from the resting sea level z = 0 (so
        typically negative in the water column). Used as a proxy for
        pressure.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        In-situ density [kg m-3], of the same type as the inputs. DataArray
        results have dimensions ordered (time, s, eta, xi).

    Notes
    -----
    Equation of state from ROMS ``rho_eos.F``. Check value: T = 3 degC,
    S = 35.5 PSU, z = -5000 m gives 1050.3639165364 kg m-3.
    """
    A00 = +19092.56
    A01 = +209.8925
    A02 = -3.041638
    A03 = -1.852732e-3
    A04 = -1.361629e-5
    B00 = +104.4077
    B01 = -6.500517
    B02 = +0.1553190
    B03 = +2.326469e-4
    D00 = -5.587545
    D01 = +0.7390729
    D02 = -1.909078e-2
    E00 = +4.721788e-1
    E01 = +1.028859e-2
    E02 = -2.512549e-4
    E03 = -5.939910e-7
    F00 = -1.571896e-2
    F01 = -2.598241e-4
    F02 = +7.267926e-6
    G00 = +2.042967e-3
    G01 = +1.045941e-5
    G02 = -5.782165e-10
    G03 = +1.296821e-7
    H00 = -2.595994e-7
    H01 = -1.248266e-9
    H02 = -3.508914e-9
    Q00 = +999.842594
    Q01 = +6.793952e-2
    Q02 = -9.095290e-3
    Q03 = +1.001685e-4
    Q04 = -1.120083e-6
    Q05 = +6.536332e-9
    U00 = +0.824493e0
    U01 = -4.08990e-3
    U02 = +7.64380e-5
    U03 = -8.24670e-7
    U04 = +5.38750e-9
    V00 = -5.72466e-3
    V01 = +1.02270e-4
    V02 = -1.65460e-6
    W00 = +4.8314e-4

    temp, salt, z = _roms_order(temp), _roms_order(salt), _roms_order(z)
    sqrtS = np.sqrt(salt)
    den1 = (
        Q00
        + Q01 * temp
        + Q02 * temp**2
        + Q03 * temp**3
        + Q04 * temp**4
        + Q05 * temp**5
        + U00 * salt
        + U01 * salt * temp
        + U02 * salt * temp**2
        + U03 * salt * temp**3
        + U04 * salt * temp**4
        + V00 * salt * sqrtS
        + V01 * salt * sqrtS * temp
        + V02 * salt * sqrtS * temp**2
        + W00 * salt**2
    )
    K0 = (
        A00
        + A01 * temp
        + A02 * temp**2
        + A03 * temp**3
        + A04 * temp**4
        + B00 * salt
        + B01 * salt * temp
        + B02 * salt * temp**2
        + B03 * salt * temp**3
        + D00 * salt * sqrtS
        + D01 * salt * sqrtS * temp
        + D02 * salt * sqrtS * temp**2
    )
    K1 = (
        E00
        + E01 * temp
        + E02 * temp**2
        + E03 * temp**3
        + F00 * salt
        + F01 * salt * temp
        + F02 * salt * temp**2
        + G00 * salt * sqrtS
    )
    K2 = (
        G01
        + G02 * temp
        + G03 * temp**2
        + H00 * salt
        + H01 * salt * temp
        + H02 * salt * temp**2
    )
    bulk = K0 - K1 * z + K2 * z**2
    return (den1 * bulk) / (bulk + 0.1 * z)


def compute_potential_density(
    temp: ArrayLike,
    salt: ArrayLike,
    *,
    zref: float = 0.0,
) -> ArrayLike:
    """Compute the potential density anomaly.

    The density evaluated at reference height ``zref`` minus 1000 kg m-3.

    Parameters
    ----------
    temp : xarray.DataArray or numpy.ndarray
        Potential temperature [degC].
    salt : xarray.DataArray or numpy.ndarray
        Salinity [PSU].
    zref : float, default 0.0
        Reference height z [m], positive upwards from the resting sea level
        z = 0.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Potential density anomaly [kg m-3], of the same type as the inputs.

    See Also
    --------
    compute_density : The equation of state used.
    """
    return compute_density(temp, salt, zref) - 1000.0


def compute_buoyancy(
    temp: ArrayLike,
    salt: ArrayLike,
    *,
    zref: float = 0.0,
    rho0: float = DEFAULT_RHO0,
) -> ArrayLike:
    """Compute buoyancy from the potential density anomaly.

    ``b = -g * sigma / rho0`` with g = 9.81 m s-2, where ``sigma`` is the
    potential density anomaly referenced to ``zref``.

    Parameters
    ----------
    temp : xarray.DataArray or numpy.ndarray
        Potential temperature [degC].
    salt : xarray.DataArray or numpy.ndarray
        Salinity [PSU].
    zref : float, default 0.0
        Reference height z for the potential density [m], positive upwards
        from the resting sea level z = 0.
    rho0 : float, default 1025.0
        Boussinesq reference density [kg m-3].

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Buoyancy [m s-2], of the same type as the inputs.

    See Also
    --------
    compute_potential_density : The potential density anomaly used.
    """
    g = 9.81
    return -compute_potential_density(temp, salt, zref=zref) * g / rho0


def add_insitu_density(ds: xr.Dataset) -> xr.Dataset:
    """Add the in-situ density.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``temp`` and ``salt``, and either ``z_rho`` or the
        variables needed by :func:`~ucla_roms_post_processing.compute_z_rho`.

    Returns
    -------
    xarray.Dataset
        A new dataset with an ``insitu_density`` variable [kg m-3]. The input
        is not modified.

    See Also
    --------
    compute_density : The equation of state used.
    """
    z = compute_z_rho(ds)
    density = xr.apply_ufunc(
        compute_density,
        to_roms_order(ds["temp"]),
        to_roms_order(ds["salt"]),
        z,
        input_core_dims=[[], [], []],
        output_core_dims=[[]],
        dask="allowed",
    )
    density = density.assign_attrs(
        standard_name="sea_water_density",
        long_name="In-situ seawater density",
        units="kg m-3",
    )
    return ds.assign(insitu_density=density)


def add_potential_density(ds: xr.Dataset, zref: float = 0.0) -> xr.Dataset:
    """Add the potential density anomaly.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``temp`` and ``salt``.
    zref : float, default 0.0
        Reference height z [m], positive upwards from the resting sea level
        z = 0.

    Returns
    -------
    xarray.Dataset
        A new dataset with a ``potential_density`` variable [kg m-3]. The
        input is not modified.

    See Also
    --------
    compute_potential_density : The calculation used.
    """
    sigma = xr.apply_ufunc(
        compute_potential_density,
        to_roms_order(ds["temp"]),
        to_roms_order(ds["salt"]),
        input_core_dims=[[], []],
        output_core_dims=[[]],
        dask="allowed",
        kwargs={"zref": zref},
    )
    attrs = {
        "long_name": "Potential density anomaly",
        "units": "kg m-3",
    }
    if zref == 0.0:
        attrs["standard_name"] = "sea_water_sigma_theta"
    else:
        attrs["comment"] = f"Potential density anomaly referenced to zref={zref} m"
    return ds.assign(potential_density=sigma.assign_attrs(attrs))


def add_buoyancy(
    ds: xr.Dataset, zref: float = 0.0, rho0: float | None = None
) -> xr.Dataset:
    """Add the buoyancy.

    Parameters
    ----------
    ds : xarray.Dataset
        ROMS output with ``temp`` and ``salt``.
    zref : float, default 0.0
        Reference height z for the potential density [m], positive upwards
        from the resting sea level z = 0.
    rho0 : float, optional
        Boussinesq reference density [kg m-3]. By default the ``rho0``
        attribute of ``ds`` is used if present, otherwise 1025.0.

    Returns
    -------
    xarray.Dataset
        A new dataset with a ``buoyancy`` variable [m s-2]. The input is not
        modified.

    See Also
    --------
    compute_buoyancy : The calculation used.
    """
    if rho0 is None:
        rho0 = ds.attrs.get("rho0", DEFAULT_RHO0)
    buoyancy = xr.apply_ufunc(
        compute_buoyancy,
        to_roms_order(ds["temp"]),
        to_roms_order(ds["salt"]),
        input_core_dims=[[], []],
        output_core_dims=[[]],
        dask="allowed",
        kwargs={"zref": zref, "rho0": rho0},
    )
    buoyancy = buoyancy.assign_attrs(
        standard_name="specific_buoyancy",
        long_name="Seawater buoyancy",
        units="m s-2",
    )
    return ds.assign(buoyancy=buoyancy)
