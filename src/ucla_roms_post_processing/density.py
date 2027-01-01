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


# Coefficients of ROMS rho_eos.F, lowest power of temperature first: _Q holds
# Q00..Q05, _U holds U00..U04, and so on.
_Q = (+999.842594, +6.793952e-2, -9.095290e-3, +1.001685e-4, -1.120083e-6, +6.536332e-9)
_U = (+0.824493e0, -4.08990e-3, +7.64380e-5, -8.24670e-7, +5.38750e-9)
_V = (-5.72466e-3, +1.02270e-4, -1.65460e-6)
_W00 = +4.8314e-4
_A = (+19092.56, +209.8925, -3.041638, -1.852732e-3, -1.361629e-5)
_B = (+104.4077, -6.500517, +0.1553190, +2.326469e-4)
_D = (-5.587545, +0.7390729, -1.909078e-2)
_E = (+4.721788e-1, +1.028859e-2, -2.512549e-4, -5.939910e-7)
_F = (-1.571896e-2, -2.598241e-4, +7.267926e-6)
_G00 = +2.042967e-3
_G = (+1.045941e-5, -5.782165e-10, +1.296821e-7)  # G01, G02, G03
_H = (-2.595994e-7, -1.248266e-9, -3.508914e-9)


def _horner(x, coeffs):
    """Evaluate a polynomial in nested (Horner) form.

    Parameters
    ----------
    x : numpy.ndarray or float
        Argument.
    coeffs : tuple of float
        Coefficients, lowest power first.

    Returns
    -------
    numpy.ndarray or float
        ``sum(c * x**i for i, c in enumerate(coeffs))``.
    """
    result = coeffs[-1] * x + coeffs[-2]
    for c in coeffs[-3::-1]:
        result = result * x + c
    return result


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

    The polynomials are evaluated in nested (Horner) form. At z = 0 the
    secant bulk modulus cancels, so for a scalar ``z == 0`` only the
    one-atmosphere density is computed.
    """
    temp, salt, z = _roms_order(temp), _roms_order(salt), _roms_order(z)
    sqrt_salt = np.sqrt(salt)
    # one-atmosphere density
    den1 = _horner(temp, _Q) + salt * (
        _horner(temp, _U) + sqrt_salt * _horner(temp, _V) + _W00 * salt
    )
    if np.ndim(z) == 0 and z == 0:
        # the secant bulk modulus cancels: den1 * K / (K + 0)
        return den1
    # secant bulk modulus K = K0 - K1 z + K2 z^2
    K0 = _horner(temp, _A) + salt * (_horner(temp, _B) + sqrt_salt * _horner(temp, _D))
    K1 = _horner(temp, _E) + salt * (_horner(temp, _F) + _G00 * sqrt_salt)
    K2 = _horner(temp, _G) + salt * _horner(temp, _H)
    bulk = K0 + z * (K2 * z - K1)
    return den1 * bulk / (bulk + 0.1 * z)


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
    density = compute_density(ds["temp"], ds["salt"], compute_z_rho(ds))
    # replace, not merge: arithmetic can carry over the inputs' attributes
    density.attrs = {
        "standard_name": "sea_water_density",
        "long_name": "In-situ seawater density",
        "units": "kg m-3",
    }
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
        input is not modified. Its ``zref`` attribute records the reference
        height; for ``zref = 0`` it also has the CF standard name
        ``sea_water_sigma_theta``.

    See Also
    --------
    compute_potential_density : The calculation used.
    """
    sigma = compute_potential_density(ds["temp"], ds["salt"], zref=zref)
    attrs = {
        "long_name": "Potential density anomaly",
        "units": "kg m-3",
        "zref": zref,
    }
    if zref == 0.0:
        attrs["standard_name"] = "sea_water_sigma_theta"
    else:
        attrs["comment"] = f"Potential density anomaly referenced to zref={zref} m"
    # replace, not merge: arithmetic can carry over the inputs' attributes
    sigma.attrs = attrs
    return ds.assign(potential_density=sigma)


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
        A new dataset with a ``buoyancy`` variable [m s-2], with ``zref`` and
        ``rho0`` attributes recording the values used. The input is not
        modified.

    See Also
    --------
    compute_buoyancy : The calculation used.
    """
    if rho0 is None:
        rho0 = ds.attrs.get("rho0", DEFAULT_RHO0)
    buoyancy = compute_buoyancy(ds["temp"], ds["salt"], zref=zref, rho0=rho0)
    # replace, not merge: arithmetic can carry over the inputs' attributes
    # CF has no standard name for buoyancy.
    buoyancy.attrs = {
        "long_name": "Seawater buoyancy",
        "units": "m s-2",
        "zref": zref,
        "rho0": rho0,
    }
    return ds.assign(buoyancy=buoyancy)
