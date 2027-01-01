"""Dimension order of ROMS variables.

ROMS writes every variable with its dimensions ordered (time, s, eta, xi), and
the package keeps that order. Results are built in that order from the start
rather than transposed at the end. xarray orders a result's dimensions by
their first appearance among the operands and transposes any operand that
disagrees, so each expression puts its operand with the most dimensions first
and combines lower-dimensional operands only when their dimensions are
trailing (numpy broadcasting). With inputs already in ROMS order no transpose
enters the dask graph.
"""

S_DIMS = frozenset({"s_rho", "s_w"})
ETA_DIMS = frozenset({"eta_rho", "eta_u", "eta_v", "eta_psi"})
XI_DIMS = frozenset({"xi_rho", "xi_u", "xi_v", "xi_psi"})


def _rank(dim: str) -> int:
    """Position class of a dimension: other (e.g. time) < s < eta < xi.

    Parameters
    ----------
    dim : str
        Dimension name.

    Returns
    -------
    int
        0 for dimensions other than s, eta or xi, then 1, 2 and 3.
    """
    if dim in S_DIMS:
        return 1
    if dim in ETA_DIMS:
        return 2
    if dim in XI_DIMS:
        return 3
    return 0


def roms_order(dims) -> tuple:
    """Sort dimension names into ROMS order.

    Parameters
    ----------
    dims : iterable of str
        Dimension names.

    Returns
    -------
    tuple of str
        The names ordered (other, s, eta, xi). Other dimensions such as time
        keep their relative order.
    """
    return tuple(sorted(dims, key=_rank))


def to_roms_order(obj):
    """Transpose a DataArray or Dataset into ROMS dimension order.

    This costs nothing when the input is already in ROMS order: xarray returns
    a shallow copy and no transpose is added to a dask graph.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Object to reorder.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        ``obj`` with every variable's dimensions in ROMS order.
    """
    return obj.transpose(*roms_order(obj.dims))
