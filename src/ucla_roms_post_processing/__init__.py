"""Post processing tools for UCLA ROMS output."""

from importlib.metadata import version

from .density import (
    add_buoyancy,
    add_insitu_density,
    add_potential_density,
    compute_buoyancy,
    compute_density,
    compute_potential_density,
)
from .grid import (
    add_grid_stretching,
    add_s_coordinates,
    add_z_coordinates,
    compute_z_rho,
    compute_z_w,
    get_vtransform,
)
from .potential_vorticity import add_potential_vorticity, compute_potential_vorticity
from .time import add_time_coordinate, make_ocean_time_dim

__version__ = version("ucla-roms-post-processing")

__all__ = [
    "add_buoyancy",
    "add_grid_stretching",
    "add_insitu_density",
    "add_potential_density",
    "add_potential_vorticity",
    "add_s_coordinates",
    "add_time_coordinate",
    "add_z_coordinates",
    "compute_buoyancy",
    "compute_density",
    "compute_potential_density",
    "compute_potential_vorticity",
    "compute_z_rho",
    "compute_z_w",
    "get_vtransform",
    "make_ocean_time_dim",
]
