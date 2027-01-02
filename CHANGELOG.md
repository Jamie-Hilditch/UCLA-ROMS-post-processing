# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
version is 0.x, minor releases may include breaking changes.

## [Unreleased]

## [0.1.0] - 2027-01-02

First release.

### Added

- Heights of the rho and w levels (`compute_z_rho`, `compute_z_w`, `add_z_coordinates`) for
  both ROMS vertical transformations, `Vtransform` 1 and 2, with `add_s_coordinates`,
  `add_grid_stretching` and `get_vtransform` to prepare the dataset.
- In-situ density, potential density anomaly and buoyancy from the ROMS nonlinear equation
  of state (`rho_eos.F`): `compute_density`, `compute_potential_density`,
  `compute_buoyancy` and their `add_*` counterparts, with CF attributes.
- Hydrostatic Ertel potential vorticity (`compute_potential_vorticity`,
  `add_potential_vorticity`) on curvilinear grids, including the metric terms in the
  relative vorticity and a vertical spacing consistent with the vertical derivatives.
- Time helpers: `make_ocean_time_dim`, and `add_time_coordinate`, which rounds `ocean_time`
  to a datetime coordinate in a chosen unit (milliseconds by default).
- Support for NumPy-backed and lazy, dask-backed datasets. Results are returned in ROMS
  dimension order (time, s, eta, xi), and the `add_*` functions return new datasets without
  modifying their input.

[Unreleased]: https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing/releases/tag/v0.1.0
