# UCLA-ROMS-post-processing

[![CI](https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing/actions/workflows/ci.yml/badge.svg)](https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25902570.svg)](https://doi.org/10.5281/zenodo.25902570)

Post-processing of UCLA ROMS output with xarray: s-coordinate heights, seawater density and
buoyancy, and Ertel potential vorticity on curvilinear grids.

## What it provides

- Heights of the rho and w levels from the s-coordinate stretching, for both ROMS vertical
  transformations (`Vtransform` 1 and 2).
- In-situ density, potential density and buoyancy from the ROMS nonlinear equation of state
  (`rho_eos.F`).
- Hydrostatic Ertel potential vorticity, including the curvilinear metric terms in the
  relative vorticity.
- Helpers to turn `ocean_time` into a datetime coordinate.

All functions work on NumPy-backed and lazy, dask-backed datasets.

## Installation

Requires Python 3.10 or later.

```bash
uv add git+https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing
# or
pip install git+https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing
```

To pin a release, append its tag, e.g.
`git+https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing@v0.1.0`. The
[changelog](CHANGELOG.md) lists what changed in each release.

## Input data

The functions work on an `xarray.Dataset` of UCLA ROMS output (joined files, not per-node
partial files) with the grid file merged in. For example, open the history files with
`xr.open_mfdataset` and combine them with the grid file using `xr.merge`. If you want to use
`add_time_coordinate`, open the output with `decode_times=False`.

| Name | Source | Used by |
|---|---|---|
| `temp`, `salt` | history file | density and buoyancy |
| `u`, `v` | history file | potential vorticity |
| `zeta` | history file | level heights |
| `ocean_time` | history file | time helpers |
| `h` | grid file | level heights |
| `pm`, `pn`, `f` | grid file | potential vorticity |
| `hc`, `Cs_r`, `Cs_w` | global attributes | level heights |
| `Vtransform`, `rho0` | global attributes (optional) | level heights (default 2), buoyancy (default 1025 kg m-3) |

The usual ROMS dimension names are expected: `s_rho`, `s_w`, `eta_rho`, `xi_rho`, `eta_v`
and `xi_u`, plus `time`. An `s_w` dimension must be present, which is the case when the
output contains at least one w-level variable.

## Order of operations

Each `add_*` function returns a new dataset and leaves its input unchanged, like xarray's
own methods, so the calls can be chained. Call them in this order:

1. `add_s_coordinates(ds)`: adds the `s_rho` and `s_w` coordinate values.
2. `add_grid_stretching(ds, Vtransform=2)`: moves `Cs_r` and `Cs_w` from the global
   attributes to variables and records the vertical transformation. UCLA ROMS uses
   `Vtransform=2`.
3. `add_z_coordinates(ds)` (optional): stores the level heights `z_rho` and `z_w`. If
   they aren't stored, later steps compute them as needed with `compute_z_rho` and
   `compute_z_w`.
4. `add_insitu_density(ds)`, `add_potential_density(ds, zref=0.0)` and
   `add_buoyancy(ds, zref=0.0, rho0=None)`: add `insitu_density`, `potential_density` and
   `buoyancy`. Only the in-situ density needs the level heights, and so steps 1 and 2.
5. `add_potential_vorticity(ds, tracer="buoyancy")`: adds `potential_vorticity`. This
   needs `buoyancy` (or the variable named by `tracer`), `u`, `v`, `f`, `pm` and `pn`.

```python
import ucla_roms_post_processing as urpp

ds = urpp.add_s_coordinates(ds)
ds = urpp.add_grid_stretching(ds)
ds = urpp.add_z_coordinates(ds)
ds = urpp.add_buoyancy(ds)
ds = urpp.add_potential_vorticity(ds)
```

Time can be handled at any point:
1. `make_ocean_time_dim(ds)` makes `ocean_time` the time dimension.
2. `add_time_coordinate(ds, origin)` then adds a datetime `time` coordinate, where `origin`
   is the model time origin as a `numpy.datetime64`.

Each function also has a `compute_*` counterpart that returns the variable on its own
instead of a new dataset: `compute_z_rho`, `compute_z_w`, `compute_density`,
`compute_potential_density`, `compute_buoyancy` and `compute_potential_vorticity`. The
density functions also accept plain NumPy arrays.

## Conventions

- `z` is a height in metres, positive upwards from the resting sea level z = 0. The bottom
  is at z = −h and the free surface at z = ζ.
- Variables stay on their ROMS grid points. Potential vorticity is returned at rho-points on
  the `s_rho` levels.
- Results have their dimensions ordered `(time, s, eta, xi)`, as ROMS writes them, whatever
  the order of the input.
- Density, buoyancy and potential vorticity carry `units` and `long_name` attributes. The
  level heights `z_rho` and `z_w` are in metres.

## Dask and memory

- Results keep the chunks of their inputs. Chunking by time, e.g. `chunks={"time": 1}`,
  works well.
- Each time step is then processed independently, and peak memory is set by the number of
  threads or workers, not by the length of the run.
- Potential vorticity needs roughly six 4-D fields of one time step in memory per thread,
  or about eleven if buoyancy is computed in the same graph.
- Computing or saving `buoyancy` first reduces that cost, and so does limiting the number
  of workers.

## Numerical notes

The potential vorticity is the hydrostatic Ertel PV,
q = (f + ζ) b_z − v_z b_x + u_z b_y. Vertical velocity terms are neglected. It is evaluated
directly in ROMS's s-coordinates, so no slope corrections are needed. The module docstring
of [`potential_vorticity.py`](src/ucla_roms_post_processing/potential_vorticity.py) gives the
full derivation. In brief:

- **Vertical derivatives** use a centred stencil two cells wide, (q[k+1] − q[k−1]) / 2.
  The vertical spacing comes from the same stencil applied to `z_rho`, so fields that are
  linear in z are differentiated exactly on stretched grids.
  - This differs from ROMS's own N² (`bvf`), which uses one-cell differences at the
    w-levels.
  - The centred stencil can't see level-to-level (2Δz) oscillations.
- **Relative vorticity** includes the curvilinear metric terms. It is computed in
  circulation form at psi-points with ROMS's staggered grid metrics, then averaged to
  rho-points. The metric terms vanish on uniform grids but can be significant on grids with
  varying resolution.
- **Edges:** the top and bottom s-levels and the outer ring of horizontal points are NaN,
  because the stencils run off the domain there.
- **Buoyancy** is computed from potential density referenced to `zref` (default the resting
  sea level z = 0). It is not the locally referenced density ROMS uses for its N², so the
  two stratifications can differ slightly at depth.

## Development

```bash
git clone https://github.com/Stanford-Thomas-Group/UCLA-ROMS-post-processing
cd UCLA-ROMS-post-processing
uv sync
```

CI runs these checks on every pull request into `main`:

```bash
uv run ruff check
uv run ruff format --check
uv run numpydoc lint src/ucla_roms_post_processing/*.py
uv run pytest
```

- `main` is protected: work on a branch and open a pull request. The CI checks must pass
  before it can be merged.
- Every public function needs a complete numpy-style docstring. Ruff and numpydoc enforce
  this.
- Add a line for any user-visible change under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).

### Making a release

1. On a branch, set the new `version` in `pyproject.toml`, and update `version` and
   `date-released` in `CITATION.cff`. In `CHANGELOG.md`, move the "Unreleased" entries under
   a heading for the new version and date, and update the comparison links at the bottom.
   The tests check that the three files agree.
2. Open a pull request and merge it.
3. Tag the merge commit on `main` and push the tag:

   ```bash
   git switch main && git pull
   git tag -a v0.2.0 -m "v0.2.0"
   git push origin v0.2.0
   ```

4. On GitHub, draft a release from the tag and paste in its changelog entry.

## Citing

If you use this package in published work, please cite it. GitHub's "Cite this repository"
button, generated from [CITATION.cff](CITATION.cff), gives the citation.

Each release is archived on Zenodo. The DOI
[10.5281/zenodo.25902570](https://doi.org/10.5281/zenodo.25902570) always resolves to the
latest release; the Zenodo record lists a DOI for each version, which is better for citing
the exact version you used.

## License

MIT. See [LICENSE](LICENSE).
