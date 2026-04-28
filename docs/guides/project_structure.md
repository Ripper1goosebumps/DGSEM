# Project Structure

This project is organized by responsibility first, and by equation/example type second.
The goal is to keep the current 1D DGSEM implementation easy to extend toward 2D
without mixing geometry, physics, time stepping, and post-processing logic.

## Source Layout

The project now uses a `responsibility/dimension` split:

- `include/dgsem/core/1d/`
- `include/dgsem/core/2d/`
- `include/dgsem/equations/1d/`
- `include/dgsem/equations/2d/`
- `include/dgsem/boundaries/1d/`
- `include/dgsem/boundaries/2d/`
- `include/dgsem/fluxes/1d/`
- `include/dgsem/fluxes/2d/`
- `include/dgsem/limiters/1d/`
- `include/dgsem/limiters/2d/`
- `include/dgsem/operators/1d/`
- `include/dgsem/operators/2d/`
- `include/dgsem/time/1d/`
- `include/dgsem/time/2d/`

The `src/` tree mirrors the same categories.

## Compatibility

Legacy headers under `include/dgsem/*.hpp` and intermediate compatibility headers
such as `include/dgsem/core/reference_element_1d.hpp` are kept as forwarding
headers. This means existing 1D code can still include paths such as
`dgsem/mesh_1d.hpp`, while new code can directly use the dimension-aware layout.

## Example Layout

- `examples/1d/advection/`: linear advection demos and convergence studies
- `examples/1d/heat/`: heat-conduction demos and convergence studies
- `examples/1d/euler/`: Euler smooth-wave and shock-tube examples
- `examples/1d/mesh/`: mesh generation and visualization checks
- `examples/2d/advection/`
- `examples/2d/heat/`
- `examples/2d/euler/`
- `examples/2d/mesh/`

## Plotting Scripts

- `scripts/1d/advection/`
- `scripts/1d/heat/`
- `scripts/1d/euler/`
- `scripts/2d/advection/`
- `scripts/2d/heat/`
- `scripts/2d/euler/`

Each directory groups the post-processing tools for its corresponding examples.

## Regression Tests

- `tests/accuracy/1d/`: smooth-solution accuracy and convergence regression checks
- `tests/accuracy/2d/`
- `tests/robustness/1d/`: shock-tube positivity and stability regression checks
- `tests/robustness/2d/`
- `tests/common/1d/`: shared test helpers
- `tests/common/2d/`

## Suggested 2D Extension Path

When adding 2D support later, keep the same responsibility split:

- add 2D reference elements and meshes under `core/`
- add 2D equations under `equations/`
- add 2D boundary and flux strategies under `boundaries/` and `fluxes/`
- add `spatial_operator_2d` and `solver_2d` under `operators/`
- keep plotting and examples separated by physics and dimension
