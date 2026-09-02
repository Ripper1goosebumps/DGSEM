# AGARD NACA0012 HOHQMesh grids

The viscous \(M_\infty=0.5,\ Re_c=5000\) boundary-layer O-grid is generated
separately by
`scripts/2d/mesh/generate_naca0012_boundary_layer_mesh.py`. It is not an
HOHQMesh background/refinement-line grid: its explicit wall-normal layers
are required to resolve the laminar boundary layer. See
`docs/guides/naca0012_laminar_re5000_amr_mpi.md`.

## AGARD03

These controls generate three geometrically identical, unstructured
quadrilateral meshes for the symmetric inviscid AGARD03 case. The only
comparison variable is the circular farfield radius.

| Parameter | Value |
|---|---:|
| Airfoil | closed-trailing-edge NACA0012 |
| Geometry/order written by HOHQMesh | 3 |
| Mesh format | ISM-v2 |
| Farfield center | `(0.5c, 0)` |
| Farfield radii | `75c`, `100c`, `150c` (four exact rational quarter-circle segments) |
| Background size | `8c` |
| Airfoil-line size/width | `0.06c` / `0.12c` |
| Leading-edge size/radius | `0.03c` / `0.20c` |
| Trailing-edge size/radius | `0.03c` / `0.20c` |
| Wake line | `x/c = 0.8` to `40`, `h=0.50c`, width `4c` |
| Smoother | `LinearAndCrossBarSpring`, 50 iterations |

Run HOHQMesh from the repository root so that the relative output paths in
the controls resolve correctly:

```bash
/path/to/HOHQMesh -f examples/2d/mesh/hohq/naca0012_agard03_r75.control
/path/to/HOHQMesh -f examples/2d/mesh/hohq/naca0012_agard03_r100.control
/path/to/HOHQMesh -f examples/2d/mesh/hohq/naca0012_agard03_r150.control
```

The generated outer boundary is named `Farfield`; the two slip-wall
segments are named `AirfoilTop` and `AirfoilBottom`.

HOHQMesh's per-element statistics output is disabled to avoid creating three
large text files. A compact validation summary is stored in
`../data/naca0012_agard03_mesh_quality.csv`.

The meshes use the full closed airfoil as an inner boundary. Their geometry is
exactly symmetric, but the unstructured topology is not an exact node-for-node
reflection. HOHQMesh's `:symmetry` reflection mode was not used because, for
this sharp leading/closed trailing-edge half-domain at these scale ratios, it
produced elements with negative high-order Jacobians. Surface-pressure and
lift symmetry should therefore be checked as part of the converged-solution
assessment.

## AGARD04 and AGARD05

`naca0012_agard04_r48.control` generates the default grid for the symmetric
supersonic I6/AGARD04 case, \(M_\infty=1.20\) and
\(\alpha=0^\circ\).  Its outer-boundary radius follows the canonical
Pulliam--Barton calculation.  Unlike the AGARD03 grids, its static
refinement is concentrated ahead of the leading edge and along the two weak
trailing-edge shocks.

The I7/AGARD05 case, \(M_\infty=1.20\) and \(\alpha=7^\circ\), deliberately
reuses this same grid. This follows the canonical comparison, in which
AGARD04 and AGARD05 used the same C-grid. Keeping the root mesh fixed also
makes the angle-of-attack effect unambiguous; runtime AMR is free to move
refinement toward the asymmetric bow shock and the dominant upper
trailing-edge shock.

| Parameter | Value |
|---|---:|
| Airfoil | closed-trailing-edge NACA0012 |
| Geometry/order written by HOHQMesh | 3 |
| Mesh format | ISM-v2 |
| Circular farfield | center `(0.5c, 0)`, radius `48c` |
| Background size | `6c` |
| Airfoil-line size/width | `0.05c` / `0.14c` |
| Leading-edge size/radius | `0.025c` / `0.35c` |
| Bow-shock seed band | `x/c=-0.15`, `h=0.08c`, width `0.30c` |
| Trailing-edge size/radius | `0.03c` / `0.20c` |
| Broad trailing-shock seed band | `x/c=0.85` to `6`, `h=0.50c`, width `4c` |
| Smoother | `LinearAndCrossBarSpring`, 50 iterations |

Generate it from the repository root:

```bash
/path/to/HOHQMesh -f examples/2d/mesh/hohq/naca0012_agard04_r48.control
```

The root grid only seeds the expected discontinuity regions.  The density
Loehner indicator is responsible for following the actual detached bow shock
during the run.  The generated mesh has 2018 root elements and a positive
minimum DGSEM Jacobian of `3.35189e-5`; the compact generator/import check is
stored in `../data/naca0012_agard04_mesh_quality.csv`.
