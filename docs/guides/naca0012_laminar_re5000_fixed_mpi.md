# Fixed-grid laminar NACA0012 reference case

This executable solves the steady two-dimensional compressible
Navier--Stokes equations around a unit-chord NACA0012 airfoil at

- \(M_\infty=0.5\);
- \(\alpha=0^\circ\);
- \(Re_c=5000\);
- \(\gamma=1.4\) and \(Pr=0.72\);
- an adiabatic no-slip wall and a uniform subsonic farfield.

The case has its own main program,
`examples/2d/navier_stokes/main_2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi.cpp`,
and its own CMake target. It neither includes nor compiles the AMR main
program. The executable only reuses common library operators, MPI
communication, restart, force-integration, and output components.

All steady advancement paths store their local solution in the distributed
forest container. In this main program the minimum and maximum tree levels
are both zero, initial adaptation and all topology transactions are disabled,
and the Morton ownership partition is never changed during the solve. Thus
the committed mesh remains bit-for-bit topologically fixed.

## Production fixed grid

The committed body-fitted O-grid has 192 circumferential by 64 wall-normal
elements:

| Quantity | Value |
|---|---:|
| Fixed quadrilateral elements | 12288 |
| DG polynomial degree | 3 |
| Solution nodes per variable | 196608 |
| Geometry degree | 3 |
| Airfoil wall faces | 192 |
| Farfield radius | \(20c\) |
| First wall-normal element height | \(0.0025c\) |
| Wall-normal growth ratio | 1.111578737 |

This is the one-level global refinement of the existing 96 by 32 O-grid.
It follows the 3072/12288/49152-element global-refinement sequence used by
Hartmann and Houston for this exact NACA0012 flow. At \(p=3\), the production
grid has 196608 solution points per variable, 1.37 times the 143360 independent
cell-average unknowns per variable in the finite-volume reference mesh cited
in the accompanying VFV thesis. It retains a wall-normal first layer four
times finer than the AMR root grid.

Regenerate it with

```bash
python3 scripts/2d/mesh/generate_naca0012_boundary_layer_mesh.py \
  --circumferential-elements 192 \
  --radial-elements 64 \
  --geometry-degree 3 \
  --farfield-radius 20 \
  --first-layer-height 0.0025 \
  --output examples/2d/mesh/data/naca0012_laminar_re5000_fixed_reference.mesh \
  --quality-output examples/2d/mesh/data/naca0012_laminar_re5000_fixed_reference_mesh_quality.csv
```

## Selectable steady marching

The fixed-grid target keeps point-block LU-SGS as its default and provides two
explicit element-local pseudo-time schemes: `forward-euler-lts` and
`ssprk3-lts`. All three paths use the same complete Rusanov /
Ranocha-flux-differencing / BR1 Navier--Stokes residual, initial condition,
boundary conditions, positivity hook, force calculation, and steady stopping
test. Only the pseudo-time update changes.

### LU-SGS

| Setting | Default |
|---|---:|
| Initial pseudo-CFL | 1 |
| Maximum pseudo-CFL | 10 |
| CFL continuation | residual-driven SER |
| Maximum SER growth per residual check | 2 |
| Correction relaxation | 0.8 |
| Residual check interval | 50 iterations |
| Scaled residual tolerance | \(10^{-10}\) |
| Required consecutive checks | 3 |
| Maximum iterations | 100000 |

The virtual CFL of 40 in the supplied finite-volume reference is not used as
a DG default. For this exact NACA0012 case, Hartmann and Houston instead use
a fully implicit damped Newton method with GMRES and ILU; their result does
not provide a transferable LU-SGS CFL.

This executable retains the available point-block LU-SGS solver and controls
its pseudo-time step with switched evolution relaxation (SER). At every
residual check,

\[
\mathrm{CFL}_{k+1} =
\operatorname{clip}\left(
\mathrm{CFL}_k\frac{\lVert R_k\rVert}{\lVert R_{k+1}\rVert},
\mathrm{CFL}_{\min},\mathrm{CFL}_{\max}\right).
\]

The per-check growth limiter prevents one noisy residual sample from causing
a large jump. If the physicality line search damps a correction, the next CFL
is reduced in the same proportion. The ceiling of 10 is a conservative
default for the current MPI block-Jacobi/LU-SGS preconditioner, not a
universal DG constant. It should only be raised after a rank-count-specific
pilot run shows monotone residual decay without repeated physicality
backtracks.

### Forward Euler and SSPRK3 with local time stepping

Both explicit options start at CFL 0.02 and use residual-driven SER between
the configurable bounds \(10^{-4}\) and 0.2. For every owned element \(K\),
they compute

\[
\Delta\tau_K =
\frac{\mathrm{CFL}}
{(2p+1)\rho_{c,K}+(p+1)^4\rho_{v,K}},
\]

with the curved-element metric estimates

\[
\rho_{c,K}=\max_{i\in K}\left[
\frac{q_K}{2}\left(
\lVert\nabla r\rVert_i+\lVert\nabla s\rVert_i\right)
\right],
\qquad
\rho_{v,K}=\max_{i\in K}\left[
\frac{\nu_K}{4}
\left(\lVert\nabla r\rVert_i^2+
      \lVert\nabla s\rVert_i^2\right)\right].
\]

Here \(q_K\) and \(\nu_K\) are maxima over all element nodes and face-neighbor
states. Thus an MPI interface exchanges only neighboring traces; it does not
perform a global minimum reduction. The factors \(2p+1\) and \((p+1)^4\)
account for the convective and BR1 viscous DG spectral growth, while the
physical inverse metrics retain the wall-normal scale of the curved O-grid.

Because `computeNavierStokesRHS` already returns the mass-inverted DG
residual, one Forward Euler-LTS iteration is

\[
U^{m+1}=U^m+D_{\Delta\tau(U^m)}R(U^m).
\]

SSPRK3-LTS applies the three Shu--Osher stages and recomputes
\(D_{\Delta\tau}\) from each stage state. This costs three complete
Navier--Stokes residual evaluations per accepted iteration, versus one for
Forward Euler, but has a substantially larger nonlinear stability margin.
The local preconditioner is state dependent, so stage-local recomputation is
intentional; pseudo-time accuracy is not the objective, and both methods have
the same steady fixed point \(R(U)=0\).

After every stage the existing positivity hook is applied and all ranks check
the updated state. If any rank rejects a stage, the complete iteration is
rolled back, the trial CFL is halved, and the stage sequence is retried. The
history records requested and accepted CFL values, the number of backtracks,
and RHS evaluations. Global minimum and maximum steps are reduced only for
diagnostics and pseudo-time bookkeeping; they never replace the element-local
values in an explicit update.

Run the robust three-stage mode with:

```bash
mpirun -np 64 \
  build_mpi/dgsem2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi_example \
  --steady-solver ssprk3-lts \
  --lts-initial-cfl 0.02 \
  --lts-max-cfl 0.2 \
  --output-dir /path/to/ssprk3_lts_run \
  --checkpoint /path/to/ssprk3_lts_run/final.restart
```

Use `--steady-solver forward-euler-lts` with the same `--lts-*` controls for
the one-stage comparison. Compare residual reduction per RHS evaluation and
wall time, not only the outer iteration count.

The run stops only after the scaled full Navier--Stokes residual and integrated
forces have both stabilized. A large pseudo-time ceiling is used so that the
residual criterion, rather than an arbitrary final time, normally terminates
the calculation. The 100000-iteration default is a safety ceiling rather than
a convergence target: a successful run should report `steady convergence
criteria`, while `maximum iterations` means that the result is not yet a
reference solution.

## Build and run

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi \
  --target dgsem2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi_example \
  -j

mpirun -np 64 \
  build_mpi/dgsem2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi_example
```

The default output directory is
`docs/results/2d/navier_stokes/naca0012_laminar_re5000_fixed_mpi`.
For production runs, place output on a fast scratch filesystem:

```bash
mpirun -np 64 \
  build_mpi/dgsem2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi_example \
  --output-dir /path/to/run \
  --checkpoint /path/to/run/final.restart
```

For a SLURM cluster, edit the account/partition and resource lines in
`scripts/2d/navier_stokes/run_2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi.slurm`,
then submit from the repository root:

```bash
cmake -S . -B build_hpc \
  -DDGSEM_ENABLE_MPI=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_hpc \
  --target dgsem2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi_example \
  -j

DGSEM_RUN_ROOT=/scratch/$USER/dgsem_runs \
  sbatch \
  scripts/2d/navier_stokes/run_2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi.slurm
```

The SLURM template accepts the steady solver, explicit LTS initial CFL, an
iteration override, and a restart produced by a previous run:

```bash
DGSEM_RUN_ROOT=/scratch/$USER/dgsem_runs \
DGSEM_STEADY_SOLVER=ssprk3-lts \
DGSEM_LTS_INITIAL_CFL=0.02 \
DGSEM_MAX_ITERATIONS=100000 \
DGSEM_RESTART=/scratch/$USER/previous/final.restart \
  sbatch \
  scripts/2d/navier_stokes/run_2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi.slurm
```

The template starts with 64 MPI ranks, or 192 elements per rank. Benchmark 32,
64, and 128 ranks before using more. LU-SGS lags inter-rank couplings in its
parallel block-Jacobi split. Forward Euler-LTS exchanges traces once per
iteration, while SSPRK3-LTS does so three times. In all cases excessive
partitioning can increase communication and iteration cost. Keep one MPI rank
per physical core, request exclusive cores, and avoid simultaneous
multithreading unless a machine-specific scaling test proves beneficial.

Useful robustness overrides are:

```bash
# More conservative SER bounds for a difficult restart.
--lusgs-initial-cfl 0.5 --lusgs-max-cfl 5 \
  --lusgs-ser-max-growth 1.25

# Carefully test a larger ceiling only after the default is stable.
--lusgs-max-cfl 15 --lusgs-ser-max-growth 1.5
```

Explicit LTS controls are shared by Forward Euler and SSPRK3:

```bash
--lts-initial-cfl 0.02 --lts-min-cfl 1e-4 \
  --lts-max-cfl 0.2 --lts-ser-max-growth 1.2 \
  --lts-max-backtracks 20
```

Plot all solution, surface, and convergence outputs with

```bash
python3 \
  scripts/2d/navier_stokes/plot_2d_navier_stokes_naca0012_laminar_re5000_lusgs_amr_mpi.py \
  --input-dir /path/to/run \
  --prefix naca0012_laminar_re5000_fixed \
  --case-label "NACA0012 M=0.5 Re=5000 fixed p=3"
```

The plotting script automatically selects the LU-SGS, Forward Euler-LTS, or
SSPRK3-LTS convergence-history file found in the run directory.

## Reference checks

The final summary reports pressure and viscous drag separately. Fine-grid
SIPDG reference values for the same analytical airfoil and normalization are

\[
C_{d,p}=0.0222875,\qquad
C_{d,f}=0.032535,\qquad
C_d=0.0548225.
\]

Also check:

- \(|C_l|\) approaches zero and upper/lower surface curves are symmetric;
- the full residual reaches the requested tolerance instead of stopping only
  on force stagnation;
- \(C_p\) and \(C_f\) reproduce the trailing-edge separation near
  \(x/c\approx0.81\);
- a separately generated 384 by 128 verification result changes the integrated
  drag and surface curves only by the chosen reference tolerance relative to
  the committed 192 by 64 production grid before claiming grid independence.

The committed 12288-element grid is the production reference candidate, not
proof by itself of grid independence. The final bullet is still the required
verification step for publication-quality reference data; the 49152-element
mesh is therefore a verification configuration rather than the production
default.

## Primary references

- R. Hartmann and P. Houston, *Symmetric Interior Penalty DG Methods for the
  Compressible Navier--Stokes Equations I: Method Formulation*,
  [DLR record](https://elib.dlr.de/44199/).
- R. Hartmann, *Discontinuous Galerkin methods for compressible flows*,
  NIA06 presentation; the exact NACA0012 case uses damped Newton with
  GMRES/ILU,
  [DLR PDF](https://elib.dlr.de/46769/1/nia06.pdf).
- M. Ceze and K. Fidkowski, *A Robust Adaptive Solution Strategy for
  High-Order Implicit CFD Solvers*, including SER and physicality-aware CFL
  control,
  [University of Michigan PDF](https://websites.umich.edu/~kfid/MYPUBS/Ceze_Fidkowski_2011.pdf).
- R. C. Swanson and S. Langer, *Steady-state laminar flow solutions for NACA
  0012 airfoil*, Computers & Fluids 126 (2016), 102--128,
  [DOI](https://doi.org/10.1016/j.compfluid.2015.11.009).
- F. Manzanero et al., *HORSES3D: A high-order discontinuous Galerkin solver
  for flow simulations and multi-physics applications*, Computer Physics
  Communications 287 (2023), 108700,
  [DOI](https://doi.org/10.1016/j.cpc.2023.108700).
- J. Du et al., *Adaptive local discontinuous Galerkin methods with
  semi-implicit time discretizations for the Navier--Stokes equations*,
  Advances in Aerodynamics 4 (2022),
  [DOI](https://doi.org/10.1186/s42774-022-00110-4).
