# Laminar NACA0012 at Mach 0.5 and Reynolds 5000

This case solves the two-dimensional compressible Navier--Stokes equations
around a unit-chord NACA0012 airfoil at

- freestream Mach number \(M_\infty=0.5\);
- angle of attack \(\alpha=0^\circ\);
- chord Reynolds number \(Re_c=5000\);
- ratio of specific heats \(\gamma=1.4\);
- Prandtl number \(Pr=0.72\);
- adiabatic no-slip airfoil and uniform subsonic farfield.

It is the physical configuration of Example 6 in Meng and Xu (2022), not the
different \(M=0.8,\alpha=10^\circ\) viscous NACA0012 example shipped with
Trixi. The Trixi example is used only to select compatible numerical choices:
degree-three DGSEM, a local Lax--Friedrichs/Rusanov surface flux, an adiabatic
no-slip viscous wall, and a nominal final time of 10. The executable retains
Trixi's RDPK3SpFSAL49 integrator as an option, but defaults to the same
five-stage SSPRK54 scheme used by the repository's other MPI NACA0012 cases.
For this CFL-limited viscous calculation, SSPRK54 avoids the error-estimator
and rejected-attempt overhead of adaptive RDPK while preserving a
positivity check after every Runge--Kutta stage.

## Nondimensional state and viscosity

The implementation uses

| Quantity | Value |
|---|---:|
| \(\rho_\infty\) | 1 |
| \(p_\infty\) | 1 |
| \(a_\infty=\sqrt{\gamma p_\infty/\rho_\infty}\) | 1.1832159566 |
| \(u_\infty=M_\infty a_\infty\) | 0.5916079783 |
| \(c\) | 1 |
| \(\mu=\rho_\infty u_\infty c/Re_c\) | \(1.1832159566\times10^{-4}\) |
| \(Pr\) | 0.72 |

The uniform freestream initializes the domain. The inviscid part of the
airfoil boundary is a slip wall, while the BR1 viscous operator imposes zero
wall velocity and zero normal heat flux. The outer circle uses a subsonic
characteristic Euler condition and freestream-velocity/adiabatic viscous
condition.

## Boundary-layer O-grid

Generate the committed ISM-V2 mesh with

```bash
python3 scripts/2d/mesh/generate_naca0012_boundary_layer_mesh.py
```

The generator uses the \(-0.1015x^4\) NACA0012 formula up to its first
zero-thickness root \(x=1.0089304113651427\), then rescales both coordinates
to unit chord. Arc-length parameterization avoids a degenerate high-order
mapping at the closed sharp trailing edge.

| Mesh parameter | Default |
|---|---:|
| Topology | body-fitted O-grid |
| Circumferential root elements | 96 |
| Wall-normal root elements | 32 |
| Root elements | 3072 |
| Geometry degree | 3 |
| Farfield radius | \(20c\) |
| First wall-normal element height | \(0.01c\) |
| Wall-normal growth ratio | 1.20619826 |
| DG-node minimum Jacobian, \(p=3\) | \(7.45917\times10^{-6}\) |

For degree three, the first interior GLL node lies at about
\(0.2764h_1=0.00276c\). A flat-plate estimate at \(Re_c=5000\) gives
\(y^+\) close to one near the rear chord; the computed wall shear should be
used for the final \(y^+\) check.

The boundary-layer root cells touching the airfoil are intentionally capped
at AMR level zero. Isotropically splitting these already anisotropic cells
would reduce the explicit viscous time step without improving the
wall-normal design. Vorticity-based AMR remains active in the outer
boundary-layer rows, leading/trailing-edge neighborhoods, and wake.

## Numerical defaults

| Setting | Default |
|---|---:|
| DG polynomial degree | 3 |
| Hyperbolic surface flux | Rusanov |
| Volume flux | Ranocha flux differencing |
| Viscous discretization | BR1 |
| Steady solver | explicit (default), implicit LU-SGS optional |
| Time integrator | SSPRK54 |
| Optional integrators | SSPRK3, adaptive RDPK3SpFSAL49 |
| RDPK absolute/relative tolerance | \(10^{-7}/10^{-7}\) |
| Hyperbolic/parabolic CFL | 0.4 / 0.25 |
| Final time | 10 |
| AMR indicator | vorticity Löhner |
| AMR levels | 0--1 |
| Medium/maximum thresholds | 0.02 / 0.08 |
| AMR interval | 20 accepted steps |
| Coarsening delay | 5 AMR checks |
| Indicator wave filter | 0.2 |
| Log/history interval | 500 accepted steps |
| Dynamic MPI load balancing | enabled |
| Density/pressure positivity hook | enabled |

Use `--max-level 2` for a refinement study, but expect a substantially
smaller viscous time step. Use `--max-airfoil-level 1` only as a deliberate
near-wall grid-sensitivity test.

## Build and run

```bash
cmake -S . -B build_mpi
cmake --build build_mpi \
  --target dgsem2d_navier_stokes_naca0012_laminar_re5000_amr_mpi_example \
  -j

mpirun -np 128 \
  build_mpi/dgsem2d_navier_stokes_naca0012_laminar_re5000_amr_mpi_example \
  --time-integrator ssprk54 \
  --t-end 10 \
  --analysis-interval 500 \
  --output-dir docs/results/2d/navier_stokes/naca0012_laminar_re5000_amr_mpi \
  --checkpoint docs/results/2d/navier_stokes/naca0012_laminar_re5000_amr_mpi/final.restart
```

The root mesh has 3072 elements. Start with 64--256 MPI ranks; 128 is a
balanced default. Using 512 ranks initially leaves only six root elements per
rank and is likely to spend more time on communication than useful work.

For steady pseudo-time marching, select the distributed adaptive
Navier--Stokes LU-SGS path:

```bash
mpirun -np 128 \
  build_mpi/dgsem2d_navier_stokes_naca0012_laminar_re5000_amr_mpi_example \
  --solver lusgs \
  --t-end 10 \
  --lusgs-initial-cfl 1 \
  --lusgs-max-cfl 10 \
  --lusgs-ramp-iterations 1000 \
  --lusgs-relaxation 0.8 \
  --residual-check-interval 500 \
  --residual-tol 1e-7 \
  --convergence-checks 5 \
  --stable-amr-cycles 5 \
  --analysis-interval 500 \
  --output-dir docs/results/2d/navier_stokes/naca0012_laminar_re5000_amr_mpi \
  --checkpoint docs/results/2d/navier_stokes/naca0012_laminar_re5000_amr_mpi/final.restart
```

Here `--t-end` is a maximum pseudo-time rather than a required physical end
time. LU-SGS stops earlier only after the full Navier--Stokes residual, force
history, and AMR topology all satisfy their convergence checks. Add
`--fixed-pseudo-time` to disable this early stop.

The nonlinear defect is the complete distributed hyperbolic-plus-BR1
operator, including local and cross-rank mortars. The point-block
preconditioner retains element and conforming-face hyperbolic couplings plus
the parabolic spectral rate in its diagonal; viscous and mortar off-diagonal
couplings are lagged. AMR is therefore performed only between completed
LU-SGS iterations, and the CFL ramp is restarted after a mesh or ownership
change.

If the AMR topology has formed but refine/coarsen oscillation prevents the
steady solver from accumulating stable convergence checks, restart from the
checkpoint with a frozen topology:

```bash
OLD_RUN=docs/results/2d/navier_stokes/naca0012_laminar_re5000_amr_mpi
NEW_RUN=docs/results/2d/navier_stokes/naca0012_laminar_re5000_frozen_restart

mpirun -np 128 \
  build_mpi/dgsem2d_navier_stokes_naca0012_laminar_re5000_amr_mpi_example \
  --solver lusgs \
  --restart "$OLD_RUN/final.restart" \
  --freeze-amr \
  --t-end 30 \
  --lusgs-initial-cfl 1 \
  --lusgs-max-cfl 10 \
  --lusgs-ramp-iterations 1000 \
  --lusgs-relaxation 0.8 \
  --residual-check-interval 500 \
  --residual-tol 1e-7 \
  --convergence-checks 5 \
  --analysis-interval 500 \
  --output-dir "$NEW_RUN" \
  --checkpoint "$NEW_RUN/final.restart"
```

`--freeze-amr` preserves the checkpoint leaf topology exactly and disables
both adaptation and dynamic repartitioning. In LU-SGS mode the stable-AMR
part of the stopping criterion is then considered satisfied, while the
residual and force checks remain active. The restart restores the distributed
DG solution, leaf topology, mesh revision, pseudo-time, global accepted-step
counter, and coarsening-delay history. It deliberately restarts the LU-SGS
CFL ramp and the consecutive residual/force counters because those algorithmic
monitor states are not stored in the checkpoint. The MPI-IO loader can use a
different rank count and repartitions the restored leaves once during loading.
`--t-end` is an absolute pseudo-time, so it must be larger than the time stored
in the checkpoint; it is not an additional duration.

Restart loading validates the equation/reference shape and the reconstructed
curved-mesh geometry. Use the same polynomial degree and exactly the mesh file
that produced the checkpoint. A checkpoint may be repartitioned to a different
MPI rank count on the same installation, but copying it to a different
platform/build can fail the deliberately strict bitwise geometry check.

The executable writes the large, rank-sharded volume solution only once at
the end. It also writes:

- `naca0012_laminar_re5000_amr_history.csv`, containing \(C_D,C_L\), flow
  extrema, leaf/mortar and per-rank ownership counts, wall vorticity, and
  load-balancing events every 500 accepted steps;
- `naca0012_laminar_re5000_amr_lusgs_history.csv` in LU-SGS mode, containing
  component residuals, CFL, accepted relaxation, maximum correction,
  \(C_D/C_L\), and the AMR/convergence counters;
- `naca0012_laminar_re5000_amr_surface.csv`, a single compact final wall file
  containing \(C_p\), tangential \(C_f\), pressure, shear, and normals;
- one MPI-IO restart file when `--checkpoint` is supplied.

The history schema is newer than the original 12-column file. When
resuming a checkpoint produced by an older executable, keep that legacy CSV
and select a new `--output-dir`; the executable rejects an incompatible
history header instead of appending malformed rows.

Plot the result with

```bash
python3 \
  scripts/2d/navier_stokes/plot_2d_navier_stokes_naca0012_laminar_amr_mpi.py \
  --input-dir docs/results/2d/navier_stokes/naca0012_laminar_re5000_amr_mpi
```

The script creates final Mach, pressure, density, AMR-level, \(C_p/C_f\), and
history figures.

The terminal format follows the repository's AGARD NACA0012 MPI AMR cases:
one complete startup banner followed by one compact line per analysis
interval with `step`, `t`, leaves, mortars, the minimum/maximum leaves owned
per rank, minimum density and pressure, maximum Mach number, and
\(C_D/C_L\). The final block contains the complete run statistics.

## Convergence assessment

The nominal end time follows Trixi, but it is not itself proof of a steady
solution. Since the exact symmetric solution has \(C_L\approx0\), a relative
change divided by \(C_L\) is ill-conditioned. The LU-SGS early-stop logic
therefore requires five consecutive residual checks satisfying

\[
\max_k \lVert R_k\rVert_{L^2,\mathrm{scaled}}<10^{-7},\qquad
\frac{|C_D^n-C_D^{n-1}|}{\max(|C_D^n|,10^{-12})}<10^{-4},\qquad
|C_L^n-C_L^{n-1}|<10^{-6},
\]

and at least five AMR checks with no requested or published topology change.
For an independent post-run assessment, inspect the last history window
using

\[
\frac{\max C_D-\min C_D}{\max(|\overline{C_D}|,10^{-12})}<10^{-4},
\qquad
\max |C_L|<10^{-6},
\]

together with stable \(C_p/C_f\), wake structure, AMR leaf count, and a
second mesh level. Extend from the checkpoint if these conditions are not
met.

## References

- X. Meng and Y. Xu, *Adaptive local discontinuous Galerkin methods with
  semi-implicit time discretizations for the Navier--Stokes equations*,
  Advances in Aerodynamics 4, 22 (2022),
  <https://doi.org/10.1186/s42774-022-00110-4>.
- Trixi.jl viscous NACA0012 example,
  <https://github.com/trixi-framework/Trixi.jl/blob/main/examples/p4est_2d_dgsem/elixir_navierstokes_NACA0012airfoil_mach08.jl>.
