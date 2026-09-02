#!/usr/bin/env bash
#SBATCH --job-name=naca0012-m2-re1e4-a2
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

repo_dir="${DGSEM_REPO_DIR:-${SLURM_SUBMIT_DIR}}"
build_dir="${DGSEM_BUILD_DIR:-${repo_dir}/build_hpc}"
run_root="${DGSEM_RUN_ROOT:-${repo_dir}/hpc_runs}"
run_id="${SLURM_JOB_ID:-manual}"
run_dir="${run_root}/naca0012_laminar_mach2_re10000_alpha2_amr_mpi/${run_id}"
executable="${build_dir}/dgsem2d_navier_stokes_naca0012_laminar_mach2_re10000_alpha2_amr_mpi_example"
mesh="${DGSEM_MESH:-${repo_dir}/examples/2d/mesh/data/naca0012_laminar_mach2_re10000_alpha2_boundary_layer.mesh}"
restart_path="${DGSEM_RESTART:-}"
max_iterations="${DGSEM_MAX_ITERATIONS:-20000000}"
lts_initial_cfl="${DGSEM_LTS_INITIAL_CFL:-0.005}"
lts_minimum_cfl="${DGSEM_LTS_MINIMUM_CFL:-0.0001}"
lts_maximum_cfl="${DGSEM_LTS_MAXIMUM_CFL:-0.1}"

if [[ ! -x "${executable}" ]]; then
  echo "Missing executable: ${executable}" >&2
  echo "Configure and build the Mach-2 NACA0012 MPI target before submitting." >&2
  exit 1
fi
if [[ ! -f "${mesh}" ]]; then
  echo "Missing mesh: ${mesh}" >&2
  exit 1
fi

mkdir -p "${run_dir}"

arguments=(
  --mesh "${mesh}"
  --solver ssprk3-lts
  --degree 3
  --indicator density-pressure
  --medium-level 1
  --max-level 2
  --min-airfoil-level 0
  --max-airfoil-level 1
  --medium-threshold 0.01
  --max-threshold 0.05
  --amr-interval 500
  --coarsening-delay 5
  --lts-initial-cfl "${lts_initial_cfl}"
  --lts-min-cfl "${lts_minimum_cfl}"
  --lts-max-cfl "${lts_maximum_cfl}"
  --lts-ser-max-growth 1.2
  --lts-max-backtracks 20
  --max-iterations "${max_iterations}"
  --residual-check-interval 500
  --residual-tol 1e-8
  --convergence-checks 5
  --stable-amr-cycles 5
  --analysis-interval 500
  --t-end 1e9
  --output-dir "${run_dir}"
  --checkpoint "${run_dir}/final.restart"
)

if [[ -n "${restart_path}" ]]; then
  if [[ ! -f "${restart_path}" ]]; then
    echo "Missing restart file: ${restart_path}" >&2
    exit 1
  fi
  arguments+=(--restart "${restart_path}")
fi

srun --cpu-bind=cores "${executable}" "${arguments[@]}"
