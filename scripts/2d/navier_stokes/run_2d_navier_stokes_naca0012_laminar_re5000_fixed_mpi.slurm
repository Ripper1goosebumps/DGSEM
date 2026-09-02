#!/usr/bin/env bash
#SBATCH --job-name=naca0012-re5000-fixed
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

repo_dir="${DGSEM_REPO_DIR:-${SLURM_SUBMIT_DIR}}"
build_dir="${DGSEM_BUILD_DIR:-${repo_dir}/build_hpc}"
run_root="${DGSEM_RUN_ROOT:-${repo_dir}/hpc_runs}"
run_id="${SLURM_JOB_ID:-manual}"
steady_solver="${DGSEM_STEADY_SOLVER:-lusgs}"
lts_initial_cfl="${DGSEM_LTS_INITIAL_CFL:-0.02}"
run_dir="${run_root}/naca0012_laminar_re5000_fixed/${steady_solver}/${run_id}"
executable="${build_dir}/dgsem2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi_example"
max_iterations="${DGSEM_MAX_ITERATIONS:-100000}"
restart_path="${DGSEM_RESTART:-}"

if [[ "${steady_solver}" != "lusgs" &&
      "${steady_solver}" != "forward-euler-lts" &&
      "${steady_solver}" != "ssprk3-lts" ]]; then
  echo "DGSEM_STEADY_SOLVER must be lusgs, forward-euler-lts, or ssprk3-lts." >&2
  exit 1
fi

if [[ ! -x "${executable}" ]]; then
  echo "Missing executable: ${executable}" >&2
  echo "Configure and build the fixed-grid MPI target before submitting." >&2
  exit 1
fi

mkdir -p "${run_dir}"

solver_arguments=(
  --steady-solver "${steady_solver}"
  --max-iterations "${max_iterations}"
  --output-dir "${run_dir}"
  --checkpoint "${run_dir}/final.restart"
)
if [[ "${steady_solver}" != "lusgs" ]]; then
  solver_arguments+=(--lts-initial-cfl "${lts_initial_cfl}")
fi
if [[ -n "${restart_path}" ]]; then
  if [[ ! -f "${restart_path}" ]]; then
    echo "Missing restart file: ${restart_path}" >&2
    exit 1
  fi
  solver_arguments+=(--restart "${restart_path}")
fi

srun --cpu-bind=cores "${executable}" "${solver_arguments[@]}"
