#define DGSEM_NACA0012_CASE_NAME "AGARD02"
#define DGSEM_NACA0012_MACH_INF 0.85
#define DGSEM_NACA0012_ANGLE_OF_ATTACK_DEGREES 1.0
#define DGSEM_NACA0012_DEFAULT_MESH \
  "examples/2d/mesh/data/naca0012_refined_l1.mesh"
#define DGSEM_NACA0012_DEFAULT_OUTPUT_DIRECTORY \
  "docs/results/2d/euler/naca0012_mach085_amr_mpi"
#define DGSEM_NACA0012_DEFAULT_RUN_TO_TIME false

#include "naca0012_amr_mpi_case.inc"
