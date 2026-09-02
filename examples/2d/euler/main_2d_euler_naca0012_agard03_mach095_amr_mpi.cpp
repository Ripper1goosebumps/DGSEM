#define DGSEM_NACA0012_CASE_NAME "AGARD03"
#define DGSEM_NACA0012_MACH_INF 0.95
#define DGSEM_NACA0012_ANGLE_OF_ATTACK_DEGREES 0.0
#define DGSEM_NACA0012_DEFAULT_MESH \
  "examples/2d/mesh/data/naca0012_agard03_r100.mesh"
#define DGSEM_NACA0012_DEFAULT_OUTPUT_DIRECTORY \
  "docs/results/2d/euler/naca0012_agard03_mach095_amr_mpi"
#define DGSEM_NACA0012_DEFAULT_RUN_TO_TIME true

#include "naca0012_amr_mpi_case.inc"
