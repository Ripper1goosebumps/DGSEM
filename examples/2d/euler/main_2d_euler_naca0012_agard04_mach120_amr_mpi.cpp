#define DGSEM_NACA0012_CASE_NAME "AGARD04"
#define DGSEM_NACA0012_MACH_INF 1.20
#define DGSEM_NACA0012_ANGLE_OF_ATTACK_DEGREES 0.0
#define DGSEM_NACA0012_DEFAULT_MESH \
  "examples/2d/mesh/data/naca0012_agard04_r48.mesh"
#define DGSEM_NACA0012_DEFAULT_OUTPUT_DIRECTORY \
  "docs/results/2d/euler/naca0012_agard04_mach120_amr_mpi"
#define DGSEM_NACA0012_DEFAULT_RUN_TO_TIME true

#include "naca0012_amr_mpi_case.inc"
