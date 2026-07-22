#include "subsonic_cylinder_mpi_solver.hpp"

int main(int argc, char** argv) {
  dgsem_examples::SubsonicCylinderMpiConfig config{};
  config.gamma = 1.4;
  config.densityInf = 1.4;
  config.pressureInf = 1.0;
  config.machInf = 0.38;
  config.angleOfAttackDegrees = 0.0;
  config.cylinderRadius = 0.5;
  config.outerRadius = 40.0;
  config.radialGrid = dgsem_examples::SubsonicCylinderRadialGrid::kTable37;
  config.defaultDegree = 3;
  config.defaultRadialElements = 8;
  config.defaultAngularElements = 16;
  config.defaultFinalTime = 1000.0;
  config.defaultCfl = 0.2;
  config.defaultResidualDropTolerance = 1.0e-10;
  config.defaultResidualCheckInterval = 100;
  config.defaultMaximumSteps = 5000000;
  config.defaultProgressInterval = 1000;
  config.defaultSolverMode = "lusgs";
  config.defaultLusgsInitialCfl = 0.2;
  config.defaultLusgsMaximumCfl = 2.0;
  config.defaultLusgsMinimumCfl = 0.05;
  config.defaultLusgsRampSteps = 500;
  config.defaultLusgsRelaxation = 0.8;
  config.defaultLusgsStagnationChecks = 20;
  config.defaultLusgsStagnationMinimumImprovement = 0.05;
  config.requireDefaultDegree = true;
  config.characteristicFarfieldOnly = true;
  config.writeEntropyNorms = true;
  config.defaultOutputDir =
      "docs/results/2d/euler/subsonic_cylinder_entropy_accuracy_mpi";
  config.outputBaseName =
      "dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi";
  config.entropyNormsFileName =
      "dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi_entropy_norms.csv";
  config.residualHistoryFileName =
      "dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi_residual_history.csv";
  config.metadataFileName =
      "dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi_metadata.csv";
  config.programName =
      "dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi_example";
  config.geometryType = "analytic_table3_7_annulus";
  config.runDescription =
      "2D Euler subsonic cylinder Table 3.7 entropy-accuracy MPI run";
  return dgsem_examples::runSubsonicCylinderMpi(argc, argv, config);
}
