#include "subsonic_cylinder_mpi_solver.hpp"

int main(int argc, char** argv) {
  dgsem_examples::SubsonicCylinderMpiConfig config{};
  config.gamma = 1.4;
  config.densityInf = 1.4;
  config.pressureInf = 1.0;
  config.machInf = 0.38;
  config.angleOfAttackDegrees = 0.0;
  config.cylinderRadius = 0.5;
  config.outerRadius = 50.0;
  config.radialGrid =
      dgsem_examples::SubsonicCylinderRadialGrid::kLogarithmic;
  config.defaultDegree = 3;
  config.defaultRadialElements = 64;
  config.defaultAngularElements = 64;
  config.defaultFinalTime = 1000.0;
  config.defaultCfl = 0.2;
  config.defaultResidualDropTolerance = 1.0e-8;
  config.defaultResidualCheckInterval = 100;
  config.defaultMaximumSteps = 5000000;
  config.defaultProgressInterval = 1000;
  config.requireDefaultDegree = false;
  config.characteristicFarfieldOnly = false;
  config.writeEntropyNorms = false;
  config.defaultOutputDir =
      "docs/results/2d/euler/subsonic_cylinder_annulus_mpi";
  config.outputBaseName = "dgsem2d_euler_subsonic_cylinder_annulus_mpi";
  config.entropyNormsFileName =
      "dgsem2d_euler_subsonic_cylinder_annulus_mpi_entropy_norms.csv";
  config.residualHistoryFileName =
      "dgsem2d_euler_subsonic_cylinder_annulus_mpi_residual_history.csv";
  config.metadataFileName =
      "dgsem2d_euler_subsonic_cylinder_annulus_mpi_metadata.csv";
  config.programName =
      "dgsem2d_euler_subsonic_cylinder_annulus_mpi_example";
  config.geometryType = "analytic_annulus";
  config.runDescription = "2D Euler subsonic cylinder annulus MPI run";
  return dgsem_examples::runSubsonicCylinderMpi(argc, argv, config);
}
