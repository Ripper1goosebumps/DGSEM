#pragma once

#include <filesystem>
#include <string>

namespace dgsem_examples {

enum class SubsonicCylinderRadialGrid {
  kLogarithmic,
  kTable37,
};

struct SubsonicCylinderMpiConfig {
  double gamma = 0.0;
  double densityInf = 0.0;
  double pressureInf = 0.0;
  double machInf = 0.0;
  double angleOfAttackDegrees = 0.0;
  double cylinderRadius = 0.0;
  double outerRadius = 0.0;

  SubsonicCylinderRadialGrid radialGrid =
      SubsonicCylinderRadialGrid::kLogarithmic;
  int defaultDegree = 0;
  int defaultRadialElements = 0;
  int defaultAngularElements = 0;
  double defaultFinalTime = 0.0;
  double defaultCfl = 0.0;
  double defaultResidualDropTolerance = 0.0;
  int defaultResidualCheckInterval = 0;
  int defaultMaximumSteps = 0;
  int defaultProgressInterval = 0;
  std::string defaultSolverMode = "explicit";
  double defaultLusgsInitialCfl = 0.2;
  double defaultLusgsMaximumCfl = 2.0;
  double defaultLusgsMinimumCfl = 0.05;
  int defaultLusgsRampSteps = 500;
  double defaultLusgsRelaxation = 0.8;
  int defaultLusgsStagnationChecks = 20;
  double defaultLusgsStagnationMinimumImprovement = 0.05;

  bool requireDefaultDegree = false;
  bool characteristicFarfieldOnly = false;
  bool writeEntropyNorms = false;

  std::filesystem::path defaultOutputDir;
  std::string outputBaseName;
  std::string entropyNormsFileName;
  std::string residualHistoryFileName;
  std::string metadataFileName;
  std::string programName;
  std::string geometryType;
  std::string runDescription;
};

int runSubsonicCylinderMpi(int argc, char** argv,
                           const SubsonicCylinderMpiConfig& config);

}  // namespace dgsem_examples
