#include "parallel_wall_blast_problem.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kGamma = 1.4;
constexpr double kDomainMinimum = 0.0;
constexpr double kMaximumX = dgsem::examples::kParallelWallBlastMaximumX3D;
constexpr double kMaximumY = dgsem::examples::kParallelWallBlastMaximumY3D;
constexpr double kMaximumZ = dgsem::examples::kParallelWallBlastMaximumZ3D;

struct Configuration {
  int numElementsX = 75;
  int numElementsY = 75;
  int numElementsZ = 50;
  int degree = 3;
  int analysisInterval = 25;
  int vtkInterval = 0;
  double cfl = 0.08;
  double endTime = 0.7;
  double innerDensity = 1.0;
  double innerPressure = 5.0;
  double outerDensity = 1.0;
  double outerPressure = 1.0;
  double sphereRadius = 0.2;
  int profileBinsR = 128;
  int profileBinsZ = 100;
  bool writeCylindricalProfile = true;
  double densityFloor = 1.0e-12;
  double pressureFloor = 1.0e-12;
  double alphaMax = 0.5;
  double alphaMin = 0.001;
  std::string lowOrderFlux = "hllc";
  std::string reconstruction = "muscl-mc";
  std::string volumeMode = "hybrid";
  bool alphaSmooth = true;
  bool writeVtk = true;
  bool writeInitialVtk = true;
  bool writeFinalVtk = true;
  bool showHelp = false;
  dgsem::VtuOutputOptions3D vtkOptions;
  dgsem::HyperbolicStepRetryOptions3D retry;
  std::filesystem::path outputDirectory =
      "docs/results/3d/euler/parallel_wall_blast_mpi";
  std::filesystem::path csvPath;
};

struct FlowDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double maximumVelocity = 0.0;
  double maximumMach = 0.0;
  double minimumCylindricalRadialVelocity = std::numeric_limits<double>::infinity();
  double maximumCylindricalRadialVelocity = -std::numeric_limits<double>::infinity();
  double maximumAzimuthalVelocity = 0.0;
  double rmsAzimuthalVelocity = 0.0;
  double overpressureExtent = 0.0;
  double minimumAxialVelocity = std::numeric_limits<double>::infinity();
  double maximumAxialVelocity = -std::numeric_limits<double>::infinity();
  std::array<double, 2> wallPressureMin{
      std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
  std::array<double, 2> wallPressureMax{
      -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  std::array<double, 2> wallPressureMean{};
};

struct HistoryRow {
  long long step = 0;
  double time = 0.0;
  double timeStep = 0.0;
  double wallTimeSeconds = 0.0;
  FlowDiagnostics flow;
  dgsem::HennemannGassnerIndicatorStats3D indicator;
  dgsem::EulerPositivityStatistics3D positivity;
  long long rejectedSteps = 0;
  std::array<double, 5> totals{};
  std::array<double, 5> changes{};
};

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string(option) +
                                " requires an integer.");
  }
  return value;
}

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(std::string(option) +
                                " requires a finite number.");
  }
  return value;
}

std::vector<std::string> splitCommaSeparated(const std::string& text,
                                             const char* option) {
  std::vector<std::string> values;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t end = text.find(',', begin);
    const std::string item = text.substr(
        begin, end == std::string::npos ? std::string::npos : end - begin);
    if (item.empty()) {
      throw std::invalid_argument(std::string(option) +
                                  " contains an empty name.");
    }
    values.push_back(item);
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return values;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "MPI Euler3D parallel-wall blast problem with HG DG/FV shock capturing and "
         "stage-wise positivity preservation.\n\n"
      << "  --elements K                 Set Kx=Ky=Kz (defaults 75,75,50)\n"
      << "  --elements-x K               Elements in x (default 75)\n"
      << "  --elements-y K               Elements in y (default 75)\n"
      << "  --elements-z K               Elements in z (default 50)\n"
      << "  --degree N                   Polynomial degree (default 3)\n"
      << "  --cfl X                      Global CFL number (default 0.08)\n"
      << "  --t-end X                    Final time (default 0.7)\n"
      << "  --analysis-interval N        Log/CSV interval in steps (default 25)\n"
      << "  --vtk-interval N             Intermediate VTK interval; 0 means "
         "initial/final only\n"
      << "  --vtk-format NAME            binary or ascii (default binary)\n"
      << "  --vtk-compression NAME       none or zlib (default none)\n"
      << "  --vtk-subcells N             Uniform subcells/direction; 0=native\n"
      << "  --vtk-fields LIST            Comma-separated point fields\n"
      << "  --no-initial-vtk             Disable invocation-start snapshot\n"
      << "  --no-final-vtk               Disable final snapshot\n"
      << "  --sphere-radius X            Initial sphere radius (default 0.2)\n"
      << "  --inner-density X            Interior density (default 1)\n"
      << "  --inner-pressure X           Interior pressure (default 5)\n"
      << "  --outer-density X            Exterior density (default 1)\n"
      << "  --outer-pressure X           Exterior pressure (default 1)\n"
      << "  --profile-bins-r N           Cylindrical-radius bins (default 128)\n"
      << "  --profile-bins-z N           Axial bins (default 100)\n"
      << "  --no-cylindrical-profile     Disable initial/final (R,z) CSV\n"
      << "  --density-floor X            Positivity density floor "
         "(default 1e-12)\n"
      << "  --pressure-floor X           Positivity pressure floor "
         "(default 1e-12)\n"
      << "  --alpha-max X                Maximum FV fraction (default 0.5)\n"
      << "  --alpha-min X                HG cutoff fraction (default 0.001)\n"
      << "  --low-order-flux NAME        rusanov or hllc (default hllc)\n"
      << "  --reconstruction NAME        first-order, muscl-minmod, or muscl-mc (default)\n"
      << "  --volume-mode NAME           hybrid or full-fv\n"
      << "  --no-alpha-smoothing         Disable face-neighbor alpha smoothing\n"
      << "  --max-retries N              Positivity attempts per step (default 8)\n"
      << "  --retry-factor X             Rejected-step reduction (default 0.5)\n"
      << "  --minimum-dt X               Abort retry below this dt (default 1e-14)\n"
      << "  --output-dir PATH            CSV/VTU output directory\n"
      << "  --csv PATH                   Override history CSV path\n"
      << "  --no-vtk                     Disable VTU/PVTU output\n"
      << "  --help                       Show this message\n";
}

Configuration parseArguments(int argc, char** argv, int rank) {
  Configuration config;
  config.vtkOptions.format = dgsem::VtuDataFormat3D::kAppendedRaw;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const char* option) {
      if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(option) +
                                    " requires a value.");
      }
      return std::string(argv[++index]);
    };
    if (argument == "--elements") {
      const int elements = parseInteger(value("--elements"), "--elements");
      config.numElementsX = elements;
      config.numElementsY = elements;
      config.numElementsZ = elements;
    } else if (argument == "--elements-x") {
      config.numElementsX =
          parseInteger(value("--elements-x"), "--elements-x");
    } else if (argument == "--elements-y") {
      config.numElementsY =
          parseInteger(value("--elements-y"), "--elements-y");
    } else if (argument == "--elements-z") {
      config.numElementsZ =
          parseInteger(value("--elements-z"), "--elements-z");
    } else if (argument == "--degree") {
      config.degree = parseInteger(value("--degree"), "--degree");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--vtk-interval") {
      config.vtkInterval =
          parseInteger(value("--vtk-interval"), "--vtk-interval");
    } else if (argument == "--vtk-format") {
      const std::string format = value("--vtk-format");
      if (format == "binary" || format == "appended-raw") {
        config.vtkOptions.format = dgsem::VtuDataFormat3D::kAppendedRaw;
      } else if (format == "ascii") {
        config.vtkOptions.format = dgsem::VtuDataFormat3D::kAscii;
      } else {
        throw std::invalid_argument("--vtk-format must be binary or ascii.");
      }
    } else if (argument == "--vtk-compression") {
      const std::string compression = value("--vtk-compression");
      if (compression == "none") {
        config.vtkOptions.compression = dgsem::VtuCompression3D::kNone;
      } else if (compression == "zlib") {
        config.vtkOptions.compression = dgsem::VtuCompression3D::kZlib;
      } else {
        throw std::invalid_argument(
            "--vtk-compression must be none or zlib.");
      }
    } else if (argument == "--vtk-subcells") {
      config.vtkOptions.subcellsPerDirection =
          parseInteger(value("--vtk-subcells"), "--vtk-subcells");
    } else if (argument == "--vtk-fields") {
      config.vtkOptions.selectedVariables =
          splitCommaSeparated(value("--vtk-fields"), "--vtk-fields");
    } else if (argument == "--no-initial-vtk") {
      config.writeInitialVtk = false;
    } else if (argument == "--no-final-vtk") {
      config.writeFinalVtk = false;
    } else if (argument == "--sphere-radius") {
      config.sphereRadius = parseDouble(value("--sphere-radius"), "--sphere-radius");
    } else if (argument == "--inner-density") {
      config.innerDensity = parseDouble(value("--inner-density"), "--inner-density");
    } else if (argument == "--inner-pressure") {
      config.innerPressure = parseDouble(value("--inner-pressure"), "--inner-pressure");
    } else if (argument == "--outer-density") {
      config.outerDensity = parseDouble(value("--outer-density"), "--outer-density");
    } else if (argument == "--outer-pressure") {
      config.outerPressure = parseDouble(value("--outer-pressure"), "--outer-pressure");
    } else if (argument == "--profile-bins-r") {
      config.profileBinsR = parseInteger(value("--profile-bins-r"), "--profile-bins-r");
    } else if (argument == "--profile-bins-z") {
      config.profileBinsZ = parseInteger(value("--profile-bins-z"), "--profile-bins-z");
    } else if (argument == "--no-cylindrical-profile") {
      config.writeCylindricalProfile = false;
    } else if (argument == "--density-floor") {
      config.densityFloor =
          parseDouble(value("--density-floor"), "--density-floor");
    } else if (argument == "--pressure-floor") {
      config.pressureFloor =
          parseDouble(value("--pressure-floor"), "--pressure-floor");
    } else if (argument == "--alpha-max") {
      config.alphaMax =
          parseDouble(value("--alpha-max"), "--alpha-max");
    } else if (argument == "--alpha-min") {
      config.alphaMin =
          parseDouble(value("--alpha-min"), "--alpha-min");
    } else if (argument == "--low-order-flux") {
      config.lowOrderFlux = value("--low-order-flux");
    } else if (argument == "--reconstruction") {
      config.reconstruction = value("--reconstruction");
    } else if (argument == "--volume-mode") {
      config.volumeMode = value("--volume-mode");
    } else if (argument == "--no-alpha-smoothing") {
      config.alphaSmooth = false;
    } else if (argument == "--max-retries") {
      config.retry.maximumAttempts =
          parseInteger(value("--max-retries"), "--max-retries");
    } else if (argument == "--retry-factor") {
      config.retry.reductionFactor =
          parseDouble(value("--retry-factor"), "--retry-factor");
    } else if (argument == "--minimum-dt") {
      config.retry.minimumTimeStep =
          parseDouble(value("--minimum-dt"), "--minimum-dt");
    } else if (argument == "--output-dir") {
      config.outputDirectory = value("--output-dir");
    } else if (argument == "--csv") {
      config.csvPath = value("--csv");
    } else if (argument == "--no-vtk") {
      config.writeVtk = false;
    } else if (argument == "--help") {
      if (rank == 0) {
        printUsage(argv[0]);
      }
      config.showHelp = true;
      return config;
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.numElementsX < 1 || config.numElementsY < 1 ||
      config.numElementsZ < 1 || config.degree < 2 ||
      config.analysisInterval < 1 || config.vtkInterval < 0 ||
      config.vtkOptions.subcellsPerDirection < 0 ||
      config.vtkOptions.subcellsPerDirection > 64 ||
      !(config.cfl > 0.0) || !(config.endTime > 0.0) ||
      !(config.innerDensity > config.densityFloor) ||
      !(config.outerDensity > config.densityFloor) ||
      !(config.outerPressure > config.pressureFloor) ||
      !(config.innerPressure > config.outerPressure) ||
      !(config.sphereRadius > 0.0) ||
      config.profileBinsR < 1 || config.profileBinsZ < 1 ||
      config.profileBinsR > 2048 || config.profileBinsZ > 2048 ||
      static_cast<long long>(config.profileBinsR) * config.profileBinsZ > 1000000 ||
      !(config.densityFloor > 0.0) || !(config.pressureFloor > 0.0) ||
      !(config.alphaMax > 0.0) || config.alphaMax > 1.0 ||
      config.alphaMin < 0.0 || !(config.alphaMin < 1.0) ||
      config.retry.maximumAttempts < 1 ||
      !(config.retry.reductionFactor > 0.0) ||
      !(config.retry.reductionFactor < 1.0) ||
      !(config.retry.minimumTimeStep > 0.0)) {
    throw std::invalid_argument("Invalid MPI parallel-wall blast configuration.");
  }
  if (config.sphereRadius >= std::min(
          dgsem::examples::kParallelWallBlastCenterZ3D,
          kMaximumZ - dgsem::examples::kParallelWallBlastCenterZ3D)) {
    throw std::invalid_argument("--sphere-radius must be smaller than 0.4, so the sphere does not intersect either wall.");
  }
  if (config.lowOrderFlux != "rusanov" && config.lowOrderFlux != "hllc") {
    throw std::invalid_argument("--low-order-flux must be rusanov or hllc.");
  }
  if (config.reconstruction != "first-order" &&
      config.reconstruction != "muscl-minmod" &&
      config.reconstruction != "muscl-mc") {
    throw std::invalid_argument(
        "--reconstruction must be first-order, muscl-minmod, or muscl-mc.");
  }
  if (config.volumeMode != "hybrid" && config.volumeMode != "full-fv") {
    throw std::invalid_argument("--volume-mode must be hybrid or full-fv.");
  }
  if (config.vtkOptions.compression == dgsem::VtuCompression3D::kZlib &&
      config.vtkOptions.format != dgsem::VtuDataFormat3D::kAppendedRaw) {
    throw std::invalid_argument(
        "--vtk-compression zlib requires --vtk-format binary.");
  }
  if (config.vtkOptions.compression == dgsem::VtuCompression3D::kZlib &&
      !dgsem::vtuZlibCompressionAvailable3D()) {
    throw std::invalid_argument(
        "--vtk-compression zlib was requested, but this build has no zlib.");
  }
  if (config.csvPath.empty()) {
    config.csvPath =
        config.outputDirectory / "parallel_wall_blast_3d_mpi_history.csv";
  }
  return config;
}

dgsem::EulerState3D initialState(
    const dgsem::EulerEquation3D& equation,
    const Configuration& config, double x, double y, double z) {
  return dgsem::examples::parallelWallBlastInitialState3D(
      equation, x, y, z, config.sphereRadius, config.innerDensity,
      config.innerPressure, config.outerDensity, config.outerPressure);
}

dgsem::EulerState3D nodalState(const dgsem::Field3D& state, int node,
                               int element) {
  dgsem::EulerState3D value;
  for (int variable = 0; variable < value.size(); ++variable) {
    value(variable) = state.var(variable)(node, element);
  }
  return value;
}

std::array<double, 5> globalConservedTotals(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  std::array<double, 5> totals{};
  for (int variable = 0; variable < 5; ++variable) {
    double localTotal = 0.0;
    for (int element = 0; element < state.numElements(); ++element) {
      for (int node = 0; node < state.numNodesPerElement(); ++node) {
        localTotal += spatial.reference().weights()(node) *
                      spatial.mesh().jacobians()(node, element) *
                      state.var(variable)(node, element);
      }
    }
    totals[static_cast<std::size_t>(variable)] =
        dgsem::mpiAllReduceSum(localTotal, communicator);
  }
  return totals;
}

FlowDiagnostics computeGlobalFlowDiagnostics(
    const dgsem::EulerEquation3D& equation, const Configuration& config,
    const dgsem::OrthonormalLegendre3D& reference, const dgsem::Mesh3D& mesh,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  FlowDiagnostics local;
  double localVolume = 0.0, localAzimuthalIntegral = 0.0;
  std::array<double, 2> localWallArea{}, localWallPressureIntegral{};
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const auto conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const auto velocity = equation.velocity(conservative);
      const double mach = velocity.norm() / equation.soundSpeed(conservative);
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !conservative.allFinite() || !std::isfinite(mach)) {
        throw std::runtime_error("Parallel-wall blast diagnostics found a non-admissible Euler state.");
      }
      local.minimumDensity = std::min(local.minimumDensity, density);
      local.maximumDensity = std::max(local.maximumDensity, density);
      local.minimumPressure = std::min(local.minimumPressure, pressure);
      local.maximumPressure = std::max(local.maximumPressure, pressure);
      local.maximumVelocity = std::max(local.maximumVelocity, velocity.norm());
      local.maximumMach = std::max(local.maximumMach, mach);
      const Eigen::Vector3d position(mesh.x()(node, element),
                                     mesh.y()(node, element), mesh.z()(node, element));
      const auto cylindrical = dgsem::examples::parallelWallBlastVelocity3D(position, velocity);
      local.minimumCylindricalRadialVelocity = std::min(local.minimumCylindricalRadialVelocity, cylindrical.radial);
      local.maximumCylindricalRadialVelocity = std::max(local.maximumCylindricalRadialVelocity, cylindrical.radial);
      local.minimumAxialVelocity = std::min(local.minimumAxialVelocity, cylindrical.axial);
      local.maximumAxialVelocity = std::max(local.maximumAxialVelocity, cylindrical.axial);
      local.maximumAzimuthalVelocity = std::max(local.maximumAzimuthalVelocity, std::abs(cylindrical.azimuthal));
      const double weight = reference.weights()(node) * mesh.jacobians()(node, element);
      localVolume += weight;
      localAzimuthalIntegral += weight * cylindrical.azimuthal * cylindrical.azimuthal;
    }
    for (int wall = 0; wall < 2; ++wall) {
      const int face = wall == 0 ? dgsem::OrthonormalLegendre3D::kBackFace
                                 : dgsem::OrthonormalLegendre3D::kFrontFace;
      const int firstNode = reference.faceNodeIndex(face, 0, 0);
      const double wallZ = wall == 0 ? 0.0 : kMaximumZ;
      if (std::abs(mesh.z()(firstNode, element) - wallZ) > 1.0e-12) continue;
      const double surfaceJacobian = kMaximumX * kMaximumY /
          (4.0 * config.numElementsX * config.numElementsY);
      for (int faceNode = 0; faceNode < reference.numFaceNodes(); ++faceNode) {
        const int node = reference.faceNodeIndices()(face, faceNode);
        const double pressure = equation.pressure(nodalState(state, node, element));
        const double weight = reference.faceWeights()(faceNode) * surfaceJacobian;
        local.wallPressureMin[wall] = std::min(local.wallPressureMin[wall], pressure);
        local.wallPressureMax[wall] = std::max(local.wallPressureMax[wall], pressure);
        localWallArea[wall] += weight;
        localWallPressureIntegral[wall] += weight * pressure;
      }
    }
  }
  FlowDiagnostics global;
  global.minimumDensity = dgsem::mpiAllReduceMin(local.minimumDensity, communicator);
  global.maximumDensity = dgsem::mpiAllReduceMax(local.maximumDensity, communicator);
  global.minimumPressure = dgsem::mpiAllReduceMin(local.minimumPressure, communicator);
  global.maximumPressure = dgsem::mpiAllReduceMax(local.maximumPressure, communicator);
  global.maximumVelocity = dgsem::mpiAllReduceMax(local.maximumVelocity, communicator);
  global.maximumMach = dgsem::mpiAllReduceMax(local.maximumMach, communicator);
  global.minimumCylindricalRadialVelocity = dgsem::mpiAllReduceMin(local.minimumCylindricalRadialVelocity, communicator);
  global.maximumCylindricalRadialVelocity = dgsem::mpiAllReduceMax(local.maximumCylindricalRadialVelocity, communicator);
  global.minimumAxialVelocity = dgsem::mpiAllReduceMin(local.minimumAxialVelocity, communicator);
  global.maximumAxialVelocity = dgsem::mpiAllReduceMax(local.maximumAxialVelocity, communicator);
  global.maximumAzimuthalVelocity = dgsem::mpiAllReduceMax(local.maximumAzimuthalVelocity, communicator);
  const double volume = dgsem::mpiAllReduceSum(localVolume, communicator);
  global.rmsAzimuthalVelocity = std::sqrt(
      dgsem::mpiAllReduceSum(localAzimuthalIntegral, communicator) / volume);
  for (int wall = 0; wall < 2; ++wall) {
    global.wallPressureMin[wall] = dgsem::mpiAllReduceMin(local.wallPressureMin[wall], communicator);
    global.wallPressureMax[wall] = dgsem::mpiAllReduceMax(local.wallPressureMax[wall], communicator);
    const double area = dgsem::mpiAllReduceSum(localWallArea[wall], communicator);
    if (!(area > 0.0)) throw std::runtime_error("Missing physical wall in pressure diagnostics.");
    global.wallPressureMean[wall] =
        dgsem::mpiAllReduceSum(localWallPressureIntegral[wall], communicator) / area;
  }
  // Extent relative to the initial sphere center, not a unique shock radius.
  const double frontPressure = config.outerPressure +
      0.10 * (global.maximumPressure - config.outerPressure);
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      if (equation.pressure(nodalState(state, node, element)) >= frontPressure) {
        const Eigen::Vector3d relative(mesh.x()(node, element), mesh.y()(node, element),
            mesh.z()(node, element) - dgsem::examples::kParallelWallBlastCenterZ3D);
        local.overpressureExtent = std::max(local.overpressureExtent, relative.norm());
      }
    }
  }
  global.overpressureExtent = dgsem::mpiAllReduceMax(local.overpressureExtent, communicator);
  return global;
}

dgsem::SubcellFiniteVolumeReconstruction3D reconstruction(
    const Configuration& config) {
  if (config.reconstruction == "first-order") {
    return dgsem::SubcellFiniteVolumeReconstruction3D::kFirstOrder;
  }
  if (config.reconstruction == "muscl-minmod") {
    return dgsem::SubcellFiniteVolumeReconstruction3D::
        kMUSCLMinmodPrimitiveInner;
  }
  return dgsem::SubcellFiniteVolumeReconstruction3D::
      kMUSCLMonotonizedCentralPrimitiveInner;
}

dgsem::HybridVolumeMode3D volumeMode(const Configuration& config) {
  return config.volumeMode == "full-fv"
             ? dgsem::HybridVolumeMode3D::kFullFiniteVolume
             : dgsem::HybridVolumeMode3D::kIndicatorBlend;
}

HistoryRow analyzeState(
    long long step, double time, double timeStep, double wallTimeSeconds,
    const dgsem::EulerEquation3D& equation,
    const Configuration& config,
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::MPIInterfaceExchangeCache3D& exchangeCache,
    const dgsem::HennemannGassnerShockIndicator3D& indicator,
    const dgsem::EulerPositivityPreservingHook3D& positivity,
    const dgsem::Field3D& state,
    const std::array<double, 5>& initialTotals,
    long long rejectedSteps, MPI_Comm communicator,
    Eigen::VectorXd& localAlpha) {
  localAlpha = indicator.computeAlphaWithMPIInterfaceFaces(
      spatial.reference(), spatial.mesh(), equation, state, localMesh,
      exchangeCache);

  HistoryRow row;
  row.step = step;
  row.time = time;
  row.timeStep = timeStep;
  row.wallTimeSeconds = wallTimeSeconds;
  row.flow = computeGlobalFlowDiagnostics(
      equation, config, spatial.reference(), spatial.mesh(), state, communicator);
  row.indicator = indicator.summarizeGlobal(localAlpha, communicator);
  row.positivity = positivity.globalCumulativeStatistics(communicator);
  if (row.positivity.stageApplications == 0) {
    row.positivity.minimumDensityBefore = row.flow.minimumDensity;
    row.positivity.minimumPressureBefore = row.flow.minimumPressure;
    row.positivity.minimumDensityAfter = row.flow.minimumDensity;
    row.positivity.minimumPressureAfter = row.flow.minimumPressure;
  }
  row.rejectedSteps = rejectedSteps;
  row.totals = globalConservedTotals(spatial, state, communicator);
  for (int variable = 0; variable < 5; ++variable) {
    row.changes[static_cast<std::size_t>(variable)] =
        row.totals[static_cast<std::size_t>(variable)] -
        initialTotals[static_cast<std::size_t>(variable)];
  }
  return row;
}

dgsem::Field3D makeVisualizationField(
    const dgsem::EulerEquation3D& equation,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& state,
    const Eigen::VectorXd& alpha) {
  if (alpha.size() != state.numElements()) {
    throw std::invalid_argument(
        "Parallel-wall blast visualization alpha/field element mismatch.");
  }
  dgsem::Field3D output(12, state.numNodesPerElement(),
                        state.numElements());
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const dgsem::EulerState3D conservative =
          nodalState(state, node, element);
      const dgsem::EulerState3D primitive =
          equation.conservativeToPrimitive(conservative);
      const double speed = Eigen::Vector3d(
          primitive(1), primitive(2), primitive(3)).norm();
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      const double z = mesh.z()(node, element);
      output.var(0)(node, element) = primitive(0);
      output.var(1)(node, element) = primitive(1);
      output.var(2)(node, element) = primitive(2);
      output.var(3)(node, element) = primitive(3);
      output.var(4)(node, element) = primitive(4);
      output.var(5)(node, element) =
          speed / equation.soundSpeed(conservative);
      output.var(6)(node, element) = alpha(element);
      output.var(7)(node, element) = std::hypot(x, y);
      output.var(8)(node, element) =
          primitive(4) / std::pow(primitive(0), equation.gamma());
      const Eigen::Vector3d position(x, y, z);
      const Eigen::Vector3d velocity(primitive(1), primitive(2), primitive(3));
      const auto cylindrical = dgsem::examples::parallelWallBlastVelocity3D(position, velocity);
      output.var(9)(node, element) = cylindrical.radial;
      output.var(10)(node, element) = cylindrical.azimuthal;
      output.var(11)(node, element) = Eigen::Vector3d(
          x, y, z - dgsem::examples::kParallelWallBlastCenterZ3D).norm();
    }
  }
  return output;
}

std::string snapshotBaseName(long long step) {
  std::ostringstream name;
  name << "parallel_wall_blast_3d_step_" << std::setw(8)
       << std::setfill('0') << step;
  return name.str();
}

void writeSnapshot(
    const Configuration& config, long long step, double time,
    const dgsem::EulerEquation3D& equation,
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::Field3D& state, const Eigen::VectorXd& alpha,
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::Field3D visualization = makeVisualizationField(
      equation, localMesh.mesh(), state, alpha);
  const std::string baseName = snapshotBaseName(step);
  dgsem::writeMPIFieldSolutionVtu3D(
      config.outputDirectory, baseName, reference, localMesh.mesh(),
      localMesh, visualization,
      {"density", "velocity_x", "velocity_y", "velocity_z", "pressure",
       "mach", "shock_indicator_alpha", "cylindrical_radius", "entropy_measure",
       "cylindrical_radial_velocity", "azimuthal_velocity", "sphere_center_distance"},
      time, config.vtkOptions, mpi.communicator());
  if (mpi.isRoot()) {
    std::cout << "PVTU        : "
              << dgsem::mpiPvtuPath3D(config.outputDirectory, baseName)
              << '\n';
  }
}

// Samples binned in (R,z), not spherical shells. Bin scatter includes finite
// R/z variation and is not a pure axisymmetry error.
void writeCylindricalProfile(
    const Configuration& config, long long step, double time,
    const dgsem::EulerEquation3D& equation,
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::Field3D& state, const Eigen::VectorXd& alpha,
    const dgsem::MPIEnvironment& mpi) {
  constexpr int stride = 14;
  const double widthR = std::hypot(kMaximumX, kMaximumY) / config.profileBinsR;
  const double widthZ = kMaximumZ / config.profileBinsZ;
  std::vector<double> local(static_cast<std::size_t>(stride) *
      config.profileBinsR * config.profileBinsZ, 0.0);
  const auto& mesh = localMesh.mesh();
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector3d position(mesh.x()(node, element),
                                     mesh.y()(node, element), mesh.z()(node, element));
      const double radius = std::hypot(position.x(), position.y());
      const int binR = std::min(config.profileBinsR - 1, static_cast<int>(radius / widthR));
      const int binZ = std::min(config.profileBinsZ - 1, static_cast<int>(position.z() / widthZ));
      double* values = local.data() +
          (static_cast<std::size_t>(binZ) * config.profileBinsR + binR) * stride;
      const auto conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const auto cylindrical = dgsem::examples::parallelWallBlastVelocity3D(
          position, equation.velocity(conservative));
      const double weight = reference.weights()(node) * mesh.jacobians()(node, element);
      values[0] += 1.0;
      values[1] += weight;
      values[2] += weight * radius;
      values[3] += weight * position.z();
      values[4] += weight * density;
      values[5] += weight * pressure;
      values[6] += weight * cylindrical.radial;
      values[7] += weight * cylindrical.axial;
      values[8] += weight * density * density;
      values[9] += weight * pressure * pressure;
      values[10] += weight * cylindrical.radial * cylindrical.radial;
      values[11] += weight * cylindrical.axial * cylindrical.axial;
      values[12] += weight * cylindrical.azimuthal * cylindrical.azimuthal;
      values[13] += weight * alpha(element);
    }
  }
  std::vector<double> global(local.size(), 0.0);
#if DGSEM_USE_MPI
  if (MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()),
                    MPI_DOUBLE, MPI_SUM, mpi.communicator()) != MPI_SUCCESS) {
    throw std::runtime_error("Cylindrical-profile MPI reduction failed.");
  }
#else
  global = local;
#endif
  if (!mpi.isRoot()) return;
  std::filesystem::create_directories(config.outputDirectory);
  std::ostringstream baseName;
  baseName << "parallel_wall_blast_3d_cylindrical_step_" << std::setw(8)
           << std::setfill('0') << step << ".csv";
  const auto path = config.outputDirectory / baseName.str();
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Could not open cylindrical CSV: " + path.string());
  out << "step,time,bin_r,bin_z,R_lower,R_upper,z_lower,z_upper,"
         "R_weighted_mean,z_weighted_mean,nodal_samples,quadrature_volume,"
         "density_mean,pressure_mean,cylindrical_radial_velocity_mean,axial_velocity_mean,"
         "density_std,pressure_std,cylindrical_radial_velocity_std,axial_velocity_std,"
         "azimuthal_velocity_rms,alpha_mean\n";
  for (int binZ = 0; binZ < config.profileBinsZ; ++binZ) {
    for (int binR = 0; binR < config.profileBinsR; ++binR) {
      const double* values = global.data() +
          (static_cast<std::size_t>(binZ) * config.profileBinsR + binR) * stride;
      const double weight = values[1];
      if (!(weight > 0.0)) continue;
      const auto deviation = [weight](double secondMoment, double mean) {
        return std::sqrt(std::max(0.0, secondMoment / weight - mean * mean));
      };
      out << step << ',' << std::fixed << std::setprecision(12) << time << ','
          << binR << ',' << binZ << ',' << std::scientific << std::setprecision(16)
          << binR * widthR << ',' << (binR + 1) * widthR << ','
          << binZ * widthZ << ',' << (binZ + 1) * widthZ << ','
          << values[2] / weight << ',' << values[3] / weight << ','
          << static_cast<long long>(values[0]) << ',' << weight;
      for (int value = 4; value < 8; ++value) out << ',' << values[value] / weight;
      for (int value = 4; value < 8; ++value)
        out << ',' << deviation(values[value + 4], values[value] / weight);
      out << ',' << std::sqrt(values[12] / weight) << ',' << values[13] / weight << '\n';
    }
  }
  out.flush();
  if (!out) throw std::runtime_error("Failed writing cylindrical CSV: " + path.string());
  std::cout << "Cylindrical CSV: " << path << '\n';
}

void writeCsvHeader(std::ostream& out) {
  out << "step,time,dt,wall_time_seconds,minimum_density,maximum_density,"
         "minimum_pressure,maximum_pressure,maximum_velocity,maximum_mach,"
         "cylindrical_radial_velocity_min,cylindrical_radial_velocity_max,azimuthal_velocity_max,"
         "azimuthal_velocity_rms,overpressure_extent_from_center,"
         "alpha_min,alpha_max,alpha_mean,troubled_elements,"
         "total_elements,troubled_fraction,rejected_steps,"
         "limiter_stage_calls,limited_elements,density_limited_elements,"
         "pressure_limited_elements,positivity_failed_elements,"
         "stage_rho_min_before,stage_p_min_before,stage_rho_min_after,"
         "stage_p_min_after,total_mass,total_momentum_x,"
         "total_momentum_y,total_momentum_z,total_energy,mass_change,"
         "momentum_x_change,momentum_y_change,momentum_z_change,"
         "energy_change,axial_velocity_min,axial_velocity_max,"
         "lower_wall_pressure_min,lower_wall_pressure_max,lower_wall_pressure_mean,"
         "upper_wall_pressure_min,upper_wall_pressure_max,upper_wall_pressure_mean\n";
}

void writeCsvRow(std::ostream& out, const HistoryRow& row) {
  out << row.step << ',' << std::fixed << std::setprecision(12)
      << row.time << ',' << std::scientific << std::setprecision(16)
      << row.timeStep << ',' << row.wallTimeSeconds << ','
      << row.flow.minimumDensity << ',' << row.flow.maximumDensity << ','
      << row.flow.minimumPressure << ',' << row.flow.maximumPressure << ','
      << row.flow.maximumVelocity << ',' << row.flow.maximumMach << ','
      << row.flow.minimumCylindricalRadialVelocity << ','
      << row.flow.maximumCylindricalRadialVelocity << ','
      << row.flow.maximumAzimuthalVelocity << ','
      << row.flow.rmsAzimuthalVelocity << ','
      << row.flow.overpressureExtent << ',' << row.indicator.minAlpha << ','
      << row.indicator.maxAlpha << ',' << row.indicator.meanAlpha << ','
      << row.indicator.activeElements << ',' << row.indicator.totalElements
      << ',' << row.indicator.activeFraction << ',' << row.rejectedSteps
      << ',' << row.positivity.stageApplications << ','
      << row.positivity.limitedElements << ','
      << row.positivity.densityLimitedElements << ','
      << row.positivity.pressureLimitedElements << ','
      << row.positivity.failedElements << ','
      << row.positivity.minimumDensityBefore << ','
      << row.positivity.minimumPressureBefore << ','
      << row.positivity.minimumDensityAfter << ','
      << row.positivity.minimumPressureAfter;
  for (double total : row.totals) {
    out << ',' << total;
  }
  for (double change : row.changes) {
    out << ',' << change;
  }
  out << ',' << row.flow.minimumAxialVelocity << ',' << row.flow.maximumAxialVelocity;
  for (int wall = 0; wall < 2; ++wall)
    out << ',' << row.flow.wallPressureMin[wall] << ',' << row.flow.wallPressureMax[wall]
        << ',' << row.flow.wallPressureMean[wall];
  out << '\n';
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed writing parallel-wall blast history CSV.");
  }
}

void writeProgressLog(std::ostream& out, const HistoryRow& row) {
  out << "Step " << row.step << ", time = " << std::fixed
      << std::setprecision(9) << row.time << ", dt = "
      << std::scientific << std::setprecision(6) << row.timeStep
      << ", rho_range = [" << row.flow.minimumDensity << ", "
      << row.flow.maximumDensity << "]"
      << ", pressure_range = [" << row.flow.minimumPressure << ", "
      << row.flow.maximumPressure << "]"
      << ", max_velocity = " << row.flow.maximumVelocity
      << ", max_mach = " << row.flow.maximumMach
      << ", cylindrical_radial_velocity_range = [" << row.flow.minimumCylindricalRadialVelocity
      << ", " << row.flow.maximumCylindricalRadialVelocity << "]"
      << ", azimuthal_velocity_max = " << row.flow.maximumAzimuthalVelocity
      << ", azimuthal_velocity_rms = " << row.flow.rmsAzimuthalVelocity
      << ", overpressure_extent_from_center = " << row.flow.overpressureExtent
      << ", axial_velocity_range = [" << row.flow.minimumAxialVelocity
      << ", " << row.flow.maximumAxialVelocity << "]"
      << ", lower_wall_pressure = [" << row.flow.wallPressureMin[0] << ", "
      << row.flow.wallPressureMax[0] << "], mean = " << row.flow.wallPressureMean[0]
      << ", upper_wall_pressure = [" << row.flow.wallPressureMin[1] << ", "
      << row.flow.wallPressureMax[1] << "], mean = " << row.flow.wallPressureMean[1]
      << ", alpha_range = [" << row.indicator.minAlpha << ", "
      << row.indicator.maxAlpha << "]"
      << ", alpha_mean = " << row.indicator.meanAlpha
      << ", troubled_elements = " << row.indicator.activeElements << "/"
      << row.indicator.totalElements
      << " (" << 100.0 * row.indicator.activeFraction << "%)"
      << ", limited_elements = " << row.positivity.limitedElements
      << ", rejected_steps = " << row.rejectedSteps
      << ", mass_change = " << row.changes[0]
      << ", momentum_change = [" << row.changes[1] << ", "
      << row.changes[2] << ", " << row.changes[3] << "]"
      << ", energy_change = " << row.changes[4]
      << ", wall_time = " << std::fixed << std::setprecision(3)
      << row.wallTimeSeconds << " s\n" << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config = parseArguments(argc, argv, mpi.rank());
    if (config.showHelp) {
      return 0;
    }
    const int numGlobalElements =
        dgsem::CartesianHexMeshGenerator3D::numElements(
            config.numElementsX, config.numElementsY,
            config.numElementsZ);
    if (numGlobalElements < mpi.size()) {
      throw std::invalid_argument(
          "Parallel-wall blast MPI example requires at least one element per rank; "
          "increase the mesh or reduce MPI ranks.");
    }

    const dgsem::OrthonormalLegendre3D reference(config.degree);
    const dgsem::StaticElementPartition3D partition(
        config.numElementsX, config.numElementsY, config.numElementsZ,
        mpi.rank(), mpi.size());
    if (partition.localNumElements() < 1) {
      throw std::invalid_argument(
          "MPI Cartesian process grid leaves an empty rank; increase the "
          "directional mesh sizes or choose a different MPI rank count.");
    }
    const dgsem::StaticLocalMesh3D localMesh =
        dgsem::buildStaticLocalCartesianMesh3D(
            kDomainMinimum, kMaximumX, kDomainMinimum,
            kMaximumY, kDomainMinimum, kMaximumZ,
            config.numElementsX, config.numElementsY,
            config.numElementsZ, reference, partition);
    const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
        localMesh, reference, mpi.communicator());

    auto equation = std::make_shared<dgsem::EulerEquation3D>(kGamma);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
    std::shared_ptr<dgsem::HyperbolicNumericalFlux3D> lowOrderFlux;
    if (config.lowOrderFlux == "hllc") {
      lowOrderFlux = std::make_shared<dgsem::HLLCFlux3D>();
    } else {
      lowOrderFlux = std::make_shared<dgsem::RusanovFlux3D>();
    }
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>(
        dgsem::examples::makeParallelWallBlastBoundaries3D());

    const dgsem::HennemannGassnerShockIndicator3D indicator(
        config.alphaMax, config.alphaMin, config.alphaSmooth,
        dgsem::HennemannGassnerVariable3D::kDensityPressure);
    auto highOrderVolume =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
            std::make_shared<dgsem::EulerRanochaFlux3D>());
    auto hybridVolume =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(
            indicator, highOrderVolume, lowOrderFlux, nullptr,
            reconstruction(config), volumeMode(config));
    dgsem::DGSpatialOperator3D spatial(
        reference, localMesh.meshPtr(), equation, surfaceFlux, boundary,
        hybridVolume);
    auto integrator = std::make_shared<dgsem::SSPRK54Integrator3D>();
    auto positivity =
        std::make_shared<dgsem::EulerPositivityPreservingHook3D>(
            config.densityFloor, config.pressureFloor);
    dgsem::DGSolver3D solver(spatial, integrator, positivity);

    dgsem::Field3D state = spatial.sample(
        [&equation, &config](double x, double y, double z) {
          return initialState(*equation, config, x, y, z);
        });
    const std::array<double, 5> initialTotals =
        globalConservedTotals(spatial, state,
                              mpi.communicator());
    double time = 0.0;
    double lastTimeStep = 0.0;
    long long step = 0;
    long long rejectedSteps = 0;
    const double domainVolume = kMaximumX * kMaximumY * kMaximumZ;
    const double innerQuarterVolume =
        kPi * std::pow(config.sphereRadius, 3) / 3.0;
    const double continuousMass = config.outerDensity * domainVolume +
        (config.innerDensity - config.outerDensity) * innerQuarterVolume;
    const double continuousEnergy = (config.outerPressure * domainVolume +
        (config.innerPressure - config.outerPressure) * innerQuarterVolume) /
        (kGamma - 1.0);
    const long long nodes1D = reference.numNodes1D();
    const long long degreesOfFreedom =
        static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
        nodes1D * 5LL;
    const double minimumJacobian = dgsem::mpiAllReduceMin(
        localMesh.mesh().jacobians().minCoeff(), mpi.communicator());
    const double maximumJacobian = dgsem::mpiAllReduceMax(
        localMesh.mesh().jacobians().maxCoeff(), mpi.communicator());
    const double metricResidual = dgsem::mpiAllReduceMax(
        dgsem::maxDiscreteMetricIdentityResidual3D(reference,
                                                   localMesh.mesh()),
        mpi.communicator());

    if (mpi.isRoot()) {
      const auto processGrid = partition.processGrid();
      if (!config.csvPath.parent_path().empty()) {
        std::filesystem::create_directories(config.csvPath.parent_path());
      }
      std::cout
          << "DGSEM 3D Euler parallel-wall blast problem MPI\n"
          << "Equation     : " << equation->name() << '\n'
          << "Problem      : high-pressure sphere between two parallel reflecting walls\n"
          << "Reference    : Du, Yuan and Wang, CCP 26 (2019), Section 3.2.2\n"
          << "Method note  : fixed-grid DGSEM; not the paper's FV WENO scheme\n"
          << "Surface flux : " << surfaceFlux->name() << '\n'
          << "Volume       : " << hybridVolume->name() << '\n'
          << "Indicator    : " << indicator.name() << '\n'
          << "Boundary     : symmetry x/y=0; reflecting walls z=0/1; zero-gradient outflow x/y=1.5\n"
          << "Geometry     : Cartesian hexes on [0,1.5] x [0,1.5] x [0,1]\n"
          << "Integrator   : " << integrator->name()
          << " (five-stage fourth-order SSPRK)\n"
          << "MPI ranks    : " << mpi.size() << '\n'
          << "MPI topology : " << processGrid[0] << " x "
          << processGrid[1] << " x " << processGrid[2]
          << " Cartesian blocks\n"
          << "Degree       : " << config.degree << '\n'
          << "Mesh         : " << config.numElementsX << " x "
          << config.numElementsY << " x " << config.numElementsZ
          << " = " << numGlobalElements << " elements\n"
          << "DOFs         : " << degreesOfFreedom
          << " (five conservative variables included)\n"
          << "Gamma        : " << kGamma << '\n'
          << "Sphere       : radius = " << config.sphereRadius
          << ", center = (0, 0, 0.4)\n"
          << "Interior     : rho = " << config.innerDensity
          << ", velocity = (0, 0, 0), p = " << config.innerPressure << '\n'
          << "Exterior     : rho = " << config.outerDensity
          << ", velocity = (0, 0, 0), p = " << config.outerPressure << '\n'
          << "Initial mass : discrete = " << initialTotals[0]
          << ", continuous quarter = " << continuousMass << '\n'
          << "Initial energy: discrete = " << initialTotals[4]
          << ", continuous quarter = " << continuousEnergy << '\n'
          << "Low FV flux  : " << lowOrderFlux->name() << '\n'
          << "Reconstruction: " << config.reconstruction << '\n'
          << "Volume mode  : " << config.volumeMode << '\n'
          << "Time span    : [0, " << config.endTime << "]\n"
          << "CFL          : " << config.cfl << " (global minimum dt)\n"
          << "Positivity   : stage-wise Zhang-Shu scaling, rho_floor = "
          << config.densityFloor << ", p_floor = "
          << config.pressureFloor << "; reject/retry attempts = "
          << config.retry.maximumAttempts << ", factor = "
          << config.retry.reductionFactor << '\n'
          << "Analysis     : every " << config.analysisInterval
          << " steps plus initial/final state\n"
          << "Pressure extent: threshold-based distance from initial center; NOT a unique reflected-shock radius\n"
          << "Reference errors: not computed; compare wall-interaction pressure contours, not spherical radial Euler\n"
          << "Conservation : quarter-domain totals; momentum can change due to wall pressure,\n"
          << "               mass/energy can change through x/y outflow boundaries\n"
          << "Cylindrical CSV: " << (config.writeCylindricalProfile ? "initial/final" : "disabled")
          << ", bins (R,z) = " << config.profileBinsR << " x " << config.profileBinsZ << '\n'
          << "Jacobian     : [" << minimumJacobian << ", "
          << maximumJacobian << "], metric residual = "
          << metricResidual << '\n'
          << "CSV          : " << config.csvPath << '\n'
          << "VTK output   : "
          << (config.writeVtk ? config.outputDirectory.string()
                              : std::string("disabled"))
          << '\n'
          << "VTK format   : "
          << (config.writeVtk
                  ? std::string(dgsem::vtuDataFormatName3D(
                        config.vtkOptions.format)) +
                        ", compression = " +
                        dgsem::vtuCompressionName3D(
                            config.vtkOptions.compression) +
                        ", subcells/direction = " +
                        std::to_string(
                            config.vtkOptions.subcellsPerDirection)
                  : std::string("disabled"))
          << '\n'
          << "VTK schedule : initial = "
          << (config.writeVtk && config.writeInitialVtk ? "yes" : "no")
          << ", interval = " << config.vtkInterval << ", final = "
          << (config.writeVtk && config.writeFinalVtk ? "yes" : "no")
          << '\n'
          << "Log/CSV      : time, dt, rho/p ranges, velocity/Mach maxima, "
             "cylindrical radial/axial/azimuthal velocities, wall pressures, pressure-extent proxy, HG alpha/troubled elements, positivity limiter "
             "and rejected-step counts, all conserved totals and changes, "
             "wall time\n";
    }

    std::ofstream csv;
    if (mpi.isRoot()) {
      csv.open(config.csvPath, std::ios::trunc);
      if (!csv) {
        throw std::runtime_error("Could not open Parallel-wall blast history CSV: " +
                                 config.csvPath.string());
      }
      writeCsvHeader(csv);
    }

    const auto start = std::chrono::steady_clock::now();
    long long lastVtkStep = -1;
    Eigen::VectorXd alpha;
    HistoryRow row = analyzeState(
        step, time, lastTimeStep, 0.0, *equation, config, spatial,
        localMesh, exchangeCache, indicator, *positivity, state,
        initialTotals, rejectedSteps, mpi.communicator(), alpha);
    if (mpi.isRoot()) {
      writeProgressLog(std::cout, row);
      writeCsvRow(csv, row);
    }
    if (config.writeCylindricalProfile) {
      writeCylindricalProfile(config, step, time, *equation, reference, localMesh,
                         state, alpha, mpi);
    }
    if (config.writeVtk && config.writeInitialVtk) {
      writeSnapshot(config, step, time, *equation, reference, localMesh,
                    state, alpha, mpi);
      lastVtkStep = step;
    }

    long long lastAnalysisStep = step;
    while (time < config.endTime) {
      const double estimatedTimeStep = solver.estimateGlobalHyperbolicDt(
          state, config.cfl, mpi.communicator());
      const double requestedTimeStep =
          std::min(estimatedTimeStep, config.endTime - time);
      if (!std::isfinite(requestedTimeStep) ||
          !(requestedTimeStep > 0.0)) {
        throw std::runtime_error(
            "Parallel-wall blast global CFL estimate did not produce a usable time step.");
      }
      const dgsem::HyperbolicStepResult3D stepResult =
          solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
              state, time, requestedTimeStep, localMesh, exchangeCache,
              config.retry);
      lastTimeStep = stepResult.acceptedTimeStep;
      rejectedSteps += stepResult.rejectedAttempts;
      time += lastTimeStep;
      ++step;

      const bool finalState = !(time < config.endTime);
      const bool analysisStep =
          step % static_cast<long long>(config.analysisInterval) == 0;
      const bool vtkStep =
          config.writeVtk && config.vtkInterval > 0 &&
          step % static_cast<long long>(config.vtkInterval) == 0 &&
          !finalState;
      if (analysisStep || finalState || vtkStep) {
        const double localWallTime = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        const double wallTime = dgsem::mpiAllReduceMax(
            localWallTime, mpi.communicator());
        row = analyzeState(
            step, time, lastTimeStep, wallTime, *equation, config, spatial,
            localMesh, exchangeCache, indicator, *positivity, state,
            initialTotals, rejectedSteps, mpi.communicator(), alpha);
        if ((analysisStep || finalState) && step != lastAnalysisStep) {
          if (mpi.isRoot()) {
            writeProgressLog(std::cout, row);
            writeCsvRow(csv, row);
          }
          lastAnalysisStep = step;
        }
        if (vtkStep && step != lastVtkStep) {
          writeSnapshot(config, step, time, *equation, reference, localMesh,
                        state, alpha, mpi);
          lastVtkStep = step;
        }
      }
    }

    if (config.writeCylindricalProfile) {
      writeCylindricalProfile(config, step, time, *equation, reference, localMesh,
                         state, alpha, mpi);
    }
    if (config.writeVtk && config.writeFinalVtk &&
        step != lastVtkStep) {
      writeSnapshot(config, step, time, *equation, reference, localMesh,
                    state, alpha, mpi);
    }
    if (mpi.isRoot()) {
      std::cout << "parallel-wall blast problem complete\n"
                << "Final time   : " << std::setprecision(12) << time
                << '\n'
                << "Steps        : " << step << '\n'
                << "Rejected     : " << rejectedSteps << '\n'
                << "CSV          : " << config.csvPath << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << std::endl;
#if DGSEM_USE_MPI
    // A rank-local I/O failure must not leave peers blocked in collectives.
    MPI_Abort(mpi.communicator(), 1);
#endif
    return 1;
  }
}
