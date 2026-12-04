#include "sedov_pan_xu_problem.hpp"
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

constexpr double kGamma = dgsem::examples::kPanXuSedovGamma3D;
constexpr double kDomainMinimum = 0.0;
constexpr double kDomainMaximum = dgsem::examples::kPanXuSedovDomainMaximum3D;

struct Configuration {
  int numElementsX = 20;
  int numElementsY = 20;
  int numElementsZ = 20;
  int degree = 3;
  int analysisInterval = 25;
  int vtkInterval = 0;
  double cfl = 0.35;
  double startupCfl = 0.01;
  int startupSteps = 10;
  double endTime = 1.0;
  double outerDensity = dgsem::examples::kPanXuSedovDensity3D;
  double outerPressure = dgsem::examples::kPanXuSedovAmbientPressure3D;
  int profileBins = 256;
  bool writeRadialProfile = true;
  double densityFloor = 1.0e-12;
  double pressureFloor = 1.0e-12;
  double alphaMax = 0.5;
  double alphaMin = 0.001;
  std::string lowOrderFlux = "rusanov";
  std::string reconstruction = "first-order";
  std::string volumeMode = "hybrid";
  bool alphaSmooth = true;
  bool writeVtk = true;
  bool writeInitialVtk = true;
  bool writeFinalVtk = true;
  bool showHelp = false;
  dgsem::VtuOutputOptions3D vtkOptions;
  dgsem::HyperbolicStepRetryOptions3D retry;
  std::filesystem::path outputDirectory =
      "docs/results/3d/euler/sedov_pan_xu_mpi";
  std::filesystem::path csvPath;
};

struct FlowDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double maximumVelocity = 0.0;
  double maximumMach = 0.0;
  double minimumRadialVelocity = std::numeric_limits<double>::infinity();
  double maximumRadialVelocity = -std::numeric_limits<double>::infinity();
  double maximumTangentialVelocity = 0.0;
  double rmsTangentialVelocity = 0.0;
  double shockRadius = 0.0;
};

struct HistoryRow {
  long long step = 0;
  double time = 0.0;
  double timeStep = 0.0;
  double wallTimeSeconds = 0.0;
  double effectiveCfl = 0.0;
  double similarityRadius = 0.0;
  double shockRadiusError = 0.0;
  double shockRadiusRelativeError = 0.0;
  bool similarityRadiusDefined = false;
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
      << "MPI Euler3D Pan-Xu Sedov problem with HG DG/FV shock capturing and "
         "stage-wise positivity preservation.\n\n"
      << "  --elements K                 Set Kx=Ky=Kz (default 20)\n"
      << "  --elements-x K               Elements in x (default 20)\n"
      << "  --elements-y K               Elements in y (default 20)\n"
      << "  --elements-z K               Elements in z (default 20)\n"
      << "  --degree N                   Polynomial degree (default 3)\n"
      << "  --cfl X                      Normal CFL after startup (default 0.35)\n"
      << "  --startup-cfl X              CFL of startup steps (default 0.01)\n"
      << "  --startup-steps N            Successful startup steps (default 10)\n"
      << "  --t-end X                    Final time (default 1)\n"
      << "  --analysis-interval N        Log/CSV interval in steps (default 25)\n"
      << "  --vtk-interval N             Intermediate VTK interval; 0 means "
         "initial/final only\n"
      << "  --vtk-format NAME            binary or ascii (default binary)\n"
      << "  --vtk-compression NAME       none or zlib (default none)\n"
      << "  --vtk-subcells N             Uniform subcells/direction; 0=native\n"
      << "  --vtk-fields LIST            Comma-separated point fields\n"
      << "  --no-initial-vtk             Disable invocation-start snapshot\n"
      << "  --no-final-vtk               Disable final snapshot\n"
      << "  --profile-bins N             Radial shell bins (default 256)\n"
      << "  --no-radial-profile          Disable initial/final radial CSV\n"
      << "  --density-floor X            Positivity density floor "
         "(default 1e-12)\n"
      << "  --pressure-floor X           Positivity pressure floor "
         "(default 1e-12)\n"
      << "  --alpha-max X                Maximum FV fraction (default 0.5)\n"
      << "  --alpha-min X                HG cutoff fraction (default 0.001)\n"
      << "  --low-order-flux NAME        rusanov or hllc (default rusanov)\n"
      << "  --reconstruction NAME        first-order (default), muscl-minmod, or muscl-mc\n"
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
    } else if (argument == "--startup-cfl") {
      config.startupCfl = parseDouble(value("--startup-cfl"), "--startup-cfl");
    } else if (argument == "--startup-steps") {
      config.startupSteps = parseInteger(value("--startup-steps"), "--startup-steps");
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
    } else if (argument == "--profile-bins") {
      config.profileBins = parseInteger(value("--profile-bins"), "--profile-bins");
    } else if (argument == "--no-radial-profile") {
      config.writeRadialProfile = false;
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
      !(config.cfl > 0.0) || !(config.startupCfl > 0.0) ||
      config.startupSteps < 0 || !(config.endTime > 0.0) ||
      !(config.outerDensity > config.densityFloor) ||
      !(config.outerPressure > config.pressureFloor) ||
      config.profileBins < 1 || config.profileBins > 100000 ||
      !(config.densityFloor > 0.0) || !(config.pressureFloor > 0.0) ||
      !(config.alphaMax > 0.0) || config.alphaMax > 1.0 ||
      config.alphaMin < 0.0 || !(config.alphaMin < 1.0) ||
      config.retry.maximumAttempts < 1 ||
      !(config.retry.reductionFactor > 0.0) ||
      !(config.retry.reductionFactor < 1.0) ||
      !(config.retry.minimumTimeStep > 0.0)) {
    throw std::invalid_argument("Invalid MPI Pan-Xu Sedov configuration.");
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
        config.outputDirectory / "sedov_pan_xu_3d_mpi_history.csv";
  }
  return config;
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
    const dgsem::EulerEquation3D& equation,
    const Configuration& config,
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  FlowDiagnostics local;
  double localVolume = 0.0;
  double localTangentialIntegral = 0.0;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const dgsem::EulerState3D conservative =
          nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const Eigen::Vector3d velocity = equation.velocity(conservative);
      const double speed = velocity.norm();
      const double mach = speed / equation.soundSpeed(conservative);
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !std::isfinite(density) || !std::isfinite(pressure) ||
          !std::isfinite(mach)) {
        throw std::runtime_error(
            "Pan-Xu Sedov diagnostics found a non-admissible Euler state.");
      }
      local.minimumDensity = std::min(local.minimumDensity, density);
      local.maximumDensity = std::max(local.maximumDensity, density);
      local.minimumPressure = std::min(local.minimumPressure, pressure);
      local.maximumPressure = std::max(local.maximumPressure, pressure);
      local.maximumVelocity = std::max(local.maximumVelocity, speed);
      local.maximumMach = std::max(local.maximumMach, mach);
      const Eigen::Vector3d position(mesh.x()(node, element),
                                     mesh.y()(node, element),
                                     mesh.z()(node, element));
      const double radial = dgsem::examples::panXuSedovRadialVelocity3D(
          position, velocity);
      const double tangential = dgsem::examples::panXuSedovTangentialSpeed3D(
          position, velocity);
      local.minimumRadialVelocity = std::min(local.minimumRadialVelocity, radial);
      local.maximumRadialVelocity = std::max(local.maximumRadialVelocity, radial);
      local.maximumTangentialVelocity = std::max(
          local.maximumTangentialVelocity, tangential);
      const double measure = reference.weights()(node) *
                             mesh.jacobians()(node, element);
      localVolume += measure;
      localTangentialIntegral += measure * tangential * tangential;
    }
  }

  FlowDiagnostics global;
  global.minimumDensity =
      dgsem::mpiAllReduceMin(local.minimumDensity, communicator);
  global.maximumDensity =
      dgsem::mpiAllReduceMax(local.maximumDensity, communicator);
  global.minimumPressure =
      dgsem::mpiAllReduceMin(local.minimumPressure, communicator);
  global.maximumPressure =
      dgsem::mpiAllReduceMax(local.maximumPressure, communicator);
  global.maximumVelocity =
      dgsem::mpiAllReduceMax(local.maximumVelocity, communicator);
  global.maximumMach =
      dgsem::mpiAllReduceMax(local.maximumMach, communicator);

  global.minimumRadialVelocity =
      dgsem::mpiAllReduceMin(local.minimumRadialVelocity, communicator);
  global.maximumRadialVelocity =
      dgsem::mpiAllReduceMax(local.maximumRadialVelocity, communicator);
  global.maximumTangentialVelocity =
      dgsem::mpiAllReduceMax(local.maximumTangentialVelocity, communicator);
  const double volume = dgsem::mpiAllReduceSum(localVolume, communicator);
  global.rmsTangentialVelocity = std::sqrt(dgsem::mpiAllReduceSum(
      localTangentialIntegral, communicator) / volume);

  // Threshold-based front location, not an exact shock radius/reference.
  const double frontPressure = config.outerPressure +
      0.10 * (global.maximumPressure - config.outerPressure);
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const double pressure = equation.pressure(
          nodalState(state, node, element));
      if (pressure >= frontPressure) {
        const double x = mesh.x()(node, element);
        const double y = mesh.y()(node, element);
        const double z = mesh.z()(node, element);
        local.shockRadius = std::max(
            local.shockRadius, std::sqrt(x * x + y * y + z * z));
      }
    }
  }
  global.shockRadius =
      dgsem::mpiAllReduceMax(local.shockRadius, communicator);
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
  row.effectiveCfl = dgsem::examples::panXuSedovCfl3D(
      std::max(0LL, step - 1), config.startupSteps, config.startupCfl, config.cfl);
  row.similarityRadius = dgsem::examples::panXuSedovSimilarityRadius3D(time);
  row.similarityRadiusDefined = time > 0.0;
  row.flow = computeGlobalFlowDiagnostics(
      equation, config, spatial.reference(), spatial.mesh(), state, communicator);
  if (row.similarityRadiusDefined) {
    row.shockRadiusError = std::abs(row.flow.shockRadius - row.similarityRadius);
    row.shockRadiusRelativeError = row.shockRadiusError / row.similarityRadius;
  }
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
        "Pan-Xu Sedov visualization alpha/field element mismatch.");
  }
  dgsem::Field3D output(11, state.numNodesPerElement(),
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
      output.var(7)(node, element) = std::sqrt(x * x + y * y + z * z);
      output.var(8)(node, element) =
          primitive(4) / std::pow(primitive(0), equation.gamma());
      const Eigen::Vector3d position(x, y, z);
      const Eigen::Vector3d velocity(primitive(1), primitive(2), primitive(3));
      output.var(9)(node, element) =
          dgsem::examples::panXuSedovRadialVelocity3D(position, velocity);
      output.var(10)(node, element) =
          dgsem::examples::panXuSedovTangentialSpeed3D(position, velocity);
    }
  }
  return output;
}

std::string snapshotBaseName(long long step) {
  std::ostringstream name;
  name << "sedov_pan_xu_3d_step_" << std::setw(8)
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
       "mach", "shock_indicator_alpha", "radius", "entropy_measure",
       "radial_velocity", "tangential_speed"},
      time, config.vtkOptions, mpi.communicator());
  if (mpi.isRoot()) {
    std::cout << "PVTU        : "
              << dgsem::mpiPvtuPath3D(config.outputDirectory, baseName)
              << '\n';
  }
}

// Volume-weighted nodal samples in radial shells. A shell standard deviation
// includes both radial variation within its width and angular variation; it is
// not, by itself, a pure spherical-symmetry error.
void writeRadialProfile(
    const Configuration& config, long long step, double time,
    const dgsem::EulerEquation3D& equation,
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::Field3D& state, const Eigen::VectorXd& alpha,
    const dgsem::MPIEnvironment& mpi) {
  constexpr int stride = 11;
  const double maximumRadius = std::sqrt(3.0) * kDomainMaximum;
  const double binWidth = maximumRadius / config.profileBins;
  std::vector<double> local(
      static_cast<std::size_t>(stride) * config.profileBins, 0.0);
  const auto& mesh = localMesh.mesh();
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector3d position(mesh.x()(node, element),
                                     mesh.y()(node, element),
                                     mesh.z()(node, element));
      const double radius = position.norm();
      const int bin = std::min(config.profileBins - 1,
                               static_cast<int>(radius / binWidth));
      double* values = local.data() + static_cast<std::size_t>(bin) * stride;
      const auto conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const auto velocity = equation.velocity(conservative);
      const double radial = dgsem::examples::panXuSedovRadialVelocity3D(
          position, velocity);
      const double tangential = dgsem::examples::panXuSedovTangentialSpeed3D(
          position, velocity);
      const double weight = reference.weights()(node) *
                            mesh.jacobians()(node, element);
      values[0] += 1.0;
      values[1] += weight;
      values[2] += weight * radius;
      values[3] += weight * density;
      values[4] += weight * pressure;
      values[5] += weight * radial;
      values[6] += weight * density * density;
      values[7] += weight * pressure * pressure;
      values[8] += weight * radial * radial;
      values[9] += weight * tangential * tangential;
      values[10] += weight * alpha(element);
    }
  }
  std::vector<double> global(local.size(), 0.0);
#if DGSEM_USE_MPI
  if (MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()),
                    MPI_DOUBLE, MPI_SUM, mpi.communicator()) != MPI_SUCCESS) {
    throw std::runtime_error("Spherical radial-profile MPI reduction failed.");
  }
#else
  global = local;
#endif
  if (!mpi.isRoot()) {
    return;
  }
  std::filesystem::create_directories(config.outputDirectory);
  std::ostringstream baseName;
  baseName << "sedov_pan_xu_3d_radial_step_" << std::setw(8)
           << std::setfill('0') << step << ".csv";
  const auto path = config.outputDirectory / baseName.str();
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Could not open Pan-Xu Sedov radial CSV: " +
                             path.string());
  }
  out << "step,time,bin,r_lower,r_upper,r_weighted_mean,nodal_samples,"
         "shell_quadrature_volume,density_mean,pressure_mean,"
         "radial_velocity_mean,density_std,pressure_std,"
         "radial_velocity_std,tangential_velocity_rms,alpha_mean\n";
  for (int bin = 0; bin < config.profileBins; ++bin) {
    const double* values = global.data() + static_cast<std::size_t>(bin) * stride;
    const double weight = values[1];
    if (!(weight > 0.0)) {
      continue;  // No samples: do not invent a zero-density shell.
    }
    const double density = values[3] / weight;
    const double pressure = values[4] / weight;
    const double radial = values[5] / weight;
    const auto deviation = [weight](double secondMoment, double mean) {
      return std::sqrt(std::max(0.0, secondMoment / weight - mean * mean));
    };
    out << step << ',' << std::fixed << std::setprecision(12) << time << ','
        << bin << ',' << std::scientific << std::setprecision(16)
        << bin * binWidth << ',' << (bin + 1) * binWidth << ','
        << values[2] / weight << ',' << static_cast<long long>(values[0]) << ','
        << weight << ',' << density << ',' << pressure << ',' << radial << ','
        << deviation(values[6], density) << ','
        << deviation(values[7], pressure) << ','
        << deviation(values[8], radial) << ','
        << std::sqrt(values[9] / weight) << ',' << values[10] / weight << '\n';
  }
  out.close();
  if (!out) {
    throw std::runtime_error("Failed writing Pan-Xu Sedov radial CSV: " + path.string());
  }
  std::cout << "Radial CSV   : " << path << '\n' << std::flush;
}

void writeCsvHeader(std::ostream& out) {
  out << "step,time,dt,effective_cfl,wall_time_seconds,minimum_density,maximum_density,"
         "minimum_pressure,maximum_pressure,maximum_velocity,maximum_mach,"
         "radial_velocity_min,radial_velocity_max,tangential_velocity_max,"
         "tangential_velocity_rms,shock_radius_proxy,sedov_similarity_radius,"
         "shock_radius_proxy_error,shock_radius_proxy_relative_error,"
         "similarity_radius_defined,"
         "alpha_min,alpha_max,alpha_mean,troubled_elements,"
         "total_elements,troubled_fraction,rejected_steps,"
         "limiter_stage_calls,limited_elements,density_limited_elements,"
         "pressure_limited_elements,positivity_failed_elements,"
         "stage_rho_min_before,stage_p_min_before,stage_rho_min_after,"
         "stage_p_min_after,total_mass,total_momentum_x,"
         "total_momentum_y,total_momentum_z,total_energy,mass_change,"
         "momentum_x_change,momentum_y_change,momentum_z_change,"
         "energy_change\n";
}

void writeCsvRow(std::ostream& out, const HistoryRow& row) {
  out << row.step << ',' << std::fixed << std::setprecision(12)
      << row.time << ',' << std::scientific << std::setprecision(16)
      << row.timeStep << ',' << row.effectiveCfl << ',' << row.wallTimeSeconds << ','
      << row.flow.minimumDensity << ',' << row.flow.maximumDensity << ','
      << row.flow.minimumPressure << ',' << row.flow.maximumPressure << ','
      << row.flow.maximumVelocity << ',' << row.flow.maximumMach << ','
      << row.flow.minimumRadialVelocity << ','
      << row.flow.maximumRadialVelocity << ','
      << row.flow.maximumTangentialVelocity << ','
      << row.flow.rmsTangentialVelocity << ','
      << row.flow.shockRadius << ',' << row.similarityRadius << ','
      << row.shockRadiusError << ',' << row.shockRadiusRelativeError << ','
      << (row.similarityRadiusDefined ? 1 : 0) << ','
      << row.indicator.minAlpha << ','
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
  out << '\n';
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed writing Pan-Xu Sedov history CSV.");
  }
}

void writeProgressLog(std::ostream& out, const HistoryRow& row) {
  out << "Step " << row.step << ", time = " << std::fixed
      << std::setprecision(9) << row.time << ", dt = "
      << std::scientific << std::setprecision(6) << row.timeStep
      << ", effective_cfl = " << row.effectiveCfl
      << ", rho_range = [" << row.flow.minimumDensity << ", "
      << row.flow.maximumDensity << "]"
      << ", pressure_range = [" << row.flow.minimumPressure << ", "
      << row.flow.maximumPressure << "]"
      << ", max_velocity = " << row.flow.maximumVelocity
      << ", max_mach = " << row.flow.maximumMach
      << ", radial_velocity_range = [" << row.flow.minimumRadialVelocity
      << ", " << row.flow.maximumRadialVelocity << "]"
      << ", tangential_velocity_max = " << row.flow.maximumTangentialVelocity
      << ", tangential_velocity_rms = " << row.flow.rmsTangentialVelocity
      << ", shock_radius_proxy = " << row.flow.shockRadius
      << ", sedov_similarity_radius = " << row.similarityRadius
      << ", shock_radius_proxy_relative_error = " << row.shockRadiusRelativeError
      << " (defined=" << (row.similarityRadiusDefined ? "yes" : "no") << ")"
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
          "Pan-Xu Sedov MPI example requires at least one element per rank; "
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
            kDomainMinimum, kDomainMaximum, kDomainMinimum,
            kDomainMaximum, kDomainMinimum, kDomainMaximum,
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
        dgsem::examples::makePanXuSedovBoundaries3D());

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

    const double hotCellVolume = dgsem::examples::panXuSedovHotCellVolume3D(
        config.numElementsX, config.numElementsY, config.numElementsZ);
    dgsem::Field3D state = dgsem::examples::panXuSedovInitialField3D(
        *equation, localMesh.mesh(), partition, hotCellVolume);
    const std::array<double, 5> initialTotals =
        globalConservedTotals(spatial, state,
                              mpi.communicator());
    double time = 0.0;
    double lastTimeStep = 0.0;
    long long step = 0;
    long long rejectedSteps = 0;
    const double domainVolume = std::pow(
        kDomainMaximum - kDomainMinimum, 3);
    const double continuousMass = config.outerDensity * domainVolume;
    const double continuousEnergy = dgsem::examples::kPanXuSedovOctantEnergy3D +
        config.outerPressure * (domainVolume - hotCellVolume) / (kGamma - 1.0);
    const double initialEnergyMismatch = std::abs(initialTotals[4] - continuousEnergy);
    if (initialEnergyMismatch > 1.0e-11 * std::max(1.0, continuousEnergy)) {
      throw std::runtime_error("Pan-Xu Sedov single-cell energy initialization mismatch.");
    }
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
          << "DGSEM 3D Euler Pan-Xu Sedov problem MPI\n"
          << "Equation     : " << equation->name() << '\n'
          << "Problem      : single-origin-cell Sedov blast in the positive octant\n"
          << "Reference    : Pan and Xu, JSC 88:8 (2021), Section 4.4\n"
          << "Method note  : fixed-grid DGSEM; not the paper's ALE scheme\n"
          << "Surface flux : " << surfaceFlux->name() << '\n'
          << "Volume       : " << hybridVolume->name() << '\n'
          << "Indicator    : " << indicator.name() << '\n'
          << "Boundary     : symmetry at x/y/z=0; characteristic farfield at x/y/z=1.2\n"
          << "Geometry     : Cartesian hexes on [0, 1.2]^3\n"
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
          << "Initial state: rho = 1, velocity = (0, 0, 0), ambient p = 1e-6\n"
          << "Deposition   : global element 0 only; V = " << hotCellVolume
          << ", p_hot = " << dgsem::examples::panXuSedovHotCellPressure3D(kGamma, hotCellVolume)
          << '\n'
          << "Blast energy : octant hot-cell energy = "
          << dgsem::examples::kPanXuSedovOctantEnergy3D
          << ", mirrored full-space energy = "
          << 8.0 * dgsem::examples::kPanXuSedovOctantEnergy3D << '\n'
          << "Initial mass : discrete = " << initialTotals[0]
          << ", continuous octant = " << continuousMass << '\n'
          << "Initial energy: discrete = " << initialTotals[4]
          << ", continuous octant = " << continuousEnergy << '\n'
          << "Low FV flux  : " << lowOrderFlux->name() << '\n'
          << "Reconstruction: " << config.reconstruction << '\n'
          << "Volume mode  : " << config.volumeMode << '\n'
          << "Time span    : [0, " << config.endTime << "]\n"
          << "CFL          : first " << config.startupSteps
          << " accepted steps = " << config.startupCfl
          << ", then " << config.cfl << " (global minimum dt, DG stability scaling)\n"
          << "Positivity   : stage-wise Zhang-Shu scaling, rho_floor = "
          << config.densityFloor << ", p_floor = "
          << config.pressureFloor << "; reject/retry attempts = "
          << config.retry.maximumAttempts << ", factor = "
          << config.retry.reductionFactor << '\n'
          << "Analysis     : every " << config.analysisInterval
          << " steps plus initial/final state\n"
          << "Shock radius : proxy = largest nodal r above 10% of peak overpressure\n"
          << "Reference    : ideal point-blast R(t)=t^(2/5), R(1)=1; strong-shock rho=6\n"
          << "Reference note: radius PROXY discrepancy only, not a density/pressure L2 error;\n"
          << "               finite hot cell and ambient p differ from ideal similarity data\n"
          << "Order output : none; no smooth-solution N+1 claim or automatic pass/fail\n"
          << "Conservation : octant totals; momentum can change at symmetry walls,\n"
          << "               mass/energy can change through outer farfield boundaries\n"
          << "Radial CSV   : " << (config.writeRadialProfile ? "initial/final" : "disabled")
          << ", bins = " << config.profileBins << '\n'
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
             "radial/tangential velocities, shock-radius proxy/similarity discrepancy, effective CFL, HG alpha/troubled elements, positivity limiter "
             "and rejected-step counts, all conserved totals and changes, "
             "wall time\n";
    }

    std::ofstream csv;
    if (mpi.isRoot()) {
      csv.open(config.csvPath, std::ios::trunc);
      if (!csv) {
        throw std::runtime_error("Could not open Pan-Xu Sedov history CSV: " +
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
    if (config.writeRadialProfile) {
      writeRadialProfile(config, step, time, *equation, reference, localMesh,
                         state, alpha, mpi);
    }
    if (config.writeVtk && config.writeInitialVtk) {
      writeSnapshot(config, step, time, *equation, reference, localMesh,
                    state, alpha, mpi);
      lastVtkStep = step;
    }

    long long lastAnalysisStep = step;
    while (time < config.endTime) {
      const double effectiveCfl = dgsem::examples::panXuSedovCfl3D(
          step, config.startupSteps, config.startupCfl, config.cfl);
      if (step == config.startupSteps && mpi.isRoot()) {
        std::cout << "CFL switch   : after " << step
                  << " accepted steps, normal CFL = " << config.cfl << '\n';
      }
      const double estimatedTimeStep = solver.estimateGlobalHyperbolicDt(
          state, effectiveCfl, mpi.communicator());
      const double requestedTimeStep =
          std::min(estimatedTimeStep, config.endTime - time);
      if (!std::isfinite(requestedTimeStep) ||
          !(requestedTimeStep > 0.0)) {
        throw std::runtime_error(
            "Pan-Xu Sedov global CFL estimate did not produce a usable time step.");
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

    if (config.writeRadialProfile) {
      writeRadialProfile(config, step, time, *equation, reference, localMesh,
                         state, alpha, mpi);
    }
    if (config.writeVtk && config.writeFinalVtk &&
        step != lastVtkStep) {
      writeSnapshot(config, step, time, *equation, reference, localMesh,
                    state, alpha, mpi);
    }
    if (mpi.isRoot()) {
      std::cout << "Pan-Xu Sedov problem complete\n"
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
