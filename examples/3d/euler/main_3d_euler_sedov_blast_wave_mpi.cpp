#include "dgsem3d.hpp"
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
constexpr double kDomainMinimum = -2.0;
constexpr double kDomainMaximum = 2.0;

struct Configuration {
  int numElementsX = 64;
  int numElementsY = 64;
  int numElementsZ = 64;
  int degree = 3;
  int analysisInterval = 25;
  int vtkInterval = 0;
  double cfl = 0.10;
  double endTime = 0.50;
  double ambientDensity = 1.0;
  double ambientPressure = 1.0e-5;
  double blastEnergy = 1.0;
  double blastRadius = 0.21875;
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
      "docs/results/3d/euler/sedov_blast_wave_mpi";
  std::filesystem::path csvPath;
};

struct FlowDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double maximumVelocity = 0.0;
  double maximumMach = 0.0;
  double shockRadius = 0.0;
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
      << "MPI Euler3D Sedov blast wave with HG DG/FV shock capturing and "
         "stage-wise positivity preservation.\n\n"
      << "  --elements K                 Set Kx=Ky=Kz (default 64)\n"
      << "  --elements-x K               Elements in x (default 64)\n"
      << "  --elements-y K               Elements in y (default 64)\n"
      << "  --elements-z K               Elements in z (default 64)\n"
      << "  --degree N                   Polynomial degree (default 3)\n"
      << "  --cfl X                      Global CFL number (default 0.10)\n"
      << "  --t-end X                    Final time (default 0.50)\n"
      << "  --analysis-interval N        Log/CSV interval in steps (default 25)\n"
      << "  --vtk-interval N             Intermediate VTK interval; 0 means "
         "initial/final only\n"
      << "  --vtk-format NAME            binary or ascii (default binary)\n"
      << "  --vtk-compression NAME       none or zlib (default none)\n"
      << "  --vtk-subcells N             Uniform subcells/direction; 0=native\n"
      << "  --vtk-fields LIST            Comma-separated point fields\n"
      << "  --no-initial-vtk             Disable invocation-start snapshot\n"
      << "  --no-final-vtk               Disable final snapshot\n"
      << "  --ambient-density X          Ambient density (default 1)\n"
      << "  --ambient-pressure X         Ambient pressure (default 1e-5)\n"
      << "  --blast-energy X             Deposited energy (default 1)\n"
      << "  --blast-radius X             Initial hot-sphere radius "
         "(default 0.21875)\n"
      << "  --density-floor X            Positivity density floor "
         "(default 1e-12)\n"
      << "  --pressure-floor X           Positivity pressure floor "
         "(default 1e-12)\n"
      << "  --alpha-max X                Maximum FV fraction (default 0.5)\n"
      << "  --alpha-min X                HG cutoff fraction (default 0.001)\n"
      << "  --low-order-flux NAME        rusanov or hllc (default rusanov)\n"
      << "  --reconstruction NAME        first-order, muscl-minmod, or muscl-mc\n"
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
    } else if (argument == "--ambient-density") {
      config.ambientDensity = parseDouble(
          value("--ambient-density"), "--ambient-density");
    } else if (argument == "--ambient-pressure") {
      config.ambientPressure = parseDouble(
          value("--ambient-pressure"), "--ambient-pressure");
    } else if (argument == "--blast-energy") {
      config.blastEnergy =
          parseDouble(value("--blast-energy"), "--blast-energy");
    } else if (argument == "--blast-radius") {
      config.blastRadius =
          parseDouble(value("--blast-radius"), "--blast-radius");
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
      !(config.ambientDensity > config.densityFloor) ||
      !(config.ambientPressure > config.pressureFloor) ||
      !(config.blastEnergy > 0.0) || !(config.blastRadius > 0.0) ||
      !(config.densityFloor > 0.0) || !(config.pressureFloor > 0.0) ||
      !(config.alphaMax > 0.0) || config.alphaMax > 1.0 ||
      config.alphaMin < 0.0 || !(config.alphaMin < 1.0) ||
      config.retry.maximumAttempts < 1 ||
      !(config.retry.reductionFactor > 0.0) ||
      !(config.retry.reductionFactor < 1.0) ||
      !(config.retry.minimumTimeStep > 0.0)) {
    throw std::invalid_argument("Invalid MPI Sedov configuration.");
  }
  if (config.blastRadius >= kDomainMaximum) {
    throw std::invalid_argument(
        "--blast-radius must fit inside the centered domain.");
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
        config.outputDirectory / "sedov_blast_wave_3d_mpi_history.csv";
  }
  return config;
}

double initialInnerPressure(const Configuration& config) {
  const double hotSphereVolume =
      (4.0 / 3.0) * kPi * std::pow(config.blastRadius, 3);
  return config.ambientPressure +
         (kGamma - 1.0) * config.blastEnergy / hotSphereVolume;
}

dgsem::EulerState3D initialState(
    const dgsem::EulerEquation3D& equation,
    const Configuration& config, double x, double y, double z) {
  const double radius = std::sqrt(x * x + y * y + z * z);
  const double pressure = radius <= config.blastRadius
                              ? initialInnerPressure(config)
                              : config.ambientPressure;
  return equation.primitiveToConservative(
      config.ambientDensity, 0.0, 0.0, 0.0, pressure);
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
    const Configuration& config, const dgsem::Mesh3D& mesh,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  FlowDiagnostics local;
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
            "Sedov diagnostics found a non-admissible Euler state.");
      }
      local.minimumDensity = std::min(local.minimumDensity, density);
      local.maximumDensity = std::max(local.maximumDensity, density);
      local.minimumPressure = std::min(local.minimumPressure, pressure);
      local.maximumPressure = std::max(local.maximumPressure, pressure);
      local.maximumVelocity = std::max(local.maximumVelocity, speed);
      local.maximumMach = std::max(local.maximumMach, mach);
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

  // A fixed multiple of the tiny Sedov background pressure is too
  // sensitive to roundoff and weak numerical tails. One percent of the
  // instantaneous peak overpressure gives a reproducible front proxy over
  // the useful part of the blast evolution.
  const double frontPressure =
      config.ambientPressure +
      0.01 * (global.maximumPressure - config.ambientPressure);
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
  row.flow = computeGlobalFlowDiagnostics(
      equation, config, spatial.mesh(), state, communicator);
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
        "Sedov visualization alpha/field element mismatch.");
  }
  dgsem::Field3D output(9, state.numNodesPerElement(),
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
    }
  }
  return output;
}

std::string snapshotBaseName(long long step) {
  std::ostringstream name;
  name << "sedov_blast_wave_3d_step_" << std::setw(8)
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
       "mach", "shock_indicator_alpha", "radius", "entropy_measure"},
      time, config.vtkOptions, mpi.communicator());
  if (mpi.isRoot()) {
    std::cout << "PVTU        : "
              << dgsem::mpiPvtuPath3D(config.outputDirectory, baseName)
              << '\n';
  }
}

void writeCsvHeader(std::ostream& out) {
  out << "step,time,dt,wall_time_seconds,minimum_density,maximum_density,"
         "minimum_pressure,maximum_pressure,maximum_velocity,maximum_mach,"
         "shock_radius,alpha_min,alpha_max,alpha_mean,troubled_elements,"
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
  out << std::setprecision(16) << row.step << ',' << row.time << ','
      << row.timeStep << ',' << row.wallTimeSeconds << ','
      << row.flow.minimumDensity << ',' << row.flow.maximumDensity << ','
      << row.flow.minimumPressure << ',' << row.flow.maximumPressure << ','
      << row.flow.maximumVelocity << ',' << row.flow.maximumMach << ','
      << row.flow.shockRadius << ',' << row.indicator.minAlpha << ','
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
      << ", shock_radius = " << row.flow.shockRadius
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
      << row.wallTimeSeconds << " s\n";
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
          "Sedov MPI example requires at least one element per rank; "
          "increase the mesh or reduce MPI ranks.");
    }

    const dgsem::OrthonormalLegendre3D reference(config.degree);
    const dgsem::StaticElementPartition3D partition(
        config.numElementsX, config.numElementsY, config.numElementsZ,
        mpi.rank(), mpi.size());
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
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
    auto slipWall = std::make_shared<dgsem::SlipWallEulerBoundary3D>();
    for (const char* name :
         {"left", "right", "bottom", "top", "back", "front"}) {
      boundary->registerBoundary(name, slipWall);
    }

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

    const dgsem::Field3D initialStateField = spatial.sample(
        [&equation, &config](double x, double y, double z) {
          return initialState(*equation, config, x, y, z);
        });
    const std::array<double, 5> initialTotals =
        globalConservedTotals(spatial, initialStateField,
                              mpi.communicator());
    dgsem::Field3D state = initialStateField;
    double time = 0.0;
    double lastTimeStep = 0.0;
    long long step = 0;
    long long rejectedSteps = 0;
    const double domainVolume = std::pow(
        kDomainMaximum - kDomainMinimum, 3);
    const double discreteBlastEnergy =
        initialTotals[4] -
        config.ambientPressure * domainVolume / (kGamma - 1.0);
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
          << "DGSEM 3D Euler Sedov blast wave MPI\n"
          << "Equation     : " << equation->name() << '\n'
          << "Problem      : centered finite-radius Sedov energy deposition\n"
          << "Reference    : Trixi/FLASH-style Sedov setup generalized to a "
             "3D sphere\n"
          << "Surface flux : " << surfaceFlux->name() << '\n'
          << "Volume       : " << hybridVolume->name() << '\n'
          << "Indicator    : " << indicator.name() << '\n'
          << "Boundary     : slip wall on all six faces\n"
          << "Geometry     : Cartesian hexes on [-2, 2]^3\n"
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
          << "Ambient      : density = " << config.ambientDensity
          << ", pressure = " << config.ambientPressure << '\n'
          << "Blast        : target energy = " << config.blastEnergy
          << ", radius = " << config.blastRadius
          << ", inner pressure = " << initialInnerPressure(config) << '\n'
          << "Discrete blast energy: " << discreteBlastEnergy
          << " (quadrature-sampled initial sphere)\n"
          << "Time span    : [0, " << config.endTime << "]\n"
          << "CFL          : " << config.cfl << " (global minimum dt)\n"
          << "Positivity   : stage-wise Zhang-Shu scaling, rho_floor = "
          << config.densityFloor << ", p_floor = "
          << config.pressureFloor << "; reject/retry attempts = "
          << config.retry.maximumAttempts << ", factor = "
          << config.retry.reductionFactor << '\n'
          << "Analysis     : every " << config.analysisInterval
          << " steps plus initial/final state\n"
          << "Shock radius : largest nodal r above 1% of current peak "
             "overpressure\n"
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
             "shock radius, HG alpha/troubled elements, positivity limiter "
             "and rejected-step counts, all conserved totals and changes, "
             "wall time\n";
    }

    std::ofstream csv;
    if (mpi.isRoot()) {
      csv.open(config.csvPath, std::ios::trunc);
      if (!csv) {
        throw std::runtime_error("Could not open Sedov history CSV: " +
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
            "Sedov global CFL estimate did not produce a usable time step.");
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

    if (config.writeVtk && config.writeFinalVtk &&
        step != lastVtkStep) {
      writeSnapshot(config, step, time, *equation, reference, localMesh,
                    state, alpha, mpi);
    }
    if (mpi.isRoot()) {
      std::cout << "Sedov blast wave complete\n"
                << "Final time   : " << std::setprecision(12) << time
                << '\n'
                << "Steps        : " << step << '\n'
                << "Rejected     : " << rejectedSteps << '\n'
                << "CSV          : " << config.csvPath << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << '\n';
    return 1;
  }
}
