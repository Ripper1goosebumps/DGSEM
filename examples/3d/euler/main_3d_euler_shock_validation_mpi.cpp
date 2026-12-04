#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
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

enum class Problem {
  kTiltedSod,
  kTiltedLax,
  kRiemannEightState,
  kShockEntropy,
  kShockVortex,
};

struct Configuration {
  Problem problem = Problem::kTiltedSod;
  int elementsX = 64;
  int elementsY = 64;
  int elementsZ = 64;
  int degree = 3;
  int analysisInterval = 25;
  int vtkInterval = 0;
  double cfl = 0.08;
  double endTime = -1.0;
  double densityFloor = 1.0e-12;
  double pressureFloor = 1.0e-12;
  double alphaMax = 0.5;
  double alphaMin = 0.001;
  Eigen::Vector3d normal = Eigen::Vector3d(1.0, 1.0, 1.0).normalized();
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
  std::filesystem::path outputDirectory;
  std::filesystem::path csvPath;
};

struct ProblemMetadata {
  std::string name;
  std::string description;
  double domainMinimum = -1.0;
  double domainMaximum = 1.0;
  double defaultEndTime = 0.2;
};

struct FlowDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double maximumMach = 0.0;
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
    const std::string value =
        text.substr(begin, end == std::string::npos ? std::string::npos
                                                    : end - begin);
    if (value.empty()) {
      throw std::invalid_argument(std::string(option) +
                                  " contains an empty name.");
    }
    values.push_back(value);
    if (end == std::string::npos) {
      break;
    }
    begin = end + 1;
  }
  return values;
}

Problem parseProblem(const std::string& name) {
  if (name == "tilted-sod" || name == "sod") {
    return Problem::kTiltedSod;
  }
  if (name == "tilted-lax" || name == "lax") {
    return Problem::kTiltedLax;
  }
  if (name == "riemann-3d" || name == "riemann") {
    return Problem::kRiemannEightState;
  }
  if (name == "shock-entropy") {
    return Problem::kShockEntropy;
  }
  if (name == "shock-vortex") {
    return Problem::kShockVortex;
  }
  throw std::invalid_argument("Unknown --problem: " + name);
}

ProblemMetadata metadata(Problem problem) {
  switch (problem) {
    case Problem::kTiltedSod:
      return {"tilted_sod", "Sod tube embedded along an oblique normal",
              -1.0, 1.0, 0.2};
    case Problem::kTiltedLax:
      return {"tilted_lax", "Lax tube embedded along an oblique normal",
              -1.0, 1.0, 0.14};
    case Problem::kRiemannEightState:
      return {"riemann_3d", "genuinely 3D eight-octant Riemann problem",
              -1.0, 1.0, 0.15};
    case Problem::kShockEntropy:
      return {"shock_entropy", "Shu-Osher-type shock/entropy-wave interaction",
              -5.0, 5.0, 0.8};
    case Problem::kShockVortex:
      return {"shock_vortex", "normal-shock/isentropic-vortex-tube interaction",
              -2.0, 2.0, 1.0};
  }
  throw std::logic_error("Unknown 3D shock validation problem.");
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "MPI shock-capturing validation suite for Euler3D.\n\n"
      << "  --problem NAME          tilted-sod, tilted-lax, riemann-3d,\n"
      << "                          shock-entropy, or shock-vortex\n"
      << "  --elements K            Set Kx=Ky=Kz (default 64)\n"
      << "  --elements-x/y/z K      Directional element counts\n"
      << "  --degree N              Polynomial degree (default 3)\n"
      << "  --normal NX NY NZ       Planar-wave unit normal (default 1,1,1)\n"
      << "  --cfl X                 Global CFL number (default 0.08)\n"
      << "  --t-end X               Override problem final time\n"
      << "  --low-order-flux NAME   rusanov or hllc (default hllc)\n"
      << "  --reconstruction NAME   first-order, muscl-minmod, or muscl-mc\n"
      << "  --volume-mode NAME      hybrid or full-fv\n"
      << "  --alpha-max/min X       HG blend controls (0.5/0.001)\n"
      << "  --no-alpha-smoothing    Disable neighbor smoothing\n"
      << "  --max-retries N         Positivity attempts per step (default 8)\n"
      << "  --retry-factor X        Rejected-step reduction (default 0.5)\n"
      << "  --minimum-dt X          Abort retry below this dt (default 1e-14)\n"
      << "  --analysis-interval N   Log/CSV interval (default 25 steps)\n"
      << "  --vtk-interval N        Intermediate snapshot interval\n"
      << "  --vtk-format NAME       binary or ascii (default binary)\n"
      << "  --vtk-compression NAME  none or zlib (default none)\n"
      << "  --vtk-subcells N        Uniform subcells/element direction; 0=native\n"
      << "  --vtk-fields LIST       Comma-separated point fields to write\n"
      << "  --no-initial-vtk        Do not write the invocation-start snapshot\n"
      << "  --no-final-vtk          Do not write the final snapshot\n"
      << "  --output-dir PATH       CSV/VTU output directory\n"
      << "  --csv PATH              Override history CSV path\n"
      << "  --no-vtk                Disable VTU/PVTU output\n";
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
    if (argument == "--problem") {
      config.problem = parseProblem(value("--problem"));
    } else if (argument == "--elements") {
      const int elements = parseInteger(value("--elements"), "--elements");
      config.elementsX = elements;
      config.elementsY = elements;
      config.elementsZ = elements;
    } else if (argument == "--elements-x") {
      config.elementsX = parseInteger(value("--elements-x"), "--elements-x");
    } else if (argument == "--elements-y") {
      config.elementsY = parseInteger(value("--elements-y"), "--elements-y");
    } else if (argument == "--elements-z") {
      config.elementsZ = parseInteger(value("--elements-z"), "--elements-z");
    } else if (argument == "--degree") {
      config.degree = parseInteger(value("--degree"), "--degree");
    } else if (argument == "--normal") {
      const double nx = parseDouble(value("--normal"), "--normal");
      const double ny = parseDouble(value("--normal"), "--normal");
      const double nz = parseDouble(value("--normal"), "--normal");
      config.normal = {nx, ny, nz};
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--low-order-flux") {
      config.lowOrderFlux = value("--low-order-flux");
    } else if (argument == "--reconstruction") {
      config.reconstruction = value("--reconstruction");
    } else if (argument == "--volume-mode") {
      config.volumeMode = value("--volume-mode");
    } else if (argument == "--alpha-max") {
      config.alphaMax = parseDouble(value("--alpha-max"), "--alpha-max");
    } else if (argument == "--alpha-min") {
      config.alphaMin = parseDouble(value("--alpha-min"), "--alpha-min");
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

  const ProblemMetadata problem = metadata(config.problem);
  if (config.endTime < 0.0) {
    config.endTime = problem.defaultEndTime;
  }
  const double normalMagnitude = config.normal.norm();
  if (config.elementsX < 1 || config.elementsY < 1 ||
      config.elementsZ < 1 || config.degree < 2 ||
      config.analysisInterval < 1 || config.vtkInterval < 0 ||
      config.vtkOptions.subcellsPerDirection < 0 ||
      config.vtkOptions.subcellsPerDirection > 64 ||
      !(config.cfl > 0.0) || !(config.endTime > 0.0) ||
      !(normalMagnitude > 0.0) || !(config.densityFloor > 0.0) ||
      !(config.pressureFloor > 0.0) || !(config.alphaMax > 0.0) ||
      config.alphaMax > 1.0 || config.alphaMin < 0.0 ||
      !(config.alphaMin < 1.0) || config.retry.maximumAttempts < 1 ||
      !(config.retry.reductionFactor > 0.0) ||
      !(config.retry.reductionFactor < 1.0) ||
      !(config.retry.minimumTimeStep > 0.0)) {
    throw std::invalid_argument("Invalid 3D MPI shock validation settings.");
  }
  config.normal /= normalMagnitude;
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
  if (config.outputDirectory.empty()) {
    config.outputDirectory =
        std::filesystem::path("docs/results/3d/euler/shock_validation_mpi") /
        problem.name;
  }
  if (config.csvPath.empty()) {
    config.csvPath = config.outputDirectory /
                     (problem.name + "_3d_mpi_history.csv");
  }
  return config;
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> transverseBasis(
    const Eigen::Vector3d& normal) {
  const Eigen::Vector3d seed =
      std::abs(normal.z()) < 0.9 ? Eigen::Vector3d::UnitZ()
                                 : Eigen::Vector3d::UnitY();
  const Eigen::Vector3d first = normal.cross(seed).normalized();
  return {first, normal.cross(first).normalized()};
}

dgsem::EulerState3D initialState(
    const dgsem::EulerEquation3D& equation, const Configuration& config,
    double x, double y, double z) {
  const Eigen::Vector3d coordinate(x, y, z);
  const double s = config.normal.dot(coordinate);
  if (config.problem == Problem::kTiltedSod) {
    const bool left = s <= 0.0;
    return equation.primitiveToConservative(
        left ? 1.0 : 0.125, 0.0, 0.0, 0.0, left ? 1.0 : 0.1);
  }
  if (config.problem == Problem::kTiltedLax) {
    const bool left = s <= 0.0;
    const double normalVelocity = left ? 0.698 : 0.0;
    const Eigen::Vector3d velocity = normalVelocity * config.normal;
    return equation.primitiveToConservative(
        left ? 0.445 : 0.5, velocity.x(), velocity.y(), velocity.z(),
        left ? 3.528 : 0.571);
  }
  if (config.problem == Problem::kRiemannEightState) {
    const int sx = x >= 0.0 ? 1 : -1;
    const int sy = y >= 0.0 ? 1 : -1;
    const int sz = z >= 0.0 ? 1 : -1;
    const int code = (sx > 0 ? 1 : 0) + (sy > 0 ? 2 : 0) +
                     (sz > 0 ? 4 : 0);
    const double density = 0.75 + 0.05 * static_cast<double>(code);
    const double pressure = (sx * sy * sz > 0) ? 1.0 : 0.35;
    return equation.primitiveToConservative(
        density, -0.18 * sx, -0.18 * sy, -0.18 * sz, pressure);
  }
  if (config.problem == Problem::kShockEntropy) {
    if (s < -4.0) {
      const Eigen::Vector3d velocity = 2.629369 * config.normal;
      return equation.primitiveToConservative(
          3.857143, velocity.x(), velocity.y(), velocity.z(), 10.333333);
    }
    return equation.primitiveToConservative(
        1.0 + 0.2 * std::sin(5.0 * s), 0.0, 0.0, 0.0, 1.0);
  }

  // A stationary M=1.5 normal shock and an upstream isentropic vortex tube.
  constexpr double upstreamMach = 1.5;
  const double upstreamVelocity = upstreamMach * std::sqrt(kGamma);
  const double densityRatio =
      (kGamma + 1.0) * upstreamMach * upstreamMach /
      ((kGamma - 1.0) * upstreamMach * upstreamMach + 2.0);
  const double downstreamPressure =
      1.0 + 2.0 * kGamma / (kGamma + 1.0) *
                (upstreamMach * upstreamMach - 1.0);
  if (s >= 0.0) {
    const Eigen::Vector3d velocity =
        (upstreamVelocity / densityRatio) * config.normal;
    return equation.primitiveToConservative(
        densityRatio, velocity.x(), velocity.y(), velocity.z(),
        downstreamPressure);
  }
  const auto [first, second] = transverseBasis(config.normal);
  const Eigen::Vector3d relative = coordinate + config.normal;
  const double a = relative.dot(first);
  const double b = relative.dot(second);
  const double radiusSquared = a * a + b * b;
  constexpr double strength = 5.0;
  const double envelope = std::exp(0.5 * (1.0 - radiusSquared));
  const double deltaFirst = -strength / (2.0 * kPi) * envelope * b;
  const double deltaSecond = strength / (2.0 * kPi) * envelope * a;
  const double temperature =
      1.0 - (kGamma - 1.0) * strength * strength /
                (8.0 * kGamma * kPi * kPi) *
                std::exp(1.0 - radiusSquared);
  const double density = std::pow(temperature, 1.0 / (kGamma - 1.0));
  const double pressure = std::pow(density, kGamma);
  const Eigen::Vector3d velocity =
      upstreamVelocity * config.normal + deltaFirst * first +
      deltaSecond * second;
  return equation.primitiveToConservative(
      density, velocity.x(), velocity.y(), velocity.z(), pressure);
}

dgsem::EulerState3D nodalState(const dgsem::Field3D& state, int node,
                               int element) {
  dgsem::EulerState3D value;
  for (int variable = 0; variable < value.size(); ++variable) {
    value(variable) = state.var(variable)(node, element);
  }
  return value;
}

std::array<double, 5> globalTotals(
    const dgsem::DGSpatialOperator3D& spatial, const dgsem::Field3D& state,
    MPI_Comm communicator) {
  std::array<double, 5> totals{};
  for (int variable = 0; variable < 5; ++variable) {
    double local = 0.0;
    for (int element = 0; element < state.numElements(); ++element) {
      local += (spatial.reference().weights().array() *
                spatial.mesh().jacobians().col(element).array() *
                state.var(variable).col(element).array())
                   .sum();
    }
    totals[static_cast<std::size_t>(variable)] =
        dgsem::mpiAllReduceSum(local, communicator);
  }
  return totals;
}

FlowDiagnostics diagnostics(const dgsem::EulerEquation3D& equation,
                            const dgsem::Field3D& state,
                            MPI_Comm communicator) {
  FlowDiagnostics local;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const dgsem::EulerState3D value = nodalState(state, node, element);
      const double density = equation.density(value);
      const double pressure = equation.pressure(value);
      const double mach = equation.velocity(value).norm() /
                          equation.soundSpeed(value);
      local.minimumDensity = std::min(local.minimumDensity, density);
      local.maximumDensity = std::max(local.maximumDensity, density);
      local.minimumPressure = std::min(local.minimumPressure, pressure);
      local.maximumPressure = std::max(local.maximumPressure, pressure);
      local.maximumMach = std::max(local.maximumMach, mach);
    }
  }
  return {dgsem::mpiAllReduceMin(local.minimumDensity, communicator),
          dgsem::mpiAllReduceMax(local.maximumDensity, communicator),
          dgsem::mpiAllReduceMin(local.minimumPressure, communicator),
          dgsem::mpiAllReduceMax(local.maximumPressure, communicator),
          dgsem::mpiAllReduceMax(local.maximumMach, communicator)};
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

dgsem::Field3D visualizationField(
    const dgsem::EulerEquation3D& equation, const dgsem::Field3D& state,
    const Eigen::VectorXd& alpha) {
  dgsem::Field3D output(7, state.numNodesPerElement(), state.numElements());
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const dgsem::EulerState3D conservative =
          nodalState(state, node, element);
      const dgsem::EulerState3D primitive =
          equation.conservativeToPrimitive(conservative);
      for (int variable = 0; variable < 5; ++variable) {
        output.var(variable)(node, element) = primitive(variable);
      }
      output.var(5)(node, element) =
          equation.velocity(conservative).norm() /
          equation.soundSpeed(conservative);
      output.var(6)(node, element) = alpha(element);
    }
  }
  return output;
}

std::string snapshotName(const ProblemMetadata& problem, long long step) {
  std::ostringstream name;
  name << problem.name << "_3d_step_" << std::setw(8)
       << std::setfill('0') << step;
  return name.str();
}

void writeSnapshot(const Configuration& config,
                   const ProblemMetadata& problem, long long step,
                   double time, const dgsem::EulerEquation3D& equation,
                   const dgsem::OrthonormalLegendre3D& reference,
                   const dgsem::StaticLocalMesh3D& localMesh,
                   const dgsem::Field3D& state,
                   const Eigen::VectorXd& alpha,
                   const dgsem::MPIEnvironment& mpi) {
  const std::string name = snapshotName(problem, step);
  dgsem::writeMPIFieldSolutionVtu3D(
      config.outputDirectory, name, reference, localMesh.mesh(), localMesh,
      visualizationField(equation, state, alpha),
      {"density", "velocity_x", "velocity_y", "velocity_z", "pressure",
       "mach", "shock_indicator_alpha"},
      time, config.vtkOptions, mpi.communicator());
  if (mpi.isRoot()) {
    std::cout << "PVTU        : "
              << dgsem::mpiPvtuPath3D(config.outputDirectory, name) << '\n';
  }
}

void writeHeader(std::ostream& out) {
  out << "step,time,dt,rejected_steps,rho_min,rho_max,pressure_min,"
         "pressure_max,max_mach,alpha_min,alpha_max,alpha_mean,"
         "troubled_elements,total_elements,troubled_fraction,"
         "limiter_stage_calls,limited_elements,density_limited_elements,"
         "pressure_limited_elements,positivity_failed_elements,"
         "stage_rho_min_before,stage_p_min_before,stage_rho_min_after,"
         "stage_p_min_after,mass_change,momentum_x_change,"
         "momentum_y_change,momentum_z_change,energy_change,"
         "wall_time_seconds\n";
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config = parseArguments(argc, argv, mpi.rank());
    if (config.showHelp) {
      return 0;
    }
    const ProblemMetadata problem = metadata(config.problem);
    const int globalElements = dgsem::CartesianHexMeshGenerator3D::numElements(
        config.elementsX, config.elementsY, config.elementsZ);
    if (globalElements < mpi.size()) {
      throw std::invalid_argument(
          "3D shock validation requires at least one element per rank.");
    }

    const dgsem::OrthonormalLegendre3D reference(config.degree);
    const dgsem::StaticElementPartition3D partition(
        config.elementsX, config.elementsY, config.elementsZ, mpi.rank(),
        mpi.size());
    const dgsem::StaticLocalMesh3D localMesh =
        dgsem::buildStaticLocalCartesianMesh3D(
            problem.domainMinimum, problem.domainMaximum,
            problem.domainMinimum, problem.domainMaximum,
            problem.domainMinimum, problem.domainMaximum, config.elementsX,
            config.elementsY, config.elementsZ, reference, partition);
    const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
        localMesh, reference, mpi.communicator());

    auto equation = std::make_shared<dgsem::EulerEquation3D>(kGamma);
    std::shared_ptr<dgsem::HyperbolicNumericalFlux3D> lowOrderFlux;
    if (config.lowOrderFlux == "hllc") {
      lowOrderFlux = std::make_shared<dgsem::HLLCFlux3D>();
    } else {
      lowOrderFlux = std::make_shared<dgsem::RusanovFlux3D>();
    }
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
    auto outflow =
        std::make_shared<dgsem::SupersonicOutflowEulerBoundary3D>();
    for (const char* name :
         {"left", "right", "bottom", "top", "back", "front"}) {
      boundary->registerBoundary(name, outflow);
    }
    const dgsem::HennemannGassnerShockIndicator3D indicator(
        config.alphaMax, config.alphaMin, config.alphaSmooth,
        dgsem::HennemannGassnerVariable3D::kDensityPressure);
    auto highOrder =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
            std::make_shared<dgsem::EulerRanochaFlux3D>());
    auto hybrid =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(
            indicator, highOrder, lowOrderFlux, nullptr,
            reconstruction(config), volumeMode(config));
    dgsem::DGSpatialOperator3D spatial(reference, localMesh.meshPtr(),
                                       equation, surfaceFlux, boundary,
                                       hybrid);
    auto positivity =
        std::make_shared<dgsem::EulerPositivityPreservingHook3D>(
            config.densityFloor, config.pressureFloor);
    auto integrator = std::make_shared<dgsem::SSPRK54Integrator3D>();
    dgsem::DGSolver3D solver(spatial, integrator, positivity);
    const dgsem::Field3D initialStateField = spatial.sample(
        [&equation, &config](double x, double y, double z) {
          return initialState(*equation, config, x, y, z);
        });
    const std::array<double, 5> initialTotals =
        globalTotals(spatial, initialStateField, mpi.communicator());
    dgsem::Field3D state = initialStateField;
    double time = 0.0;
    double lastDt = 0.0;
    long long step = 0;
    long long rejectedSteps = 0;

    if (mpi.isRoot()) {
      if (!config.csvPath.parent_path().empty()) {
        std::filesystem::create_directories(config.csvPath.parent_path());
      }
      const auto processGrid = partition.processGrid();
      std::cout
          << "DGSEM 3D Euler shock validation MPI\n"
          << "Problem      : " << problem.name << " ("
          << problem.description << ")\n"
          << "Equation     : Euler3D, gamma = " << kGamma << '\n'
          << "Surface flux : " << surfaceFlux->name() << '\n'
          << "Volume       : " << hybrid->name() << '\n'
          << "Boundary     : transmissive/extrapolation on all six faces\n"
          << "Geometry     : Cartesian hexes on [" << problem.domainMinimum
          << ", " << problem.domainMaximum << "]^3\n"
          << "Wave normal  : (" << config.normal.x() << ", "
          << config.normal.y() << ", " << config.normal.z() << ")\n"
          << "Integrator   : " << integrator->name() << '\n'
          << "MPI ranks    : " << mpi.size() << '\n'
          << "MPI topology : " << processGrid[0] << " x " << processGrid[1]
          << " x " << processGrid[2] << '\n'
          << "Degree       : " << config.degree << '\n'
          << "Mesh         : " << config.elementsX << " x "
          << config.elementsY << " x " << config.elementsZ << '\n'
          << "Time span    : [0, " << config.endTime << "]\n"
          << "CFL          : " << config.cfl << '\n'
          << "Positivity   : stage-wise rho/p scaling; reject and retry up to "
          << config.retry.maximumAttempts << " attempts, factor = "
          << config.retry.reductionFactor << '\n'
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
          << "Log/CSV      : time/dt, density-pressure ranges, max Mach, HG "
             "alpha/troubled cells, positivity limiter/retry statistics, "
             "conservative changes, wall time\n";
    }

    std::ofstream csv;
    if (mpi.isRoot()) {
      csv.open(config.csvPath, std::ios::trunc);
      if (!csv) {
        throw std::runtime_error("Could not open history CSV: " +
                                 config.csvPath.string());
      }
      writeHeader(csv);
    }

    const auto start = std::chrono::steady_clock::now();
    long long lastVtkStep = -1;
    const auto analyze = [&](bool writeLog) {
      const FlowDiagnostics flow =
          diagnostics(*equation, state, mpi.communicator());
      const Eigen::VectorXd alpha =
          indicator.computeAlphaWithMPIInterfaceFaces(
              reference, localMesh.mesh(), *equation, state, localMesh,
              exchangeCache);
      const auto indicatorStats =
          indicator.summarizeGlobal(alpha, mpi.communicator());
      auto limiterStats =
          positivity->globalCumulativeStatistics(mpi.communicator());
      if (limiterStats.stageApplications == 0) {
        limiterStats.minimumDensityBefore = flow.minimumDensity;
        limiterStats.minimumPressureBefore = flow.minimumPressure;
        limiterStats.minimumDensityAfter = flow.minimumDensity;
        limiterStats.minimumPressureAfter = flow.minimumPressure;
      }
      const auto totals = globalTotals(spatial, state, mpi.communicator());
      std::array<double, 5> changes{};
      for (int variable = 0; variable < 5; ++variable) {
        changes[static_cast<std::size_t>(variable)] =
            totals[static_cast<std::size_t>(variable)] -
            initialTotals[static_cast<std::size_t>(variable)];
      }
      const double wallTime = dgsem::mpiAllReduceMax(
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start)
              .count(),
          mpi.communicator());
      if (mpi.isRoot() && writeLog) {
        std::cout << "Step " << step << ", time = " << std::fixed
                  << std::setprecision(9) << time << ", dt = " << lastDt
                  << std::scientific << std::setprecision(6)
                  << ", rho_range = [" << flow.minimumDensity << ", "
                  << flow.maximumDensity << "]"
                  << ", pressure_range = [" << flow.minimumPressure << ", "
                  << flow.maximumPressure << "]"
                  << ", max_mach = " << flow.maximumMach
                  << ", troubled_elements = "
                  << indicatorStats.activeElements << "/"
                  << indicatorStats.totalElements
                  << ", alpha_max = " << indicatorStats.maxAlpha
                  << ", limited_elements = "
                  << limiterStats.limitedElements
                  << ", rejected_steps = " << rejectedSteps
                  << ", mass_change = " << changes[0]
                  << ", energy_change = " << changes[4]
                  << ", wall_time = " << std::fixed << std::setprecision(3)
                  << wallTime << " s\n";
        csv << std::setprecision(16) << step << ',' << time << ',' << lastDt
            << ',' << rejectedSteps << ',' << flow.minimumDensity << ','
            << flow.maximumDensity << ',' << flow.minimumPressure << ','
            << flow.maximumPressure << ',' << flow.maximumMach << ','
            << indicatorStats.minAlpha << ',' << indicatorStats.maxAlpha
            << ',' << indicatorStats.meanAlpha << ','
            << indicatorStats.activeElements << ','
            << indicatorStats.totalElements << ','
            << indicatorStats.activeFraction << ','
            << limiterStats.stageApplications << ','
            << limiterStats.limitedElements << ','
            << limiterStats.densityLimitedElements << ','
            << limiterStats.pressureLimitedElements << ','
            << limiterStats.failedElements << ','
            << limiterStats.minimumDensityBefore << ','
            << limiterStats.minimumPressureBefore << ','
            << limiterStats.minimumDensityAfter << ','
            << limiterStats.minimumPressureAfter;
        for (double change : changes) {
          csv << ',' << change;
        }
        csv << ',' << wallTime << '\n';
        csv.flush();
      }
      return alpha;
    };

    Eigen::VectorXd alpha = analyze(true);
    if (config.writeVtk && config.writeInitialVtk) {
      writeSnapshot(config, problem, step, time, *equation, reference,
                    localMesh, state, alpha, mpi);
      lastVtkStep = step;
    }
    while (time < config.endTime) {
      const double requestedDt = std::min(
          solver.estimateGlobalHyperbolicDt(
              state, config.cfl, mpi.communicator()),
          config.endTime - time);
      const dgsem::HyperbolicStepResult3D result =
          solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
              state, time, requestedDt, localMesh, exchangeCache,
              config.retry);
      lastDt = result.acceptedTimeStep;
      rejectedSteps += result.rejectedAttempts;
      time += lastDt;
      ++step;
      const bool finalState = !(time < config.endTime);
      const bool analysisStep = step % config.analysisInterval == 0;
      const bool vtkStep = config.writeVtk && config.vtkInterval > 0 &&
                           step % config.vtkInterval == 0 && !finalState;
      if (analysisStep || finalState || vtkStep) {
        alpha = analyze(analysisStep || finalState);
      }
      if (vtkStep) {
        writeSnapshot(config, problem, step, time, *equation, reference,
                      localMesh, state, alpha, mpi);
        lastVtkStep = step;
      }
    }
    if (config.writeVtk && config.writeFinalVtk &&
        lastVtkStep != step) {
      writeSnapshot(config, problem, step, time, *equation, reference,
                    localMesh, state, alpha, mpi);
    }
    if (mpi.isRoot()) {
      std::cout << "3D shock validation complete\n"
                << "Final time   : " << std::fixed << std::setprecision(9)
                << time << '\n'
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
