#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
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
#include <utility>

namespace {

constexpr double kPi = 3.14159265358979323846;

constexpr double kGamma = 1.4;
constexpr double kPrandtl = 0.72;
constexpr double kReynoldsDiameter = 200.0;
constexpr double kMachInf = 0.5;
constexpr double kDiameter = 1.0;
constexpr double kDensityInf = 1.0;
constexpr double kVelocityInf = 1.0;
constexpr double kPressureInf = 20.0 / 7.0;
constexpr double kDynamicViscosity =
    kDensityInf * kVelocityInf * kDiameter / kReynoldsDiameter;
constexpr int kDefaultDegree = 3;
constexpr double kDefaultFinalTime = 100.0;
constexpr double kDefaultTimeStep = 1.4e-3;
constexpr double kDefaultSaveInterval = 1.0;
constexpr int kDefaultProgressInterval = 100;
constexpr double kDefaultCfl = 0.5;
constexpr double kDefaultParabolicCfl = 0.5;
constexpr double kDefaultBR2Stabilization = 1.0;
constexpr double kDefaultAbsoluteTolerance = 1.0e-7;
constexpr double kDefaultRelativeTolerance = 1.0e-7;
constexpr double kDefaultMinTimeStep = 1.0e-12;
constexpr double kDefaultMaxTimeStep = std::numeric_limits<double>::infinity();
constexpr double kDefaultAdaptiveSafetyFactor = 0.9;
constexpr double kDefaultAdaptiveMinFactor = 0.2;
constexpr double kDefaultAdaptiveMaxFactor = 5.0;
constexpr int kDefaultAdaptiveMaxAttempts = 20;

const std::filesystem::path kDefaultMeshPath =
    "examples/2d/mesh/data/trixi_cylinder_vortex_street.mesh";
const std::filesystem::path kDefaultOutputDir =
    "docs/results/2d/navier_stokes/vortex_street_mpi";
constexpr const char* kOutputBaseName =
    "dgsem2d_navier_stokes_vortex_street_mpi";

struct RunOptions {
  int degree = kDefaultDegree;
  double finalTime = kDefaultFinalTime;
  double timeStep = kDefaultTimeStep;
  double saveInterval = kDefaultSaveInterval;
  int progressInterval = kDefaultProgressInterval;
  double cfl = kDefaultCfl;
  double parabolicCfl = kDefaultParabolicCfl;
  double br2Stabilization = kDefaultBR2Stabilization;
  double absoluteTolerance = kDefaultAbsoluteTolerance;
  double relativeTolerance = kDefaultRelativeTolerance;
  double minTimeStep = kDefaultMinTimeStep;
  double maxTimeStep = kDefaultMaxTimeStep;
  double adaptiveSafetyFactor = kDefaultAdaptiveSafetyFactor;
  double adaptiveMinFactor = kDefaultAdaptiveMinFactor;
  double adaptiveMaxFactor = kDefaultAdaptiveMaxFactor;
  int adaptiveMaxAttempts = kDefaultAdaptiveMaxAttempts;
  std::string timeIntegrator = "rdpk3spfsal49";
  bool useGlobalCfl = false;
  std::filesystem::path meshPath = kDefaultMeshPath;
  std::filesystem::path outputDir = kDefaultOutputDir;
};

struct Diagnostics {
  double mass = 0.0;
  double totalEnergy = 0.0;
  double kineticEnergy = 0.0;
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double minTemperature = std::numeric_limits<double>::infinity();
  double maxTemperature = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct TimeStepStatistics {
  int steps = 0;
  int rejectedSteps = 0;
  int rhsEvaluations = 0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
  double lastErrorEstimate = 0.0;
  double nextDt = 0.0;
};

class FreestreamEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit FreestreamEulerBoundary2D(Eigen::Vector4d state)
      : state_(std::move(state)) {}

  std::string name() const override { return "EulerFreestreamDirichlet2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (dynamic_cast<const dgsem::EulerEquation2D*>(&equation) == nullptr) {
      throw std::invalid_argument(
          "FreestreamEulerBoundary2D requires EulerEquation2D.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)equation;
    (void)faceGeometry;
    (void)interiorState;
    (void)time;
    return state_;
  }

 private:
  Eigen::Vector4d state_ = Eigen::Vector4d::Zero();
};

bool hasFlag(int argc, char** argv, const std::string& flag) {
  for (int argument = 1; argument < argc; ++argument) {
    if (argv[argument] == flag) {
      return true;
    }
  }
  return false;
}

std::string optionString(int argc, char** argv, const std::string& option,
                         const std::string& defaultValue) {
  for (int argument = 1; argument + 1 < argc; ++argument) {
    if (argv[argument] == option) {
      return argv[argument + 1];
    }
  }
  return defaultValue;
}

int optionInt(int argc, char** argv, const std::string& option,
              int defaultValue) {
  const std::string value =
      optionString(argc, argv, option, std::to_string(defaultValue));
  const int parsed = std::stoi(value);
  if (parsed <= 0) {
    throw std::invalid_argument(option + " requires a positive integer.");
  }
  return parsed;
}

std::string optionDefaultDoubleString(double value) {
  if (std::isinf(value)) {
    return "inf";
  }
  std::ostringstream out;
  out << std::setprecision(17) << value;
  return out.str();
}

double optionDouble(int argc, char** argv, const std::string& option,
                    double defaultValue) {
  const std::string value =
      optionString(argc, argv, option, optionDefaultDoubleString(defaultValue));
  const double parsed = std::stod(value);
  if (!std::isfinite(parsed) || parsed <= 0.0) {
    throw std::invalid_argument(option + " requires a positive value.");
  }
  return parsed;
}

double optionDoubleAllowInfinity(int argc, char** argv,
                                 const std::string& option,
                                 double defaultValue) {
  const std::string value =
      optionString(argc, argv, option, optionDefaultDoubleString(defaultValue));
  const double parsed = std::stod(value);
  if (!(parsed > 0.0)) {
    throw std::invalid_argument(option + " requires a positive value.");
  }
  return parsed;
}

void printUsage() {
  std::cout
      << "Usage: dgsem2d_navier_stokes_vortex_street_mpi_example [options]\n"
      << "  --degree N              DG degree (default 3)\n"
      << "  --mesh PATH             imported ISM-V2 mesh path\n"
      << "  --t-end T               final time (default 100)\n"
      << "  --dt DT                 initial/adaptive or fixed RK4 time step (default 1.4e-3)\n"
      << "  --save-dt DT            snapshot interval (default 1.0)\n"
      << "  --progress-interval N   root progress print interval (default 100)\n"
      << "  --output-dir PATH       output directory\n"
      << "  --time-integrator NAME  rdpk3spfsal49 or rk4 (default rdpk3spfsal49)\n"
      << "  --abstol A              adaptive absolute tolerance (default 1e-7)\n"
      << "  --reltol R              adaptive relative tolerance (default 1e-7)\n"
      << "  --min-dt DT             adaptive minimum dt (default 1e-12)\n"
      << "  --max-dt DT             adaptive maximum dt (default inf)\n"
      << "  --adaptive-safety S     adaptive safety factor (default 0.9)\n"
      << "  --adaptive-min-factor F adaptive shrink factor floor (default 0.2)\n"
      << "  --adaptive-max-factor F adaptive growth factor cap (default 5)\n"
      << "  --adaptive-max-attempts N max rejected attempts per step (default 20)\n"
      << "  --br2-stabilization A   BR2 stabilization factor (default 1)\n"
      << "  --use-global-cfl        also cap dt by global hyperbolic/parabolic CFL\n"
      << "  --cfl C                 CFL used only with --use-global-cfl\n"
      << "  --cfl-parabolic C       parabolic CFL used only with --use-global-cfl\n";
}

RunOptions parseOptions(int argc, char** argv) {
  if (hasFlag(argc, argv, "--help")) {
    printUsage();
  }

  RunOptions options;
  options.degree = optionInt(argc, argv, "--degree", options.degree);
  options.finalTime =
      optionDouble(argc, argv, "--t-end", options.finalTime);
  options.timeStep = optionDouble(argc, argv, "--dt", options.timeStep);
  options.saveInterval =
      optionDouble(argc, argv, "--save-dt", options.saveInterval);
  options.progressInterval =
      optionInt(argc, argv, "--progress-interval", options.progressInterval);
  options.cfl = optionDouble(argc, argv, "--cfl", options.cfl);
  options.parabolicCfl =
      optionDouble(argc, argv, "--cfl-parabolic", options.parabolicCfl);
  options.br2Stabilization = optionDouble(
      argc, argv, "--br2-stabilization", options.br2Stabilization);
  options.absoluteTolerance =
      optionDouble(argc, argv, "--abstol", options.absoluteTolerance);
  options.relativeTolerance =
      optionDouble(argc, argv, "--reltol", options.relativeTolerance);
  options.minTimeStep =
      optionDouble(argc, argv, "--min-dt", options.minTimeStep);
  options.maxTimeStep =
      optionDoubleAllowInfinity(argc, argv, "--max-dt", options.maxTimeStep);
  options.adaptiveSafetyFactor = optionDouble(
      argc, argv, "--adaptive-safety", options.adaptiveSafetyFactor);
  options.adaptiveMinFactor = optionDouble(
      argc, argv, "--adaptive-min-factor", options.adaptiveMinFactor);
  options.adaptiveMaxFactor = optionDouble(
      argc, argv, "--adaptive-max-factor", options.adaptiveMaxFactor);
  options.adaptiveMaxAttempts = optionInt(
      argc, argv, "--adaptive-max-attempts", options.adaptiveMaxAttempts);
  options.timeIntegrator =
      optionString(argc, argv, "--time-integrator", options.timeIntegrator);
  if (options.timeIntegrator != "rdpk3spfsal49" &&
      options.timeIntegrator != "rk4") {
    throw std::invalid_argument(
        "--time-integrator must be rdpk3spfsal49 or rk4.");
  }
  if (options.maxTimeStep < options.minTimeStep) {
    throw std::invalid_argument("--max-dt must be >= --min-dt.");
  }
  options.useGlobalCfl = hasFlag(argc, argv, "--use-global-cfl");
  options.meshPath =
      optionString(argc, argv, "--mesh", options.meshPath.string());
  options.outputDir =
      optionString(argc, argv, "--output-dir", options.outputDir.string());
  return options;
}

dgsem::EulerPrimitiveState2D freestreamPrimitive() {
  dgsem::EulerPrimitiveState2D primitive;
  primitive.density = kDensityInf;
  primitive.velocityX = kVelocityInf;
  primitive.velocityY = 0.0;
  primitive.pressure = kPressureInf;
  return primitive;
}

Eigen::Vector4d freestreamState(const dgsem::EulerEquation2D& equation) {
  const dgsem::EulerPrimitiveState2D primitive = freestreamPrimitive();
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

bool isCylinderBoundary(const std::string& boundaryName) {
  return boundaryName == "Circle" || boundaryName == "Circle_R";
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries(const Eigen::Vector4d& freeStream) {
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto wall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  auto farfield = std::make_shared<FreestreamEulerBoundary2D>(freeStream);

  boundary->registerBoundary("Circle", wall)
      .registerBoundary("Circle_R", wall)
      .registerBoundary("Left", farfield)
      .registerBoundary("Left_R", farfield)
      .registerBoundary("Right", farfield)
      .registerBoundary("Right_R", farfield)
      .registerBoundary("Top", farfield)
      .registerBoundary("Top_R", farfield);
  return boundary;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundaries() {
  auto boundary = std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto wall =
      std::make_shared<dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>(
          Eigen::Vector2d(0.0, 0.0));
  auto farfield = std::make_shared<
      dgsem::VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D>(
      Eigen::Vector2d(kVelocityInf, 0.0));

  boundary->registerBoundary("Circle", wall)
      .registerBoundary("Circle_R", wall)
      .registerBoundary("Left", farfield)
      .registerBoundary("Left_R", farfield)
      .registerBoundary("Right", farfield)
      .registerBoundary("Right_R", farfield)
      .registerBoundary("Top", farfield)
      .registerBoundary("Top_R", farfield);
  return boundary;
}

Diagnostics computeLocalDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state) {
  Diagnostics diagnostics;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double density = primitive(0);
      const double velocityX = primitive(1);
      const double velocityY = primitive(2);
      const double pressure = primitive(3);
      const double temperature = pressure / density;
      const double velocitySquared =
          velocityX * velocityX + velocityY * velocityY;
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      if (!std::isfinite(density) || !std::isfinite(pressure) ||
          !std::isfinite(temperature) || density <= 0.0 || pressure <= 0.0 ||
          temperature <= 0.0) {
        throw std::runtime_error(
            "Vortex street MPI run produced a nonphysical state.");
      }

      diagnostics.mass += weight * density;
      diagnostics.totalEnergy +=
          weight * conservative(dgsem::EulerEquation2D::kEnergyIndex);
      diagnostics.kineticEnergy += 0.5 * weight * density * velocitySquared;
      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
      diagnostics.minTemperature =
          std::min(diagnostics.minTemperature, temperature);
      diagnostics.maxTemperature =
          std::max(diagnostics.maxTemperature, temperature);
      diagnostics.maxMach = std::max(diagnostics.maxMach, mach);
    }
  }
  return diagnostics;
}

Diagnostics reduceDiagnostics(const Diagnostics& local,
                              MPI_Comm communicator) {
  Diagnostics global;
  global.mass = dgsem::mpiAllReduceSum(local.mass, communicator);
  global.totalEnergy =
      dgsem::mpiAllReduceSum(local.totalEnergy, communicator);
  global.kineticEnergy =
      dgsem::mpiAllReduceSum(local.kineticEnergy, communicator);
  global.minDensity = dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.maxDensity = dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.minPressure = dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxPressure = dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  global.minTemperature =
      dgsem::mpiAllReduceMin(local.minTemperature, communicator);
  global.maxTemperature =
      dgsem::mpiAllReduceMax(local.maxTemperature, communicator);
  global.maxMach = dgsem::mpiAllReduceMax(local.maxMach, communicator);
  return global;
}

std::string zeroPaddedIndex(int index) {
  std::ostringstream stream;
  stream << std::setw(6) << std::setfill('0') << index;
  return stream.str();
}

std::string snapshotQuantity(const std::string& quantity, int snapshot) {
  return quantity + "_step" + zeroPaddedIndex(snapshot);
}

void removeSnapshotCsvFiles(const std::filesystem::path& outputDir,
                            const std::string& quantityPrefix) {
  if (!std::filesystem::exists(outputDir)) {
    return;
  }
  const std::string prefix =
      std::string(kOutputBaseName) + "_" + quantityPrefix + "_step";
  constexpr const char* suffix = ".csv";
  for (const std::filesystem::directory_entry& entry :
       std::filesystem::directory_iterator(outputDir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string filename = entry.path().filename().string();
    if (filename.rfind(prefix, 0) == 0 &&
        filename.size() >= std::string(suffix).size() &&
        filename.compare(filename.size() - std::string(suffix).size(),
                         std::string(suffix).size(), suffix) == 0) {
      std::filesystem::remove(entry.path());
    }
  }
}

void writeLocalSolutionSnapshotCsv(
    const std::filesystem::path& path,
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::ParabolicGradient2D& gradient,
    const dgsem::StaticLocalMesh2D& localMesh, const dgsem::Field2D& state,
    double timeValue, int rank) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open vortex street solution CSV: " +
                             path.string());
  }

  out << "time,rank,local_element,global_element,node,x,y,rho,u,v,p,T,mach,"
         "total_energy,vorticity\n";
  out << std::setprecision(16);
  for (int element = 0; element < spatial.numElements(); ++element) {
    const int globalElement = localMesh.globalElement(element);
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double velocitySquared =
          primitive(1) * primitive(1) + primitive(2) * primitive(2);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);
      const double temperature = primitive(3) / primitive(0);
      const double vorticity =
          gradient.dWdx().var(
              dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex)(
              node, element) -
          gradient.dWdy().var(
              dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex)(
              node, element);

      out << timeValue << ',' << rank << ',' << element << ','
          << globalElement << ',' << node << ','
          << spatial.mesh().x()(node, element) << ','
          << spatial.mesh().y()(node, element) << ',' << primitive(0) << ','
          << primitive(1) << ',' << primitive(2) << ',' << primitive(3) << ','
          << temperature << ',' << mach << ','
          << conservative(dgsem::EulerEquation2D::kEnergyIndex) << ','
          << vorticity << '\n';
    }
  }
}

void writeLocalCylinderSnapshotCsv(
    const std::filesystem::path& path,
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::ParabolicGradient2D& gradient,
    const dgsem::StaticLocalMesh2D& localMesh, const dgsem::Field2D& state,
    double timeValue, int rank) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open vortex street cylinder CSV: " +
                             path.string());
  }

  const double dynamicPressure =
      0.5 * kDensityInf * kVelocityInf * kVelocityInf;
  const auto& faceNodeIndices = spatial.reference().faceNodeIndices();
  const dgsem::Mesh2D& mesh = spatial.mesh();

  out << "time,rank,local_element,global_element,local_face,node,x,y,theta,"
         "rho,u,v,p,cp,vorticity,normal_x,normal_y\n";
  out << std::setprecision(16);
  for (const auto& boundaryFace :
       spatial.parabolicOperator().meshCache().boundaryFaces) {
    if (!isCylinderBoundary(boundaryFace.boundaryName)) {
      continue;
    }
    const int element = boundaryFace.element;
    const int localFace = boundaryFace.localFace;
    const int globalElement = localMesh.globalElement(element);
    for (int localNode = 0; localNode < spatial.numFaceNodes(); ++localNode) {
      const int node = faceNodeIndices(localFace, localNode);
      const int faceRow = localFace * spatial.numFaceNodes() + localNode;
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double pressure = primitive(3);
      const double cp = (pressure - kPressureInf) / dynamicPressure;
      const double x = mesh.faceNodeX()(faceRow, element);
      const double y = mesh.faceNodeY()(faceRow, element);
      double theta = std::atan2(y, x);
      if (theta < 0.0) {
        theta += 2.0 * kPi;
      }
      const double vorticity =
          gradient.dWdx().var(
              dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex)(
              node, element) -
          gradient.dWdy().var(
              dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex)(
              node, element);

      out << timeValue << ',' << rank << ',' << element << ','
          << globalElement << ',' << localFace << ',' << localNode << ','
          << x << ',' << y << ',' << theta << ',' << primitive(0) << ','
          << primitive(1) << ',' << primitive(2) << ',' << pressure << ','
          << cp << ',' << vorticity << ','
          << mesh.faceNormalsX()(faceRow, element) << ','
          << mesh.faceNormalsY()(faceRow, element) << '\n';
    }
  }
}

void writeSnapshot(
    const RunOptions& options,
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh, const dgsem::Field2D& state,
    double timeValue, int snapshot, int rank, MPI_Comm communicator) {
  const dgsem::ParabolicGradient2D gradient =
      spatial.computeGradientWithMPIInterfaceFaces(state, timeValue, localMesh,
                                                   communicator);

  writeLocalSolutionSnapshotCsv(
      dgsem::mpiRankCsvPath(options.outputDir, kOutputBaseName,
                            snapshotQuantity("solution", snapshot), rank),
      equation, spatial, gradient, localMesh, state, timeValue, rank);
  writeLocalCylinderSnapshotCsv(
      dgsem::mpiRankCsvPath(options.outputDir, kOutputBaseName,
                            snapshotQuantity("cylinder", snapshot), rank),
      equation, spatial, gradient, localMesh, state, timeValue, rank);
}

void writeDiagnosticsCsv(const std::filesystem::path& path,
                         const Diagnostics& initial,
                         const Diagnostics& final,
                         const TimeStepStatistics& timeStats,
                         int snapshotsWritten) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open vortex street diagnostics CSV: " +
                             path.string());
  }

  out << "stage,mass,total_energy,kinetic_energy,min_density,max_density,"
         "min_pressure,max_pressure,min_temperature,max_temperature,max_mach,"
         "accepted_steps,rejected_steps,rhs_evaluations,min_dt,max_dt,"
         "last_error_estimate,next_dt,snapshots_written\n";
  out << std::setprecision(16);
  const auto writeRow = [&](const char* stage, const Diagnostics& diagnostics,
                            bool includeTimeStats) {
    out << stage << ',' << diagnostics.mass << ',' << diagnostics.totalEnergy
        << ',' << diagnostics.kineticEnergy << ',' << diagnostics.minDensity
        << ',' << diagnostics.maxDensity << ',' << diagnostics.minPressure
        << ',' << diagnostics.maxPressure << ',' << diagnostics.minTemperature
        << ',' << diagnostics.maxTemperature << ',' << diagnostics.maxMach
        << ',';
    if (includeTimeStats) {
      out << timeStats.steps << ',' << timeStats.rejectedSteps << ','
          << timeStats.rhsEvaluations << ',' << timeStats.minDt << ','
          << timeStats.maxDt << ',' << timeStats.lastErrorEstimate << ','
          << timeStats.nextDt << ',' << snapshotsWritten;
    } else {
      out << ",,,,,,,";
    }
    out << '\n';
  };
  writeRow("initial", initial, false);
  writeRow("final", final, true);
}

void writeMetadataCsv(
    const std::filesystem::path& path,
    const RunOptions& options,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::CurvilinearQuadMeshData2D& meshData,
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    int ranks, int globalElements, int partitionedElements,
    const TimeStepStatistics& timeStats, int snapshotsWritten) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open vortex street metadata CSV: " +
                             path.string());
  }

  out << "mesh_file,ranks,degree,geometry_degree,global_elements,"
         "partitioned_elements,gamma,prandtl,re_d,mach_inf,diameter,"
         "density_inf,velocity_inf,pressure_inf,temperature_inf,"
         "dynamic_viscosity,thermal_conductivity,final_time,initial_dt,"
         "save_dt,time_integrator,abstol,reltol,min_dt_allowed,"
         "max_dt_allowed,adaptive_safety,adaptive_min_factor,"
         "adaptive_max_factor,adaptive_max_attempts,use_global_cfl,cfl,"
         "cfl_parabolic,br2_stabilization,accepted_steps,rejected_steps,"
         "rhs_evaluations,min_dt,max_dt,last_error_estimate,next_dt,"
         "snapshots_written,solution_file_pattern,"
         "cylinder_file_pattern,surface_flux,volume_integral,viscous_form,"
         "integrator\n";
  out << std::setprecision(16)
      << options.meshPath.string() << ',' << ranks << ',' << options.degree
      << ',' << meshData.geometryDegree << ',' << globalElements << ','
      << partitionedElements << ',' << kGamma << ',' << kPrandtl << ','
      << kReynoldsDiameter << ',' << kMachInf << ',' << kDiameter << ','
      << kDensityInf << ',' << kVelocityInf << ',' << kPressureInf << ','
      << (kPressureInf / kDensityInf) << ','
      << diffusion.dynamicViscosity() << ','
      << diffusion.thermalConductivity() << ',' << options.finalTime << ','
      << options.timeStep << ',' << options.saveInterval << ','
      << options.timeIntegrator << ',' << options.absoluteTolerance << ','
      << options.relativeTolerance << ',' << options.minTimeStep << ','
      << options.maxTimeStep << ',' << options.adaptiveSafetyFactor << ','
      << options.adaptiveMinFactor << ',' << options.adaptiveMaxFactor << ','
      << options.adaptiveMaxAttempts << ','
      << (options.useGlobalCfl ? 1 : 0) << ',' << options.cfl << ','
      << options.parabolicCfl << ',' << options.br2Stabilization << ','
      << timeStats.steps << ',' << timeStats.rejectedSteps << ','
      << timeStats.rhsEvaluations << ',' << timeStats.minDt << ','
      << timeStats.maxDt << ',' << timeStats.lastErrorEstimate << ','
      << timeStats.nextDt << ',' << snapshotsWritten << ','
      << kOutputBaseName << "_solution_stepXXXXXX_rankXXXX.csv"
      << ','
      << kOutputBaseName << "_cylinder_stepXXXXXX_rankXXXX.csv"
      << ",HLL,StandardVolumeIntegral2D,BR2," << options.timeIntegrator
      << "\n";
  (void)reference;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    dgsem::MPIEnvironment mpi(argc, argv);
    dgsem::RankAwareLogger logger(mpi);
    const RunOptions options = parseOptions(argc, argv);
    if (hasFlag(argc, argv, "--help")) {
      return 0;
    }

    const dgsem::OrthonormalLegendre2D reference(options.degree);
    dgsem::CurvilinearQuadMeshData2D meshData =
        dgsem::readHohqMesh2D(options.meshPath);
    auto globalMesh = std::make_shared<dgsem::CurvilinearQuadMesh2D>(
        meshData, reference);
    if (mpi.size() > globalMesh->numElements()) {
      throw std::invalid_argument(
          "MPI rank count cannot exceed the global element count.");
    }

    const dgsem::StaticElementPartition2D partition(
        globalMesh->numElements(), mpi.rank(), mpi.size());
    const dgsem::StaticLocalMesh2D localMesh =
        dgsem::buildStaticLocalCurvilinearQuadMesh2D(
            *globalMesh, partition, reference);
    if (!localMesh.hasMesh()) {
      throw std::runtime_error(
          "Vortex street MPI partition produced an empty local mesh.");
    }

    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    const Eigen::Vector4d freeStream = freestreamState(*equation);
    auto surfaceFlux = std::make_shared<dgsem::HLLFlux2D>();
    auto volumeIntegral =
        std::make_shared<dgsem::StandardVolumeIntegral2D>();
    auto diffusion =
        std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
            *equation, kDynamicViscosity, kPrandtl);

    auto localMeshPtr = localMesh.meshPtr();
    dgsem::DGSpatialOperator2D hyperbolic(
        reference, localMeshPtr, equation, surfaceFlux,
        makeHyperbolicBoundaries(freeStream), volumeIntegral);
    auto parabolic = std::make_shared<dgsem::BR2ParabolicOperator2D>(
        reference, localMeshPtr, diffusion, makeParabolicBoundaries(),
        options.br2Stabilization);
    dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);
    dgsem::RK4HyperbolicParabolicIntegrator2D rk4Integrator;
    dgsem::RDPK3SpFSAL49Options2D adaptiveOptions;
    adaptiveOptions.absoluteTolerance = options.absoluteTolerance;
    adaptiveOptions.relativeTolerance = options.relativeTolerance;
    adaptiveOptions.minTimeStep = options.minTimeStep;
    adaptiveOptions.maxTimeStep = options.maxTimeStep;
    adaptiveOptions.safetyFactor = options.adaptiveSafetyFactor;
    adaptiveOptions.minFactor = options.adaptiveMinFactor;
    adaptiveOptions.maxFactor = options.adaptiveMaxFactor;
    adaptiveOptions.maxAttempts = options.adaptiveMaxAttempts;
    dgsem::RDPK3SpFSAL49HyperbolicParabolicIntegrator2D adaptiveIntegrator(
        adaptiveOptions);
    const bool useAdaptiveTimeIntegrator =
        options.timeIntegrator == "rdpk3spfsal49";

    dgsem::Field2D state =
        spatial.sample([&](double, double) { return freeStream; });

    if (mpi.isRoot()) {
      std::filesystem::create_directories(options.outputDir);
      removeSnapshotCsvFiles(options.outputDir, "solution");
      removeSnapshotCsvFiles(options.outputDir, "cylinder");
    }
#if DGSEM_USE_MPI
    MPI_Barrier(mpi.communicator());
#endif

    const Diagnostics initialDiagnostics =
        reduceDiagnostics(computeLocalDiagnostics(*equation, spatial, state),
                          mpi.communicator());
    int snapshot = 0;
    writeSnapshot(options, *equation, spatial, localMesh, state, 0.0,
                  snapshot, mpi.rank(), mpi.communicator());
    int snapshotsWritten = 1;
    ++snapshot;

    TimeStepStatistics timeStats;
    double time = 0.0;
    double nextOutputTime =
        std::min(options.saveInterval, options.finalTime);

    std::ostringstream header;
    header << std::setprecision(16)
           << "2D Navier-Stokes Trixi vortex-street MPI run\n"
           << "  ranks              : " << mpi.size() << '\n'
           << "  degree/geometry    : " << options.degree << "/"
           << meshData.geometryDegree << '\n'
           << "  global elements    : " << globalMesh->numElements() << '\n'
           << "  mesh               : " << options.meshPath << '\n'
           << "  Re_D/Ma/Pr         : " << kReynoldsDiameter << " / "
           << kMachInf << " / " << kPrandtl << '\n'
           << "  rho/U/p/mu         : " << kDensityInf << " / "
           << kVelocityInf << " / " << kPressureInf << " / "
           << kDynamicViscosity << '\n'
           << "  surface flux       : " << surfaceFlux->name() << '\n'
           << "  volume integral    : " << volumeIntegral->name() << '\n'
           << "  viscous form       : BR2, alpha = "
           << options.br2Stabilization << '\n'
           << "  integrator         : "
           << (useAdaptiveTimeIntegrator
                   ? "RDPK3SpFSAL49 adaptive"
                   : "RK4 fixed step")
           << (options.useGlobalCfl ? " + global CFL cap" : "") << '\n'
           << "  t_end/dt/save_dt   : " << options.finalTime << " / "
           << options.timeStep << " / " << options.saveInterval << '\n';
    if (useAdaptiveTimeIntegrator) {
      header << "  abstol/reltol      : " << options.absoluteTolerance
             << " / " << options.relativeTolerance << '\n'
             << "  min/max dt         : " << options.minTimeStep << " / "
             << options.maxTimeStep << '\n';
    }
    header << "  progress interval  : " << options.progressInterval
           << " steps\n";
    logger.root() << header.str() << std::flush;

    double candidateDt = options.timeStep;
    timeStats.nextDt = candidateDt;
    while (time < options.finalTime) {
      double dt = std::min(candidateDt, options.finalTime - time);
      dt = std::min(dt, nextOutputTime - time);
      if (options.useGlobalCfl) {
        const double cflDt = spatial.estimateGlobalHyperbolicParabolicDt(
            state, options.cfl, options.parabolicCfl, mpi.communicator());
        if (!std::isfinite(cflDt) || cflDt <= 0.0) {
          throw std::runtime_error(
              "Vortex street MPI run produced an invalid CFL time step.");
        }
        dt = std::min(dt, cflDt);
      }
      if (!std::isfinite(dt) || dt <= 0.0) {
        throw std::runtime_error(
            "Vortex street MPI run produced an invalid time step.");
      }

      int rejectedThisStep = 0;
      if (useAdaptiveTimeIntegrator) {
        const dgsem::RDPK3SpFSAL49StepResult2D step =
            adaptiveIntegrator.stepAdaptiveWithMPIInterfaceFaces(
                spatial, state, time, dt, localMesh, mpi.communicator());
        dt = step.dtAccepted;
        candidateDt = step.dtNext;
        rejectedThisStep = std::max(0, step.attempts - 1);
        timeStats.rejectedSteps += rejectedThisStep;
        timeStats.rhsEvaluations += step.rhsEvaluations;
        timeStats.lastErrorEstimate = step.errorEstimate;
        timeStats.nextDt = candidateDt;
      } else {
        rk4Integrator.stepWithMPIInterfaceFaces(spatial, state, time, dt,
                                                localMesh,
                                                mpi.communicator());
        candidateDt = options.timeStep;
        timeStats.rhsEvaluations += 4;
        timeStats.lastErrorEstimate = 0.0;
        timeStats.nextDt = candidateDt;
      }
      time += dt;
      ++timeStats.steps;
      timeStats.minDt = std::min(timeStats.minDt, dt);
      timeStats.maxDt = std::max(timeStats.maxDt, dt);

      const bool reachedOutput =
          time >= nextOutputTime - 10.0 * std::numeric_limits<double>::epsilon();
      if (reachedOutput || time >= options.finalTime) {
        writeSnapshot(options, *equation, spatial, localMesh, state, time,
                      snapshot, mpi.rank(), mpi.communicator());
        ++snapshot;
        ++snapshotsWritten;
        while (nextOutputTime <= time + 10.0 * std::numeric_limits<double>::epsilon() &&
               nextOutputTime < options.finalTime) {
          nextOutputTime =
              std::min(nextOutputTime + options.saveInterval,
                       options.finalTime);
        }
      }

      if (timeStats.steps == 1 ||
          timeStats.steps % options.progressInterval == 0 ||
          time >= options.finalTime) {
        const Diagnostics current =
            reduceDiagnostics(computeLocalDiagnostics(*equation, spatial, state),
                              mpi.communicator());
        std::ostringstream progress;
        progress << std::setprecision(16) << "  step " << timeStats.steps
                 << ", t = " << time << " / " << options.finalTime
                 << ", dt = " << dt;
        if (useAdaptiveTimeIntegrator) {
          progress << ", next dt = " << timeStats.nextDt
                   << ", err = " << timeStats.lastErrorEstimate
                   << ", rejected = " << rejectedThisStep;
        }
        progress
                 << ", min rho/p/T = " << current.minDensity << " / "
                 << current.minPressure << " / " << current.minTemperature
                 << ", max Mach = " << current.maxMach << '\n';
        logger.root() << progress.str() << std::flush;
      }
    }
    if (timeStats.steps == 0) {
      timeStats.minDt = 0.0;
    }

    const Diagnostics finalDiagnostics =
        reduceDiagnostics(computeLocalDiagnostics(*equation, spatial, state),
                          mpi.communicator());
    const int partitionedElements = static_cast<int>(dgsem::mpiAllReduceSum(
        static_cast<double>(localMesh.numLocalElements()),
        mpi.communicator()));

    if (mpi.isRoot()) {
      writeDiagnosticsCsv(
          options.outputDir /
              "dgsem2d_navier_stokes_vortex_street_mpi_diagnostics.csv",
          initialDiagnostics, finalDiagnostics, timeStats, snapshotsWritten);
      writeMetadataCsv(
          options.outputDir /
              "dgsem2d_navier_stokes_vortex_street_mpi_metadata.csv",
          options, reference, meshData, *diffusion, mpi.size(),
          globalMesh->numElements(), partitionedElements, timeStats,
          snapshotsWritten);
    }

    std::ostringstream summary;
    summary << std::setprecision(16)
            << "  steps/final time   : " << timeStats.steps << "/" << time
            << '\n'
            << "  rejected steps     : " << timeStats.rejectedSteps << '\n'
            << "  rhs evaluations    : " << timeStats.rhsEvaluations << '\n'
            << "  dt range           : [" << timeStats.minDt << ", "
            << timeStats.maxDt << "]\n"
            << "  last err/next dt   : " << timeStats.lastErrorEstimate
            << " / " << timeStats.nextDt << '\n'
            << "  snapshots written  : " << snapshotsWritten << '\n'
            << "  partitioned elems  : " << partitionedElements << '\n'
            << "  mass change        : "
            << (finalDiagnostics.mass - initialDiagnostics.mass) << '\n'
            << "  rho range          : [" << finalDiagnostics.minDensity
            << ", " << finalDiagnostics.maxDensity << "]\n"
            << "  pressure range     : [" << finalDiagnostics.minPressure
            << ", " << finalDiagnostics.maxPressure << "]\n"
            << "  temperature range  : [" << finalDiagnostics.minTemperature
            << ", " << finalDiagnostics.maxTemperature << "]\n"
            << "  max Mach           : " << finalDiagnostics.maxMach << '\n'
            << "  output directory   : " << options.outputDir << '\n';
    logger.root() << summary.str() << std::flush;

    if (partitionedElements != globalMesh->numElements()) {
      logger.rootError()
          << "Vortex street MPI run lost elements during partitioning.\n"
          << std::flush;
      return 1;
    }
    logger.root() << "  status             : completed\n" << std::flush;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Vortex street MPI run failed: " << error.what() << '\n';
    return 1;
  }
}
