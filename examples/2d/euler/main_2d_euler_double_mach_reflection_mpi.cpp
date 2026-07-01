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
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 4.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;

constexpr int kDefaultDegree = 3;
constexpr int kDefaultNumElementsX = 960;
constexpr int kDefaultNumElementsY = 240;
constexpr double kDefaultEndTime = 0.2;
constexpr double kDefaultCfl = 0.1;
constexpr int kDefaultProgressInterval = 100;

constexpr double kInitialShockFootX = 1.0 / 6.0;
constexpr double kShockAngleRadians = kPi / 3.0;
constexpr double kShockMachNumber = 10.0;
constexpr double kDensityFloor = 5.0e-6;
constexpr double kPressureFloor = 5.0e-6;
constexpr double kHgAlphaMax = 0.5;
constexpr double kHgAlphaMin = 0.001;
constexpr bool kHgAlphaSmooth = true;

const dgsem::EulerPrimitiveState2D kPreShockState{1.4, 0.0, 0.0, 1.0};
const dgsem::EulerPrimitiveState2D kPostShockState{
    8.0, 8.25 * std::cos(kPi / 6.0), -8.25 * std::sin(kPi / 6.0), 116.5};
const std::string kOutputBaseName =
    "dgsem2d_euler_double_mach_reflection_mpi";

struct RunConfig {
  int degree = kDefaultDegree;
  int numElementsX = kDefaultNumElementsX;
  int numElementsY = kDefaultNumElementsY;
  double endTime = kDefaultEndTime;
  double cfl = kDefaultCfl;
  int progressInterval = kDefaultProgressInterval;
  std::filesystem::path outputDir =
      "docs/results/2d/euler/double_mach_reflection_mpi";
};

struct PrimitiveDiagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct HgAccumulation {
  double minAlpha = std::numeric_limits<double>::infinity();
  double maxAlpha = 0.0;
  double sumAlpha = 0.0;
  int activeElements = 0;
  int numElements = 0;
};

struct HgSummary {
  double minAlpha = 0.0;
  double maxAlpha = 0.0;
  double meanAlpha = 0.0;
  int activeElements = 0;
};

RunConfig parseArguments(int argc, char* argv[]) {
  RunConfig config;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    auto requireValue = [&](const char* option) -> const char* {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("Missing value for ") + option);
      }
      return argv[++i];
    };

    if (argument == "--degree") {
      config.degree = std::stoi(requireValue("--degree"));
    } else if (argument == "--nx") {
      config.numElementsX = std::stoi(requireValue("--nx"));
    } else if (argument == "--ny") {
      config.numElementsY = std::stoi(requireValue("--ny"));
    } else if (argument == "--t-end") {
      config.endTime = std::stod(requireValue("--t-end"));
    } else if (argument == "--cfl") {
      config.cfl = std::stod(requireValue("--cfl"));
    } else if (argument == "--progress-interval") {
      config.progressInterval =
          std::stoi(requireValue("--progress-interval"));
    } else if (argument == "--output-dir") {
      config.outputDir = requireValue("--output-dir");
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.degree < 0) {
    throw std::invalid_argument("--degree must be non-negative.");
  }
  if (config.numElementsX <= 0 || config.numElementsY <= 0) {
    throw std::invalid_argument("--nx and --ny must be positive.");
  }
  if (!std::isfinite(config.endTime) || config.endTime <= 0.0 ||
      !std::isfinite(config.cfl) || config.cfl <= 0.0) {
    throw std::invalid_argument("--t-end and --cfl must be positive.");
  }
  if (config.progressInterval <= 0) {
    throw std::invalid_argument("--progress-interval must be positive.");
  }
  return config;
}

double preShockSoundSpeed() {
  return std::sqrt(kGamma * kPreShockState.pressure /
                   kPreShockState.density);
}

double shockPositionX(double y, double timeValue) {
  const double normalShockSpeed = kShockMachNumber * preShockSoundSpeed();
  return kInitialShockFootX + y / std::tan(kShockAngleRadians) +
         normalShockSpeed * timeValue / std::sin(kShockAngleRadians);
}

dgsem::EulerPrimitiveState2D doubleMachPrimitiveState(double x, double y,
                                                      double timeValue) {
  return x <= shockPositionX(y, timeValue) ? kPostShockState
                                           : kPreShockState;
}

Eigen::Vector4d doubleMachConservativeState(
    const dgsem::EulerEquation2D& equation, double x, double y,
    double timeValue) {
  const dgsem::EulerPrimitiveState2D primitive =
      doubleMachPrimitiveState(x, y, timeValue);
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

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D> makeBoundary() {
  auto rightBoundary =
      std::make_shared<dgsem::SupersonicOutflowEulerBoundary2D>();
  auto wallBoundary = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  auto doubleMachBoundary =
      std::make_shared<dgsem::DoubleMachReflectionBoundary2D>(
          kPreShockState, kPostShockState, kInitialShockFootX,
          kShockAngleRadians, kShockMachNumber, rightBoundary, wallBoundary);
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  boundary->registerBoundary("left", doubleMachBoundary)
      .registerBoundary("right", doubleMachBoundary)
      .registerBoundary("bottom", doubleMachBoundary)
      .registerBoundary("top", doubleMachBoundary);
  return boundary;
}

std::shared_ptr<dgsem::VolumeIntegral2D> makeVolumeIntegral(
    const dgsem::HennemannGassnerShockIndicator2D& shockIndicator,
    const std::shared_ptr<dgsem::HyperbolicNumericalFlux2D>& surfaceFlux) {
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto highOrderVolumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  return std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
      shockIndicator, highOrderVolumeIntegral, surfaceFlux);
}

std::shared_ptr<dgsem::HyperbolicStageHook2D> makeStageHook() {
  return std::make_shared<dgsem::EulerPositivityPreservingHook2D>(
      kDensityFloor, kPressureFloor);
}

PrimitiveDiagnostics computeLocalDiagnostics(
    const dgsem::EulerEquation2D& equation, const dgsem::Field2D& state) {
  PrimitiveDiagnostics diagnostics;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const Eigen::Vector2d velocity = equation.velocity(conservative);
      const double mach = velocity.norm() / equation.soundSpeed(conservative);

      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
      diagnostics.maxMach = std::max(diagnostics.maxMach, mach);
    }
  }
  return diagnostics;
}

PrimitiveDiagnostics reduceDiagnostics(const PrimitiveDiagnostics& local,
                                       MPI_Comm communicator) {
  PrimitiveDiagnostics global;
  global.minDensity = dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.minPressure = dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxDensity = dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.maxPressure = dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  global.maxMach = dgsem::mpiAllReduceMax(local.maxMach, communicator);
  return global;
}

HgAccumulation computeLocalHgAccumulation(const Eigen::VectorXd& alpha) {
  HgAccumulation accumulation;
  accumulation.numElements = static_cast<int>(alpha.size());
  if (alpha.size() == 0) {
    return accumulation;
  }

  accumulation.minAlpha = alpha.minCoeff();
  accumulation.maxAlpha = alpha.maxCoeff();
  accumulation.sumAlpha = alpha.sum();
  for (int element = 0; element < alpha.size(); ++element) {
    if (alpha(element) > 0.0) {
      ++accumulation.activeElements;
    }
  }
  return accumulation;
}

HgSummary reduceHgSummary(const HgAccumulation& local,
                          MPI_Comm communicator) {
  HgSummary global;
  const double globalElements = dgsem::mpiAllReduceSum(
      static_cast<double>(local.numElements), communicator);
  const double globalActiveElements = dgsem::mpiAllReduceSum(
      static_cast<double>(local.activeElements), communicator);
  const double globalSumAlpha =
      dgsem::mpiAllReduceSum(local.sumAlpha, communicator);
  global.minAlpha = dgsem::mpiAllReduceMin(local.minAlpha, communicator);
  global.maxAlpha = dgsem::mpiAllReduceMax(local.maxAlpha, communicator);
  global.meanAlpha =
      globalElements > 0.0 ? globalSumAlpha / globalElements : 0.0;
  global.activeElements = static_cast<int>(globalActiveElements);
  return global;
}

void writeLocalSolutionCsv(
    const std::filesystem::path& path,
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh, const dgsem::Field2D& state,
    const Eigen::VectorXd& hgAlpha, double timeValue, int rank) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI solution CSV output file: " +
                             path.string());
  }
  if (hgAlpha.size() != spatial.numElements()) {
    throw std::invalid_argument("HG alpha size does not match local elements.");
  }

  out << "time,rank,local_element,global_element,node,x,y,rho,u,v,p,mach,"
         "hg_alpha\n";
  out << std::setprecision(16);
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative =
          nodalState(state, node, localElement);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double mach =
          Eigen::Vector2d(primitive(1), primitive(2)).norm() /
          equation.soundSpeed(conservative);
      out << timeValue << ',' << rank << ',' << localElement << ','
          << globalElement << ',' << node << ','
          << spatial.physicalNodesX()(node, localElement) << ','
          << spatial.physicalNodesY()(node, localElement) << ','
          << primitive(0) << ',' << primitive(1) << ',' << primitive(2) << ','
          << primitive(3) << ',' << mach << ',' << hgAlpha(localElement)
          << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const RunConfig& config,
                      const dgsem::OrthonormalLegendre2D& reference,
                      int numRanks, int globalElements,
                      int partitionedElements, int numSteps, double minDt,
                      double maxDt, double initialGlobalDt,
                      const PrimitiveDiagnostics& diagnostics,
                      const HgSummary& hgSummary) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,end_time,cfl,shock_mach_number,shock_angle_radians,"
         "initial_shock_foot_x,tvb_enabled,density_floor,pressure_floor,"
         "num_ranks,global_elements,partitioned_elements,num_steps,min_dt,"
         "max_dt,cond_v,initial_global_dt,min_density,min_pressure,"
         "max_density,max_pressure,max_mach,hg_alpha_max_param,"
         "hg_alpha_min_param,hg_alpha_smooth,hg_active_elements,"
         "hg_min_alpha,hg_mean_alpha,hg_max_alpha,stage_hook,"
         "solution_file_pattern\n";
  out << config.degree << ',' << config.numElementsX << ','
      << config.numElementsY << ',' << kXLeft << ',' << kXRight << ','
      << kYBottom << ',' << kYTop << ',' << kGamma << ',' << config.endTime
      << ',' << config.cfl << ',' << kShockMachNumber << ','
      << kShockAngleRadians << ',' << kInitialShockFootX << ",0,"
      << kDensityFloor << ',' << kPressureFloor << ',' << numRanks << ','
      << globalElements << ',' << partitionedElements << ',' << numSteps << ','
      << minDt << ',' << maxDt << ','
      << reference.vandermondeConditionNumber() << ',' << initialGlobalDt
      << ',' << diagnostics.minDensity << ',' << diagnostics.minPressure << ','
      << diagnostics.maxDensity << ',' << diagnostics.maxPressure << ','
      << diagnostics.maxMach << ',' << kHgAlphaMax << ',' << kHgAlphaMin << ','
      << (kHgAlphaSmooth ? 1 : 0) << ',' << hgSummary.activeElements << ','
      << hgSummary.minAlpha << ',' << hgSummary.meanAlpha << ','
      << hgSummary.maxAlpha << ",EulerPositivityPreserving,"
      << dgsem::mpiRankFilePattern(kOutputBaseName, "solution") << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  dgsem::RankAwareLogger logger(mpi);
  const RunConfig config = parseArguments(argc, argv);

  const dgsem::OrthonormalLegendre2D reference(config.degree);
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, config.numElementsX,
      config.numElementsY, reference);
  const int numGlobalElements = globalMesh->numElements();
  if (mpi.size() > numGlobalElements) {
    throw std::invalid_argument(
        "MPI rank count cannot exceed the global element count.");
  }

  const dgsem::StaticElementPartition2D partition(
      numGlobalElements, mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error("MPI partition produced an empty local mesh.");
  }

  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
      kHgAlphaMax, kHgAlphaMin, kHgAlphaSmooth,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  auto volumeIntegral = makeVolumeIntegral(shockIndicator, surfaceFlux);
  auto stageHook = makeStageHook();

  dgsem::DGSpatialOperator2D localSpatial(
      reference, localMesh.meshPtr(), equation, surfaceFlux, makeBoundary(),
      volumeIntegral);
  dgsem::DGSolver2D localSolver(
      localSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>(), stageHook);
  dgsem::Field2D localState = localSpatial.sample(
      [&](double x, double y) {
        return doubleMachConservativeState(*equation, x, y, 0.0);
      });

  if (mpi.isRoot()) {
    std::filesystem::create_directories(config.outputDir);
    dgsem::removeMPIRankCsvFiles(config.outputDir, kOutputBaseName,
                                "solution");
    logger.root() << "2D Euler double Mach reflection pure MPI\n"
                  << "  ranks           : " << mpi.size() << '\n'
                  << "  degree          : " << config.degree << '\n'
                  << "  elements        : " << config.numElementsX << " x "
                  << config.numElementsY << '\n'
                  << "  final time      : " << config.endTime << '\n'
                  << "  CFL             : " << config.cfl << '\n'
                  << "  volume integral : HG(Ranocha high, Rusanov low)\n"
                  << "  surface flux    : Rusanov\n"
                  << "  integrator      : SSPRK3\n"
                  << "  stage hook      : positivity only (TVB disabled)\n"
                  << std::flush;
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif

  const double initialGlobalDt = localSolver.estimateGlobalHyperbolicDt(
      localState, config.cfl, mpi.communicator());
  if (!std::isfinite(initialGlobalDt) || initialGlobalDt <= 0.0) {
    throw std::runtime_error("Invalid initial global time-step estimate.");
  }

  double timeValue = 0.0;
  int step = 0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
  while (timeValue < config.endTime) {
    const double dtEstimate = localSolver.estimateGlobalHyperbolicDt(
        localState, config.cfl, mpi.communicator());
    if (!std::isfinite(dtEstimate) || dtEstimate <= 0.0) {
      throw std::runtime_error("Invalid global time-step estimate.");
    }
    const double dt = std::min(dtEstimate, config.endTime - timeValue);
    localSolver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        localState, timeValue, dt, localMesh, mpi.communicator());
    timeValue += dt;
    ++step;
    minDt = std::min(minDt, dt);
    maxDt = std::max(maxDt, dt);

    if (step == 1 || step % config.progressInterval == 0 ||
        timeValue >= config.endTime) {
      const PrimitiveDiagnostics diagnostics = reduceDiagnostics(
          computeLocalDiagnostics(*equation, localState), mpi.communicator());
      logger.root() << std::setprecision(10) << "step " << step
                    << ", time = " << timeValue << " / " << config.endTime
                    << ", dt = " << dt
                    << ", min(rho) = " << diagnostics.minDensity
                    << ", min(p) = " << diagnostics.minPressure << std::endl;
    }
  }

  const PrimitiveDiagnostics diagnostics = reduceDiagnostics(
      computeLocalDiagnostics(*equation, localState), mpi.communicator());
  const Eigen::VectorXd localHgAlpha =
      shockIndicator.computeAlphaWithMPIInterfaceFaces(
          reference, localSpatial.mesh(), *equation, localState, localMesh,
          mpi.communicator());
  const HgSummary hgSummary = reduceHgSummary(
      computeLocalHgAccumulation(localHgAlpha), mpi.communicator());
  const int partitionedElements = static_cast<int>(dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator()));

  const std::filesystem::path solutionCsvPath = dgsem::mpiRankCsvPath(
      config.outputDir, kOutputBaseName, "solution", mpi.rank());
  writeLocalSolutionCsv(solutionCsvPath, *equation, localSpatial, localMesh,
                        localState, localHgAlpha, timeValue, mpi.rank());
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif

  if (mpi.isRoot()) {
    const std::filesystem::path metadataCsvPath =
        config.outputDir /
        "dgsem2d_euler_double_mach_reflection_mpi_metadata.csv";
    writeMetadataCsv(metadataCsvPath, config, reference, mpi.size(),
                     numGlobalElements, partitionedElements, step, minDt,
                     maxDt, initialGlobalDt, diagnostics, hgSummary);
  }

  logger.root() << std::setprecision(16)
                << "completed\n"
                << "  steps              : " << step << '\n'
                << "  dt range           : [" << minDt << ", " << maxDt
                << "]\n"
                << "  min/max rho        : " << diagnostics.minDensity
                << " / " << diagnostics.maxDensity << '\n'
                << "  min/max p          : " << diagnostics.minPressure
                << " / " << diagnostics.maxPressure << '\n'
                << "  max Mach           : " << diagnostics.maxMach << '\n'
                << "  HG active elems    : " << hgSummary.activeElements
                << " / " << numGlobalElements << '\n'
                << "  HG alpha mean/max  : " << hgSummary.meanAlpha << " / "
                << hgSummary.maxAlpha << '\n'
                << "  output directory   : " << config.outputDir << '\n';

  if (partitionedElements != numGlobalElements) {
    logger.rootError() << "MPI partition does not cover all global elements.\n";
    return 1;
  }
  if (diagnostics.minDensity <= 0.0 || diagnostics.minPressure <= 0.0) {
    logger.rootError() << "Double Mach reflection produced a nonphysical state.\n";
    return 1;
  }
  return 0;
}
