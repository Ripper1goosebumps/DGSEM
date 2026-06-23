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
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 4.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kEndTime = 0.02;
constexpr double kCfl = 0.05;
constexpr double kTolerance = 1.0e-8;
constexpr int kDegree = 2;
constexpr int kNumElementsX = 20;
constexpr int kNumElementsY = 5;

constexpr double kInitialShockFootX = 1.0 / 6.0;
constexpr double kShockAngleRadians = kPi / 3.0;
constexpr double kShockMachNumber = 10.0;
constexpr double kLimiterTvbConstant = 0.0;
constexpr double kDensityFloor = 5.0e-6;
constexpr double kPressureFloor = 5.0e-6;
constexpr double kHgAlphaMax = 0.5;
constexpr double kHgAlphaMin = 0.001;
constexpr bool kHgAlphaSmooth = true;

const dgsem::EulerPrimitiveState2D kPreShockState{1.4, 0.0, 0.0, 1.0};
const dgsem::EulerPrimitiveState2D kPostShockState{
    8.0, 8.25 * std::cos(kPi / 6.0), -8.25 * std::sin(kPi / 6.0), 116.5};
const std::filesystem::path kOutputDir =
    "docs/results/2d/euler/double_mach_reflection_mpi";
const std::string kOutputBaseName =
    "dgsem2d_euler_double_mach_reflection_mpi";

struct PrimitiveDiagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxDensity = 0.0;
  double maxPressure = 0.0;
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

double preShockSoundSpeed() {
  return std::sqrt(kGamma * kPreShockState.pressure /
                   kPreShockState.density);
}

double shockPositionX(double y, double timeValue) {
  const double normalShockSpeed = kShockMachNumber * preShockSoundSpeed();
  return kInitialShockFootX + y / std::tan(kShockAngleRadians) +
         normalShockSpeed * timeValue / std::sin(kShockAngleRadians);
}

bool isPostShockRegion(double x, double y, double timeValue) {
  return x <= shockPositionX(y, timeValue);
}

dgsem::EulerPrimitiveState2D doubleMachPrimitiveState(double x, double y,
                                                      double timeValue) {
  return isPostShockRegion(x, y, timeValue) ? kPostShockState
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
  return std::make_shared<dgsem::SequentialHyperbolicStageHook2D>(
      std::vector<std::shared_ptr<dgsem::HyperbolicStageHook2D>>{
          std::make_shared<dgsem::TVBMinmodLimiter2D>(
              kLimiterTvbConstant),
          std::make_shared<dgsem::EulerPositivityPreservingHook2D>(
              kDensityFloor, kPressureFloor)});
}

PrimitiveDiagnostics computeLocalDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGSpatialOperator2D& spatial, const dgsem::Field2D& state) {
  PrimitiveDiagnostics diagnostics;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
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
    accumulation.minAlpha = std::numeric_limits<double>::infinity();
    return accumulation;
  }

  accumulation.minAlpha = alpha.minCoeff();
  accumulation.maxAlpha = alpha.maxCoeff();
  accumulation.sumAlpha = alpha.sum();
  for (int element = 0; element < alpha.size(); ++element) {
    if (alpha(element) > kHgAlphaMin) {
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
  global.meanAlpha = globalElements > 0.0 ? globalSumAlpha / globalElements : 0.0;
  global.activeElements = static_cast<int>(globalActiveElements);
  if (globalElements == 0.0) {
    global.minAlpha = 0.0;
  }
  return global;
}

double maxDifferenceAgainstGlobal(const dgsem::Field2D& localField,
                                  const dgsem::Field2D& globalField,
                                  const dgsem::StaticLocalMesh2D& localMesh) {
  double maximum = 0.0;
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int variable = 0; variable < localField.numVars(); ++variable) {
      const double diff =
          (localField.var(variable).col(localElement) -
           globalField.var(variable).col(globalElement))
              .cwiseAbs()
              .maxCoeff();
      maximum = std::max(maximum, diff);
    }
  }
  return maximum;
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
      const double x = spatial.physicalNodesX()(node, localElement);
      const double y = spatial.physicalNodesY()(node, localElement);
      const double mach =
          Eigen::Vector2d(primitive(1), primitive(2)).norm() /
          equation.soundSpeed(conservative);
      out << timeValue << ',' << rank << ',' << localElement << ','
          << globalElement << ',' << node << ',' << x << ',' << y << ','
          << primitive(0) << ',' << primitive(1) << ',' << primitive(2) << ','
          << primitive(3) << ',' << mach << ',' << hgAlpha(localElement)
          << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::OrthonormalLegendre2D& reference,
                      int numRanks, int globalElements,
                      int partitionedElements, int numSteps, double minDt,
                      double maxDt, double initialGlobalDt,
                      const PrimitiveDiagnostics& diagnostics,
                      const HgSummary& hgSummary,
                      double maxSerialDifference) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,time_end,cfl,shock_mach_number,shock_angle_radians,"
         "initial_shock_foot_x,tvb_constant,density_floor,pressure_floor,"
         "num_ranks,global_elements,partitioned_elements,num_steps,min_dt,"
         "max_dt,cond_v,initial_global_dt,min_density,min_pressure,"
         "max_density,max_pressure,max_mach,hg_alpha_max_param,"
         "hg_alpha_min_param,hg_alpha_smooth,hg_active_elements,"
         "hg_min_alpha,hg_mean_alpha,hg_max_alpha,max_serial_difference,"
         "solution_file_pattern\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ','
      << kGamma << ',' << kEndTime << ',' << kCfl << ','
      << kShockMachNumber << ',' << kShockAngleRadians << ','
      << kInitialShockFootX << ',' << kLimiterTvbConstant << ','
      << kDensityFloor << ',' << kPressureFloor << ',' << numRanks << ','
      << globalElements << ',' << partitionedElements << ',' << numSteps
      << ',' << minDt << ',' << maxDt << ','
      << reference.vandermondeConditionNumber() << ',' << initialGlobalDt
      << ',' << diagnostics.minDensity << ',' << diagnostics.minPressure
      << ',' << diagnostics.maxDensity << ',' << diagnostics.maxPressure
      << ',' << diagnostics.maxMach << ',' << kHgAlphaMax << ','
      << kHgAlphaMin << ',' << (kHgAlphaSmooth ? 1 : 0) << ','
      << hgSummary.activeElements << ',' << hgSummary.minAlpha << ','
      << hgSummary.meanAlpha << ',' << hgSummary.maxAlpha << ','
      << maxSerialDifference << ','
      << dgsem::mpiRankFilePattern(kOutputBaseName, "solution") << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  dgsem::RankAwareLogger logger(mpi);

  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
      kHgAlphaMax, kHgAlphaMin, kHgAlphaSmooth,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);

  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, kNumElementsX, kNumElementsY,
      reference);
  dgsem::DGSpatialOperator2D globalSpatial(
      reference, globalMesh, equation, surfaceFlux, makeBoundary(),
      makeVolumeIntegral(shockIndicator, surfaceFlux));
  dgsem::DGSolver2D globalSolver(
      globalSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>(),
      makeStageHook());
  const dgsem::Field2D globalInitial =
      globalSpatial.sample([&](double x, double y) {
        return doubleMachConservativeState(*equation, x, y, 0.0);
      });

  dgsem::Field2D globalFinal = globalInitial;
  double globalTime = 0.0;
  int numSteps = 0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
  while (globalTime < kEndTime) {
    const double dtEstimate =
        globalSolver.estimateHyperbolicDt(globalFinal, kCfl);
    const double dt = std::min(dtEstimate, kEndTime - globalTime);
    globalSolver.advanceOneStepHyperbolic(globalFinal, globalTime, dt);
    globalTime += dt;
    ++numSteps;
    minDt = std::min(minDt, dt);
    maxDt = std::max(maxDt, dt);
  }

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);

  if (mpi.isRoot()) {
    std::filesystem::create_directories(kOutputDir);
    dgsem::removeMPIRankCsvFiles(kOutputDir, kOutputBaseName, "solution");
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif

  double localMaxDifference = 0.0;
  double localInitialDt = 0.0;
  PrimitiveDiagnostics localDiagnostics;
  HgAccumulation localHgAccumulation;
  if (localMesh.hasMesh()) {
    auto localMeshPtr = localMesh.meshPtr();
    dgsem::DGSpatialOperator2D localSpatial(
        reference, localMeshPtr, equation, surfaceFlux, makeBoundary(),
        makeVolumeIntegral(shockIndicator, surfaceFlux));
    dgsem::DGSolver2D localSolver(
        localSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>(),
        makeStageHook());
    dgsem::Field2D localState =
        dgsem::extractLocalField2D(globalInitial, localMesh);

    localInitialDt = localSolver.estimateGlobalHyperbolicDt(
        localState, kCfl, mpi.communicator());
    double localTime = 0.0;
    while (localTime < kEndTime) {
      const double dtEstimate = localSolver.estimateGlobalHyperbolicDt(
          localState, kCfl, mpi.communicator());
      const double dt = std::min(dtEstimate, kEndTime - localTime);
      localSolver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
          localState, localTime, dt, localMesh, mpi.communicator());
      localTime += dt;
    }

    localDiagnostics =
        computeLocalDiagnostics(*equation, localSpatial, localState);
    localMaxDifference =
        maxDifferenceAgainstGlobal(localState, globalFinal, localMesh);
    const Eigen::VectorXd localHgAlpha =
        shockIndicator.computeAlphaWithMPIInterfaceFaces(
            reference, localSpatial.mesh(), *equation, localState, localMesh,
            mpi.communicator());
    localHgAccumulation = computeLocalHgAccumulation(localHgAlpha);

    const std::filesystem::path solutionCsvPath =
        dgsem::mpiRankCsvPath(kOutputDir, kOutputBaseName, "solution",
                              mpi.rank());
    writeLocalSolutionCsv(solutionCsvPath, *equation, localSpatial, localMesh,
                          localState, localHgAlpha, kEndTime, mpi.rank());
  }

  const double globalMaxDifference =
      dgsem::mpiAllReduceMax(localMaxDifference, mpi.communicator());
  const double globalInitialDt =
      dgsem::mpiAllReduceMax(localInitialDt, mpi.communicator());
  const double globalLocalElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  const int partitionedElements = static_cast<int>(globalLocalElements);
  const PrimitiveDiagnostics diagnostics =
      reduceDiagnostics(localDiagnostics, mpi.communicator());
  const HgSummary hgSummary =
      reduceHgSummary(localHgAccumulation, mpi.communicator());

  if (mpi.isRoot()) {
    const std::filesystem::path metadataCsvPath =
        kOutputDir / "dgsem2d_euler_double_mach_reflection_mpi_metadata.csv";
    writeMetadataCsv(metadataCsvPath, reference, mpi.size(),
                     globalMesh->numElements(), partitionedElements, numSteps,
                     minDt, maxDt, globalInitialDt, diagnostics, hgSummary,
                     globalMaxDifference);
  }

  logger.root() << std::setprecision(16)
                << "2D Euler double Mach reflection MPI example\n"
                << "  ranks              : " << mpi.size() << '\n'
                << "  degree             : " << kDegree << '\n'
                << "  global elements    : " << globalMesh->numElements()
                << '\n'
                << "  partitioned elems  : " << partitionedElements << '\n'
                << "  final time         : " << kEndTime << '\n'
                << "  CFL                : " << kCfl << '\n'
                << "  steps              : " << numSteps << '\n'
                << "  dt range           : [" << minDt << ", " << maxDt
                << "]\n"
                << "  initial global dt  : " << globalInitialDt << '\n'
                << "  min rho / p        : " << diagnostics.minDensity
                << " / " << diagnostics.minPressure << '\n'
                << "  max rho / p        : " << diagnostics.maxDensity
                << " / " << diagnostics.maxPressure << '\n'
                << "  max Mach           : " << diagnostics.maxMach << '\n'
                << "  HG active elems    : " << hgSummary.activeElements
                << '\n'
                << "  HG alpha range     : [" << hgSummary.minAlpha << ", "
                << hgSummary.maxAlpha << "], mean = "
                << hgSummary.meanAlpha << '\n'
                << "  max serial diff    : " << globalMaxDifference << '\n'
                << "  output directory   : " << kOutputDir << '\n';

  if (globalMaxDifference > kTolerance) {
    logger.rootError()
        << "MPI double Mach example failed: max difference "
        << globalMaxDifference << " exceeds " << kTolerance << ".\n";
    return 1;
  }
  if (diagnostics.minDensity <= kDensityFloor ||
      diagnostics.minPressure <= kPressureFloor) {
    logger.rootError()
        << "MPI double Mach example failed: positivity floor reached.\n";
    return 1;
  }

  logger.root() << "  status             : passed\n";
  return 0;
}
