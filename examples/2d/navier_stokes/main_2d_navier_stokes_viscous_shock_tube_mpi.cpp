#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kGamma = 1.4;
constexpr double kReynoldsNumber = 200.0;
constexpr double kPrandtlNumber = 0.73;
constexpr double kDynamicViscosity = 1.0 / kReynoldsNumber;

constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kDiaphragmX = 0.5;

constexpr int kDefaultDegree = 3;
constexpr int kDefaultNumElementsX = 250;
constexpr int kDefaultNumElementsY = 250;
constexpr double kDefaultEndTime = 1.0;
constexpr double kDefaultCfl = 0.05;
constexpr double kDefaultParabolicCfl = 0.1;
constexpr int kDefaultProgressInterval = 1000;
constexpr double kLimiterTvbConstant = 0.0;
constexpr double kDensityFloor = 1.0e-10;
constexpr double kPressureFloor = 1.0e-10;
constexpr double kHgAlphaMax = 0.5;
constexpr double kHgAlphaMin = 0.001;
constexpr bool kHgAlphaSmooth = true;

const dgsem::EulerPrimitiveState2D kLeftState{
    120.0, 0.0, 0.0, 120.0 / kGamma};
const dgsem::EulerPrimitiveState2D kRightState{
    1.2, 0.0, 0.0, 1.2 / kGamma};
const std::string kOutputBaseName =
    "dgsem2d_navier_stokes_viscous_shock_tube_mpi";

struct RunConfig {
  int degree = kDefaultDegree;
  int numElementsX = kDefaultNumElementsX;
  int numElementsY = kDefaultNumElementsY;
  double endTime = kDefaultEndTime;
  double cfl = kDefaultCfl;
  double parabolicCfl = kDefaultParabolicCfl;
  int progressInterval = kDefaultProgressInterval;
  std::filesystem::path outputDir =
      "docs/results/2d/navier_stokes/viscous_shock_tube_mpi";
};

struct Diagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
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
    } else if (argument == "--cfl-parabolic") {
      config.parabolicCfl = std::stod(requireValue("--cfl-parabolic"));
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
  if (config.numElementsX % 2 != 0) {
    throw std::invalid_argument(
        "--nx must be even so x=0.5 is an element boundary.");
  }
  if (config.endTime <= 0.0 || config.cfl <= 0.0 ||
      config.parabolicCfl <= 0.0) {
    throw std::invalid_argument(
        "--t-end, --cfl, and --cfl-parabolic must be positive.");
  }
  if (config.progressInterval <= 0) {
    throw std::invalid_argument("--progress-interval must be positive.");
  }
  return config;
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  boundaries
      ->registerBoundary(
          "left", std::make_shared<dgsem::SlipWallEulerBoundary2D>())
      .registerBoundary(
          "right", std::make_shared<dgsem::SlipWallEulerBoundary2D>())
      .registerBoundary(
          "bottom", std::make_shared<dgsem::SlipWallEulerBoundary2D>())
      .registerBoundary(
          "top", std::make_shared<dgsem::SlipWallEulerBoundary2D>());
  return boundaries;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  boundaries
      ->registerBoundary(
          "left",
          std::make_shared<
              dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>())
      .registerBoundary(
          "right",
          std::make_shared<
              dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>())
      .registerBoundary(
          "bottom",
          std::make_shared<
              dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>())
      .registerBoundary(
          "top",
          std::make_shared<
              dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>());
  return boundaries;
}

std::shared_ptr<dgsem::HyperbolicStageHook2D> makeStageHook() {
  return std::make_shared<dgsem::SequentialHyperbolicStageHook2D>(
      std::vector<std::shared_ptr<dgsem::HyperbolicStageHook2D>>{
          std::make_shared<dgsem::TVBMinmodLimiter2D>(kLimiterTvbConstant),
          std::make_shared<dgsem::EulerPositivityPreservingHook2D>(
              kDensityFloor, kPressureFloor)});
}

void advanceOneStepSsprk3(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    dgsem::Field2D& state, double time, double dt,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache,
    const dgsem::HyperbolicStageHook2D& stageHook) {
  const dgsem::Field2D initialState = state;

  dgsem::Field2D stageOne =
      initialState +
      dt * spatial.computeRHSWithMPIInterfaceFaces(
               initialState, time, localMesh, exchangeCache);
  stageHook.applyWithMPIInterfaceFaces(
      spatial.hyperbolicOperator(), stageOne, localMesh, exchangeCache);

  dgsem::Field2D stageTwo =
      0.75 * initialState +
      0.25 *
          (stageOne +
           dt * spatial.computeRHSWithMPIInterfaceFaces(
                    stageOne, time + dt, localMesh, exchangeCache));
  stageHook.applyWithMPIInterfaceFaces(
      spatial.hyperbolicOperator(), stageTwo, localMesh, exchangeCache);

  dgsem::Field2D stageThree =
      (1.0 / 3.0) * initialState +
      (2.0 / 3.0) *
          (stageTwo +
           dt * spatial.computeRHSWithMPIInterfaceFaces(
                    stageTwo, time + 0.5 * dt, localMesh, exchangeCache));
  stageHook.applyWithMPIInterfaceFaces(
      spatial.hyperbolicOperator(), stageThree, localMesh, exchangeCache);
  state = stageThree;
}

dgsem::Field2D makeInitialState(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::EulerEquation2D& equation) {
  dgsem::Field2D state(4, spatial.numNodesPerElement(), spatial.numElements());

  for (int element = 0; element < spatial.numElements(); ++element) {
    const double centerX = spatial.physicalNodesX().col(element).mean();
    const auto& primitive =
        centerX < kDiaphragmX ? kLeftState : kRightState;
    const Eigen::Vector4d conservative = equation.primitiveToConservative(
        primitive.density, primitive.velocityX, primitive.velocityY,
        primitive.pressure);

    for (int variable = 0; variable < 4; ++variable) {
      state.var(variable).col(element).setConstant(conservative(variable));
    }
  }
  return state;
}

Eigen::Vector4d stateAtNode(const dgsem::Field2D& state, int node,
                            int element) {
  Eigen::Vector4d conservative;
  for (int variable = 0; variable < 4; ++variable) {
    conservative(variable) = state.var(variable)(node, element);
  }
  return conservative;
}

Diagnostics computeLocalDiagnostics(const dgsem::EulerEquation2D& equation,
                                    const dgsem::Field2D& state) {
  Diagnostics diagnostics;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative =
          stateAtNode(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
    }
  }
  return diagnostics;
}

Diagnostics reduceDiagnostics(const Diagnostics& local,
                              MPI_Comm communicator) {
  Diagnostics global;
  global.minDensity = dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.maxDensity = dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.minPressure = dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxPressure = dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  return global;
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
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto highOrderVolumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
      kHgAlphaMax, kHgAlphaMin, kHgAlphaSmooth,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  auto volumeIntegral =
      std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
          shockIndicator, highOrderVolumeIntegral, surfaceFlux);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtlNumber);

  dgsem::DGSpatialOperator2D hyperbolic(
      reference, localMesh.meshPtr(), equation, surfaceFlux,
      makeHyperbolicBoundaries(), volumeIntegral);
  auto parabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(
      reference, localMesh.meshPtr(), diffusion, makeParabolicBoundaries());
  dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);
  const auto stageHook = makeStageHook();
  const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, reference, mpi.communicator());

  dgsem::Field2D state = makeInitialState(spatial, *equation);

  if (mpi.isRoot()) {
    std::filesystem::create_directories(config.outputDir);
    dgsem::removeMPIRankCsvFiles(config.outputDir, kOutputBaseName,
                                "solution");
    logger.root() << "2D viscous shock tube MPI baseline\n"
                  << "  ranks           : " << mpi.size() << '\n'
                  << "  degree          : " << config.degree << '\n'
                  << "  elements        : " << config.numElementsX << " x "
                  << config.numElementsY << '\n'
                  << "  Re / Pr / mu    : " << kReynoldsNumber << " / "
                  << kPrandtlNumber << " / " << kDynamicViscosity << '\n'
                  << "  volume integral : HG(Ranocha high, Rusanov low)\n"
                  << "  surface flux    : Rusanov\n"
                  << "  viscous form    : BR1\n"
                  << "  integrator      : SSPRK3\n"
                  << "  stage limiter   : TVB(M=0) + positivity\n"
                  << std::flush;
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif

  double time = 0.0;
  int step = 0;
  double minimumDt = std::numeric_limits<double>::infinity();
  double maximumDt = 0.0;
  while (time < config.endTime) {
    const double estimatedDt =
        spatial.estimateGlobalHyperbolicParabolicDt(
            state, config.cfl, config.parabolicCfl, mpi.communicator());
    if (!std::isfinite(estimatedDt) || estimatedDt <= 0.0) {
      throw std::runtime_error("Invalid explicit time-step estimate.");
    }
    const double dt = std::min(estimatedDt, config.endTime - time);
    advanceOneStepSsprk3(spatial, state, time, dt, localMesh, exchangeCache,
                         *stageHook);
    time += dt;
    ++step;
    minimumDt = std::min(minimumDt, dt);
    maximumDt = std::max(maximumDt, dt);

    if (mpi.isRoot() &&
        (step == 1 || step % config.progressInterval == 0 ||
         time >= config.endTime)) {
      logger.root() << std::setprecision(10) << "step " << step
                    << ", time = " << time << " / " << config.endTime
                    << ", dt = " << dt << std::endl;
    }
  }

  const Diagnostics diagnostics = reduceDiagnostics(
      computeLocalDiagnostics(*equation, state), mpi.communicator());
  const Eigen::VectorXd finalHgAlpha =
      shockIndicator.computeAlphaWithMPIInterfaceFaces(
          reference, spatial.mesh(), *equation, state, localMesh,
          exchangeCache);
  const double globalHgAlphaMax =
      dgsem::mpiAllReduceMax(finalHgAlpha.maxCoeff(), mpi.communicator());
  const double globalHgAlphaSum =
      dgsem::mpiAllReduceSum(finalHgAlpha.sum(), mpi.communicator());
  int localHgActiveElements = 0;
  for (int element = 0; element < finalHgAlpha.size(); ++element) {
    if (finalHgAlpha(element) > 0.0) {
      ++localHgActiveElements;
    }
  }
  const int globalHgActiveElements = static_cast<int>(dgsem::mpiAllReduceSum(
      static_cast<double>(localHgActiveElements), mpi.communicator()));
  const double globalHgAlphaMean =
      globalHgAlphaSum / static_cast<double>(numGlobalElements);
  const std::filesystem::path solutionPath = dgsem::mpiRankCsvPath(
      config.outputDir, kOutputBaseName, "solution", mpi.rank());
  dgsem::writeMPIEulerStateSolutionCsv2D(
      solutionPath, *equation, spatial.mesh(), localMesh, state, time,
      mpi.rank());

  logger.root() << std::setprecision(16)
                << "completed\n"
                << "  steps           : " << step << '\n'
                << "  dt range        : [" << minimumDt << ", " << maximumDt
                << "]\n"
                << "  density min/max : " << diagnostics.minDensity << " / "
                << diagnostics.maxDensity << '\n'
                << "  pressure min/max: " << diagnostics.minPressure << " / "
                << diagnostics.maxPressure << '\n'
                << "  HG active elems : " << globalHgActiveElements << '\n'
                << "  HG alpha mean/max: " << globalHgAlphaMean << " / "
                << globalHgAlphaMax << '\n'
                << "  output directory: " << config.outputDir << std::endl;

  return 0;
}
