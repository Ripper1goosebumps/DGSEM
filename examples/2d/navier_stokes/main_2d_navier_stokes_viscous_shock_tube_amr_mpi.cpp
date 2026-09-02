#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kGamma = 1.4;
constexpr double kReynoldsNumber = 200.0;
constexpr double kPrandtlNumber = 0.73;
constexpr double kDynamicViscosity = 1.0 / kReynoldsNumber;

// These physical and spatial-discretization parameters intentionally match
// main_2d_navier_stokes_viscous_shock_tube_mpi.cpp. Only the mesh hierarchy
// and AMR machinery differ between the fixed-grid and adaptive cases.
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kDiaphragmX = 0.5;
constexpr int kDefaultDegree = 3;
constexpr double kDefaultEndTime = 1.0;
constexpr double kDefaultCfl = 0.05;
constexpr double kDefaultParabolicCfl = 0.1;
constexpr int kDefaultAnalysisInterval = 1000;
constexpr double kHgAlphaMax = 0.5;
constexpr double kHgAlphaMin = 0.001;
constexpr bool kHgAlphaSmooth = true;

// A 64 x 64 root mesh with two isotropic refinement levels gives a finest
// equivalent Cartesian resolution of 256 x 256. This is the closest
// conservative power-of-two AMR hierarchy at or above the validated
// 250 x 250 fixed-grid resolution. The even root count also keeps x = 0.5
// exactly on an element face, matching the fixed-grid discrete initial state.
constexpr int kDefaultRootNx = 64;
constexpr int kDefaultRootNy = 64;
constexpr int kDefaultMediumLevel = 1;
constexpr int kDefaultMaximumLevel = 2;
constexpr const char* kOutputBaseName =
    "dgsem2d_navier_stokes_viscous_shock_tube_amr_mpi";

const dgsem::EulerPrimitiveState2D kLeftState{
    120.0, 0.0, 0.0, 120.0 / kGamma};
const dgsem::EulerPrimitiveState2D kRightState{
    1.2, 0.0, 0.0, 1.2 / kGamma};

struct Configuration {
  int rootNx = kDefaultRootNx;
  int rootNy = kDefaultRootNy;
  int degree = kDefaultDegree;
  int mediumLevel = kDefaultMediumLevel;
  int maximumLevel = kDefaultMaximumLevel;
  int amrInterval = 10;
  int coarseningDelay = 5;
  int analysisInterval = kDefaultAnalysisInterval;
  double mediumThreshold = 0.035;
  double maximumThreshold = 0.085;
  double mediumCoarseningThreshold = 0.02;
  double maximumCoarseningThreshold = 0.055;
  double cfl = kDefaultCfl;
  double parabolicCfl = kDefaultParabolicCfl;
  double endTime = kDefaultEndTime;
  double densityFloor = 1.0e-10;
  double pressureFloor = 1.0e-10;
  bool writeOutput = true;
  bool requireAmr = false;
  bool requireNonconforming = false;
  std::filesystem::path outputDirectory =
      "docs/results/2d/navier_stokes/viscous_shock_tube_amr_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
};

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(
        std::string(option) + " requires an integer.");
  }
  return value;
}

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(
        std::string(option) + " requires a finite number.");
  }
  return value;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "MPI Navier-Stokes viscous shock tube with BR1, HG shock "
         "capturing,\n"
         "dynamic AMR/load balancing, parallel output, and MPI-IO "
         "restart.\n\n"
      << "  --root-nx N --root-ny N      Root mesh (default 64 x 64)\n"
      << "  --degree N                   Polynomial degree (default 3)\n"
      << "  --medium-level N             Intermediate AMR level (default 1)\n"
      << "  --max-level N                Maximum AMR level (default 2)\n"
      << "  --medium-threshold X         Lohner L1 threshold (default 0.035)\n"
      << "  --max-threshold X            Lohner L2 threshold (default 0.085)\n"
      << "  --medium-coarsen-threshold X L1 coarsening threshold (default 0.02)\n"
      << "  --max-coarsen-threshold X    L2 coarsening threshold (default 0.055)\n"
      << "  --amr-interval N             AMR interval (default 10 steps)\n"
      << "  --coarsening-delay K         Coarsening delay (default 5 cycles)\n"
      << "  --cfl X                      Hyperbolic CFL (default 0.05)\n"
      << "  --cfl-parabolic X            Parabolic CFL (default 0.1)\n"
      << "  --t-end X                    Final time (default 1.0)\n"
      << "  --analysis-interval N        Root log interval (default 1000)\n"
      << "  --output-dir PATH            Final parallel CSV directory\n"
      << "  --checkpoint PATH            Write a final MPI-IO checkpoint\n"
      << "  --restart PATH               Resume from an MPI-IO checkpoint\n"
      << "  --no-output                  Disable final solution output\n"
      << "  --require-amr                Fail unless the mesh changes\n"
      << "  --require-nonconforming      Fail unless a 2:1 mortar exists\n"
      << "  --help                       Show this message\n";
}

Configuration parseArguments(int argc, char** argv, int rank) {
  Configuration config;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const char* option) {
      if (index + 1 >= argc) {
        throw std::invalid_argument(
            std::string(option) + " requires a value.");
      }
      return std::string(argv[++index]);
    };
    if (argument == "--root-nx") {
      config.rootNx =
          parseInteger(value("--root-nx"), "--root-nx");
    } else if (argument == "--root-ny") {
      config.rootNy =
          parseInteger(value("--root-ny"), "--root-ny");
    } else if (argument == "--degree") {
      config.degree =
          parseInteger(value("--degree"), "--degree");
    } else if (argument == "--medium-level") {
      config.mediumLevel =
          parseInteger(value("--medium-level"), "--medium-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--medium-threshold") {
      config.mediumThreshold = parseDouble(
          value("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold = parseDouble(
          value("--max-threshold"), "--max-threshold");
    } else if (argument == "--medium-coarsen-threshold") {
      config.mediumCoarseningThreshold = parseDouble(
          value("--medium-coarsen-threshold"),
          "--medium-coarsen-threshold");
    } else if (argument == "--max-coarsen-threshold") {
      config.maximumCoarseningThreshold = parseDouble(
          value("--max-coarsen-threshold"),
          "--max-coarsen-threshold");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--coarsening-delay") {
      config.coarseningDelay = parseInteger(
          value("--coarsening-delay"), "--coarsening-delay");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--cfl-parabolic") {
      config.parabolicCfl = parseDouble(
          value("--cfl-parabolic"), "--cfl-parabolic");
    } else if (argument == "--t-end") {
      config.endTime =
          parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--output-dir") {
      config.outputDirectory = value("--output-dir");
    } else if (argument == "--checkpoint") {
      config.checkpoint = value("--checkpoint");
    } else if (argument == "--restart") {
      config.restart = value("--restart");
    } else if (argument == "--no-output") {
      config.writeOutput = false;
    } else if (argument == "--require-amr") {
      config.requireAmr = true;
    } else if (argument == "--require-nonconforming") {
      config.requireNonconforming = true;
    } else if (argument == "--help") {
      if (rank == 0) {
        printUsage(argv[0]);
      }
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.rootNx < 1 || config.rootNy < 1 ||
      config.rootNx % 2 != 0 ||
      config.degree < 2 || config.mediumLevel < 0 ||
      config.maximumLevel < config.mediumLevel ||
      config.amrInterval < 1 || config.coarseningDelay < 1 ||
      config.analysisInterval < 1 ||
      config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      config.mediumCoarseningThreshold < 0.0 ||
      config.maximumCoarseningThreshold <
          config.mediumCoarseningThreshold ||
      config.mediumCoarseningThreshold > config.mediumThreshold ||
      config.maximumCoarseningThreshold > config.maximumThreshold ||
      !(config.cfl > 0.0) || !(config.parabolicCfl > 0.0) ||
      !(config.endTime > 0.0)) {
    throw std::invalid_argument(
        "Invalid MPI Navier-Stokes shock-tube AMR configuration; "
        "--root-nx must be even so x=0.5 is an element face.");
  }
  return config;
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const auto slip =
      std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  boundaries->registerBoundary("left", slip)
      .registerBoundary("right", slip)
      .registerBoundary("bottom", slip)
      .registerBoundary("top", slip);
  return boundaries;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  const auto wall = std::make_shared<
      dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>();
  boundaries->registerBoundary("left", wall)
      .registerBoundary("right", wall)
      .registerBoundary("bottom", wall)
      .registerBoundary("top", wall);
  return boundaries;
}

// The fixed-grid baseline uses no Runge--Kutta stage limiter. Preserve that
// behavior here while applying positivity preservation only after AMR
// prolongation/restriction, where it is part of robust mesh transfer rather
// than a change to the time-discretization parameters.
class AMRTransferEulerPositivityHook2D final
    : public dgsem::DistributedAdaptiveHyperbolicStageHook2D {
 public:
  AMRTransferEulerPositivityHook2D(double densityFloor,
                                   double pressureFloor)
      : transferLimiter_(densityFloor, pressureFloor) {}

  std::string name() const override {
    return "AMRTransferEulerPositivity";
  }

  void apply(
      const dgsem::AdaptiveDGSpatialOperator2D& spatial,
      dgsem::Field2D& localState,
      const dgsem::ElementGeometryCache2D& localGeometry,
      const dgsem::DistributedLeafDirectory2D& directory) const override {
    (void)spatial;
    (void)localState;
    (void)localGeometry;
    (void)directory;
  }

  void applyAfterAMRTransfer(
      const dgsem::AdaptiveDGSpatialOperator2D& spatial,
      const dgsem::Field2D& oldLocalState,
      const dgsem::ElementGeometryCache2D& oldLocalGeometry,
      const dgsem::DistributedLeafDirectory2D& oldDirectory,
      dgsem::Field2D& newLocalState,
      const dgsem::ElementGeometryCache2D& newLocalGeometry,
      const dgsem::DistributedLeafDirectory2D& newDirectory,
      const std::vector<dgsem::CellId2D>& refinedParents,
      const std::vector<dgsem::CellId2D>& coarsenedParents) const override {
    transferLimiter_.applyAfterAMRTransfer(
        spatial, oldLocalState, oldLocalGeometry, oldDirectory,
        newLocalState, newLocalGeometry, newDirectory,
        refinedParents, coarsenedParents);
  }

 private:
  dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D
      transferLimiter_;
};

Eigen::Vector4d initialState(
    const dgsem::EulerEquation2D& equation, double x) {
  const dgsem::EulerPrimitiveState2D& primitive =
      x < kDiaphragmX ? kLeftState : kRightState;
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

void refineRootUniformly(
    dgsem::QuadForest2D& forest, const dgsem::CellId2D& root,
    int targetLevel, int maximumLevel) {
  std::vector<dgsem::CellId2D> leaves{root};
  for (int level = 0; level < targetLevel; ++level) {
    forest.refineUnbalanced(leaves, maximumLevel);
    std::vector<dgsem::CellId2D> children;
    children.reserve(4 * leaves.size());
    for (const dgsem::CellId2D& parent : leaves) {
      const auto family = forest.children(parent);
      children.insert(children.end(), family.begin(), family.end());
    }
    leaves = std::move(children);
  }
}

dgsem::QuadForest2D makeInitialForest(
    const Configuration& config, std::size_t numRoots) {
  dgsem::QuadForest2D forest(numRoots);
  if (config.maximumLevel == 0) {
    return forest;
  }

  // The element-local Lohner sensor cannot see a piecewise-constant jump
  // located exactly on a face at t=0. Seed a graded strip around the
  // diaphragm so the Riemann problem starts at the validated fine-grid
  // resolution. For the default max level 2, the two roots touching x=0.5
  // are uniform L2 and their two outer neighbors are uniform L1.
  const int rightShockColumn = config.rootNx / 2;
  const int leftShockColumn = rightShockColumn - 1;
  for (int row = 0; row < config.rootNy; ++row) {
    for (int column = 0; column < config.rootNx; ++column) {
      const int distanceFromShock =
          column < rightShockColumn
              ? leftShockColumn - column
              : column - rightShockColumn;
      const int targetLevel =
          std::max(0, config.maximumLevel - distanceFromShock);
      if (targetLevel == 0) {
        continue;
      }
      const auto rootIndex = static_cast<std::uint32_t>(
          row * config.rootNx + column);
      refineRootUniformly(
          forest, dgsem::CellId2D::root(rootIndex),
          targetLevel, config.maximumLevel);
    }
  }
  return forest;
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          rootMesh, forest, reference, transfer);
  dgsem::AdaptiveField2D field(
      4, reference.numNodes(), forest);
  for (int element = 0; element < field.numElements(); ++element) {
    const double centerX =
        geometry.elements().x.col(element).mean();
    const Eigen::Vector4d value =
        initialState(equation, centerX);
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      for (int variable = 0; variable < 4; ++variable) {
        field.var(variable)(node, element) = value(variable);
      }
    }
  }
  return field;
}

struct Diagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
};

Diagnostics computeDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  Diagnostics local;
  for (int element = 0;
       element < state.localSolution().numElements(); ++element) {
    for (int node = 0;
         node < state.localSolution().numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      local.minDensity = std::min(local.minDensity, density);
      local.maxDensity = std::max(local.maxDensity, density);
      local.minPressure = std::min(local.minPressure, pressure);
      local.maxPressure = std::max(local.maxPressure, pressure);
    }
  }
  Diagnostics global;
  global.minDensity =
      dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.maxDensity =
      dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.minPressure =
      dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxPressure =
      dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  return global;
}

void createParentDirectory(
    const std::filesystem::path& path,
    const dgsem::MPIEnvironment& mpi) {
  if (path.empty()) {
    return;
  }
  if (mpi.isRoot() && !path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config =
        parseArguments(argc, argv, mpi.rank());
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const dgsem::CartesianQuadMesh2D rootMesh(
        kXLeft, kXRight, kYBottom, kYTop,
        config.rootNx, config.rootNy,
        reference);
    if (mpi.size() > rootMesh.numElements()) {
      throw std::invalid_argument(
          "MPI rank count cannot exceed the root element count.");
    }

    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    const dgsem::HennemannGassnerShockIndicator2D hgIndicator(
        kHgAlphaMax, kHgAlphaMin, kHgAlphaSmooth,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    auto volumeIntegral =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            hgIndicator,
            std::make_shared<
                dgsem::FluxDifferencingVolumeIntegral2D>(
                std::make_shared<dgsem::EulerRanochaFlux2D>()),
            surfaceFlux);
    dgsem::AdaptiveDGSpatialOperator2D hyperbolic(
        reference, equation, surfaceFlux,
        makeHyperbolicBoundaries(), volumeIntegral);
    auto diffusion = std::make_shared<
        dgsem::CompressibleNavierStokesDiffusion2D>(
        *equation, kDynamicViscosity, kPrandtlNumber);
    auto parabolic = std::make_shared<
        dgsem::AdaptiveBR1ParabolicOperator2D>(
        reference, diffusion, makeParabolicBoundaries());

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = 0;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    amrConfig.loadBalanceRemoteFaceWeight = 0.25;
    amrConfig.loadBalanceMortarWeight = 0.5;
    auto stageHook =
        std::make_shared<AMRTransferEulerPositivityHook2D>(
            config.densityFloor, config.pressureFloor);
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(hyperbolic), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
        mpi.communicator(), stageHook, parabolic);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = 0;
    levelConfig.mediumLevel = config.mediumLevel;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = config.mediumThreshold;
    levelConfig.maximumThreshold = config.maximumThreshold;
    levelConfig.mediumCoarseningThreshold =
        config.mediumCoarseningThreshold;
    levelConfig.maximumCoarseningThreshold =
        config.maximumCoarseningThreshold;
    const dgsem::DistributedLoehnerEulerAMRController2D
        amrController(
            reference, *equation,
            dgsem::EulerAMRIndicatorVariable2D::kDensityPressure,
            levelConfig, 0.2);
    const auto controller =
        [&amrController](
            const dgsem::DistributedAdaptiveAMRState2D& state,
            double time, std::size_t acceptedSteps) {
          return amrController(state, time, acceptedSteps);
        };

    double startTime = 0.0;
    dgsem::DistributedAdaptiveSolveStart2D solveStart;
    dgsem::DistributedAdaptiveAMRState2D state = [&]() {
      if (!config.restart.empty()) {
        dgsem::LoadedDistributedAMRRestart2D loaded =
            dgsem::loadDistributedAMRRestart2D(
                config.restart, solver);
        startTime = loaded.metadata.time;
        solveStart = loaded.solveStart();
        return std::move(loaded.state);
      }
      dgsem::QuadForest2D forest = makeInitialForest(
          config, static_cast<std::size_t>(rootMesh.numElements()));
      dgsem::AdaptiveField2D initial = makeInitialField(
          rootMesh, forest, reference, *equation);
      return solver.createInitialState(
          std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument(
          "Restart time exceeds --t-end.");
    }

    if (mpi.isRoot()) {
      const std::size_t finestScale =
          std::size_t{1} << config.maximumLevel;
      std::cout
          << "2D viscous shock tube MPI AMR\n"
          << "  domain / diaphragm    : [0,1] x [0,1] / x=0.5\n"
          << "  degree                : " << config.degree << '\n'
          << "  root mesh             : " << config.rootNx << " x "
          << config.rootNy << '\n'
          << "  AMR levels            : 0 / " << config.mediumLevel
          << " / " << config.maximumLevel << '\n'
          << "  finest equivalent     : "
          << finestScale * static_cast<std::size_t>(config.rootNx)
          << " x "
          << finestScale * static_cast<std::size_t>(config.rootNy)
          << '\n'
          << "  Re / Pr / mu          : " << kReynoldsNumber << " / "
          << kPrandtlNumber << " / " << kDynamicViscosity << '\n'
          << "  volume integral       : HG(Ranocha high, Rusanov low)\n"
          << "  surface flux          : Rusanov\n"
          << "  viscous form          : BR1\n"
          << "  integrator            : SSPRK3\n"
          << "  CFL hyperbolic/viscous: " << config.cfl << " / "
          << config.parabolicCfl << '\n'
          << "  stage limiter         : none (HG subcell only)\n"
          << "  AMR transfer limiter  : Euler positivity\n"
          << "  AMR interval/delay    : " << config.amrInterval << " / "
          << config.coarseningDelay << '\n'
          << "  AMR refine thresholds : " << config.mediumThreshold
          << " / " << config.maximumThreshold << '\n'
          << "  AMR coarsen thresholds: "
          << config.mediumCoarseningThreshold << " / "
          << config.maximumCoarseningThreshold << '\n'
          << "  final time            : " << config.endTime << '\n'
          << std::flush;
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const auto observer =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            const dgsem::DistributedAdaptiveSolveObservation2D&
                observation) {
          const bool report =
              observation.initialState || observation.finalState ||
              (observation.acceptedSteps > 0 &&
               observation.acceptedSteps %
                       static_cast<std::size_t>(
                           config.analysisInterval) ==
                   0);
          if (report && mpi.isRoot()) {
            std::cout
                << std::setprecision(9)
                << "t=" << observation.time
                << " step=" << observation.acceptedSteps
                << " dt=" << observation.stepSize
                << " leaves=" << current.numGlobalLeaves()
                << " mortars=" << current.numGlobalMortars()
                << " revision=" << current.meshRevision() << '\n';
          }
        };
    const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
        solver.solveNavierStokesWithCfl(
            state, startTime, config.endTime, config.cfl,
            config.parabolicCfl, controller, observer, solveStart);

    const Diagnostics diagnostics =
        computeDiagnostics(*equation, state, mpi.communicator());
    if (!(diagnostics.minDensity > config.densityFloor) ||
        !(diagnostics.minPressure > config.pressureFloor) ||
        !std::isfinite(diagnostics.maxDensity) ||
        !std::isfinite(diagnostics.maxPressure)) {
      throw std::runtime_error(
          "MPI Navier-Stokes AMR solution is not admissible.");
    }
    if (config.requireAmr &&
        statistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error(
          "--require-amr: no mesh-changing cycle ran.");
    }
    if (config.requireNonconforming &&
        state.numGlobalMortars() == 0) {
      throw std::runtime_error(
          "--require-nonconforming: final mesh has no 2:1 mortar.");
    }

    if (!config.checkpoint.empty()) {
      createParentDirectory(config.checkpoint, mpi);
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = statistics.finalTime;
      metadata.stepSize =
          statistics.acceptedSteps == 0
              ? 0.0
              : statistics.lastAcceptedStepSize;
      metadata.acceptedSteps = statistics.acceptedStepsAtEnd;
      metadata.coarseningDelayHistory =
          statistics.coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }

    if (config.writeOutput) {
      dgsem::writeMPIAdaptiveEulerStateSolutionCsv2D(
          config.outputDirectory, kOutputBaseName, *equation, state,
          statistics.finalTime, mpi.communicator());
    }

    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const Eigen::VectorXd conservationDrift =
        finalAnalysis.conservativeIntegrals -
        initialAnalysis.conservativeIntegrals;
    if (mpi.isRoot()) {
      std::cout
          << "MPI Navier-Stokes viscous shock-tube AMR complete\n"
          << "  ranks                 : " << mpi.size() << '\n'
          << "  Re / Pr / mu          : " << kReynoldsNumber << " / "
          << kPrandtlNumber << " / " << kDynamicViscosity << '\n'
          << "  accepted steps        : " << statistics.acceptedSteps
          << " (global " << statistics.acceptedStepsAtStart << " -> "
          << statistics.acceptedStepsAtEnd << ")\n"
          << "  dt min/max            : "
          << statistics.minimumAcceptedStepSize << " / "
          << statistics.maximumAcceptedStepSize << '\n'
          << "  AMR cycles/changed    : "
          << statistics.controllerEvaluations << " / "
          << statistics.meshChangingAdaptationCycles << '\n'
          << "  migrated leaves       : "
          << statistics.totalMigratedLeaves << '\n'
          << "  final leaves/mortars  : " << state.numGlobalLeaves()
          << " / " << state.numGlobalMortars() << '\n'
          << "  density min/max       : " << diagnostics.minDensity
          << " / " << diagnostics.maxDensity << '\n'
          << "  pressure min/max      : " << diagnostics.minPressure
          << " / " << diagnostics.maxPressure << '\n'
          << "  conservation drift    : "
          << conservationDrift.transpose() << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] "
              << error.what() << '\n';
    return 1;
  }
}
