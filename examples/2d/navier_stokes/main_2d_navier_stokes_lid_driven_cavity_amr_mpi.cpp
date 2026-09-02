#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Locked to Trixi.jl's official
// p4est_2d_dgsem/elixir_navierstokes_lid_driven_cavity_amr.jl setup.
constexpr double kGamma = 1.4;
constexpr double kPrandtlNumber = 0.72;
constexpr double kDynamicViscosity = 0.001;
constexpr double kCavityMach = 0.1;
constexpr double kLidSpeed = 1.0;
constexpr double kInitialDensity = 1.0;
constexpr double kInitialPressure =
    1.0 / (kCavityMach * kCavityMach * kGamma);
constexpr int kDegree = 3;
constexpr int kRootElementsX = 6;
constexpr int kRootElementsY = 6;
constexpr int kInitialLevel = 2;
constexpr int kTrixiBaseLevel = 0;
constexpr int kTrixiMediumLevel = 1;
constexpr int kTrixiMaximumLevel = 2;
constexpr double kTrixiMediumThreshold = 0.005;
constexpr double kTrixiMaximumThreshold = 0.01;
constexpr int kTrixiCoarseningDelay = 1;
// Accuracy-oriented cavity strategy. The global L1 floor retains enough
// interior resolution for centerline profiles. Keeping wall-adjacent sibling
// groups on L2 resolves the moving-lid shear layer and all four corner
// vortices, while the composite sensor may promote additional interior cells.
constexpr int kAccuracyBaseLevel = 1;
constexpr int kAccuracyMediumLevel = 1;
constexpr int kAccuracyMaximumLevel = 2;
constexpr double kAccuracyMediumThreshold = 0.015;
constexpr double kAccuracyMaximumThreshold = 0.04;
constexpr double kAccuracyMediumCoarseningThreshold = 0.01;
constexpr double kAccuracyMaximumCoarseningThreshold = 0.025;
constexpr int kAccuracyCoarseningDelay = 3;
constexpr int kAccuracyWallMinimumLevel = 2;
constexpr int kUniformLevel = 2;
constexpr double kDomainMinimum = -1.0;
constexpr double kDomainMaximum = 1.0;
constexpr int kAmrInterval = 50;
constexpr double kAbsoluteTolerance = 1.0e-8;
constexpr double kRelativeTolerance = 1.0e-8;
constexpr double kOfficialEndTime = 25.0;
constexpr int kOfficialAnalysisInterval = 2000;
constexpr const char* kOutputBaseName =
    "dgsem2d_navier_stokes_lid_driven_cavity_amr_mpi";

enum class AMRPreset {
  kAccuracy,
  kTrixi,
  kUniformL2,
};

struct Configuration {
  AMRPreset amrPreset = AMRPreset::kAccuracy;
  double endTime = kOfficialEndTime;
  int analysisInterval = kOfficialAnalysisInterval;
  // Trixi's elixir has no CFL callback. The current distributed AMR solve
  // interface retains these only as global safety ceilings on the adaptive
  // RDPK proposal; error control remains active with the official tolerances.
  double hyperbolicCflSafetyCap = 0.5;
  double parabolicCflSafetyCap = 0.5;
  bool writeOutput = true;
  bool requireAmr = false;
  bool requireNonconforming = false;
  std::filesystem::path outputDirectory =
      "docs/results/2d/navier_stokes/lid_driven_cavity_amr_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
};

const char* amrPresetName(AMRPreset preset) {
  switch (preset) {
    case AMRPreset::kAccuracy:
      return "accuracy";
    case AMRPreset::kTrixi:
      return "trixi";
    case AMRPreset::kUniformL2:
      return "uniform-l2";
  }
  throw std::logic_error("Unknown lid-driven-cavity AMR preset.");
}

AMRPreset parseAmrPreset(const std::string& text) {
  if (text == "accuracy") {
    return AMRPreset::kAccuracy;
  }
  if (text == "trixi") {
    return AMRPreset::kTrixi;
  }
  if (text == "uniform-l2") {
    return AMRPreset::kUniformL2;
  }
  throw std::invalid_argument(
      "--amr-preset requires 'accuracy', 'trixi', or 'uniform-l2'.");
}

struct CavityDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double maximumSpeed = 0.0;
  double maximumMach = 0.0;
};

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(
        std::string(option) + " requires a finite number.");
  }
  return value;
}

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(
        std::string(option) + " requires an integer.");
  }
  return value;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Lid-driven-cavity MPI Navier-Stokes AMR benchmark.\n\n"
      << "Locked official configuration:\n"
      << "  domain / roots         [-1,1]^2 / 6 x 6\n"
      << "  equation               gamma=1.4, mu=0.001, Pr=0.72\n"
      << "  initial state          rho=1, u=v=0, Mach=0.1 pressure\n"
      << "  discretization         P3 standard DGSEM / Rusanov / BR1\n"
      << "  boundaries             slip Euler; no-slip adiabatic NS;\n"
      << "                         top lid velocity=(1,0)\n"
      << "  AMR                    density Lohner, L0/L1/L2,\n"
      << "                         thresholds 0.005/0.01, interval=50\n"
      << "  initial mesh           uniform L2; initial AMR refine-only\n"
      << "  integrator             RDPK3SpFSAL49 adaptive\n"
      << "  tolerances             abstol=reltol=1e-8\n"
      << "  official final time    25\n"
      << "  official log interval  2000 accepted steps\n\n"
      << "AMR presets:\n"
      << "  accuracy (default)     max(Lohner density, amplitude-gated\n"
      << "                         velocity magnitude and vorticity),\n"
      << "                         interior >= L1, walls >= L2,\n"
      << "                         refine/retain L2 at 0.04/0.025,\n"
      << "                         coarsening delay=3\n"
      << "  trixi                  official density-only L0/L1/L2 mapping\n"
      << "  uniform-l2             fixed 576-leaf L2 reference; no indicator,\n"
      << "                         AMR transaction, or repartition\n\n"
      << "Runtime/output options:\n"
      << "  --amr-preset NAME      accuracy (default), trixi, or uniform-l2\n"
      << "  --t-end X              Final time; default 25\n"
      << "  --analysis-interval N  Root progress interval; default 2000\n"
      << "  --cfl X                Repository hyperbolic safety cap; "
         "default 0.5\n"
      << "  --cfl-parabolic X      Repository parabolic safety cap; "
         "default 0.5\n"
      << "  --output-dir PATH      Final rank-sharded CSV directory\n"
      << "  --checkpoint PATH      Write final parallel restart\n"
      << "  --restart PATH         Resume from a parallel restart\n"
      << "  --no-output            Disable final CSV output\n"
      << "  --require-amr          Fail unless a mesh-changing AMR cycle ran\n"
      << "  --require-nonconforming\n"
      << "                         Fail unless the final mesh has a mortar\n"
      << "  --help                 Show this message\n\n"
      << "The two CFL values are repository safety ceilings, not parameters "
         "from\n"
      << "the official Trixi elixir. RDPK error control always uses the "
         "locked\n"
      << "absolute and relative tolerances above.\n";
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
    if (argument == "--amr-preset") {
      config.amrPreset =
          parseAmrPreset(value("--amr-preset"));
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--cfl") {
      config.hyperbolicCflSafetyCap =
          parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--cfl-parabolic") {
      config.parabolicCflSafetyCap = parseDouble(
          value("--cfl-parabolic"), "--cfl-parabolic");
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
      std::exit(EXIT_SUCCESS);
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.endTime < 0.0 || config.analysisInterval < 1 ||
      !(config.hyperbolicCflSafetyCap > 0.0) ||
      !(config.parabolicCflSafetyCap > 0.0)) {
    throw std::invalid_argument(
        "Invalid lid-driven-cavity runtime configuration.");
  }
  if (config.amrPreset == AMRPreset::kUniformL2 &&
      (config.requireAmr || config.requireNonconforming)) {
    throw std::invalid_argument(
        "--require-amr and --require-nonconforming are incompatible with "
        "--amr-preset uniform-l2.");
  }
  return config;
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const auto slipWall =
      std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  boundaries->registerBoundary("left", slipWall)
      .registerBoundary("right", slipWall)
      .registerBoundary("bottom", slipWall)
      .registerBoundary("top", slipWall);
  return boundaries;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  const auto stationaryWall = std::make_shared<
      dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>(
      Eigen::Vector2d::Zero());
  const auto movingLid = std::make_shared<
      dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>(
      Eigen::Vector2d(kLidSpeed, 0.0));
  boundaries->registerBoundary("left", stationaryWall)
      .registerBoundary("right", stationaryWall)
      .registerBoundary("bottom", stationaryWall)
      .registerBoundary("top", movingLid);
  return boundaries;
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation) {
  dgsem::AdaptiveField2D initial(
      equation.numVars(), reference.numNodes(), forest);
  const Eigen::Vector4d restState =
      equation.primitiveToConservative(
          kInitialDensity, 0.0, 0.0, kInitialPressure);
  for (int variable = 0; variable < initial.numVars(); ++variable) {
    initial.var(variable).setConstant(restState(variable));
  }
  return initial;
}

CavityDiagnostics computeDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  CavityDiagnostics local;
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
      const double speed = equation.velocity(conservative).norm();
      const double soundSpeed = equation.soundSpeed(conservative);
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !(soundSpeed > 0.0) || !std::isfinite(speed)) {
        throw std::runtime_error(
            "Lid-driven-cavity diagnostics encountered an "
            "inadmissible nodal state.");
      }
      local.minimumDensity = std::min(local.minimumDensity, density);
      local.maximumDensity = std::max(local.maximumDensity, density);
      local.minimumPressure =
          std::min(local.minimumPressure, pressure);
      local.maximumPressure =
          std::max(local.maximumPressure, pressure);
      local.maximumSpeed = std::max(local.maximumSpeed, speed);
      local.maximumMach =
          std::max(local.maximumMach, speed / soundSpeed);
    }
  }

  CavityDiagnostics global;
  global.minimumDensity =
      dgsem::mpiAllReduceMin(local.minimumDensity, communicator);
  global.maximumDensity =
      dgsem::mpiAllReduceMax(local.maximumDensity, communicator);
  global.minimumPressure =
      dgsem::mpiAllReduceMin(local.minimumPressure, communicator);
  global.maximumPressure =
      dgsem::mpiAllReduceMax(local.maximumPressure, communicator);
  global.maximumSpeed =
      dgsem::mpiAllReduceMax(local.maximumSpeed, communicator);
  global.maximumMach =
      dgsem::mpiAllReduceMax(local.maximumMach, communicator);
  return global;
}

std::vector<int> globalLevelCounts(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  std::vector<int> counts(
      static_cast<std::size_t>(kTrixiMaximumLevel + 1), 0);
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    ++counts[static_cast<std::size_t>(leaf.cell.level())];
  }
  for (int& count : counts) {
    count = static_cast<int>(
        dgsem::mpiAllReduceSum(
            static_cast<double>(count), communicator));
  }
  return counts;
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
    const dgsem::OrthonormalLegendre2D reference(kDegree);
    const dgsem::CartesianQuadMesh2D rootMesh(
        -1.0, 1.0, -1.0, 1.0, kRootElementsX, kRootElementsY,
        reference);

    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto diffusion = std::make_shared<
        dgsem::CompressibleNavierStokesDiffusion2D>(
        *equation, kDynamicViscosity, kPrandtlNumber);
    dgsem::AdaptiveDGSpatialOperator2D hyperbolic(
        reference, equation, std::make_shared<dgsem::RusanovFlux2D>(),
        makeHyperbolicBoundaries());
    auto parabolic = std::make_shared<
        dgsem::AdaptiveBR1ParabolicOperator2D>(
        reference, diffusion, makeParabolicBoundaries());

    const bool useAccuracyPreset =
        config.amrPreset == AMRPreset::kAccuracy;
    const bool useUniformL2Preset =
        config.amrPreset == AMRPreset::kUniformL2;
    int baseLevel = kTrixiBaseLevel;
    int mediumLevel = kTrixiMediumLevel;
    int maximumLevel = kTrixiMaximumLevel;
    double mediumThreshold = kTrixiMediumThreshold;
    double maximumThreshold = kTrixiMaximumThreshold;
    if (useAccuracyPreset) {
      baseLevel = kAccuracyBaseLevel;
      mediumLevel = kAccuracyMediumLevel;
      maximumLevel = kAccuracyMaximumLevel;
      mediumThreshold = kAccuracyMediumThreshold;
      maximumThreshold = kAccuracyMaximumThreshold;
    } else if (useUniformL2Preset) {
      baseLevel = kUniformLevel;
      mediumLevel = kUniformLevel;
      maximumLevel = kUniformLevel;
      mediumThreshold = 0.0;
      maximumThreshold = 1.0;
    }

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = baseLevel;
    amrConfig.maxLevel = maximumLevel;
    amrConfig.interval = useUniformL2Preset ? 0 : kAmrInterval;
    amrConfig.coarseningDelay =
        useAccuracyPreset ? kAccuracyCoarseningDelay
                          : kTrixiCoarseningDelay;
    amrConfig.adaptInitialCondition = !useUniformL2Preset;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = !useUniformL2Preset;

    dgsem::RDPK3SpFSAL49Options2D adaptiveTimeOptions;
    adaptiveTimeOptions.absoluteTolerance = kAbsoluteTolerance;
    adaptiveTimeOptions.relativeTolerance = kRelativeTolerance;
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(hyperbolic), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::
            kRDPK3SpFSAL49Adaptive,
        mpi.communicator(),
        std::make_shared<
            dgsem::NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
        parabolic, adaptiveTimeOptions);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = baseLevel;
    levelConfig.mediumLevel = mediumLevel;
    levelConfig.maximumLevel = maximumLevel;
    levelConfig.mediumThreshold = mediumThreshold;
    levelConfig.maximumThreshold = maximumThreshold;
    if (useAccuracyPreset) {
      levelConfig.mediumCoarseningThreshold =
          kAccuracyMediumCoarseningThreshold;
      levelConfig.maximumCoarseningThreshold =
          kAccuracyMaximumCoarseningThreshold;
    }
    const dgsem::ThreeLevelAMRController2D levelController(levelConfig);
    const dgsem::DistributedLoehnerEulerAMRController2D
        densityIndicator(
            reference, *equation,
            dgsem::EulerAMRIndicatorVariable2D::kDensity,
            levelConfig);
    const dgsem::DistributedLoehnerEulerAMRController2D
        velocityMagnitudeIndicator(
            reference, *equation,
            dgsem::EulerAMRIndicatorVariable2D::kVelocityMagnitude,
            levelConfig);
    const dgsem::DistributedLoehnerEulerAMRController2D
        vorticityIndicator(
            reference, *equation,
            dgsem::EulerAMRIndicatorVariable2D::kVorticity,
            levelConfig);
    const auto controller =
        [&densityIndicator, &velocityMagnitudeIndicator,
         &vorticityIndicator, &levelController, &reference, &mpi,
         &config, useAccuracyPreset, useUniformL2Preset](
            const dgsem::DistributedAdaptiveAMRState2D& state,
            double time, std::size_t acceptedSteps) {
          if (useUniformL2Preset) {
            return std::vector<dgsem::AMRDecision>(
                static_cast<std::size_t>(
                    state.directory().numLocalLeaves()),
                dgsem::AMRDecision::kKeep);
          }
          const Eigen::VectorXd densityValues =
              densityIndicator.indicatorValues(state);
          Eigen::VectorXd velocityMagnitudeValues;
          Eigen::VectorXd vorticityValues;
          Eigen::VectorXd values = densityValues;
          if (useAccuracyPreset) {
            const Eigen::MatrixXd velocityMagnitudeNodal =
                velocityMagnitudeIndicator.scalarNodalValues(state);
            const Eigen::MatrixXd vorticityNodal =
                vorticityIndicator.scalarNodalValues(state);
            velocityMagnitudeValues =
                dgsem::computeLoehnerIndicator2D(
                    reference, velocityMagnitudeNodal);
            vorticityValues =
                dgsem::computeLoehnerIndicator2D(
                    reference, vorticityNodal);
            const dgsem::ElementGeometryCache2D& geometry =
                state.localMesh().ownedGeometry();
            for (const dgsem::DistributedLeafRecord2D& leaf :
                 state.directory().localRecords()) {
              const int local = leaf.ownerLocalIndex;
              const double elementWidth =
                  geometry.x.col(local).maxCoeff() -
                  geometry.x.col(local).minCoeff();
              const double elementHeight =
                  geometry.y.col(local).maxCoeff() -
                  geometry.y.col(local).minCoeff();
              const double elementLength =
                  std::max(elementWidth, elementHeight);
              const double velocityGate = std::min(
                  1.0,
                  velocityMagnitudeNodal.col(local).maxCoeff() /
                      kLidSpeed);
              const double vorticityGate = std::min(
                  1.0,
                  vorticityNodal.col(local).maxCoeff() *
                      elementLength / kLidSpeed);
              velocityMagnitudeValues(local) *= velocityGate;
              vorticityValues(local) *= vorticityGate;
            }
            values = values.cwiseMax(velocityMagnitudeValues);
            values = values.cwiseMax(vorticityValues);
          }

          std::vector<dgsem::AMRDecision> decisions(
              static_cast<std::size_t>(
                  state.directory().numLocalLeaves()),
              dgsem::AMRDecision::kKeep);
          const dgsem::ElementGeometryCache2D& geometry =
              state.localMesh().ownedGeometry();
          int localWallConstrained = 0;
          constexpr double boundaryTolerance =
              64.0 * std::numeric_limits<double>::epsilon();
          for (const dgsem::DistributedLeafRecord2D& leaf :
               state.directory().localRecords()) {
            const int local = leaf.ownerLocalIndex;
            dgsem::AMRDecision decision =
                levelController.decision(leaf.cell, values(local));
            if (useAccuracyPreset) {
              const double minimumX =
                  geometry.x.col(local).minCoeff();
              const double maximumX =
                  geometry.x.col(local).maxCoeff();
              const double minimumY =
                  geometry.y.col(local).minCoeff();
              const double maximumY =
                  geometry.y.col(local).maxCoeff();
              const bool touchesPhysicalWall =
                  minimumX <= kDomainMinimum + boundaryTolerance ||
                  maximumX >= kDomainMaximum - boundaryTolerance ||
                  minimumY <= kDomainMinimum + boundaryTolerance ||
                  maximumY >= kDomainMaximum - boundaryTolerance;
              if (touchesPhysicalWall) {
                ++localWallConstrained;
                if (leaf.cell.level() < kAccuracyWallMinimumLevel) {
                  decision = dgsem::AMRDecision::kRefine;
                } else {
                  decision = dgsem::AMRDecision::kKeep;
                }
              }
            }
            decisions[static_cast<std::size_t>(local)] = decision;
          }

          const bool reportController =
              acceptedSteps == 0 ||
              acceptedSteps %
                      static_cast<std::size_t>(
                          config.analysisInterval) ==
                  0;
          if (reportController) {
            int localRefine = 0;
            int localKeep = 0;
            int localCoarsen = 0;
            for (const dgsem::AMRDecision decision : decisions) {
              if (decision == dgsem::AMRDecision::kRefine) {
                ++localRefine;
              } else if (decision == dgsem::AMRDecision::kCoarsen) {
                ++localCoarsen;
              } else {
                ++localKeep;
              }
            }
            const auto globalCount = [&](int local) {
              return static_cast<int>(dgsem::mpiAllReduceSum(
                  static_cast<double>(local), mpi.communicator()));
            };
            const auto globalMaximum =
                [&](const Eigen::VectorXd& localValues) {
                  const double localMaximum =
                      localValues.size() == 0
                          ? 0.0
                          : localValues.maxCoeff();
                  return dgsem::mpiAllReduceMax(
                      localMaximum, mpi.communicator());
                };
            const int globalRefine = globalCount(localRefine);
            const int globalKeep = globalCount(localKeep);
            const int globalCoarsen = globalCount(localCoarsen);
            const int globalWallConstrained =
                globalCount(localWallConstrained);
            const double densityMaximum =
                globalMaximum(densityValues);
            const double velocityMagnitudeMaximum =
                useAccuracyPreset
                    ? globalMaximum(velocityMagnitudeValues)
                    : 0.0;
            const double vorticityMaximum =
                useAccuracyPreset
                    ? globalMaximum(vorticityValues)
                    : 0.0;
            if (mpi.isRoot()) {
              std::cout
                  << std::setprecision(10)
                  << "AMR controller t=" << time
                  << " step=" << acceptedSteps
                  << " raw_refine/keep/coarsen=" << globalRefine
                  << "/" << globalKeep << "/" << globalCoarsen
                  << " wall_constrained=" << globalWallConstrained
                  << " indicator_max_density=" << densityMaximum;
              if (useAccuracyPreset) {
                std::cout
                    << " indicator_max_speed="
                    << velocityMagnitudeMaximum
                    << " indicator_max_vorticity="
                    << vorticityMaximum;
              }
              std::cout << '\n';
            }
          }
          return decisions;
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
      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh.numElements()));
      forest.refineUniformly(kInitialLevel);
      dgsem::AdaptiveField2D initial =
          makeInitialField(forest, reference, *equation);
      return solver.createInitialState(
          std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument(
          "Restart time exceeds --t-end.");
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    CavityDiagnostics latestDiagnostics;
    bool hasLatestDiagnostics = false;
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
          if (!report) {
            return;
          }
          latestDiagnostics = computeDiagnostics(
              *equation, current, mpi.communicator());
          hasLatestDiagnostics = true;
          if (mpi.isRoot()) {
            std::cout
                << std::setprecision(10)
                << "t=" << observation.time
                << " step=" << observation.acceptedSteps
                << " dt=" << observation.stepSize
                << " rhs=" << observation.rhsEvaluations
                << " rejected=" << observation.rejectedAttempts
                << " error=" << observation.errorEstimate
                << " next_dt=" << observation.nextSuggestedStepSize
                << " leaves=" << current.numGlobalLeaves()
                << " mortars=" << current.numGlobalMortars()
                << " revision=" << current.meshRevision()
                << " max_speed=" << latestDiagnostics.maximumSpeed
                << " max_Mach=" << latestDiagnostics.maximumMach
                << '\n';
          }
        };

    const auto wallStart = std::chrono::steady_clock::now();
    const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
        solver.solveNavierStokesWithCfl(
            state, startTime, config.endTime,
            config.hyperbolicCflSafetyCap,
            config.parabolicCflSafetyCap, controller, observer,
            solveStart);
    const double elapsedSeconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wallStart)
            .count();

    if (!hasLatestDiagnostics) {
      latestDiagnostics = computeDiagnostics(
          *equation, state, mpi.communicator());
      hasLatestDiagnostics = true;
    }
    if (!(latestDiagnostics.minimumDensity > 0.0) ||
        !(latestDiagnostics.minimumPressure > 0.0) ||
        !std::isfinite(latestDiagnostics.maximumDensity) ||
        !std::isfinite(latestDiagnostics.maximumPressure) ||
        !std::isfinite(latestDiagnostics.maximumMach)) {
      throw std::runtime_error(
          "Lid-driven-cavity MPI NS-AMR solution is not admissible.");
    }
    constexpr int uniformL2Leaves =
        kRootElementsX * kRootElementsY * 16;
    if (useUniformL2Preset &&
        (state.numGlobalLeaves() != uniformL2Leaves ||
         state.numGlobalMortars() != 0 ||
         statistics.meshChangingAdaptationCycles != 0)) {
      throw std::runtime_error(
          "uniform-l2 preset did not retain its fixed conforming L2 mesh.");
    }
    if (config.requireAmr &&
        statistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error(
          "--require-amr: no mesh-changing AMR cycle ran.");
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
    const std::vector<int> levelCounts =
        globalLevelCounts(state, mpi.communicator());

    if (mpi.isRoot()) {
      const std::string indicatorDescription =
          useUniformL2Preset
              ? "disabled (fixed uniform L2)"
              : (useAccuracyPreset
                     ? "max(Lohner density, amplitude-gated velocity "
                       "magnitude, vorticity)"
                     : "Lohner density");
      const std::string thresholdDescription =
          useUniformL2Preset
              ? "disabled"
              : std::to_string(mediumThreshold) + " / " +
                    std::to_string(maximumThreshold);
      const std::string retainThresholdDescription =
          useUniformL2Preset
              ? "disabled"
              : (useAccuracyPreset
                     ? std::to_string(
                           kAccuracyMediumCoarseningThreshold) +
                           " / " +
                           std::to_string(
                               kAccuracyMaximumCoarseningThreshold)
                     : "same as refinement");
      std::cout
          << "Lid-driven-cavity MPI Navier-Stokes AMR complete\n"
          << "  ranks                 : " << mpi.size() << '\n'
          << "  roots / initial level : " << kRootElementsX << " x "
          << kRootElementsY << " / L" << kInitialLevel << '\n'
          << "  degree / flux / BR1   : P" << kDegree
          << " / Rusanov / enabled\n"
          << "  mu / Pr / Mach        : " << kDynamicViscosity
          << " / " << kPrandtlNumber << " / " << kCavityMach << '\n'
          << "  AMR preset            : "
          << amrPresetName(config.amrPreset) << '\n'
          << "  AMR indicator         : " << indicatorDescription << '\n'
          << "  AMR levels b/m/x      : L" << baseLevel << " / L"
          << mediumLevel << " / L" << maximumLevel << '\n'
          << "  AMR thresholds m/x    : " << thresholdDescription << '\n'
          << "  AMR retain thresholds : "
          << retainThresholdDescription << '\n'
          << "  AMR wall minimum      : "
          << (useUniformL2Preset
                  ? "not applicable"
                  : (useAccuracyPreset ? "L2 (all four walls)"
                                       : "disabled"))
          << '\n'
          << "  AMR coarsening delay  : "
          << (useUniformL2Preset
                  ? std::string("disabled")
                  : std::to_string(amrConfig.coarseningDelay))
          << '\n'
          << "  AMR interval          : "
          << (useUniformL2Preset
                  ? std::string("disabled")
                  : std::to_string(amrConfig.interval))
          << '\n'
          << "  integrator            : RDPK3SpFSAL49 adaptive\n"
          << "  abstol / reltol       : " << kAbsoluteTolerance
          << " / " << kRelativeTolerance << '\n'
          << "  CFL safety caps*      : "
          << config.hyperbolicCflSafetyCap << " / "
          << config.parabolicCflSafetyCap << '\n'
          << "  accepted/rejected/RHS : " << statistics.acceptedSteps
          << " / " << statistics.rejectedSteps << " / "
          << statistics.rhsEvaluations << '\n'
          << "  FSAL resets           : "
          << statistics.adaptiveFsalResets << '\n'
          << "  last error / next dt  : "
          << statistics.lastErrorEstimate << " / "
          << statistics.nextSuggestedStepSize << '\n'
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
          << "  density min/max       : "
          << latestDiagnostics.minimumDensity << " / "
          << latestDiagnostics.maximumDensity << '\n'
          << "  pressure min/max      : "
          << latestDiagnostics.minimumPressure << " / "
          << latestDiagnostics.maximumPressure << '\n'
          << "  max speed / Mach      : "
          << latestDiagnostics.maximumSpeed << " / "
          << latestDiagnostics.maximumMach << '\n'
          << "  segment drift         : "
          << conservationDrift.transpose() << '\n'
          << "  level counts          :";
      for (std::size_t level = 0; level < levelCounts.size(); ++level) {
        std::cout << " L" << level << "=" << levelCounts[level];
      }
      std::cout
          << '\n'
          << "  output directory      : "
          << (config.writeOutput
                  ? config.outputDirectory.string()
                  : std::string("disabled"))
          << '\n'
          << "  elapsed seconds       : " << elapsedSeconds << '\n'
          << "  * Repository safety ceilings; absent from the official "
             "Trixi elixir.\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] "
              << error.what() << '\n';
    return 1;
  }
}
