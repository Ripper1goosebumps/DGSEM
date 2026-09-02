#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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

constexpr double kGamma = 1.4;
constexpr double kBlastRadius = 0.2;

struct Configuration {
  int rootNx = 8;
  int rootNy = 8;
  int degree = 3;
  int mediumLevel = 1;
  int maximumLevel = 2;
  int amrInterval = 2;
  int coarseningDelay = 2;
  int analysisInterval = 10;
  double mediumThreshold = 0.04;
  double maximumThreshold = 0.09;
  double mediumCoarseningThreshold = 0.025;
  double maximumCoarseningThreshold = 0.06;
  double cfl = 0.12;
  double endTime = 0.08;
  double densityFloor = 1.0e-10;
  double pressureFloor = 1.0e-10;
  bool writeOutput = true;
  bool requireAmr = false;
  std::filesystem::path outputDirectory =
      "docs/results/2d/euler/weak_blast_wave_amr_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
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

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "MPI Euler weak blast wave with dynamic AMR, HG shock capturing,\n"
         "distributed positivity limiting, load balancing, and restart.\n\n"
      << "  --root-nx N --root-ny N      Root mesh (default 8 x 8)\n"
      << "  --degree N                   Polynomial degree (default 3)\n"
      << "  --medium-level N             Intermediate level (default 1)\n"
      << "  --max-level N                Maximum level (default 2)\n"
      << "  --medium-threshold X         Lohner L1 threshold (default 0.04)\n"
      << "  --max-threshold X            Lohner L2 threshold (default 0.09)\n"
      << "  --amr-interval N             AMR interval (default 2)\n"
      << "  --coarsening-delay K         Consecutive coarsen requests (default 2)\n"
      << "  --cfl X --t-end X            CFL/end time (default 0.12/0.08)\n"
      << "  --analysis-interval N        Root log interval (default 10)\n"
      << "  --output-dir PATH            Final per-rank leaf CSV directory\n"
      << "  --checkpoint PATH            Write a final MPI checkpoint\n"
      << "  --restart PATH               Resume from an MPI checkpoint\n"
      << "  --no-output                  Disable final CSV output\n"
      << "  --require-amr                Fail unless the mesh changes\n"
      << "  --help                       Show this message\n";
}

Configuration parseArguments(int argc, char** argv, int rank) {
  Configuration config;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const char* option) {
      if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(option) +
                                    " requires a value.");
      }
      return std::string(argv[++index]);
    };
    if (argument == "--root-nx") {
      config.rootNx = parseInteger(value("--root-nx"), "--root-nx");
    } else if (argument == "--root-ny") {
      config.rootNy = parseInteger(value("--root-ny"), "--root-ny");
    } else if (argument == "--degree") {
      config.degree = parseInteger(value("--degree"), "--degree");
    } else if (argument == "--medium-level") {
      config.mediumLevel =
          parseInteger(value("--medium-level"), "--medium-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--medium-threshold") {
      config.mediumThreshold =
          parseDouble(value("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold =
          parseDouble(value("--max-threshold"), "--max-threshold");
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
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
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
    } else if (argument == "--help") {
      if (rank == 0) {
        printUsage(argv[0]);
      }
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }
  if (config.rootNx < 1 || config.rootNy < 1 || config.degree < 2 ||
      config.mediumLevel < 0 ||
      config.maximumLevel < config.mediumLevel || config.amrInterval < 1 ||
      config.coarseningDelay < 1 || config.analysisInterval < 1 ||
      config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      !(config.cfl > 0.0) || config.endTime < 0.0) {
    throw std::invalid_argument("Invalid MPI weak-blast configuration.");
  }
  return config;
}

Eigen::Vector4d initialState(const dgsem::EulerEquation2D& equation,
                             double x, double y) {
  const double pressure =
      std::hypot(x, y) <= kBlastRadius ? 3.0 : 1.0;
  return equation.primitiveToConservative(1.1, 0.0, 0.0, pressure);
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(rootMesh, forest, reference,
                                         transfer);
  dgsem::AdaptiveField2D field(4, reference.numNodes(), forest);
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      const Eigen::Vector4d value = initialState(
          equation, geometry.elements().x(node, element),
          geometry.elements().y(node, element));
      for (int variable = 0; variable < 4; ++variable) {
        field.var(variable)(node, element) = value(variable);
      }
    }
  }
  return field;
}

void writeLocalLeafCsv(
    const std::filesystem::path& directory,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::EulerEquation2D& equation,
    const dgsem::OrthonormalLegendre2D& reference, int rank) {
  std::ostringstream name;
  name << "weak_blast_amr_rank_" << std::setw(4) << std::setfill('0')
       << rank << ".csv";
  std::ofstream output(directory / name.str());
  if (!output) {
    throw std::runtime_error("Could not open MPI AMR leaf CSV.");
  }
  output << std::setprecision(17)
         << "rank,root_id,morton_path,level,center_x,center_y,"
            "mean_density,mean_pressure,min_density,max_density\n";
  const Eigen::VectorXd& weights = reference.weights();
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    const int local = leaf.ownerLocalIndex;
    const Eigen::ArrayXd weightedMeasure =
        weights.array() *
        state.localMesh().ownedGeometry().jacobian.col(local).array();
    const double measure = weightedMeasure.sum();
    const double centerX =
        (weightedMeasure *
         state.localMesh().ownedGeometry().x.col(local).array()).sum() /
        measure;
    const double centerY =
        (weightedMeasure *
         state.localMesh().ownedGeometry().y.col(local).array()).sum() /
        measure;
    double meanDensity = 0.0;
    double meanPressure = 0.0;
    double minDensity = std::numeric_limits<double>::infinity();
    double maxDensity = -std::numeric_limits<double>::infinity();
    for (int node = 0; node < state.localSolution().numNodesPerElement();
         ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, local);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      meanDensity += weightedMeasure(node) * density / measure;
      meanPressure += weightedMeasure(node) * pressure / measure;
      minDensity = std::min(minDensity, density);
      maxDensity = std::max(maxDensity, density);
    }
    output << rank << ',' << leaf.cell.rootId() << ','
           << leaf.cell.mortonPath() << ',' << leaf.cell.level() << ','
           << centerX << ',' << centerY << ',' << meanDensity << ','
           << meanPressure << ',' << minDensity << ',' << maxDensity << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config = parseArguments(argc, argv, mpi.rank());
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const dgsem::CartesianQuadMesh2D rootMesh(
        -1.0, 1.0, -1.0, 1.0, config.rootNx, config.rootNy, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    const dgsem::HennemannGassnerShockIndicator2D hgIndicator(
        0.5, 0.001, true,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    auto volumeIntegral =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            hgIndicator,
            std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
                std::make_shared<dgsem::EulerRanochaFlux2D>()),
            surfaceFlux);
    dgsem::AdaptiveDGSpatialOperator2D spatial(
        reference, equation, surfaceFlux, boundary, volumeIntegral);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = 0;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
        config.densityFloor, config.pressureFloor);
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(spatial), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
        mpi.communicator(), positivity);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = 0;
    levelConfig.mediumLevel = config.mediumLevel;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = config.mediumThreshold;
    levelConfig.maximumThreshold = config.maximumThreshold;
    levelConfig.mediumCoarseningThreshold =
        std::min(config.mediumThreshold,
                 config.mediumCoarseningThreshold);
    levelConfig.maximumCoarseningThreshold =
        std::min(config.maximumThreshold,
                 config.maximumCoarseningThreshold);
    const dgsem::DistributedLoehnerEulerAMRController2D amrController(
        reference, *equation,
        dgsem::EulerAMRIndicatorVariable2D::kDensityPressure,
        levelConfig, 0.2);
    const auto controller =
        [&amrController](const dgsem::DistributedAdaptiveAMRState2D& state,
                         double time, std::size_t acceptedSteps) {
          return amrController(state, time, acceptedSteps);
        };

    double startTime = 0.0;
    dgsem::DistributedAdaptiveSolveStart2D solveStart;
    dgsem::DistributedAdaptiveAMRState2D state = [&]() {
      if (!config.restart.empty()) {
        dgsem::LoadedDistributedAMRRestart2D loaded =
            dgsem::loadDistributedAMRRestart2D(config.restart, solver);
        startTime = loaded.metadata.time;
        solveStart = loaded.solveStart();
        return std::move(loaded.state);
      }
      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh.numElements()));
      dgsem::AdaptiveField2D initial = makeInitialField(
          rootMesh, forest, reference, *equation);
      return solver.createInitialState(std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument("Restart time exceeds --t-end.");
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const auto observer =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            const dgsem::DistributedAdaptiveSolveObservation2D& observation) {
          const bool report = observation.initialState ||
                              observation.finalState ||
                              (observation.acceptedSteps > 0 &&
                               observation.acceptedSteps %
                                       static_cast<std::size_t>(
                                           config.analysisInterval) ==
                                   0);
          if (report && mpi.isRoot()) {
            std::cout << std::setprecision(8) << "t=" << observation.time
                      << " step=" << observation.acceptedSteps
                      << " leaves=" << current.numGlobalLeaves()
                      << " mortars=" << current.numGlobalMortars()
                      << " revision=" << current.meshRevision() << '\n';
          }
        };
    const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
        solver.solveHyperbolicWithCfl(
            state, startTime, config.endTime, config.cfl, controller,
            observer, solveStart);
    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const double conservationError =
        (finalAnalysis.conservativeIntegrals -
         initialAnalysis.conservativeIntegrals)
            .cwiseAbs()
            .maxCoeff();
    if (config.requireAmr &&
        statistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error("--require-amr: no mesh-changing cycle ran.");
    }

    if (!config.checkpoint.empty()) {
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = statistics.finalTime;
      metadata.stepSize = statistics.acceptedSteps == 0
                              ? 0.0
                              : statistics.lastAcceptedStepSize;
      metadata.acceptedSteps = statistics.acceptedStepsAtEnd;
      metadata.coarseningDelayHistory =
          statistics.coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }

    if (config.writeOutput) {
      if (mpi.isRoot()) {
        std::filesystem::create_directories(config.outputDirectory);
      }
#if DGSEM_USE_MPI
      MPI_Barrier(mpi.communicator());
#endif
      writeLocalLeafCsv(config.outputDirectory, state, *equation,
                        reference, mpi.rank());
    }
    if (mpi.isRoot()) {
      std::cout << "MPI Euler weak blast AMR complete\n"
                << "  ranks              : " << mpi.size() << '\n'
                << "  accepted steps     : " << statistics.acceptedSteps
                << " (global " << statistics.acceptedStepsAtStart << " -> "
                << statistics.acceptedStepsAtEnd << ")\n"
                << "  AMR cycles/changed : "
                << statistics.controllerEvaluations << " / "
                << statistics.meshChangingAdaptationCycles << '\n'
                << "  migrated leaves    : "
                << statistics.totalMigratedLeaves << '\n'
                << "  final leaves       : " << state.numGlobalLeaves()
                << " (mortars " << state.numGlobalMortars()
                << ")\n"
                << "  max conservation drift: " << std::setprecision(12)
                << conservationError << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << '\n';
    return 1;
  }
}
