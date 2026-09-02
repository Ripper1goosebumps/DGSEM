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
#include <utility>
#include <vector>

namespace {

constexpr double kDomainMinimum = -2.0;
constexpr double kDomainMaximum = 2.0;
constexpr int kPaperBaseTreeLevel = 2;

struct Configuration {
  int rootNx = 4;
  int rootNy = 4;
  int degree = 4;
  // Trixi starts from tree level 6. A 4 x 4 root mesh already represents
  // tree level 2, hence the equivalent forest level is 6 - 2 = 4.
  int initialLevel = 4;
  int maximumLevel = 5;
  int amrInterval = 25;
  int analysisInterval = 200;
  double timeStep = 1.0e-3;
  double endTime = 1.0;
  double amrMediumThreshold = 3.0e-4;
  double amrMaximumThreshold = 3.0e-3;
  bool writeOutput = true;
  bool requireAmr = false;
  std::filesystem::path outputDirectory =
      "docs/results/2d/scalar/kpp_amr_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
};

struct RunStatistics {
  std::size_t acceptedSteps = 0;
  std::size_t initialAdaptationCycles = 0;
  std::size_t runtimeAdaptationCycles = 0;
  std::size_t controllerEvaluations = 0;
  std::size_t meshChangingCycles = 0;
  std::size_t ownershipChangingCycles = 0;
  std::size_t migratedLeaves = 0;
  std::size_t refinedParents = 0;
  std::size_t coarsenedParents = 0;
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
      << "MPI/AMR KPP problem following Doehring et al. (2026) and the\n"
         "paper-2026-vta Trixi v0.15.8 reproducibility configuration.\n\n"
      << "  --root-nx N --root-ny N      Root mesh (default 4 x 4)\n"
      << "  --degree N                   Polynomial degree (default 4)\n"
      << "  --initial-level N            Initial forest level (default 4)\n"
      << "  --max-level N                Maximum forest level (default 5)\n"
      << "  --amr-interval N             AMR interval (default 25 steps)\n"
      << "  --analysis-interval N        Log interval (default 200 steps)\n"
      << "  --dt X --t-end X             Fixed step/end time (1e-3/1)\n"
      << "  --amr-medium-threshold X     HG medium threshold (3e-4)\n"
      << "  --amr-max-threshold X        HG maximum threshold (3e-3)\n"
      << "  --output-dir PATH            Final rank-sharded CSV directory\n"
      << "  --checkpoint PATH            Write final MPI restart\n"
      << "  --restart PATH               Resume an MPI restart\n"
      << "  --no-output                  Disable final CSV output\n"
      << "  --require-amr                Fail unless a mesh-changing cycle runs\n"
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
    } else if (argument == "--initial-level") {
      config.initialLevel =
          parseInteger(value("--initial-level"), "--initial-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--dt") {
      config.timeStep = parseDouble(value("--dt"), "--dt");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--amr-medium-threshold") {
      config.amrMediumThreshold = parseDouble(
          value("--amr-medium-threshold"),
          "--amr-medium-threshold");
    } else if (argument == "--amr-max-threshold") {
      config.amrMaximumThreshold = parseDouble(
          value("--amr-max-threshold"), "--amr-max-threshold");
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
      config.initialLevel < 0 ||
      config.maximumLevel < config.initialLevel ||
      config.maximumLevel > dgsem::CellId2D::kMaxLevel ||
      config.amrInterval < 1 || config.analysisInterval < 1 ||
      !(config.timeStep > 0.0) || config.endTime < 0.0 ||
      config.amrMediumThreshold < 0.0 ||
      config.amrMaximumThreshold < config.amrMediumThreshold) {
    throw std::invalid_argument("Invalid MPI KPP AMR configuration.");
  }
  return config;
}

double initialCondition(double x, double y) {
  const double pi = std::acos(-1.0);
  return x * x + y * y < 1.0 ? 3.5 * pi : 0.25 * pi;
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(rootMesh, forest, reference,
                                         transfer);
  dgsem::AdaptiveField2D field(1, reference.numNodes(), forest);
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      field.var(0)(node, element) = initialCondition(
          geometry.elements().x(node, element),
          geometry.elements().y(node, element));
    }
  }
  return field;
}

void accumulateAdaptation(
    const dgsem::DistributedAdaptiveAMRCycleResult2D& cycle,
    RunStatistics& statistics) {
  if (cycle.meshChanged) {
    ++statistics.meshChangingCycles;
  }
  if (cycle.ownershipChanged) {
    ++statistics.ownershipChangingCycles;
  }
  statistics.migratedLeaves += cycle.migratedLeaves;
  statistics.refinedParents += cycle.requestedRefinedParents +
                               cycle.balanceRefinedParents;
  statistics.coarsenedParents += cycle.coarsenedParents;
}

std::pair<double, double> globalStateBounds(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  double localMinimum = std::numeric_limits<double>::infinity();
  double localMaximum = -std::numeric_limits<double>::infinity();
  if (!state.localSolution().empty()) {
    localMinimum = state.localSolution().var(0).minCoeff();
    localMaximum = state.localSolution().var(0).maxCoeff();
  }
  return {dgsem::mpiAllReduceMin(localMinimum, communicator),
          dgsem::mpiAllReduceMax(localMaximum, communicator)};
}

void createDirectoryCollectively(const std::filesystem::path& directory,
                                 const dgsem::MPIEnvironment& mpi) {
  if (directory.empty()) {
    throw std::invalid_argument("Output directory must not be empty.");
  }
  if (mpi.isRoot()) {
    std::filesystem::create_directories(directory);
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
}

std::string rankFileName(int rank) {
  std::ostringstream stream;
  stream << "kpp_amr_solution_rank" << std::setw(4)
         << std::setfill('0') << rank << ".csv";
  return stream.str();
}

void writeKppOutput(
    const std::filesystem::path& directory,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::OrthonormalLegendre2D& reference,
    const Eigen::VectorXd& alpha, double time,
    const Configuration& config, const dgsem::MPIEnvironment& mpi) {
  if (alpha.size() != state.directory().numLocalLeaves()) {
    throw std::invalid_argument("KPP output alpha/local-leaf mismatch.");
  }
  createDirectoryCollectively(directory, mpi);

  std::ofstream output(directory / rankFileName(mpi.rank()));
  if (!output) {
    throw std::runtime_error("Could not open KPP MPI rank output.");
  }
  output << std::setprecision(17)
         << "time,mesh_revision,rank,global_leaf_index,owner_local_index,"
            "root_id,morton_path,forest_level,trixi_level,node,x,y,u,alpha\n";
  const dgsem::Field2D& solution = state.localSolution();
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    for (int node = 0; node < solution.numNodesPerElement(); ++node) {
      output << time << ',' << state.meshRevision() << ',' << mpi.rank()
             << ',' << leaf.globalLeafIndex << ',' << leaf.ownerLocalIndex
             << ',' << leaf.cell.rootId() << ',' << leaf.cell.mortonPath()
             << ',' << leaf.cell.level() << ','
             << leaf.cell.level() + kPaperBaseTreeLevel << ',' << node
             << ',' << geometry.x(node, leaf.ownerLocalIndex) << ','
             << geometry.y(node, leaf.ownerLocalIndex) << ','
             << solution.var(0)(node, leaf.ownerLocalIndex) << ','
             << alpha(leaf.ownerLocalIndex) << '\n';
    }
  }
  output.close();
  if (!output) {
    throw std::runtime_error("Failed while writing KPP MPI rank output.");
  }

  const int localLeaves = state.directory().numLocalLeaves();
  std::vector<int> leafCounts(
      mpi.isRoot() ? static_cast<std::size_t>(mpi.size()) : 0, 0);
#if DGSEM_USE_MPI
  MPI_Gather(&localLeaves, 1, MPI_INT,
             mpi.isRoot() ? leafCounts.data() : nullptr, 1, MPI_INT, 0,
             mpi.communicator());
#else
  leafCounts[0] = localLeaves;
#endif
  if (mpi.isRoot()) {
    std::ofstream manifest(directory / "kpp_amr_solution_manifest.csv");
    if (!manifest) {
      throw std::runtime_error("Could not open KPP output manifest.");
    }
    manifest << std::setprecision(17)
             << "format_version,time,mesh_revision,num_ranks,"
                "num_global_leaves,degree,root_nx,root_ny,"
                "max_forest_level,rank,owned_leaves,file\n";
    for (int rank = 0; rank < mpi.size(); ++rank) {
      manifest << 1 << ',' << time << ',' << state.meshRevision() << ','
               << mpi.size() << ',' << state.numGlobalLeaves() << ','
               << reference.degree() << ',' << config.rootNx << ','
               << config.rootNy << ',' << config.maximumLevel << ','
               << rank << ','
               << leafCounts[static_cast<std::size_t>(rank)] << ','
               << rankFileName(rank) << '\n';
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config = parseArguments(argc, argv, mpi.rank());
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const dgsem::CartesianQuadMesh2D rootMesh(
        kDomainMinimum, kDomainMaximum, kDomainMinimum, kDomainMaximum,
        config.rootNx, config.rootNy, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto equation = std::make_shared<dgsem::KPPEquation2D>();
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();

    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        0.6, 0.001, true,
        dgsem::HennemannGassnerVariable2D::kFirstComponent);
    const dgsem::HennemannGassnerShockIndicator2D amrIndicator(
        1.0, 0.0001, false,
        dgsem::HennemannGassnerVariable2D::kFirstComponent);
    auto volumeIntegral =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            shockIndicator,
            std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
                std::make_shared<dgsem::KPPEntropyConservativeFlux2D>()),
            surfaceFlux,
            std::make_shared<dgsem::StandardVolumeIntegral2D>());
    dgsem::AdaptiveDGSpatialOperator2D spatial(
        reference, equation, surfaceFlux, boundary, volumeIntegral);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = 0;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = 1;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(spatial), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK54,
        mpi.communicator());

    const auto controller =
        [&](const dgsem::DistributedAdaptiveAMRState2D& state,
            double time, std::size_t acceptedSteps) {
          (void)time;
          (void)acceptedSteps;
          const Eigen::VectorXd primary =
              amrIndicator.computeAlphaDistributedAdaptive(
                  reference, state.localMesh().connectivity(), *equation,
                  state.localSolution(), state.directory(),
                  state.traceExchange());
          const Eigen::VectorXd secondary =
              shockIndicator.computeAlphaDistributedAdaptive(
                  reference, state.localMesh().connectivity(), *equation,
                  state.localSolution(), state.directory(),
                  state.traceExchange());
          if (primary.size() != state.directory().numLocalLeaves() ||
              secondary.size() != state.directory().numLocalLeaves()) {
            throw std::logic_error("KPP combined AMR indicator size mismatch.");
          }

          std::vector<dgsem::AMRDecision> decisions(
              static_cast<std::size_t>(state.directory().numLocalLeaves()),
              dgsem::AMRDecision::kKeep);
          for (const dgsem::DistributedLeafRecord2D& leaf :
               state.directory().localRecords()) {
            const int local = leaf.ownerLocalIndex;
            const int currentLevel = leaf.cell.level();
            int targetLevel = currentLevel;
            if (primary(local) > config.amrMaximumThreshold) {
              targetLevel = config.maximumLevel;
            } else if (primary(local) > config.amrMediumThreshold) {
              // Trixi's med_level = 0 is a sentinel for the current level.
              targetLevel = currentLevel;
            } else {
              targetLevel = 0;
            }
            if (secondary(local) >= shockIndicator.alphaMax()) {
              targetLevel = config.maximumLevel;
            }
            decisions[static_cast<std::size_t>(local)] =
                currentLevel < targetLevel
                    ? dgsem::AMRDecision::kRefine
                    : (currentLevel > targetLevel
                           ? dgsem::AMRDecision::kCoarsen
                           : dgsem::AMRDecision::kKeep);
          }
          return decisions;
        };

    double time = 0.0;
    double lastStepSize = 0.0;
    std::size_t acceptedSteps = 0;
    bool runInitialAdaptation = true;
    std::vector<std::pair<dgsem::CellId2D, std::size_t>>
        coarseningDelayHistory;
    dgsem::DistributedAdaptiveAMRState2D state = [&]() {
      if (!config.restart.empty()) {
        dgsem::LoadedDistributedAMRRestart2D loaded =
            dgsem::loadDistributedAMRRestart2D(config.restart, solver);
        time = loaded.metadata.time;
        lastStepSize = loaded.metadata.stepSize;
        acceptedSteps = loaded.metadata.acceptedSteps;
        coarseningDelayHistory =
            std::move(loaded.metadata.coarseningDelayHistory);
        runInitialAdaptation = false;
        return std::move(loaded.state);
      }
      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh.numElements()));
      forest.refineUniformly(config.initialLevel);
      dgsem::AdaptiveField2D initial =
          makeInitialField(rootMesh, forest, reference);
      return solver.createInitialState(std::move(forest), initial);
    }();
    if (time > config.endTime) {
      throw std::invalid_argument("Restart time exceeds --t-end.");
    }

    RunStatistics statistics;
    if (runInitialAdaptation) {
      const int maximumInitialCycles =
          std::max(10, config.maximumLevel + 1);
      for (int cycleIndex = 0; cycleIndex < maximumInitialCycles;
           ++cycleIndex) {
        ++statistics.initialAdaptationCycles;
        ++statistics.controllerEvaluations;
        const dgsem::DistributedAdaptiveAMRCycleResult2D cycle =
            solver.adaptSteadyStateOnce(
                state, time, acceptedSteps, controller,
                false, false, coarseningDelayHistory);
        accumulateAdaptation(cycle, statistics);
        if (!cycle.meshChanged && !cycle.ownershipChanged) {
          break;
        }
      }
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    if (mpi.isRoot()) {
      std::cout << "KPP MPI AMR configuration\n"
                << "  ranks/root mesh    : " << mpi.size() << " / "
                << config.rootNx << " x " << config.rootNy << '\n'
                << "  degree             : " << config.degree << '\n'
                << "  forest levels      : 0.." << config.maximumLevel
                << " (Trixi " << kPaperBaseTreeLevel << ".."
                << config.maximumLevel + kPaperBaseTreeLevel << ")\n"
                << "  initial level      : " << config.initialLevel
                << " (Trixi "
                << config.initialLevel + kPaperBaseTreeLevel << ")\n"
                << "  dt / t_end         : " << config.timeStep << " / "
                << config.endTime << '\n'
                << "  initial leaves     : " << state.numGlobalLeaves()
                << " (mortars " << state.numGlobalMortars() << ")\n";
    }

    while (time < config.endTime) {
      const double remaining = config.endTime - time;
      const double stepSize = std::min(config.timeStep, remaining);
      if (!(stepSize > 0.0) || !std::isfinite(stepSize)) {
        throw std::runtime_error("KPP fixed-step loop formed an invalid dt.");
      }
      if (acceptedSteps == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("KPP accepted-step counter overflowed.");
      }
      const std::size_t attemptedStep = acceptedSteps + 1;
      solver.advanceOneStepHyperbolic(state, time, stepSize,
                                      attemptedStep);
      const bool finalStep = stepSize == remaining;
      time = finalStep ? config.endTime : time + stepSize;
      acceptedSteps = attemptedStep;
      lastStepSize = stepSize;
      ++statistics.acceptedSteps;

      bool adapted = false;
      if (!finalStep &&
          acceptedSteps % static_cast<std::size_t>(config.amrInterval) == 0) {
        ++statistics.runtimeAdaptationCycles;
        ++statistics.controllerEvaluations;
        const dgsem::DistributedAdaptiveAMRCycleResult2D cycle =
            solver.adaptSteadyStateOnce(
                state, time, acceptedSteps, controller,
                true, true, coarseningDelayHistory);
        adapted = cycle.meshChanged || cycle.ownershipChanged;
        accumulateAdaptation(cycle, statistics);
      }

      const bool report = finalStep ||
                          acceptedSteps % static_cast<std::size_t>(
                                              config.analysisInterval) == 0;
      if (report) {
        const auto [minimum, maximum] =
            globalStateBounds(state, mpi.communicator());
        if (mpi.isRoot()) {
          std::cout << std::setprecision(8) << "step=" << acceptedSteps
                    << " t=" << time
                    << " leaves=" << state.numGlobalLeaves()
                    << " mortars=" << state.numGlobalMortars()
                    << " level_max=" << state.maximumGlobalLeafLevel()
                    << " u_min=" << minimum << " u_max=" << maximum
                    << " adapted=" << (adapted ? 1 : 0) << '\n';
        }
      }
    }

    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const double massDrift =
        std::abs(finalAnalysis.conservativeIntegrals(0) -
                 initialAnalysis.conservativeIntegrals(0));
    const double initialEntropy =
        0.5 * initialAnalysis.domainMeasure *
        initialAnalysis.l2Norms(0) * initialAnalysis.l2Norms(0);
    const double finalEntropy =
        0.5 * finalAnalysis.domainMeasure *
        finalAnalysis.l2Norms(0) * finalAnalysis.l2Norms(0);

    if (config.requireAmr && statistics.meshChangingCycles == 0) {
      throw std::runtime_error("--require-amr: no mesh-changing cycle ran.");
    }

    if (!config.checkpoint.empty()) {
      if (!config.checkpoint.parent_path().empty()) {
        createDirectoryCollectively(config.checkpoint.parent_path(), mpi);
      }
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = time;
      metadata.stepSize = lastStepSize;
      metadata.acceptedSteps = acceptedSteps;
      metadata.coarseningDelayHistory = coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }

    if (config.writeOutput) {
      const Eigen::VectorXd finalAlpha =
          shockIndicator.computeAlphaDistributedAdaptive(
              reference, state.localMesh().connectivity(), *equation,
              state.localSolution(), state.directory(),
              state.traceExchange());
      writeKppOutput(config.outputDirectory, state, reference, finalAlpha,
                     time, config, mpi);
    }

    if (mpi.isRoot()) {
      std::cout << "KPP MPI AMR complete\n"
                << "  accepted steps     : " << statistics.acceptedSteps
                << " (global " << acceptedSteps - statistics.acceptedSteps
                << " -> " << acceptedSteps << ")\n"
                << "  AMR cycles initial/runtime: "
                << statistics.initialAdaptationCycles << " / "
                << statistics.runtimeAdaptationCycles << '\n'
                << "  AMR changed/ownership: "
                << statistics.meshChangingCycles << " / "
                << statistics.ownershipChangingCycles << '\n'
                << "  refined/coarsened parents: "
                << statistics.refinedParents << " / "
                << statistics.coarsenedParents << '\n'
                << "  migrated leaves    : " << statistics.migratedLeaves
                << '\n'
                << "  final leaves       : " << state.numGlobalLeaves()
                << " (mortars " << state.numGlobalMortars() << ")\n"
                << std::setprecision(12)
                << "  absolute mass drift: " << massDrift << '\n'
                << "  entropy S(tf)-S(t0): "
                << finalEntropy - initialEntropy << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << '\n';
    return 1;
  }
}
