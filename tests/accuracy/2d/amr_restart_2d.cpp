#include "dgsem/core/2d/amr/amr_restart_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/operators/2d/adaptive_solver_2d.hpp"
#include "dgsem/operators/2d/solver_2d.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename Function>
void requireThrows(Function&& function, const char* message) {
  bool caught = false;
  try {
    function();
  } catch (const Exception&) {
    caught = true;
  }
  require(caught, message);
}

class TemporaryRestartFile final {
 public:
  TemporaryRestartFile() {
    const auto stamp = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    path_ = std::filesystem::temp_directory_path() /
            ("dgsem_amr_restart_2d_" + std::to_string(stamp) + ".bin");
    cleanup();
  }

  ~TemporaryRestartFile() { cleanup(); }

  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  void cleanup() const noexcept {
    std::error_code error;
    std::filesystem::remove(path_, error);
    std::filesystem::remove(path_.string() + ".tmp", error);
  }

  std::filesystem::path path_;
};

dgsem::AMRConfig2D restartConfig() {
  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 3;
  config.interval = 2;
  return config;
}

dgsem::QuadForest2D nonuniformForest() {
  dgsem::QuadForest2D forest(2);
  const dgsem::CellId2D root0 = dgsem::CellId2D::root(0);
  forest.refineUnbalanced(root0, 3);
  forest.refineUnbalanced(
      root0.child(dgsem::QuadChild2D::kLowerLeft), 3);
  return forest;
}

dgsem::AdaptiveField2D restartField(
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::QuadForest2D& forest) {
  dgsem::AdaptiveField2D field(2, reference.numNodes(), forest);
  for (int variable = 0; variable < field.numVars(); ++variable) {
    for (int element = 0; element < field.numElements(); ++element) {
      const dgsem::CellId2D& cell = field.layout().cell(element);
      for (int node = 0; node < field.numNodesPerElement(); ++node) {
        field.var(variable)(node, element) =
            1.0 + 100.0 * static_cast<double>(variable) +
            10.0 * static_cast<double>(cell.rootId()) +
            0.25 * static_cast<double>(cell.level()) +
            0.01 * static_cast<double>(cell.mortonPath()) +
            0.001 * static_cast<double>(node);
      }
    }
  }
  return field;
}

void requireSameSolution(const dgsem::AdaptiveAMRState2D& actual,
                         const dgsem::AdaptiveAMRState2D& expected,
                         const char* message) {
  require(actual.solution().layout() == expected.solution().layout(),
          message);
  require(actual.solution().numVars() == expected.solution().numVars() &&
              actual.solution().numNodesPerElement() ==
                  expected.solution().numNodesPerElement(),
          message);
  for (int variable = 0; variable < actual.solution().numVars(); ++variable) {
    require((actual.solution().var(variable).array() ==
             expected.solution().var(variable).array())
                .all(),
            message);
  }
}

void testNonuniformRestartRoundTripAndOverwrite() {
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::CartesianQuadMesh2D rootMesh(
      -1.0, 2.0, -0.5, 0.75, 2, 1, reference);
  const dgsem::AMRTransaction2D transaction(rootMesh, reference,
                                             restartConfig());
  dgsem::QuadForest2D forest = nonuniformForest();
  dgsem::AdaptiveAMRState2D original = transaction.createInitialState(
      forest, restartField(reference, forest), 17);
  const dgsem::AMRRestartMetadata2D metadata{0.375, 0.0125, 47};
  TemporaryRestartFile file;

  dgsem::writeAMRRestart2D(file.path(), original, metadata);
  dgsem::LoadedAMRRestart2D loaded =
      dgsem::loadAMRRestart2D(file.path(), transaction, 2);
  require(loaded.metadata.time == metadata.time &&
              loaded.metadata.stepSize == metadata.stepSize &&
              loaded.metadata.acceptedSteps == metadata.acceptedSteps,
          "AMR restart metadata round trip failed.");
  require(loaded.state.meshRevision() == 17 &&
              loaded.state.forest().leafCells() ==
                  original.forest().leafCells() &&
              loaded.state.connectivity().numCoveredLeafFaces() ==
                  4 * loaded.state.forest().numLeaves(),
          "AMR restart topology round trip failed.");
  requireSameSolution(loaded.state, original,
                      "AMR restart solution round trip failed.");

  original.solution().var(0).array() += 0.75;
  const dgsem::AMRRestartMetadata2D replacement{0.5, 0.01, 64};
  dgsem::writeAMRRestart2D(file.path(), original, replacement);
  dgsem::LoadedAMRRestart2D overwritten =
      dgsem::loadAMRRestart2D(file.path(), transaction, 2);
  require(overwritten.metadata.time == replacement.time &&
              overwritten.metadata.acceptedSteps ==
                  replacement.acceptedSteps,
          "AMR restart must replace an existing checkpoint.");
  requireSameSolution(overwritten.state, original,
                      "Replacement AMR restart contains stale solution data.");
}

void testRestartCompatibilityChecks() {
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::CartesianQuadMesh2D rootMesh(
      -1.0, 2.0, -0.5, 0.75, 2, 1, reference);
  const dgsem::AMRTransaction2D transaction(rootMesh, reference,
                                             restartConfig());
  dgsem::QuadForest2D forest = nonuniformForest();
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      forest, restartField(reference, forest), 3);
  TemporaryRestartFile file;
  dgsem::writeAMRRestart2D(
      file.path(), state, dgsem::AMRRestartMetadata2D{0.2, 0.01, 11});

  requireThrows<std::runtime_error>(
      [&] { (void)dgsem::loadAMRRestart2D(file.path(), transaction, 3); },
      "AMR restart must reject an equation variable-count mismatch.");

  const dgsem::CartesianQuadMesh2D differentRootMesh(
      -2.0, 2.0, -0.5, 0.75, 2, 1, reference);
  const dgsem::AMRTransaction2D differentTransaction(
      differentRootMesh, reference, restartConfig());
  requireThrows<std::runtime_error>(
      [&] {
        (void)dgsem::loadAMRRestart2D(file.path(), differentTransaction, 2);
      },
      "AMR restart must reject a different root-mesh geometry.");

  requireThrows<std::invalid_argument>(
      [&] {
        dgsem::writeAMRRestart2D(
            file.path(), state,
            dgsem::AMRRestartMetadata2D{
                std::numeric_limits<double>::quiet_NaN(), 0.01, 11});
      },
      "AMR restart must reject non-finite integration metadata.");
}

void testRestartRejectsCorruptionAndTruncation() {
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference);
  const dgsem::AMRTransaction2D transaction(rootMesh, reference,
                                             restartConfig());
  dgsem::QuadForest2D forest(1);
  dgsem::AdaptiveField2D field(1, reference.numNodes(), forest);
  field.var(0).setConstant(1.25);
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      forest, std::move(field));
  TemporaryRestartFile file;

  dgsem::writeAMRRestart2D(
      file.path(), state, dgsem::AMRRestartMetadata2D{0.1, 0.02, 5});
  {
    std::fstream stream(file.path(),
                        std::ios::binary | std::ios::in | std::ios::out);
    require(static_cast<bool>(stream),
            "Could not open restart file for corruption test.");
    const char invalid = 'X';
    stream.write(&invalid, 1);
  }
  requireThrows<std::runtime_error>(
      [&] { (void)dgsem::loadAMRRestart2D(file.path(), transaction, 1); },
      "AMR restart must reject an invalid magic signature.");

  dgsem::writeAMRRestart2D(
      file.path(), state, dgsem::AMRRestartMetadata2D{0.1, 0.02, 5});
  {
    constexpr std::streamoff kFirstSolutionByte = 84 + 13;
    std::fstream stream(file.path(),
                        std::ios::binary | std::ios::in | std::ios::out);
    require(static_cast<bool>(stream),
            "Could not open restart file for fingerprint test.");
    stream.seekg(kFirstSolutionByte);
    char byte = 0;
    stream.read(&byte, 1);
    require(static_cast<bool>(stream),
            "Could not read restart solution byte for fingerprint test.");
    byte = static_cast<char>(static_cast<unsigned char>(byte) ^ 0x01U);
    stream.seekp(kFirstSolutionByte);
    stream.write(&byte, 1);
  }
  requireThrows<std::runtime_error>(
      [&] { (void)dgsem::loadAMRRestart2D(file.path(), transaction, 1); },
      "AMR restart must reject a finite solution-data bit flip.");

  dgsem::writeAMRRestart2D(
      file.path(), state, dgsem::AMRRestartMetadata2D{0.1, 0.02, 5});
  std::filesystem::resize_file(file.path(), 20);
  requireThrows<std::runtime_error>(
      [&] { (void)dgsem::loadAMRRestart2D(file.path(), transaction, 1); },
      "AMR restart must reject a truncated file.");
}

void testRestartedSolveMatchesUninterruptedAMRSchedule() {
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  dgsem::AMRConfig2D amrConfig = restartConfig();
  amrConfig.maxLevel = 1;
  amrConfig.interval = 2;
  amrConfig.adaptInitialCondition = true;
  amrConfig.adaptInitialConditionOnlyRefine = true;
  const dgsem::AMRTransaction2D transaction(rootMesh, reference,
                                             amrConfig);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d::Zero());
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, boundary);
  const dgsem::AdaptiveDGSolver2D solver(
      spatial, std::make_shared<dgsem::AdaptiveRK1Integrator2D>());

  const auto makeInitialState = [&] {
    dgsem::QuadForest2D forest(1);
    dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
    dgsem::AdaptiveAMRState2D state =
        transaction.createInitialState(forest, std::move(empty));
    state.solution() = spatial.sampleScalar(
        state, [](double, double) { return 1.25; });
    return state;
  };
  const auto controller = [](
                              const dgsem::AdaptiveAMRState2D& state,
                              double, std::size_t acceptedSteps) {
    dgsem::AMRDecision decision = dgsem::AMRDecision::kKeep;
    if (acceptedSteps == 2) {
      decision = dgsem::AMRDecision::kRefine;
    } else if (acceptedSteps == 4) {
      decision = dgsem::AMRDecision::kCoarsen;
    }
    return std::vector<dgsem::AMRDecision>(
        static_cast<std::size_t>(state.solution().numElements()),
        decision);
  };

  dgsem::AdaptiveAMRState2D uninterrupted = makeInitialState();
  const dgsem::AdaptiveHyperbolicSolveStatistics2D uninterruptedStats =
      solver.solveHyperbolic(uninterrupted, 0.0, 0.06, 0.01,
                             &transaction, controller);

  dgsem::AdaptiveAMRState2D firstSegment = makeInitialState();
  const dgsem::AdaptiveHyperbolicSolveStatistics2D firstStats =
      solver.solveHyperbolic(firstSegment, 0.0, 0.03, 0.01,
                             &transaction, controller);
  TemporaryRestartFile file;
  dgsem::writeAMRRestart2D(
      file.path(), firstSegment,
      dgsem::AMRRestartMetadata2D{firstStats.finalTime, 0.01,
                                  firstStats.acceptedStepsAtEnd});
  dgsem::LoadedAMRRestart2D loaded =
      dgsem::loadAMRRestart2D(file.path(), transaction, 1);
  const dgsem::AdaptiveHyperbolicSolveStart2D restartStart{
      loaded.metadata.acceptedSteps, false};
  const dgsem::AdaptiveHyperbolicSolveStatistics2D restartedStats =
      solver.solveHyperbolic(
          loaded.state, loaded.metadata.time, 0.06, 0.01,
          &transaction, controller,
          dgsem::AdaptiveHyperbolicSolveCallbacks2D{}, restartStart);

  require(uninterruptedStats.acceptedSteps == 6 &&
              uninterruptedStats.acceptedStepsAtStart == 0 &&
              uninterruptedStats.acceptedStepsAtEnd == 6 &&
              uninterruptedStats.initialAdaptationCycles == 1 &&
              firstStats.acceptedSteps == 3 &&
              firstStats.acceptedStepsAtEnd == 3 &&
              restartedStats.acceptedSteps == 3 &&
              restartedStats.acceptedStepsAtStart == 3 &&
              restartedStats.acceptedStepsAtEnd == 6 &&
              restartedStats.initialAdaptationCycles == 0 &&
              restartedStats.runtimeAdaptationCycles == 1,
          "Restarted solver progress or AMR schedule mismatch.");
  require(loaded.state.meshRevision() == uninterrupted.meshRevision() &&
              loaded.state.forest().leafCells() ==
                  uninterrupted.forest().leafCells(),
          "Restarted solve must publish the uninterrupted final topology.");
  requireSameSolution(
      loaded.state, uninterrupted,
      "Restarted solve must match the uninterrupted DG solution exactly.");
}

}  // namespace

int main() {
  testNonuniformRestartRoundTripAndOverwrite();
  testRestartCompatibilityChecks();
  testRestartRejectsCorruptionAndTruncation();
  testRestartedSolveMatchesUninterruptedAMRSchedule();
  return 0;
}
