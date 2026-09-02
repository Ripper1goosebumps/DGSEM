#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr double kTolerance = 3.0e-11;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireNear(double actual, double expected, double tolerance,
                 const char* message) {
  if (std::abs(actual - expected) > tolerance) {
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

std::pair<double, double> rootCoordinates(const dgsem::CellId2D& cell,
                                          double r, double s) {
  const dgsem::CellLogicalLocation2D location =
      dgsem::logicalLocation2D(cell);
  const double inverseCells = std::ldexp(1.0, -cell.level());
  const double centerR =
      -1.0 + (2.0 * static_cast<double>(location.x) + 1.0) * inverseCells;
  const double centerS =
      -1.0 + (2.0 * static_cast<double>(location.y) + 1.0) * inverseCells;
  return {centerR + inverseCells * r, centerS + inverseCells * s};
}

double exactSolution(double rootR, double rootS) {
  return 1.2 + 0.15 * rootR - 0.08 * rootS + 0.04 * rootR * rootS;
}

dgsem::AdaptiveField2D polynomialField(
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::QuadForest2D& forest) {
  dgsem::AdaptiveField2D field(1, reference.numNodes(), forest);
  for (int element = 0; element < field.numElements(); ++element) {
    const dgsem::CellId2D& cell = field.layout().cell(element);
    for (int node = 0; node < reference.numNodes(); ++node) {
      const auto coordinates = rootCoordinates(
          cell, reference.rNodes()(node), reference.sNodes()(node));
      field.var(0)(node, element) =
          exactSolution(coordinates.first, coordinates.second);
    }
  }
  return field;
}

double integrateSolution(const dgsem::AdaptiveAMRState2D& state,
                         const dgsem::OrthonormalLegendre2D& reference) {
  double integral = 0.0;
  for (int element = 0; element < state.solution().numElements(); ++element) {
    integral +=
        (reference.weights().array() *
         state.geometry().elements().jacobian.col(element).array() *
         state.solution().var(0).col(element).array())
            .sum();
  }
  return integral;
}

void requireExactSolution(const dgsem::AdaptiveAMRState2D& state,
                          const dgsem::OrthonormalLegendre2D& reference,
                          const char* message) {
  for (int element = 0; element < state.solution().numElements(); ++element) {
    const dgsem::CellId2D& cell = state.solution().layout().cell(element);
    for (int node = 0; node < reference.numNodes(); ++node) {
      const auto coordinates = rootCoordinates(
          cell, reference.rNodes()(node), reference.sNodes()(node));
      requireNear(state.solution().var(0)(node, element),
                  exactSolution(coordinates.first, coordinates.second),
                  kTolerance, message);
    }
  }
}

std::vector<dgsem::AMRDecision> decisionsFor(
    const dgsem::AdaptiveAMRState2D& state,
    const std::vector<std::pair<dgsem::CellId2D, dgsem::AMRDecision>>&
        selected) {
  std::vector<dgsem::AMRDecision> decisions(
      static_cast<std::size_t>(state.solution().numElements()),
      dgsem::AMRDecision::kKeep);
  for (const auto& cellDecision : selected) {
    decisions[static_cast<std::size_t>(
        state.solution().elementIndex(cellDecision.first))] =
        cellDecision.second;
  }
  return decisions;
}

dgsem::AMRConfig2D testConfig() {
  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 3;
  config.interval = 1;
  return config;
}

void testRefineCoarsenAndModes() {
  const dgsem::OrthonormalLegendre2D reference(4);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference);
  const dgsem::AMRTransaction2D transaction(rootMesh, reference,
                                             testConfig());
  dgsem::QuadForest2D rootForest(1);
  const dgsem::CellId2D root = dgsem::CellId2D::root(0);
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      rootForest, polynomialField(reference, rootForest), 10);
  const double initialIntegral = integrateSolution(state, reference);

  const dgsem::AMRStepResult2D refined = transaction.adapt(
      state, decisionsFor(state, {{root, dgsem::AMRDecision::kRefine}}));
  require(refined.meshChanged() && refined.meshRevisionBefore == 10 &&
              refined.meshRevisionAfter == 11 &&
              refined.statistics.oldLeafCount == 1 &&
              refined.statistics.newLeafCount == 4 &&
              refined.statistics.requestedRefinedParentCount == 1 &&
              refined.statistics.balanceRefinedParentCount == 0 &&
              refined.requestedRefinedParents ==
                  std::vector<dgsem::CellId2D>{root} &&
              refined.balanceRefinedParents.empty() &&
              refined.requestedCoarsenedLeaves.empty(),
          "AMR refinement transaction statistics are inconsistent.");
  require(state.meshRevision() == 11 && state.forest().numLeaves() == 4 &&
              state.connectivity().numCoveredLeafFaces() == 16,
          "AMR refinement must publish a self-consistent new snapshot.");
  requireNear(integrateSolution(state, reference), initialIntegral,
              kTolerance,
              "AMR refinement transaction must conserve the physical integral.");
  requireExactSolution(state, reference,
                       "AMR refinement must preserve a resolvable polynomial.");

  const std::array<dgsem::CellId2D, 4> levelOne =
      state.forest().children(root);
  const dgsem::AMRStepResult2D incomplete = transaction.adapt(
      state,
      decisionsFor(state,
                   {{levelOne[0], dgsem::AMRDecision::kCoarsen},
                    {levelOne[1], dgsem::AMRDecision::kCoarsen},
                    {levelOne[2], dgsem::AMRDecision::kCoarsen}}));
  require(!incomplete.meshChanged() && state.meshRevision() == 11 &&
              incomplete.statistics.requestedCoarsenedLeafCount == 3 &&
              incomplete.statistics.candidateCoarsenedParentCount == 0 &&
              incomplete.requestedCoarsenedLeaves ==
                  std::vector<dgsem::CellId2D>(levelOne.begin(),
                                                levelOne.begin() + 3) &&
              incomplete.candidateCoarsenedParents.empty(),
          "AMR must not coarsen an incompletely marked sibling family.");

  std::vector<std::pair<dgsem::CellId2D, dgsem::AMRDecision>> allCoarsen;
  for (const dgsem::CellId2D& child : levelOne) {
    allCoarsen.emplace_back(child, dgsem::AMRDecision::kCoarsen);
  }
  const dgsem::AMRStepResult2D refineOnly = transaction.adapt(
      state, decisionsFor(state, allCoarsen),
      dgsem::AMRExecutionMode2D::kRefineOnly);
  require(!refineOnly.meshChanged() && state.meshRevision() == 11,
          "Refine-only AMR mode must ignore coarsening decisions.");

  const dgsem::AMRStepResult2D coarsened =
      transaction.adapt(state, decisionsFor(state, allCoarsen));
  require(coarsened.meshChanged() &&
              coarsened.statistics.requestedCoarsenedLeafCount == 4 &&
              coarsened.statistics.candidateCoarsenedParentCount == 1 &&
              coarsened.statistics.coarsenedParentCount == 1 &&
              coarsened.statistics.skippedCoarsenedParentCount == 0 &&
              coarsened.statistics.newLeafCount == 1 &&
              coarsened.requestedCoarsenedLeaves ==
                  std::vector<dgsem::CellId2D>(levelOne.begin(),
                                                levelOne.end()) &&
              coarsened.candidateCoarsenedParents ==
                  std::vector<dgsem::CellId2D>{root} &&
              coarsened.coarsenedParents ==
                  std::vector<dgsem::CellId2D>{root} &&
              coarsened.skippedCoarsenedParents.empty() &&
              state.meshRevision() == 12 && state.forest().isLeaf(root),
          "A completely marked sibling family must coarsen transactionally.");
  requireNear(integrateSolution(state, reference), initialIntegral,
              kTolerance,
              "AMR coarsening transaction must conserve the physical integral.");
  requireExactSolution(state, reference,
                       "AMR coarsening must preserve a resolvable polynomial.");

  const dgsem::AMRStepResult2D coarsenOnly = transaction.adapt(
      state, decisionsFor(state, {{root, dgsem::AMRDecision::kRefine}}),
      dgsem::AMRExecutionMode2D::kCoarsenOnly);
  require(!coarsenOnly.meshChanged() && state.meshRevision() == 12,
          "Coarsen-only AMR mode must ignore refinement decisions.");
}

void testBalanceRefinementAndMixedTransaction() {
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference);
  const dgsem::AMRTransaction2D transaction(rootMesh, reference,
                                             testConfig());
  const dgsem::CellId2D root = dgsem::CellId2D::root(0);

  dgsem::QuadForest2D forest(1);
  forest.refineUniformly(1);
  const dgsem::CellId2D lowerLeft =
      root.child(dgsem::QuadChild2D::kLowerLeft);
  forest.refineUnbalanced(lowerLeft, 3);
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      forest, polynomialField(reference, forest));
  const dgsem::CellId2D balanceTrigger =
      lowerLeft.child(dgsem::QuadChild2D::kUpperRight);
  const dgsem::AMRStepResult2D balanced = transaction.adapt(
      state,
      decisionsFor(state,
                   {{balanceTrigger, dgsem::AMRDecision::kRefine}}));
  require(balanced.statistics.requestedRefinedParentCount == 1 &&
              balanced.statistics.balanceRefinedParentCount == 2 &&
              balanced.statistics.oldLeafCount == 7 &&
              balanced.statistics.newLeafCount == 16,
          "AMR transaction must publish all 2:1 balance refinements.");
  require(state.connectivity().numCoveredLeafFaces() ==
              4 * state.forest().numLeaves(),
          "Balanced AMR transaction connectivity must cover every leaf face.");

  dgsem::QuadForest2D mixedForest(1);
  mixedForest.refineUniformly(1);
  const dgsem::CellId2D upperRight =
      root.child(dgsem::QuadChild2D::kUpperRight);
  mixedForest.refineUnbalanced({lowerLeft, upperRight}, 3);
  dgsem::AdaptiveAMRState2D mixedState = transaction.createInitialState(
      mixedForest, polynomialField(reference, mixedForest), 4);
  const double mixedIntegral = integrateSolution(mixedState, reference);

  std::vector<std::pair<dgsem::CellId2D, dgsem::AMRDecision>> mixedDecisions;
  for (const dgsem::CellId2D& child : mixedForest.children(lowerLeft)) {
    mixedDecisions.emplace_back(child, dgsem::AMRDecision::kCoarsen);
  }
  mixedDecisions.emplace_back(
      upperRight.child(dgsem::QuadChild2D::kUpperRight),
      dgsem::AMRDecision::kRefine);
  const dgsem::AMRStepResult2D mixed = transaction.adapt(
      mixedState, decisionsFor(mixedState, mixedDecisions));
  require(mixed.meshChanged() &&
              mixed.statistics.requestedRefinedParentCount == 1 &&
              mixed.statistics.coarsenedParentCount == 1 &&
              mixed.statistics.oldLeafCount == 10 &&
              mixed.statistics.newLeafCount == 10 &&
              mixedState.meshRevision() == 5 &&
              mixedState.forest().isLeaf(lowerLeft) &&
              mixedState.forest().hasChildren(upperRight),
          "AMR transaction must support refinement and coarsening in one pass.");
  requireNear(integrateSolution(mixedState, reference), mixedIntegral,
              kTolerance,
              "A mixed AMR transaction must conserve the physical integral.");

  dgsem::QuadForest2D constrainedForest(1);
  constrainedForest.refineUniformly(1);
  const dgsem::CellId2D lowerRight =
      root.child(dgsem::QuadChild2D::kLowerRight);
  constrainedForest.refineUnbalanced(
      {lowerLeft, lowerRight, upperRight}, 3);
  const dgsem::CellId2D lowerRightUpperLeft =
      lowerRight.child(dgsem::QuadChild2D::kUpperLeft);
  constrainedForest.refineUnbalanced(lowerRightUpperLeft, 3);
  dgsem::AdaptiveAMRState2D constrainedState =
      transaction.createInitialState(
          constrainedForest, polynomialField(reference, constrainedForest),
          9);
  std::vector<std::pair<dgsem::CellId2D, dgsem::AMRDecision>>
      constrainedCoarsening;
  for (const dgsem::CellId2D& child :
       constrainedForest.children(lowerLeft)) {
    constrainedCoarsening.emplace_back(child,
                                       dgsem::AMRDecision::kCoarsen);
  }
  const dgsem::AMRStepResult2D constrained = transaction.adapt(
      constrainedState,
      decisionsFor(constrainedState, constrainedCoarsening));
  require(!constrained.meshChanged() &&
              constrained.statistics.candidateCoarsenedParentCount == 1 &&
              constrained.statistics.coarsenedParentCount == 0 &&
              constrained.statistics.skippedCoarsenedParentCount == 1 &&
              constrainedState.meshRevision() == 9 &&
              constrainedState.forest().hasChildren(lowerLeft),
          "AMR transaction must skip coarsening that would violate 2:1 "
          "balance.");
}

void testLevelBoundsAndRollback() {
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference);
  dgsem::AMRConfig2D boundedConfig = testConfig();
  boundedConfig.maxLevel = 1;
  const dgsem::AMRTransaction2D boundedTransaction(
      rootMesh, reference, boundedConfig);
  dgsem::QuadForest2D levelOneForest(1);
  levelOneForest.refineUniformly(1);
  dgsem::AdaptiveAMRState2D boundedState =
      boundedTransaction.createInitialState(
          levelOneForest, polynomialField(reference, levelOneForest), 7);
  std::vector<dgsem::AMRDecision> refineAll(
      static_cast<std::size_t>(boundedState.solution().numElements()),
      dgsem::AMRDecision::kRefine);
  const dgsem::AMRStepResult2D bounded =
      boundedTransaction.adapt(boundedState, refineAll);
  require(!bounded.meshChanged() && boundedState.meshRevision() == 7 &&
              boundedState.forest().numLeaves() == 4,
          "AMR transaction must ignore refinement at configured maxLevel.");

  dgsem::AMRConfig2D minimumConfig = testConfig();
  minimumConfig.minLevel = 1;
  const dgsem::AMRTransaction2D minimumTransaction(
      rootMesh, reference, minimumConfig);
  dgsem::AdaptiveAMRState2D minimumState =
      minimumTransaction.createInitialState(
          levelOneForest, polynomialField(reference, levelOneForest), 8);
  std::vector<dgsem::AMRDecision> coarsenAll(
      static_cast<std::size_t>(minimumState.solution().numElements()),
      dgsem::AMRDecision::kCoarsen);
  const dgsem::AMRStepResult2D minimum =
      minimumTransaction.adapt(minimumState, coarsenAll);
  require(!minimum.meshChanged() && minimumState.meshRevision() == 8 &&
              minimumState.forest().numLeaves() == 4 &&
              minimum.statistics.candidateCoarsenedParentCount == 0,
          "AMR transaction must ignore coarsening below configured minLevel.");

  const dgsem::AMRTransaction2D transaction(rootMesh, reference,
                                             testConfig());
  dgsem::QuadForest2D rootForest(1);
  const dgsem::CellId2D root = dgsem::CellId2D::root(0);
  dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
      rootForest, polynomialField(reference, rootForest),
      std::numeric_limits<std::uint64_t>::max());
  const double integralBefore = integrateSolution(state, reference);

  requireThrows<std::invalid_argument>(
      [&transaction, &state] {
        transaction.adapt(state, std::vector<dgsem::AMRDecision>{});
      },
      "AMR transaction must reject a decision/layout size mismatch.");
  require(state.meshRevision() ==
              std::numeric_limits<std::uint64_t>::max() &&
              state.forest().numLeaves() == 1,
          "Rejected AMR decisions must leave the snapshot unchanged.");

  requireThrows<std::invalid_argument>(
      [&transaction, &state] {
        transaction.adapt(
            state, {static_cast<dgsem::AMRDecision>(17)});
      },
      "AMR transaction must reject invalid decision enum values.");
  requireThrows<std::invalid_argument>(
      [&transaction, &state] {
        transaction.adapt(
            state, {dgsem::AMRDecision::kKeep},
            static_cast<dgsem::AMRExecutionMode2D>(17));
      },
      "AMR transaction must reject invalid execution mode enum values.");
  requireThrows<std::overflow_error>(
      [&transaction, &state, &root] {
        transaction.adapt(
            state,
            decisionsFor(state,
                         {{root, dgsem::AMRDecision::kRefine}}));
      },
      "AMR transaction must diagnose mesh revision overflow.");
  require(state.meshRevision() ==
              std::numeric_limits<std::uint64_t>::max() &&
              state.forest().numLeaves() == 1 && state.forest().isLeaf(root),
          "A failed staged AMR transaction must not publish its forest.");
  requireNear(integrateSolution(state, reference), integralBefore,
              kTolerance,
              "A failed staged AMR transaction must not change its solution.");
}

}  // namespace

int main() {
  testRefineCoarsenAndModes();
  testBalanceRefinementAndMixedTransaction();
  testLevelBoundsAndRollback();
  return 0;
}
