#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"

#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace dgsem {

struct AdaptiveAMRState2D::Storage {
  Storage(QuadForest2D forestIn, AdaptiveField2D solutionIn,
          AdaptiveLeafGeometry2D geometryIn,
          QuadForestConnectivity2D connectivityIn,
          std::uint64_t meshRevisionIn)
      : forest(std::move(forestIn)),
        solution(std::move(solutionIn)),
        geometry(std::move(geometryIn)),
        connectivity(std::move(connectivityIn)),
        meshRevision(meshRevisionIn) {}

  QuadForest2D forest;
  AdaptiveField2D solution;
  AdaptiveLeafGeometry2D geometry;
  QuadForestConnectivity2D connectivity;
  std::uint64_t meshRevision = 0;
};

AdaptiveAMRState2D::AdaptiveAMRState2D(
    std::unique_ptr<Storage> storage) noexcept
    : storage_(std::move(storage)) {}

AdaptiveAMRState2D::~AdaptiveAMRState2D() = default;
AdaptiveAMRState2D::AdaptiveAMRState2D(AdaptiveAMRState2D&&) noexcept =
    default;
AdaptiveAMRState2D& AdaptiveAMRState2D::operator=(
    AdaptiveAMRState2D&&) noexcept = default;

const QuadForest2D& AdaptiveAMRState2D::forest() const noexcept {
  return storage_->forest;
}

AdaptiveField2D& AdaptiveAMRState2D::solution() noexcept {
  return storage_->solution;
}

const AdaptiveField2D& AdaptiveAMRState2D::solution() const noexcept {
  return storage_->solution;
}

const AdaptiveLeafGeometry2D& AdaptiveAMRState2D::geometry() const noexcept {
  return storage_->geometry;
}

const QuadForestConnectivity2D&
AdaptiveAMRState2D::connectivity() const noexcept {
  return storage_->connectivity;
}

std::uint64_t AdaptiveAMRState2D::meshRevision() const noexcept {
  return storage_->meshRevision;
}

AMRTransaction2D::AMRTransaction2D(
    const Mesh2D& rootMesh, const OrthonormalLegendre2D& reference,
    AMRConfig2D config)
    : rootMesh_(&rootMesh),
      reference_(&reference),
      config_(config),
      transfer_(reference),
      connectivityBuilder_(rootMesh.topology()) {
  config_.validate();
  if (rootMesh.numElements() <= 0 ||
      static_cast<std::size_t>(rootMesh.numElements()) !=
          connectivityBuilder_.numRoots()) {
    throw std::invalid_argument(
        "AMR transaction requires a nonempty, self-consistent root mesh.");
  }
  if (rootMesh.numNodesPerElement() != reference.numNodes()) {
    throw std::invalid_argument(
        "AMR transaction root mesh/reference node count mismatch.");
  }
}

AdaptiveAMRState2D AMRTransaction2D::createInitialState(
    QuadForest2D forest, AdaptiveField2D solution,
    std::uint64_t meshRevision) const {
  forest.validate();
  if (forest.numRoots() != connectivityBuilder_.numRoots()) {
    throw std::invalid_argument(
        "Initial AMR forest/root mesh element count mismatch.");
  }
  if (forest.maximumLeafLevel() > config_.maxLevel) {
    throw std::out_of_range(
        "Initial AMR forest contains a leaf above configured maxLevel.");
  }
  solution.validateForest(forest);
  if (solution.numNodesPerElement() != reference_->numNodes()) {
    throw std::invalid_argument(
        "Initial AMR solution/reference node count mismatch.");
  }

  AdaptiveLeafGeometry2D geometry = buildAdaptiveLeafGeometry2D(
      *rootMesh_, forest, *reference_, transfer_);
  QuadForestConnectivity2D connectivity =
      connectivityBuilder_.build(forest);
  AdaptiveAMRState2D state(std::make_unique<AdaptiveAMRState2D::Storage>(
      std::move(forest), std::move(solution), std::move(geometry),
      std::move(connectivity), meshRevision));
  validateState(state);
  return state;
}

void AMRTransaction2D::validateState(
    const AdaptiveAMRState2D& state) const {
  if (!state.storage_) {
    throw std::invalid_argument("AMR transaction state has been moved from.");
  }

  const QuadForest2D& forest = state.storage_->forest;
  forest.validate();
  if (forest.numRoots() != connectivityBuilder_.numRoots()) {
    throw std::invalid_argument(
        "AMR state forest/root mesh element count mismatch.");
  }
  if (forest.maximumLeafLevel() > config_.maxLevel) {
    throw std::out_of_range(
        "AMR state contains a leaf above configured maxLevel.");
  }
  state.storage_->solution.validateForest(forest);
  state.storage_->geometry.validateForest(forest);
  if (state.storage_->solution.numNodesPerElement() !=
          reference_->numNodes() ||
      state.storage_->geometry.elements().jacobian.rows() !=
          reference_->numNodes()) {
    throw std::invalid_argument(
        "AMR state nodal data/reference node count mismatch.");
  }
  if (state.storage_->connectivity.numCoveredLeafFaces() !=
      4 * forest.numLeaves()) {
    throw std::invalid_argument(
        "AMR state connectivity does not cover every leaf face.");
  }
  if (!connectivityBuilder_.isTwoToOneBalanced(forest)) {
    throw std::invalid_argument(
        "AMR transaction requires a face-wise 2:1-balanced state.");
  }
}

AMRStepResult2D AMRTransaction2D::adapt(
    AdaptiveAMRState2D& state,
    const std::vector<AMRDecision>& decisions,
    AMRExecutionMode2D mode,
    const AMRTransferPostprocessor2D& postprocessor) const {
  validateState(state);
  if (!isValidAMRExecutionMode(mode)) {
    throw std::invalid_argument("AMR transaction execution mode is invalid.");
  }

  const AdaptiveLeafLayout2D& oldLayout = state.solution().layout();
  if (decisions.size() != oldLayout.leafCells().size()) {
    throw std::invalid_argument(
        "AMR decisions must contain exactly one value per current leaf.");
  }

  AMRStepResult2D result;
  result.meshRevisionBefore = state.meshRevision();
  result.meshRevisionAfter = state.meshRevision();
  result.statistics.oldLeafCount = state.forest().numLeaves();
  result.statistics.newLeafCount = state.forest().numLeaves();

  std::vector<CellId2D> requestedRefinement;
  std::set<CellId2D> requestedCoarsening;
  requestedRefinement.reserve(decisions.size());
  for (std::size_t element = 0; element < decisions.size(); ++element) {
    const AMRDecision decision = decisions[element];
    if (!isValidAMRDecision(decision)) {
      throw std::invalid_argument(
          "AMR transaction received an invalid controller decision.");
    }

    const CellId2D& leaf = oldLayout.leafCells()[element];
    if (allowsRefinement(mode) && requestsRefinement(decision) &&
        leaf.level() < config_.maxLevel) {
      requestedRefinement.push_back(leaf);
    }
    if (allowsCoarsening(mode) && requestsCoarsening(decision)) {
      requestedCoarsening.insert(leaf);
    }
  }
  result.statistics.requestedCoarsenedLeafCount =
      requestedCoarsening.size();
  result.requestedCoarsenedLeaves.assign(requestedCoarsening.begin(),
                                         requestedCoarsening.end());

  QuadForest2D stagedForest = state.forest();
  std::vector<CellId2D> refinedParents;
  if (!requestedRefinement.empty()) {
    const BalancedRefinementResult2D refinement =
        connectivityBuilder_.refineBalanced(
            stagedForest, requestedRefinement, config_.maxLevel);
    result.statistics.requestedRefinedParentCount =
        refinement.requestedRefinedParents.size();
    result.statistics.balanceRefinedParentCount =
        refinement.balanceRefinedParents.size();
    result.requestedRefinedParents = refinement.requestedRefinedParents;
    result.balanceRefinedParents = refinement.balanceRefinedParents;
    refinedParents = refinement.requestedRefinedParents;
    refinedParents.insert(refinedParents.end(),
                          refinement.balanceRefinedParents.begin(),
                          refinement.balanceRefinedParents.end());
  }

  std::map<CellId2D, std::size_t> markedChildrenByParent;
  for (const CellId2D& markedLeaf : requestedCoarsening) {
    if (markedLeaf.isRoot()) {
      continue;
    }
    const CellId2D parent = markedLeaf.parent().value();
    if (parent.level() < config_.minLevel ||
        !stagedForest.contains(markedLeaf) ||
        !stagedForest.isLeaf(markedLeaf)) {
      continue;
    }
    ++markedChildrenByParent[parent];
  }

  std::vector<CellId2D> candidateParents;
  candidateParents.reserve(markedChildrenByParent.size());
  for (const auto& parentCount : markedChildrenByParent) {
    if (parentCount.second == 4 &&
        stagedForest.canCoarsen(parentCount.first, config_.minLevel)) {
      candidateParents.push_back(parentCount.first);
    }
  }
  result.statistics.candidateCoarsenedParentCount =
      candidateParents.size();
  result.candidateCoarsenedParents = candidateParents;

  std::vector<CellId2D> coarsenedParents;
  if (!candidateParents.empty()) {
    const BalancedCoarseningResult2D coarsening =
        connectivityBuilder_.coarsenBalanced(
            stagedForest, candidateParents, config_.minLevel);
    result.statistics.coarsenedParentCount =
        coarsening.coarsenedParents.size();
    result.statistics.skippedCoarsenedParentCount =
        coarsening.skippedParents.size();
    result.coarsenedParents = coarsening.coarsenedParents;
    result.skippedCoarsenedParents = coarsening.skippedParents;
    coarsenedParents = coarsening.coarsenedParents;
  }

  result.statistics.newLeafCount = stagedForest.numLeaves();
  if (!result.meshChanged()) {
    return result;
  }
  if (state.meshRevision() ==
      std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("AMR mesh revision counter would overflow.");
  }

  AdaptiveLeafGeometry2D stagedGeometry = buildAdaptiveLeafGeometry2D(
      *rootMesh_, stagedForest, *reference_, transfer_);
  AdaptiveField2D stagedSolution = transfer_.transferConservative(
      state.solution(), state.geometry(), stagedForest, stagedGeometry);
  QuadForestConnectivity2D stagedConnectivity =
      connectivityBuilder_.build(stagedForest);
  if (postprocessor) {
    const AMRTransferContext2D context{
        state.solution(), state.geometry(), stagedSolution, stagedGeometry,
        stagedConnectivity, refinedParents, coarsenedParents};
    postprocessor(context);
  }
  const std::uint64_t stagedRevision = state.meshRevision() + 1;

  AdaptiveAMRState2D stagedState(
      std::make_unique<AdaptiveAMRState2D::Storage>(
          std::move(stagedForest), std::move(stagedSolution),
          std::move(stagedGeometry), std::move(stagedConnectivity),
          stagedRevision));
  validateState(stagedState);

  state.storage_.swap(stagedState.storage_);
  result.meshRevisionAfter = stagedRevision;
  return result;
}

}  // namespace dgsem
