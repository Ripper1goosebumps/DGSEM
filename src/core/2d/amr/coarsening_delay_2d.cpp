#include "dgsem/core/2d/amr/coarsening_delay_2d.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace dgsem {

ConsecutiveAMRCoarseningDelay2D::ConsecutiveAMRCoarseningDelay2D(
    std::size_t requiredConsecutiveRequests)
    : requiredConsecutiveRequests_(requiredConsecutiveRequests) {
  if (requiredConsecutiveRequests_ == 0) {
    throw std::invalid_argument(
        "AMR coarsening delay requires at least one consecutive request.");
  }
}

AMRCoarseningDelayResult2D ConsecutiveAMRCoarseningDelay2D::filter(
    const std::vector<CellId2D>& leafCells,
    const std::vector<AMRDecision>& decisions, bool applyDelay) {
  if (leafCells.size() != decisions.size()) {
    throw std::invalid_argument(
        "AMR coarsening delay requires one decision per leaf cell.");
  }

  AMRCoarseningDelayResult2D result;
  result.decisions = decisions;
  result.controllerRequestedCoarsenedLeaves.reserve(decisions.size());
  result.delayedCoarsenedLeaves.reserve(decisions.size());
  std::map<CellId2D, std::size_t> nextConsecutiveRequests;

  for (std::size_t index = 0; index < decisions.size(); ++index) {
    const AMRDecision decision = decisions[index];
    if (!isValidAMRDecision(decision)) {
      throw std::invalid_argument(
          "AMR coarsening delay received an invalid controller decision.");
    }
    if (!requestsCoarsening(decision)) {
      continue;
    }

    const CellId2D& leaf = leafCells[index];
    result.controllerRequestedCoarsenedLeaves.push_back(leaf);
    if (!applyDelay || requiredConsecutiveRequests_ == 1) {
      continue;
    }

    const auto previous = consecutiveRequests_.find(leaf);
    const std::size_t previousCount =
        previous == consecutiveRequests_.end() ? 0 : previous->second;
    const std::size_t count =
        std::min(requiredConsecutiveRequests_, previousCount + 1);
    nextConsecutiveRequests.emplace(leaf, count);
    if (count < requiredConsecutiveRequests_) {
      result.decisions[index] = AMRDecision::kKeep;
      result.delayedCoarsenedLeaves.push_back(leaf);
    }
  }

  consecutiveRequests_ = std::move(nextConsecutiveRequests);
  return result;
}

std::size_t ConsecutiveAMRCoarseningDelay2D::consecutiveRequests(
    const CellId2D& leaf) const noexcept {
  const auto found = consecutiveRequests_.find(leaf);
  return found == consecutiveRequests_.end() ? 0 : found->second;
}

std::vector<std::pair<CellId2D, std::size_t>>
ConsecutiveAMRCoarseningDelay2D::snapshot() const {
  return {consecutiveRequests_.begin(), consecutiveRequests_.end()};
}

void ConsecutiveAMRCoarseningDelay2D::restore(
    const std::vector<std::pair<CellId2D, std::size_t>>& history,
    const std::vector<CellId2D>& activeLeaves) {
  std::map<CellId2D, std::size_t> restored;
  for (const auto& entry : history) {
    if (entry.second == 0 || entry.second > requiredConsecutiveRequests_) {
      throw std::invalid_argument(
          "AMR coarsening delay restart streak is outside the active range.");
    }
    if (!std::binary_search(activeLeaves.begin(), activeLeaves.end(),
                            entry.first)) {
      throw std::invalid_argument(
          "AMR coarsening delay restart references a non-leaf cell.");
    }
    if (!restored.emplace(entry).second) {
      throw std::invalid_argument(
          "AMR coarsening delay restart contains a duplicate CellId2D.");
    }
  }
  consecutiveRequests_ = std::move(restored);
}

}  // namespace dgsem
