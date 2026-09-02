#pragma once

#include "dgsem/core/2d/amr/cell_id_2d.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace dgsem {

// Matches Trixi's controller convention: -1 coarsens, 0 keeps, +1 refines.
enum class AMRDecision : std::int8_t {
  kCoarsen = -1,
  kKeep = 0,
  kRefine = 1,
};

constexpr bool isValidAMRDecision(AMRDecision decision) noexcept {
  return decision == AMRDecision::kCoarsen ||
         decision == AMRDecision::kKeep ||
         decision == AMRDecision::kRefine;
}

constexpr int decisionValue(AMRDecision decision) noexcept {
  return static_cast<int>(decision);
}

constexpr bool requestsRefinement(AMRDecision decision) noexcept {
  return decision == AMRDecision::kRefine;
}

constexpr bool requestsCoarsening(AMRDecision decision) noexcept {
  return decision == AMRDecision::kCoarsen;
}

// Supports Trixi's runtime AMR and its initial-condition-only modes without
// changing controller output conventions.
enum class AMRExecutionMode2D : std::uint8_t {
  kRefineAndCoarsen = 0,
  kRefineOnly = 1,
  kCoarsenOnly = 2,
};

constexpr bool isValidAMRExecutionMode(AMRExecutionMode2D mode) noexcept {
  return mode == AMRExecutionMode2D::kRefineAndCoarsen ||
         mode == AMRExecutionMode2D::kRefineOnly ||
         mode == AMRExecutionMode2D::kCoarsenOnly;
}

constexpr bool allowsRefinement(AMRExecutionMode2D mode) noexcept {
  return mode != AMRExecutionMode2D::kCoarsenOnly;
}

constexpr bool allowsCoarsening(AMRExecutionMode2D mode) noexcept {
  return mode != AMRExecutionMode2D::kRefineOnly;
}

// Execution-level AMR options. Indicator/controller-specific thresholds remain
// separate so the mesh adaptation machinery does not depend on one indicator.
struct AMRConfig2D {
  int minLevel = 0;
  int maxLevel = 0;
  int interval = 0;
  // Runtime controller evaluations required before a leaf-level coarsening
  // request is forwarded. One preserves Trixi's stateless controller output.
  int coarseningDelay = 1;
  bool adaptInitialCondition = true;
  bool adaptInitialConditionOnlyRefine = true;
  bool dynamicLoadBalancing = true;
  // Additional compute-cost estimates used by weighted Morton partitioning.
  // A leaf always has unit base weight. Remote face relations approximate
  // communication work; nonconforming mortars approximate projection/flux
  // work. Zero values preserve leaf-count balancing exactly.
  double loadBalanceRemoteFaceWeight = 0.0;
  double loadBalanceMortarWeight = 0.0;

  void validate() const {
    if (minLevel < 0) {
      throw std::invalid_argument("AMRConfig2D minLevel must be nonnegative.");
    }
    if (maxLevel < minLevel) {
      throw std::invalid_argument(
          "AMRConfig2D maxLevel must not be smaller than minLevel.");
    }
    if (maxLevel > CellId2D::kMaxLevel) {
      throw std::invalid_argument(
          "AMRConfig2D maxLevel exceeds the CellId2D encoding limit.");
    }
    if (interval < 0) {
      throw std::invalid_argument("AMRConfig2D interval must be nonnegative.");
    }
    if (coarseningDelay < 1) {
      throw std::invalid_argument(
          "AMRConfig2D coarseningDelay must be at least one.");
    }
    if (!std::isfinite(loadBalanceRemoteFaceWeight) ||
        loadBalanceRemoteFaceWeight < 0.0 ||
        !std::isfinite(loadBalanceMortarWeight) ||
        loadBalanceMortarWeight < 0.0) {
      throw std::invalid_argument(
          "AMRConfig2D load-balance weights must be finite and "
          "nonnegative.");
    }
  }

  bool runtimeAdaptationEnabled() const noexcept { return interval > 0; }
  bool weightedLoadBalancingEnabled() const noexcept {
    return loadBalanceRemoteFaceWeight > 0.0 ||
           loadBalanceMortarWeight > 0.0;
  }
};

struct AMRStepStatistics2D {
  std::size_t oldLeafCount = 0;
  std::size_t newLeafCount = 0;
  std::size_t requestedRefinedParentCount = 0;
  std::size_t balanceRefinedParentCount = 0;
  std::size_t requestedCoarsenedLeafCount = 0;
  std::size_t candidateCoarsenedParentCount = 0;
  std::size_t coarsenedParentCount = 0;
  std::size_t skippedCoarsenedParentCount = 0;

  std::size_t refinedParentCount() const noexcept {
    return requestedRefinedParentCount + balanceRefinedParentCount;
  }

  bool meshChanged() const noexcept {
    return refinedParentCount() > 0 || coarsenedParentCount > 0;
  }
};

struct AMRStepResult2D {
  AMRStepStatistics2D statistics;
  std::uint64_t meshRevisionBefore = 0;
  std::uint64_t meshRevisionAfter = 0;

  // Stable cell identities for exact per-cycle diagnostics. Refinement
  // entries are leaves of the old forest; coarsening entries are parents that
  // become leaves of the new forest. Keeping requested and balance-induced
  // refinement separate mirrors Trixi's adapt-then-rebalance workflow.
  std::vector<CellId2D> requestedRefinedParents;
  std::vector<CellId2D> balanceRefinedParents;
  std::vector<CellId2D> requestedCoarsenedLeaves;
  std::vector<CellId2D> candidateCoarsenedParents;
  std::vector<CellId2D> coarsenedParents;
  std::vector<CellId2D> skippedCoarsenedParents;

  bool meshChanged() const noexcept { return statistics.meshChanged(); }
};

}  // namespace dgsem
