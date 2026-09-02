#pragma once

#include "dgsem/core/2d/amr/amr_types_2d.hpp"

#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace dgsem {

struct AMRCoarseningDelayResult2D {
  std::vector<AMRDecision> decisions;
  std::vector<CellId2D> controllerRequestedCoarsenedLeaves;
  std::vector<CellId2D> delayedCoarsenedLeaves;
};

// Runtime-only state filter for Trixi-style {-1, 0, +1} AMR decisions.
// Refinement and keep decisions pass through immediately. A leaf-level
// coarsening request passes through only after the same stable CellId2D has
// requested coarsening for requiredConsecutiveRequests consecutive controller
// evaluations. Any keep/refine decision, or disappearance from the leaf
// layout, resets that cell's streak.
//
// requiredConsecutiveRequests == 1 is an exact pass-through and preserves the
// original stateless controller semantics.
class ConsecutiveAMRCoarseningDelay2D final {
 public:
  explicit ConsecutiveAMRCoarseningDelay2D(
      std::size_t requiredConsecutiveRequests = 1);

  std::size_t requiredConsecutiveRequests() const noexcept {
    return requiredConsecutiveRequests_;
  }

  // applyDelay=false is the initial-condition pass-through and clears all
  // runtime history.
  AMRCoarseningDelayResult2D filter(
      const std::vector<CellId2D>& leafCells,
      const std::vector<AMRDecision>& decisions,
      bool applyDelay = true);

  void reset() noexcept { consecutiveRequests_.clear(); }

  // Stable CellId2D keyed history used by serial/MPI checkpoints. Only active
  // positive streaks are stored; restore rejects incompatible or stale data.
  std::vector<std::pair<CellId2D, std::size_t>> snapshot() const;
  void restore(
      const std::vector<std::pair<CellId2D, std::size_t>>& history,
      const std::vector<CellId2D>& activeLeaves);

  std::size_t consecutiveRequests(const CellId2D& leaf) const noexcept;

 private:
  std::size_t requiredConsecutiveRequests_ = 1;
  std::map<CellId2D, std::size_t> consecutiveRequests_;
};

}  // namespace dgsem
