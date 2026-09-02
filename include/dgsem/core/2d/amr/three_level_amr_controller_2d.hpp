#pragma once

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/amr_types_2d.hpp"

#include <Eigen/Dense>

#include <optional>
#include <vector>

namespace dgsem {

// Trixi-style three-level mapping from a scalar element indicator to a target
// refinement level. mediumLevel <= 0 uses the current leaf level as target.
struct ThreeLevelAMRControllerConfig2D {
  int baseLevel = 0;
  int mediumLevel = 0;
  int maximumLevel = 0;
  double mediumThreshold = 0.0;
  double maximumThreshold = 1.0;
  // Optional lower thresholds used only when descending from an already
  // refined level. Leaving them unset reproduces the original Trixi
  // ControllerThreeLevel exactly.
  std::optional<double> mediumCoarseningThreshold;
  std::optional<double> maximumCoarseningThreshold;

  void validate() const;
  double effectiveMediumCoarseningThreshold() const noexcept {
    return mediumCoarseningThreshold.value_or(mediumThreshold);
  }
  double effectiveMaximumCoarseningThreshold() const noexcept {
    return maximumCoarseningThreshold.value_or(maximumThreshold);
  }
};

class ThreeLevelAMRController2D final {
 public:
  explicit ThreeLevelAMRController2D(
      ThreeLevelAMRControllerConfig2D config);

  const ThreeLevelAMRControllerConfig2D& config() const noexcept {
    return config_;
  }

  // indicatorValues are ordered exactly like layout.leafCells(). Thresholds
  // use strict greater-than comparisons, matching Trixi's
  // ControllerThreeLevel. Optional coarsening thresholds retain the current
  // level inside the hysteresis bands.
  std::vector<AMRDecision> decisions(
      const AdaptiveLeafLayout2D& layout,
      const Eigen::VectorXd& indicatorValues) const;

  // Cell-local form used by owner-local MPI controllers. It is exactly the
  // same mapping as decisions(), without requiring a replicated indicator
  // vector.
  AMRDecision decision(const CellId2D& cell,
                       double indicatorValue) const;

 private:
  ThreeLevelAMRControllerConfig2D config_;
};

}  // namespace dgsem
