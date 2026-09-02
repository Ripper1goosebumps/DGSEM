#include "dgsem/core/2d/amr/three_level_amr_controller_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {

void ThreeLevelAMRControllerConfig2D::validate() const {
  if (baseLevel < 0 || maximumLevel < baseLevel ||
      maximumLevel > CellId2D::kMaxLevel) {
    throw std::invalid_argument(
        "Three-level AMR controller requires 0 <= baseLevel <= "
        "maximumLevel <= CellId2D::kMaxLevel.");
  }
  if (mediumLevel > 0 &&
      (mediumLevel < baseLevel || mediumLevel > maximumLevel)) {
    throw std::invalid_argument(
        "Three-level AMR controller mediumLevel must be non-positive "
        "(current level) or lie between baseLevel and maximumLevel.");
  }
  if (!std::isfinite(mediumThreshold) ||
      !std::isfinite(maximumThreshold) || mediumThreshold < 0.0 ||
      maximumThreshold < mediumThreshold) {
    throw std::invalid_argument(
        "Three-level AMR controller requires finite thresholds with 0 <= "
        "mediumThreshold <= maximumThreshold.");
  }
  const double mediumCoarsening =
      effectiveMediumCoarseningThreshold();
  const double maximumCoarsening =
      effectiveMaximumCoarseningThreshold();
  if (!std::isfinite(mediumCoarsening) ||
      !std::isfinite(maximumCoarsening) || mediumCoarsening < 0.0 ||
      maximumCoarsening < mediumCoarsening ||
      mediumCoarsening > mediumThreshold ||
      maximumCoarsening > maximumThreshold) {
    throw std::invalid_argument(
        "Three-level AMR hysteresis requires 0 <= medium coarsening "
        "threshold <= maximum coarsening threshold, with each coarsening "
        "threshold no larger than its refinement threshold.");
  }
}

ThreeLevelAMRController2D::ThreeLevelAMRController2D(
    ThreeLevelAMRControllerConfig2D config)
    : config_(config) {
  config_.validate();
}

std::vector<AMRDecision> ThreeLevelAMRController2D::decisions(
    const AdaptiveLeafLayout2D& layout,
    const Eigen::VectorXd& indicatorValues) const {
  if (indicatorValues.size() != layout.numElements()) {
    throw std::invalid_argument(
        "Three-level AMR controller indicator/layout size mismatch.");
  }

  std::vector<AMRDecision> result(
      static_cast<std::size_t>(layout.numElements()),
      AMRDecision::kKeep);
  for (int element = 0; element < layout.numElements(); ++element) {
    result[static_cast<std::size_t>(element)] =
        decision(layout.cell(element), indicatorValues(element));
  }
  return result;
}

AMRDecision ThreeLevelAMRController2D::decision(
    const CellId2D& cell, double indicator) const {
  if (!cell.valid() || !std::isfinite(indicator)) {
    throw std::invalid_argument(
        "Three-level AMR controller requires a valid cell and finite "
        "indicator value.");
  }
  const int currentLevel = cell.level();
  int targetLevel = currentLevel;
  if (indicator > config_.maximumThreshold) {
    targetLevel = config_.maximumLevel;
  } else if (indicator > config_.mediumThreshold) {
    if (config_.mediumLevel > 0) {
      targetLevel = config_.mediumLevel;
    }
  } else {
    targetLevel = config_.baseLevel;
  }

  const int effectiveMediumLevel =
      config_.mediumLevel > 0 ? config_.mediumLevel : currentLevel;
  if (currentLevel > effectiveMediumLevel &&
      indicator > config_.effectiveMaximumCoarseningThreshold()) {
    targetLevel = std::max(targetLevel, currentLevel);
  }
  if (currentLevel > config_.baseLevel &&
      indicator > config_.effectiveMediumCoarseningThreshold()) {
    targetLevel = std::max(
        targetLevel, std::min(currentLevel, effectiveMediumLevel));
  }
  if (currentLevel < targetLevel) {
    return AMRDecision::kRefine;
  }
  if (currentLevel > targetLevel) {
    return AMRDecision::kCoarsen;
  }
  return AMRDecision::kKeep;
}

}  // namespace dgsem
