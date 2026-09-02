#include "dgsem/core/2d/amr/amr_controller_constraints_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

std::vector<AMRLevelConstraint2D> neutralConstraints(
    int numElements) {
  return std::vector<AMRLevelConstraint2D>(
      static_cast<std::size_t>(numElements));
}

bool containsRoot(const std::vector<CellId2D::RootId>& roots,
                  CellId2D::RootId root) {
  return std::binary_search(roots.begin(), roots.end(), root);
}

bool containsBoundaryName(const std::vector<std::string>& names,
                          const std::string& name) {
  return names.empty() ||
         std::binary_search(names.begin(), names.end(), name);
}

void addNeighbor(std::vector<std::vector<int>>& neighbors,
                 const AdaptiveLeafLayout2D& layout,
                 const CellId2D& first, const CellId2D& second) {
  const int firstIndex = layout.elementIndex(first);
  const int secondIndex = layout.elementIndex(second);
  neighbors[static_cast<std::size_t>(firstIndex)].push_back(secondIndex);
  neighbors[static_cast<std::size_t>(secondIndex)].push_back(firstIndex);
}

}  // namespace

void AMRLevelConstraint2D::validate() const {
  const auto validateLevel = [](const std::optional<int>& level,
                                const char* name) {
    if (level.has_value() &&
        (*level < 0 || *level > CellId2D::kMaxLevel)) {
      throw std::invalid_argument(
          std::string("AMR constraint ") + name +
          " is outside the CellId2D level range.");
    }
  };
  validateLevel(minimumLevel, "minimum level");
  validateLevel(maximumLevel, "maximum level");
  if (minimumLevel.has_value() && maximumLevel.has_value() &&
      *minimumLevel > *maximumLevel) {
    throw std::invalid_argument(
        "AMR constraint minimum level exceeds maximum level.");
  }
}

void AMRConstraintTimeWindow2D::validate() const {
  if (std::isnan(startTime) || std::isnan(endTime) ||
      !(startTime < endTime)) {
    throw std::invalid_argument(
        "AMR constraint time window requires startTime < endTime.");
  }
}

ConstrainedAMRController2D::ConstrainedAMRController2D(
    AMRDecisionControllerFunction2D baseController,
    std::vector<AMRLevelConstraintFunction2D> constraints)
    : baseController_(std::move(baseController)),
      constraints_(std::move(constraints)) {
  if (!baseController_) {
    throw std::invalid_argument(
        "ConstrainedAMRController2D requires a base controller.");
  }
  for (const AMRLevelConstraintFunction2D& constraint : constraints_) {
    if (!constraint) {
      throw std::invalid_argument(
          "ConstrainedAMRController2D requires callable constraints.");
    }
  }
}

std::vector<AMRLevelConstraint2D>
ConstrainedAMRController2D::resolvedConstraints(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  const int numElements = state.solution().numElements();
  std::vector<AMRLevelConstraint2D> resolved =
      neutralConstraints(numElements);
  for (const AMRLevelConstraintFunction2D& evaluator : constraints_) {
    const std::vector<AMRLevelConstraint2D> values =
        evaluator(state, time, acceptedSteps);
    if (values.size() != static_cast<std::size_t>(numElements)) {
      throw std::invalid_argument(
          "AMR constraint field returned the wrong element count.");
    }
    for (int element = 0; element < numElements; ++element) {
      const AMRLevelConstraint2D& value =
          values[static_cast<std::size_t>(element)];
      value.validate();
      AMRLevelConstraint2D& target =
          resolved[static_cast<std::size_t>(element)];
      if (value.minimumLevel.has_value()) {
        target.minimumLevel = target.minimumLevel.has_value()
                                  ? std::max(*target.minimumLevel,
                                             *value.minimumLevel)
                                  : value.minimumLevel;
      }
      if (value.maximumLevel.has_value()) {
        target.maximumLevel = target.maximumLevel.has_value()
                                  ? std::min(*target.maximumLevel,
                                             *value.maximumLevel)
                                  : value.maximumLevel;
      }
      target.preventCoarsening =
          target.preventCoarsening || value.preventCoarsening;
      target.validate();
    }
  }
  return resolved;
}

std::vector<AMRDecision> ConstrainedAMRController2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  std::vector<AMRDecision> decisions =
      baseController_(state, time, acceptedSteps);
  if (decisions.size() !=
      static_cast<std::size_t>(state.solution().numElements())) {
    throw std::invalid_argument(
        "Constrained AMR base controller returned the wrong element count.");
  }
  const std::vector<AMRLevelConstraint2D> constraints =
      resolvedConstraints(state, time, acceptedSteps);
  for (int element = 0; element < state.solution().numElements();
       ++element) {
    AMRDecision& decision = decisions[static_cast<std::size_t>(element)];
    if (!isValidAMRDecision(decision)) {
      throw std::invalid_argument(
          "Constrained AMR base controller returned an invalid decision.");
    }
    const int level = state.solution().layout().cell(element).level();
    const AMRLevelConstraint2D& constraint =
        constraints[static_cast<std::size_t>(element)];
    if (constraint.minimumLevel.has_value() &&
        level < *constraint.minimumLevel) {
      decision = AMRDecision::kRefine;
    } else if (constraint.maximumLevel.has_value() &&
               level > *constraint.maximumLevel) {
      if (constraint.preventCoarsening) {
        throw std::invalid_argument(
            "AMR constraint conflict: maximum level requires coarsening "
            "while coarsening is prohibited.");
      }
      decision = AMRDecision::kCoarsen;
    } else if (requestsRefinement(decision) &&
               constraint.maximumLevel.has_value() &&
               level >= *constraint.maximumLevel) {
      decision = AMRDecision::kKeep;
    } else if (requestsCoarsening(decision) &&
               (constraint.preventCoarsening ||
                (constraint.minimumLevel.has_value() &&
                 level <= *constraint.minimumLevel))) {
      decision = AMRDecision::kKeep;
    }
  }
  return decisions;
}

AxisAlignedAMRRegionConstraint2D::AxisAlignedAMRRegionConstraint2D(
    double xMinimum, double xMaximum,
    double yMinimum, double yMaximum,
    AMRLevelConstraint2D constraint,
    AMRConstraintTimeWindow2D timeWindow,
    AMRRegionSelection2D selection)
    : xMinimum_(xMinimum),
      xMaximum_(xMaximum),
      yMinimum_(yMinimum),
      yMaximum_(yMaximum),
      constraint_(std::move(constraint)),
      timeWindow_(timeWindow),
      selection_(selection) {
  if (!std::isfinite(xMinimum_) || !std::isfinite(xMaximum_) ||
      !std::isfinite(yMinimum_) || !std::isfinite(yMaximum_) ||
      !(xMinimum_ < xMaximum_) || !(yMinimum_ < yMaximum_)) {
    throw std::invalid_argument(
        "Axis-aligned AMR region requires finite increasing bounds.");
  }
  constraint_.validate();
  timeWindow_.validate();
  if (selection_ != AMRRegionSelection2D::kElementCentroid &&
      selection_ !=
          AMRRegionSelection2D::kNodalBoundingBoxIntersection) {
    throw std::invalid_argument("Unknown AMR region selection mode.");
  }
}

std::vector<AMRLevelConstraint2D>
AxisAlignedAMRRegionConstraint2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)acceptedSteps;
  std::vector<AMRLevelConstraint2D> result =
      neutralConstraints(state.solution().numElements());
  if (!timeWindow_.contains(time)) {
    return result;
  }
  const ElementGeometryCache2D& geometry = state.geometry().elements();
  for (int element = 0; element < state.solution().numElements();
       ++element) {
    bool selected = false;
    if (selection_ == AMRRegionSelection2D::kElementCentroid) {
      const double x = geometry.x.col(element).mean();
      const double y = geometry.y.col(element).mean();
      selected = x >= xMinimum_ && x <= xMaximum_ &&
                 y >= yMinimum_ && y <= yMaximum_;
    } else {
      const double elementXMinimum = geometry.x.col(element).minCoeff();
      const double elementXMaximum = geometry.x.col(element).maxCoeff();
      const double elementYMinimum = geometry.y.col(element).minCoeff();
      const double elementYMaximum = geometry.y.col(element).maxCoeff();
      selected = elementXMaximum >= xMinimum_ &&
                 elementXMinimum <= xMaximum_ &&
                 elementYMaximum >= yMinimum_ &&
                 elementYMinimum <= yMaximum_;
    }
    if (selected) {
      result[static_cast<std::size_t>(element)] = constraint_;
    }
  }
  return result;
}

RootCellAMRConstraint2D::RootCellAMRConstraint2D(
    std::vector<CellId2D::RootId> rootIds,
    AMRLevelConstraint2D constraint,
    AMRConstraintTimeWindow2D timeWindow)
    : rootIds_(std::move(rootIds)),
      constraint_(std::move(constraint)),
      timeWindow_(timeWindow) {
  if (rootIds_.empty()) {
    throw std::invalid_argument(
        "RootCellAMRConstraint2D requires at least one root ID.");
  }
  std::sort(rootIds_.begin(), rootIds_.end());
  rootIds_.erase(std::unique(rootIds_.begin(), rootIds_.end()),
                 rootIds_.end());
  if (rootIds_.back() == CellId2D::kInvalidRootId) {
    throw std::invalid_argument(
        "RootCellAMRConstraint2D contains the invalid root ID.");
  }
  constraint_.validate();
  timeWindow_.validate();
}

std::vector<AMRLevelConstraint2D> RootCellAMRConstraint2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)acceptedSteps;
  std::vector<AMRLevelConstraint2D> result =
      neutralConstraints(state.solution().numElements());
  if (!timeWindow_.contains(time)) {
    return result;
  }
  for (int element = 0; element < state.solution().numElements();
       ++element) {
    if (containsRoot(rootIds_,
                     state.solution().layout().cell(element).rootId())) {
      result[static_cast<std::size_t>(element)] = constraint_;
    }
  }
  return result;
}

BoundaryLayerMinimumLevelConstraint2D::
    BoundaryLayerMinimumLevelConstraint2D(
        int minimumLevel, std::vector<std::string> boundaryNames,
        std::size_t neighborLayers,
        AMRConstraintTimeWindow2D timeWindow)
    : minimumLevel_(minimumLevel),
      boundaryNames_(std::move(boundaryNames)),
      neighborLayers_(neighborLayers),
      timeWindow_(timeWindow) {
  AMRLevelConstraint2D{minimumLevel_, std::nullopt, false}.validate();
  std::sort(boundaryNames_.begin(), boundaryNames_.end());
  boundaryNames_.erase(
      std::unique(boundaryNames_.begin(), boundaryNames_.end()),
      boundaryNames_.end());
  timeWindow_.validate();
}

std::vector<AMRLevelConstraint2D>
BoundaryLayerMinimumLevelConstraint2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)acceptedSteps;
  const int numElements = state.solution().numElements();
  std::vector<AMRLevelConstraint2D> result =
      neutralConstraints(numElements);
  if (!timeWindow_.contains(time)) {
    return result;
  }

  const AdaptiveLeafLayout2D& layout = state.solution().layout();
  const QuadForestConnectivity2D& connectivity = state.connectivity();
  std::vector<bool> selected(static_cast<std::size_t>(numElements), false);
  for (const AdaptiveBoundaryFace2D& boundary :
       connectivity.boundaryFaces) {
    if (containsBoundaryName(boundaryNames_, boundary.boundaryName)) {
      selected[static_cast<std::size_t>(
          layout.elementIndex(boundary.face.cell))] = true;
    }
  }

  if (neighborLayers_ > 0) {
    std::vector<std::vector<int>> neighbors(
        static_cast<std::size_t>(numElements));
    for (const AdaptiveInterface2D& interface : connectivity.interfaces) {
      addNeighbor(neighbors, layout, interface.primary.cell,
                  interface.secondary.cell);
    }
    for (const AdaptiveMortar2D& mortar : connectivity.mortars) {
      for (const AdaptiveFace2D& fine : mortar.fineFaces) {
        addNeighbor(neighbors, layout, mortar.coarse.cell, fine.cell);
      }
    }
    for (std::size_t layer = 0; layer < neighborLayers_; ++layer) {
      std::vector<bool> expanded = selected;
      for (int element = 0; element < numElements; ++element) {
        if (!selected[static_cast<std::size_t>(element)]) {
          continue;
        }
        for (int neighbor :
             neighbors[static_cast<std::size_t>(element)]) {
          expanded[static_cast<std::size_t>(neighbor)] = true;
        }
      }
      selected = std::move(expanded);
    }
  }

  for (int element = 0; element < numElements; ++element) {
    if (selected[static_cast<std::size_t>(element)]) {
      result[static_cast<std::size_t>(element)].minimumLevel =
          minimumLevel_;
    }
  }
  return result;
}

ScheduledAMRController2D::ScheduledAMRController2D(
    std::vector<ScheduledAMRControllerPhase2D> phases)
    : phases_(std::move(phases)) {
  if (phases_.empty()) {
    throw std::invalid_argument(
        "ScheduledAMRController2D requires at least one phase.");
  }
  for (std::size_t index = 0; index < phases_.size(); ++index) {
    if (std::isnan(phases_[index].startTime) ||
        !phases_[index].controller) {
      throw std::invalid_argument(
          "Scheduled AMR phases require a valid start time and controller.");
    }
    if (index > 0 &&
        !(phases_[index].startTime > phases_[index - 1].startTime)) {
      throw std::invalid_argument(
          "Scheduled AMR phase start times must be strictly increasing.");
    }
  }
}

std::size_t ScheduledAMRController2D::phaseIndex(double time) const {
  if (!std::isfinite(time)) {
    throw std::invalid_argument(
        "Scheduled AMR controller requires a finite time.");
  }
  const auto phase = std::upper_bound(
      phases_.begin(), phases_.end(), time,
      [](double value, const ScheduledAMRControllerPhase2D& candidate) {
        return value < candidate.startTime;
      });
  if (phase == phases_.begin()) {
    throw std::out_of_range(
        "No scheduled AMR controller phase is active at this time.");
  }
  return static_cast<std::size_t>(
      std::distance(phases_.begin(), phase) - 1);
}

std::vector<AMRDecision> ScheduledAMRController2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  return phases_[phaseIndex(time)].controller(
      state, time, acceptedSteps);
}

}  // namespace dgsem
