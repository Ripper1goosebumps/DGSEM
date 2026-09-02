#pragma once

#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"
#include "dgsem/core/2d/amr/amr_types_2d.hpp"

#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace dgsem {

using AMRDecisionControllerFunction2D = std::function<
    std::vector<AMRDecision>(const AdaptiveAMRState2D& state,
                             double time,
                             std::size_t acceptedSteps)>;

// Per-leaf controller constraints. Bounds influence explicit controller
// requests. A regional maximum is intentionally a soft upper bound: the AMR
// transaction may still refine a cell to enforce global face-wise 2:1
// balance. AMRConfig2D::maxLevel remains the hard upper bound.
struct AMRLevelConstraint2D {
  std::optional<int> minimumLevel;
  std::optional<int> maximumLevel;
  bool preventCoarsening = false;

  void validate() const;
};

using AMRLevelConstraintFunction2D = std::function<
    std::vector<AMRLevelConstraint2D>(
        const AdaptiveAMRState2D& state, double time,
        std::size_t acceptedSteps)>;

struct AMRConstraintTimeWindow2D {
  double startTime = -std::numeric_limits<double>::infinity();
  double endTime = std::numeric_limits<double>::infinity();

  void validate() const;
  bool contains(double time) const noexcept {
    return time >= startTime && time < endTime;
  }
};

// Applies one or more independent constraint fields after a base controller.
// Minimum levels take the maximum, maximum levels take the minimum, and
// preventCoarsening is combined with logical OR.
class ConstrainedAMRController2D final {
 public:
  ConstrainedAMRController2D(
      AMRDecisionControllerFunction2D baseController,
      std::vector<AMRLevelConstraintFunction2D> constraints);

  std::vector<AMRLevelConstraint2D> resolvedConstraints(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;
  std::vector<AMRDecision> operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  AMRDecisionControllerFunction2D baseController_;
  std::vector<AMRLevelConstraintFunction2D> constraints_;
};

enum class AMRRegionSelection2D {
  kElementCentroid,
  kNodalBoundingBoxIntersection,
};

// Axis-aligned physical region supporting local minimum/maximum levels and
// time activation. Bounding-box intersection is conservative for warped
// elements represented by their DG nodes; centroid selection is stricter.
class AxisAlignedAMRRegionConstraint2D final {
 public:
  AxisAlignedAMRRegionConstraint2D(
      double xMinimum, double xMaximum,
      double yMinimum, double yMaximum,
      AMRLevelConstraint2D constraint,
      AMRConstraintTimeWindow2D timeWindow = {},
      AMRRegionSelection2D selection =
          AMRRegionSelection2D::kNodalBoundingBoxIntersection);

  std::vector<AMRLevelConstraint2D> operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  double xMinimum_ = 0.0;
  double xMaximum_ = 0.0;
  double yMinimum_ = 0.0;
  double yMaximum_ = 0.0;
  AMRLevelConstraint2D constraint_;
  AMRConstraintTimeWindow2D timeWindow_;
  AMRRegionSelection2D selection_ =
      AMRRegionSelection2D::kNodalBoundingBoxIntersection;
};

// Applies one constraint to every leaf descending from selected immutable
// root elements. preventCoarsening=true implements a root-level no-coarsen
// region without depending on current compact element indices.
class RootCellAMRConstraint2D final {
 public:
  RootCellAMRConstraint2D(
      std::vector<CellId2D::RootId> rootIds,
      AMRLevelConstraint2D constraint,
      AMRConstraintTimeWindow2D timeWindow = {});

  std::vector<AMRLevelConstraint2D> operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  std::vector<CellId2D::RootId> rootIds_;
  AMRLevelConstraint2D constraint_;
  AMRConstraintTimeWindow2D timeWindow_;
};

// Enforces a minimum level on leaves touching selected physical boundary
// names and optionally on a number of face-neighbor layers. An empty boundary
// name list selects every nonperiodic boundary.
class BoundaryLayerMinimumLevelConstraint2D final {
 public:
  BoundaryLayerMinimumLevelConstraint2D(
      int minimumLevel, std::vector<std::string> boundaryNames = {},
      std::size_t neighborLayers = 0,
      AMRConstraintTimeWindow2D timeWindow = {});

  std::vector<AMRLevelConstraint2D> operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  int minimumLevel_ = 0;
  std::vector<std::string> boundaryNames_;
  std::size_t neighborLayers_ = 0;
  AMRConstraintTimeWindow2D timeWindow_;
};

struct ScheduledAMRControllerPhase2D {
  double startTime = 0.0;
  AMRDecisionControllerFunction2D controller;
};

// Selects a complete controller/configuration by physical time. Phases must
// be strictly increasing and the last phase with startTime <= time is used.
class ScheduledAMRController2D final {
 public:
  explicit ScheduledAMRController2D(
      std::vector<ScheduledAMRControllerPhase2D> phases);

  std::size_t phaseIndex(double time) const;
  std::vector<AMRDecision> operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  std::vector<ScheduledAMRControllerPhase2D> phases_;
};

}  // namespace dgsem
