#pragma once

#include "dgsem/core/2d/amr/cell_id_2d.hpp"

#include <string>
#include <vector>

namespace dgsem {

class AdaptiveDGSpatialOperator2D;
class DistributedLeafDirectory2D;
class Field2D;
struct ElementGeometryCache2D;

// Owner-local stage operation for the distributed AMR solver. The global
// owned geometry and ownership directory are immutable during a Runge--Kutta stage;
// implementations may modify only locally owned solution columns.
class DistributedAdaptiveHyperbolicStageHook2D {
 public:
  virtual ~DistributedAdaptiveHyperbolicStageHook2D() = default;

  virtual std::string name() const = 0;
  virtual void apply(
      const AdaptiveDGSpatialOperator2D& spatial, Field2D& localState,
      const ElementGeometryCache2D& localGeometry,
      const DistributedLeafDirectory2D& directory) const = 0;

  // Called after conservative refine/coarsen transfer and before Morton
  // repartition. At this point refined siblings still share their old parent
  // owner, enabling Trixi's one-theta child-family positivity operation.
  virtual void applyAfterAMRTransfer(
      const AdaptiveDGSpatialOperator2D& spatial,
      const Field2D& oldLocalState,
      const ElementGeometryCache2D& oldLocalGeometry,
      const DistributedLeafDirectory2D& oldDirectory,
      Field2D& newLocalState,
      const ElementGeometryCache2D& newLocalGeometry,
      const DistributedLeafDirectory2D& newDirectory,
      const std::vector<CellId2D>& refinedParents,
      const std::vector<CellId2D>& coarsenedParents) const;
};

class NoOpDistributedAdaptiveHyperbolicStageHook2D final
    : public DistributedAdaptiveHyperbolicStageHook2D {
 public:
  std::string name() const override { return "NoOpDistributedAdaptive"; }
  void apply(
      const AdaptiveDGSpatialOperator2D& spatial, Field2D& localState,
      const ElementGeometryCache2D& localGeometry,
      const DistributedLeafDirectory2D& directory) const override;
};

}  // namespace dgsem
