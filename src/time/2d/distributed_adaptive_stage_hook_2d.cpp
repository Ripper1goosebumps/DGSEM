#include "dgsem/time/2d/distributed_adaptive_stage_hook_2d.hpp"

namespace dgsem {

void DistributedAdaptiveHyperbolicStageHook2D::applyAfterAMRTransfer(
    const AdaptiveDGSpatialOperator2D& spatial,
    const Field2D&,
    const ElementGeometryCache2D&,
    const DistributedLeafDirectory2D&,
    Field2D& newLocalState,
    const ElementGeometryCache2D& newLocalGeometry,
    const DistributedLeafDirectory2D& newDirectory,
    const std::vector<CellId2D>&,
    const std::vector<CellId2D>&) const {
  apply(spatial, newLocalState, newLocalGeometry, newDirectory);
}

void NoOpDistributedAdaptiveHyperbolicStageHook2D::apply(
    const AdaptiveDGSpatialOperator2D&, Field2D&,
    const ElementGeometryCache2D&,
    const DistributedLeafDirectory2D&) const {}

}  // namespace dgsem
