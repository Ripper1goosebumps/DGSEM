#pragma once
#include "dgsem/time/3d/adaptive_time_integrator_3d.hpp"
#include "dgsem/limiters/3d/pressure_equilibrium_positivity_3d.hpp"
#include "dgsem/core/3d/amr/dgsem_amr_transfer_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"

namespace dgsem {
struct AdaptivePressureEquilibriumFloors3D {
  double partialDensity = 0, pressure = 1e-12, theta = 1e-12, density = 1e-12;
};
class AdaptivePressureEquilibriumPositivityHook3D final
    : public AdaptiveHyperbolicStageHook3D {
 public:
  explicit AdaptivePressureEquilibriumPositivityHook3D(
      AdaptivePressureEquilibriumFloors3D floors = {},
      double meanRepairRelativeTolerance = 0);
  void apply(const AdaptiveDGSpatialOperator3D&,
             AdaptiveField3D&) const override;
  const PressureEquilibriumPositivityStatistics3D&
  cumulativeStatistics() const noexcept {
    return hook_.cumulativeStatistics();
  }
  void resetStatistics() const noexcept { hook_.resetStatistics(); }

 private:
  PressureEquilibriumPositivityHook3D hook_;
};
struct AdaptiveTransferPositivityStatistics3D {
  std::uint64_t refinedFamilies = 0, limitedRefinedFamilies = 0;
  std::uint64_t coarsenedCells = 0, limitedCoarsenedCells = 0;
  double minimumScaling = 1;
};
// Shared by serial and distributed family transfers. No mean clipping or
// component-based reset of theta. Cells must already have the stated common
// physical mean (one parent, or all eight children as a group).
double limitAdaptiveTransferGroup3D(
    const PressureEquilibriumMulticomponentEulerEquation3D&, AdaptiveField3D&,
    const std::vector<int>& cells, const Eigen::VectorXd& physicalMean,
    AdaptivePressureEquilibriumFloors3D, const CellId3D& parent);
// Complete serial partitions. All new descendants of an old leaf share ONE
// scaling factor toward the old physical mean, including multi-level
// refinement. No composition-derived overwrite of independent theta and no mean
// clipping. Failure rejects the candidate and leaves the old field/forest
// unchanged.
AdaptiveField3D transferPressureEquilibriumWithPositivity3D(
    const OrthonormalLegendre3D&,
    const PressureEquilibriumMulticomponentEulerEquation3D&,
    const AdaptiveField3D& oldState, const AdaptiveLeafGeometry3D& oldGeometry,
    const OctForest3D& newForest, const AdaptiveLeafGeometry3D& newGeometry,
    AdaptivePressureEquilibriumFloors3D floors = {},
    AdaptiveTransferPositivityStatistics3D* statistics = nullptr);
} // namespace dgsem
