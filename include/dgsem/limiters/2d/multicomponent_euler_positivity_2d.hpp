#pragma once

#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"

namespace dgsem {

class MulticomponentEulerEquation2D;

// Positivity projection for a coarse multicomponent Euler face evaluated on
// one fine-half mortar. One coefficient is used for the full conservative
// state, preserving the coarse polynomial's constant mode.
EulerMortarProjectionResult2D
projectAdmissibleMulticomponentEulerMortarState2D(
    const MulticomponentEulerEquation2D& equation,
    const Eigen::MatrixXd& forward,
    const Eigen::MatrixXd& coarseFaceState,
    const Eigen::VectorXd& coarseCellAverage,
    const EulerMortarDiagnosticContext2D& context,
    double partialDensityFloor = 1.0e-12,
    double pressureFloor = 1.0e-12);

// Owner-local limiter for distributed quadtree AMR. Every stage is limited
// about the physical Jacobian-weighted cell mean. After refinement, all four
// children share one theta about the old parent's mean, which preserves the
// transferred integral across the sibling family.
class DistributedAdaptiveMulticomponentEulerPositivityPreservingHook2D final
    : public DistributedAdaptiveHyperbolicStageHook2D {
 public:
  DistributedAdaptiveMulticomponentEulerPositivityPreservingHook2D(
      double partialDensityFloor = 1.0e-12,
      double pressureFloor = 1.0e-12);

  std::string name() const override {
    return "DistributedAdaptiveMulticomponentEulerPositivity";
  }

  void apply(
      const AdaptiveDGSpatialOperator2D& spatial, Field2D& localState,
      const ElementGeometryCache2D& localGeometry,
      const DistributedLeafDirectory2D& directory) const override;

  void applyAfterAMRTransfer(
      const AdaptiveDGSpatialOperator2D& spatial,
      const Field2D& oldLocalState,
      const ElementGeometryCache2D& oldLocalGeometry,
      const DistributedLeafDirectory2D& oldDirectory,
      Field2D& newLocalState,
      const ElementGeometryCache2D& newLocalGeometry,
      const DistributedLeafDirectory2D& newDirectory,
      const std::vector<CellId2D>& refinedParents,
      const std::vector<CellId2D>& coarsenedParents) const override;

  double partialDensityFloor() const noexcept {
    return partialDensityFloor_;
  }
  double pressureFloor() const noexcept { return pressureFloor_; }

 private:
  double partialDensityFloor_ = 0.0;
  double pressureFloor_ = 0.0;
};

}  // namespace dgsem
