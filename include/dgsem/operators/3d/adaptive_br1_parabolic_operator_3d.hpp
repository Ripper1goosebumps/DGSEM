#pragma once
#include "dgsem/operators/3d/adaptive_spatial_operator_3d.hpp"
#include "dgsem/operators/3d/parabolic_operator_3d.hpp"

namespace dgsem {
struct AdaptiveParabolicStatistics3D {
  // Integral of physical outward Fv.n at registered boundaries. Periodic
  // interfaces/mortars are internal. integral(rhs) must equal this vector.
  Eigen::VectorXd boundaryFluxIntegral;
};
// Immutable complete serial snapshot, bound to and retaining the validated
// hyperbolic mesh. Geometry is shared, not duplicated; no MPI exchanges here.
class AdaptiveBR1ParabolicOperator3D final {
 public:
  AdaptiveBR1ParabolicOperator3D(
      std::shared_ptr<const AdaptiveDGSpatialOperator3D> hyperbolic,
      std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion,
      std::shared_ptr<ParabolicBoundaryCondition3D> boundary =
          std::make_shared<ParabolicBoundaryRegistry3D>());
  ~AdaptiveBR1ParabolicOperator3D();
  AdaptiveBR1ParabolicOperator3D(AdaptiveBR1ParabolicOperator3D&&) noexcept;
  AdaptiveBR1ParabolicOperator3D&
  operator=(AdaptiveBR1ParabolicOperator3D&&) noexcept;
  AdaptiveBR1ParabolicOperator3D(const AdaptiveBR1ParabolicOperator3D&) =
      delete;
  AdaptiveBR1ParabolicOperator3D&
  operator=(const AdaptiveBR1ParabolicOperator3D&) = delete;
  const AdaptiveDGSpatialOperator3D& hyperbolicOperator() const noexcept;
  const OrthonormalLegendre3D& reference() const noexcept;
  const AdaptiveLeafGeometry3D& geometry() const noexcept;
  const AdaptiveLeafLayout3D& layout() const noexcept;
  const CompressibleViscousDiffusionModel3D& diffusion() const noexcept;
  const ParabolicBoundaryCondition3D& parabolicBoundary() const noexcept;
  int numVariables() const noexcept;
  int numGradientVariables() const noexcept;
  int numElements() const noexcept;
  int numNodesPerElement() const noexcept;
  AdaptiveField3D computeGradientVariables(const AdaptiveField3D&) const;
  // Gradient fields have the same immutable leaf ordering as layout().
  ParabolicGradient3D computeGradient(const AdaptiveField3D&,
                                      double time = 0) const;
  AdaptiveField3D computeParabolicRHS(
      const AdaptiveField3D&, double time = 0,
      AdaptiveParabolicStatistics3D* statistics = nullptr) const;
  double estimateParabolicDt(const AdaptiveField3D&, double cflParabolic) const;

 private:
  friend class DistributedAdaptiveBR1ParabolicOperator3D;
  AdaptiveField3D rhsFromFluxes(const AdaptiveField3D&, const AdaptiveField3D&,
                                const ParabolicGradient3D&,
                                const ViscousFluxField3D&, double,
                                AdaptiveParabolicStatistics3D*) const;
  struct Storage;
  std::unique_ptr<Storage> storage_;
};
} // namespace dgsem
