#pragma once
#include "dgsem/operators/3d/distributed_adaptive_spatial_operator_3d.hpp"
#include "dgsem/operators/3d/adaptive_br1_parabolic_operator_3d.hpp"

namespace dgsem {
class DistributedAdaptiveBR1ParabolicOperator3D final {
 public:
  DistributedAdaptiveBR1ParabolicOperator3D(
      std::shared_ptr<const DistributedAdaptiveDGSpatialOperator3D>,
      std::shared_ptr<CompressibleViscousDiffusionModel3D>,
      std::shared_ptr<ParabolicBoundaryCondition3D> =
          std::make_shared<ParabolicBoundaryRegistry3D>());
  const DistributedAdaptiveDGSpatialOperator3D&
  hyperbolicOperator() const noexcept {
    return *hyperbolic_;
  }
  const CompressibleViscousDiffusionModel3D& diffusion() const noexcept {
    return *diffusion_;
  }
  ParabolicGradient3D computeGradient(const AdaptiveField3D&,
                                      double time = 0) const;
  // Boundary statistics are RANK-LOCAL; reduce their integrals explicitly.
  AdaptiveField3D computeParabolicRHS(
      const AdaptiveField3D&, double time = 0,
      AdaptiveParabolicStatistics3D* localStatistics = nullptr) const;
  double estimateParabolicDt(const AdaptiveField3D&, double cfl) const;

 private:
  friend class DistributedAdaptiveHyperbolicParabolicOperator3D;
  double jointDt(const AdaptiveField3D&, double, double) const;
  AdaptiveField3D assemble(const AdaptiveField3D&, double, bool,
                           AdaptiveRHSStatistics3D*,
                           AdaptiveParabolicStatistics3D*) const;
  std::shared_ptr<const DistributedAdaptiveDGSpatialOperator3D> hyperbolic_;
  std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion_;
  std::shared_ptr<AdaptiveBR1ParabolicOperator3D> local_;
};
class DistributedAdaptiveHyperbolicParabolicOperator3D final {
 public:
  explicit DistributedAdaptiveHyperbolicParabolicOperator3D(
      std::shared_ptr<DistributedAdaptiveBR1ParabolicOperator3D>);
  const DistributedAdaptiveDGSpatialOperator3D&
  hyperbolicOperator() const noexcept {
    return parabolic_->hyperbolicOperator();
  }
  const DistributedAdaptiveBR1ParabolicOperator3D&
  parabolicOperator() const noexcept {
    return *parabolic_;
  }
  AdaptiveField3D computeRHS(
      const AdaptiveField3D&, double time = 0,
      AdaptiveRHSStatistics3D* localStatistics = nullptr,
      AdaptiveParabolicStatistics3D* parabolicStatistics = nullptr) const;
  AdaptiveField3D computeParabolicRHS(
      const AdaptiveField3D&, double time = 0,
      AdaptiveParabolicStatistics3D* localStatistics = nullptr) const;
  double estimateHyperbolicDt(const AdaptiveField3D&, double cfl) const;
  double estimateParabolicDt(const AdaptiveField3D&, double cfl) const;
  double estimateHyperbolicParabolicDt(const AdaptiveField3D&, double cfl,
                                       double cflViscous) const;

 private:
  std::shared_ptr<DistributedAdaptiveBR1ParabolicOperator3D> parabolic_;
};
} // namespace dgsem
