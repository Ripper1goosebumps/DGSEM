#pragma once
#include "dgsem/operators/3d/adaptive_br1_parabolic_operator_3d.hpp"

namespace dgsem {
// Source terms belong to the hyperbolic RHS and are added exactly once.
// HG/FV modifies only the hyperbolic volume; BR1 uses the full stage state.
class AdaptiveHyperbolicParabolicOperator3D final {
 public:
  explicit AdaptiveHyperbolicParabolicOperator3D(
      std::shared_ptr<AdaptiveBR1ParabolicOperator3D> parabolic);
  AdaptiveHyperbolicParabolicOperator3D(
      std::shared_ptr<const AdaptiveDGSpatialOperator3D> hyperbolic,
      std::shared_ptr<AdaptiveBR1ParabolicOperator3D> parabolic);
  const AdaptiveDGSpatialOperator3D& hyperbolicOperator() const noexcept;
  const AdaptiveBR1ParabolicOperator3D& parabolicOperator() const noexcept;
  AdaptiveField3D
  computeRHS(const AdaptiveField3D&, double time = 0,
             AdaptiveRHSStatistics3D* statistics = nullptr) const;
  AdaptiveField3D computeHyperbolicRHS(const AdaptiveField3D&,
                                       double time = 0) const;
  AdaptiveField3D computeParabolicRHS(
      const AdaptiveField3D&, double time = 0,
      AdaptiveParabolicStatistics3D* statistics = nullptr) const;
  double estimateHyperbolicDt(const AdaptiveField3D&, double cfl) const;
  double estimateParabolicDt(const AdaptiveField3D&, double cfl) const;
  double estimateHyperbolicParabolicDt(const AdaptiveField3D&, double cfl,
                                       double cflParabolic) const;

 private:
  std::shared_ptr<AdaptiveBR1ParabolicOperator3D> parabolic_;
};
} // namespace dgsem
