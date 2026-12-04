#pragma once
#include "dgsem/operators/3d/distributed_adaptive_br1_parabolic_operator_3d.hpp"
#include "dgsem/limiters/3d/adaptive_pressure_equilibrium_positivity_3d.hpp"

namespace dgsem {
class DistributedAdaptiveStageHook3D {
 public:
  virtual ~DistributedAdaptiveStageHook3D() = default;
  // Any collectives inside a hook must include empty ranks too.
  virtual void apply(const DistributedAdaptiveDGSpatialOperator3D&,
                     AdaptiveField3D&) const = 0;
  // Called after each actual RHS evaluation, before the next stage. Optional
  // statistics are rank-local physical outward viscous flux integrals.
  virtual void afterRHS(const DistributedAdaptiveDGSpatialOperator3D&,
                        const AdaptiveField3D&, double,
                        const AdaptiveParabolicStatistics3D*) const {}
};
class NoOpDistributedAdaptiveStageHook3D final
    : public DistributedAdaptiveStageHook3D {
 public:
  void apply(const DistributedAdaptiveDGSpatialOperator3D&,
             AdaptiveField3D&) const override {}
};
class DistributedAdaptivePressureEquilibriumPositivityHook3D final
    : public DistributedAdaptiveStageHook3D {
 public:
  explicit DistributedAdaptivePressureEquilibriumPositivityHook3D(
      AdaptivePressureEquilibriumFloors3D f = {},
      double meanRepairTolerance = 0)
      : hook_(f.partialDensity, f.pressure, f.theta, f.density,
              meanRepairTolerance) {}
  void apply(const DistributedAdaptiveDGSpatialOperator3D&,
             AdaptiveField3D&) const override;
  const PressureEquilibriumPositivityStatistics3D&
  cumulativeStatistics() const noexcept {
    return hook_.cumulativeStatistics();
  }

 private:
  PressureEquilibriumPositivityHook3D hook_;
};
class DistributedAdaptiveRK4Integrator3D final {
 public:
  AdaptiveField3D advance(const DistributedAdaptiveDGSpatialOperator3D&,
                          const AdaptiveField3D&, double time, double dt,
                          const DistributedAdaptiveStageHook3D&) const;
  AdaptiveField3D
  advance(const DistributedAdaptiveHyperbolicParabolicOperator3D&,
          const AdaptiveField3D&, double time, double dt,
          const DistributedAdaptiveStageHook3D&) const;
};
class DistributedAdaptiveSSPRK3Integrator3D final {
 public:
  AdaptiveField3D advance(const DistributedAdaptiveDGSpatialOperator3D&,
                          const AdaptiveField3D&, double time, double dt,
                          const DistributedAdaptiveStageHook3D&) const;
  AdaptiveField3D
  advance(const DistributedAdaptiveHyperbolicParabolicOperator3D&,
          const AdaptiveField3D&, double time, double dt,
          const DistributedAdaptiveStageHook3D&) const;
};
AdaptiveAcceptedStep3D advanceDistributedAdaptiveSSPRK3WithRetry(
    const DistributedAdaptiveDGSpatialOperator3D&, const AdaptiveField3D&,
    double time, double dt, const DistributedAdaptiveStageHook3D&,
    AdaptivePositivityRetryOptions3D options = {});
AdaptiveAcceptedStep3D advanceDistributedAdaptiveSSPRK3WithRetry(
    const DistributedAdaptiveHyperbolicParabolicOperator3D&,
    const AdaptiveField3D&, double time, double dt,
    const DistributedAdaptiveStageHook3D&,
    AdaptivePositivityRetryOptions3D options = {});
} // namespace dgsem
