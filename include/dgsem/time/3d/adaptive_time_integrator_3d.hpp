#pragma once
#include "dgsem/operators/3d/adaptive_spatial_operator_3d.hpp"

namespace dgsem {
class AdaptiveHyperbolicParabolicOperator3D;
class AdaptiveHyperbolicStageHook3D {
 public:
  virtual ~AdaptiveHyperbolicStageHook3D() = default;
  virtual void apply(const AdaptiveDGSpatialOperator3D&,
                     AdaptiveField3D&) const = 0;
};
class NoOpAdaptiveStageHook3D final : public AdaptiveHyperbolicStageHook3D {
 public:
  void apply(const AdaptiveDGSpatialOperator3D&,
             AdaptiveField3D&) const override {}
};
// Fixed leaf snapshot. Every RHS and stage hook uses the actual RK stage.
// The caller's initial field stays unchanged, including when a stage fails.
class AdaptiveRK4Integrator3D final {
 public:
  AdaptiveField3D advance(const AdaptiveDGSpatialOperator3D&,
                          const AdaptiveField3D&, double time, double dt) const;
  AdaptiveField3D advance(const AdaptiveDGSpatialOperator3D&,
                          const AdaptiveField3D&, double time, double dt,
                          const AdaptiveHyperbolicStageHook3D&) const;
  AdaptiveField3D advance(const AdaptiveHyperbolicParabolicOperator3D&,
                          const AdaptiveField3D&, double time, double dt) const;
  AdaptiveField3D advance(const AdaptiveHyperbolicParabolicOperator3D&,
                          const AdaptiveField3D&, double time, double dt,
                          const AdaptiveHyperbolicStageHook3D&) const;
};
class AdaptiveSSPRK3Integrator3D final {
 public:
  AdaptiveField3D advance(const AdaptiveDGSpatialOperator3D&,
                          const AdaptiveField3D&, double time, double dt,
                          const AdaptiveHyperbolicStageHook3D&) const;
  AdaptiveField3D advance(const AdaptiveHyperbolicParabolicOperator3D&,
                          const AdaptiveField3D&, double time, double dt,
                          const AdaptiveHyperbolicStageHook3D&) const;
};
struct AdaptivePositivityRetryOptions3D {
  int maximumRetries = 8;
  double reductionFactor = .5;
  double minimumDt = 1e-14;
};
struct AdaptiveAcceptedStep3D {
  AdaptiveField3D state;
  double dt;
  int rejectedAttempts;
};
// Retries only typed positivity failures. Mesh/topology/programming failures
// propagate immediately; retries always restart from the original snapshot.
AdaptiveAcceptedStep3D
advanceAdaptiveSSPRK3WithRetry(const AdaptiveDGSpatialOperator3D&,
                               const AdaptiveField3D&, double time, double dt,
                               const AdaptiveHyperbolicStageHook3D&,
                               AdaptivePositivityRetryOptions3D options = {});
AdaptiveAcceptedStep3D
advanceAdaptiveSSPRK3WithRetry(const AdaptiveHyperbolicParabolicOperator3D&,
                               const AdaptiveField3D&, double time, double dt,
                               const AdaptiveHyperbolicStageHook3D&,
                               AdaptivePositivityRetryOptions3D options = {});
} // namespace dgsem
