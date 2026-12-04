#include "dgsem/time/3d/adaptive_time_integrator_3d.hpp"
#include "dgsem/operators/3d/adaptive_hyperbolic_parabolic_operator_3d.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"
#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {
void validateStep(double time, double dt) {
  if (!std::isfinite(time) || !std::isfinite(dt) || dt <= 0 ||
      !std::isfinite(time + dt) || time + dt == time)
    throw std::invalid_argument(
        "Adaptive RK requires a finite, representable positive time step.");
}
template <class System>
AdaptiveField3D rk4(const System& spatial, const AdaptiveDGSpatialOperator3D& h,
                    const AdaptiveField3D& initial, double time, double dt,
                    const AdaptiveHyperbolicStageHook3D& hook) {
  validateStep(time, dt);
  auto base = initial;
  hook.apply(h, base);
  const auto k1 = spatial.computeRHS(base, time);
  auto stage = base;
  stage.values() = base.values() + (.5 * dt) * k1.values();
  hook.apply(h, stage);
  const auto k2 = spatial.computeRHS(stage, time + .5 * dt);
  stage.values() = base.values() + (.5 * dt) * k2.values();
  hook.apply(h, stage);
  const auto k3 = spatial.computeRHS(stage, time + .5 * dt);
  stage.values() = base.values() + dt * k3.values();
  hook.apply(h, stage);
  const auto k4 = spatial.computeRHS(stage, time + dt);
  auto result = base;
  result.values() = base.values() + (dt / 6) * (k1.values() + 2 * k2.values() +
                                                2 * k3.values() + k4.values());
  hook.apply(h, result);
  return result;
}
template <class System>
AdaptiveField3D ssp3(const System& spatial,
                     const AdaptiveDGSpatialOperator3D& h,
                     const AdaptiveField3D& initial, double time, double dt,
                     const AdaptiveHyperbolicStageHook3D& hook) {
  validateStep(time, dt);
  auto base = initial;
  hook.apply(h, base);
  auto stage = base;
  stage.values() = base.values() + dt * spatial.computeRHS(base, time).values();
  hook.apply(h, stage);
  stage.values() = .75 * base.values() +
                   .25 * (stage.values() +
                          dt * spatial.computeRHS(stage, time + dt).values());
  hook.apply(h, stage);
  stage.values() =
      (1. / 3) * base.values() +
      (2. / 3) * (stage.values() +
                  dt * spatial.computeRHS(stage, time + .5 * dt).values());
  hook.apply(h, stage);
  return stage;
}
template <class System>
AdaptiveAcceptedStep3D
retry(const System& spatial, const AdaptiveField3D& initial, double time,
      double dt, const AdaptiveHyperbolicStageHook3D& hook,
      AdaptivePositivityRetryOptions3D options) {
  validateStep(time, dt);
  if (options.maximumRetries < 0 || !std::isfinite(options.reductionFactor) ||
      !(options.reductionFactor > 0 && options.reductionFactor < 1) ||
      !std::isfinite(options.minimumDt) || options.minimumDt <= 0)
    throw std::invalid_argument("Invalid adaptive positivity retry options.");
  for (int rejected = 0;; ++rejected) {
    try {
      auto result = AdaptiveSSPRK3Integrator3D().advance(spatial, initial, time,
                                                         dt, hook);
      return {std::move(result), dt, rejected};
    } catch (const HyperbolicPositivityFailure3D&) {
      if (rejected >= options.maximumRetries ||
          dt * options.reductionFactor < options.minimumDt ||
          time + dt * options.reductionFactor == time)
        throw;
      dt *= options.reductionFactor;
    }
  }
}
} // namespace
AdaptiveField3D
AdaptiveRK4Integrator3D::advance(const AdaptiveDGSpatialOperator3D& spatial,
                                 const AdaptiveField3D& initial, double time,
                                 double dt) const {
  const NoOpAdaptiveStageHook3D hook{};
  return rk4(spatial, spatial, initial, time, dt, hook);
}
AdaptiveField3D AdaptiveRK4Integrator3D::advance(
    const AdaptiveDGSpatialOperator3D& spatial, const AdaptiveField3D& initial,
    double time, double dt, const AdaptiveHyperbolicStageHook3D& hook) const {
  return rk4(spatial, spatial, initial, time, dt, hook);
}
AdaptiveField3D AdaptiveSSPRK3Integrator3D::advance(
    const AdaptiveDGSpatialOperator3D& spatial, const AdaptiveField3D& initial,
    double time, double dt, const AdaptiveHyperbolicStageHook3D& hook) const {
  return ssp3(spatial, spatial, initial, time, dt, hook);
}
AdaptiveAcceptedStep3D advanceAdaptiveSSPRK3WithRetry(
    const AdaptiveDGSpatialOperator3D& spatial, const AdaptiveField3D& initial,
    double time, double dt, const AdaptiveHyperbolicStageHook3D& hook,
    AdaptivePositivityRetryOptions3D options) {
  return retry(spatial, initial, time, dt, hook, options);
}
AdaptiveField3D AdaptiveRK4Integrator3D::advance(
    const AdaptiveHyperbolicParabolicOperator3D& spatial,
    const AdaptiveField3D& initial, double time, double dt) const {
  const NoOpAdaptiveStageHook3D hook{};
  return rk4(spatial, spatial.hyperbolicOperator(), initial, time, dt, hook);
}
AdaptiveField3D AdaptiveRK4Integrator3D::advance(
    const AdaptiveHyperbolicParabolicOperator3D& spatial,
    const AdaptiveField3D& initial, double time, double dt,
    const AdaptiveHyperbolicStageHook3D& hook) const {
  return rk4(spatial, spatial.hyperbolicOperator(), initial, time, dt, hook);
}
AdaptiveField3D AdaptiveSSPRK3Integrator3D::advance(
    const AdaptiveHyperbolicParabolicOperator3D& spatial,
    const AdaptiveField3D& initial, double time, double dt,
    const AdaptiveHyperbolicStageHook3D& hook) const {
  return ssp3(spatial, spatial.hyperbolicOperator(), initial, time, dt, hook);
}
AdaptiveAcceptedStep3D advanceAdaptiveSSPRK3WithRetry(
    const AdaptiveHyperbolicParabolicOperator3D& spatial,
    const AdaptiveField3D& initial, double time, double dt,
    const AdaptiveHyperbolicStageHook3D& hook,
    AdaptivePositivityRetryOptions3D options) {
  return retry(spatial, initial, time, dt, hook, options);
}
} // namespace dgsem
