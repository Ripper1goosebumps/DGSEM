#include "dgsem/time/3d/distributed_adaptive_time_integrator_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include <cmath>
#include <memory>

namespace dgsem {
void DistributedAdaptivePressureEquilibriumPositivityHook3D::apply(
    const DistributedAdaptiveDGSpatialOperator3D& h, AdaptiveField3D& u) const {
  std::unique_ptr<AdaptiveField3D> candidate;
  adaptiveMPICollectiveTry3D(
      h.communicator(), "AMR3D positivity candidate", [&] {
        if (u.layout() != h.layout())
          throw std::invalid_argument("Distributed positivity layout mismatch");
        candidate = std::make_unique<AdaptiveField3D>(u);
      });
  adaptiveMPICollectiveTry3D(
      h.communicator(), "AMR3D collective pressure-equilibrium positivity",
      [&] {
        hook_.applyToGeometryWithMPI(h.reference(), h.equation(),
                                     h.ownedJacobians(), candidate->values(),
                                     h.communicator());
      });
  u = std::move(*candidate);
}
namespace {
void validateStep(const DistributedAdaptiveDGSpatialOperator3D& h, double time,
                  double dt) {
  adaptiveMPICollectiveTry3D(h.communicator(), "AMR3D MPI RK validation", [&] {
    if (!std::isfinite(time) || !std::isfinite(dt) || dt <= 0 ||
        !std::isfinite(time + dt) || time + dt == time)
      throw std::invalid_argument("Invalid distributed RK time/dt");
  });
  const double minimum = mpiAllReduceMin(dt, h.communicator()),
               maximum = mpiAllReduceMax(dt, h.communicator());
  const double tmin = mpiAllReduceMin(time, h.communicator()),
               tmax = mpiAllReduceMax(time, h.communicator());
  if (minimum != maximum || tmin != tmax)
    throw std::invalid_argument(
        "All AMR3D ranks must advance with the same time/dt");
}
AdaptiveField3D stageRHS(const DistributedAdaptiveDGSpatialOperator3D& h,
                         const AdaptiveField3D& u, double time,
                         const DistributedAdaptiveStageHook3D& hook) {
  auto result = h.computeRHS(u, time);
  adaptiveMPICollectiveTry3D(h.communicator(), "AMR3D RHS observer",
                             [&] { hook.afterRHS(h, u, time, nullptr); });
  return result;
}
AdaptiveField3D
stageRHS(const DistributedAdaptiveHyperbolicParabolicOperator3D& system,
         const AdaptiveField3D& u, double time,
         const DistributedAdaptiveStageHook3D& hook) {
  AdaptiveParabolicStatistics3D stats;
  const auto& h = system.hyperbolicOperator();
  auto result = system.computeRHS(u, time, nullptr, &stats);
  adaptiveMPICollectiveTry3D(h.communicator(), "AMR3D NS RHS observer",
                             [&] { hook.afterRHS(h, u, time, &stats); });
  return result;
}
template <class System>
AdaptiveField3D advance(const System& system,
                        const DistributedAdaptiveDGSpatialOperator3D& h,
                        const AdaptiveField3D& initial, double time, double dt,
                        const DistributedAdaptiveStageHook3D& hook, bool rk4) {
  validateStep(h, time, dt);
  std::unique_ptr<AdaptiveField3D> base, stage;
  auto guard = [&](auto f) {
    adaptiveMPICollectiveTry3D(h.communicator(),
                               "AMR3D RK stage arithmetic/hook", f);
  };
  guard([&] {
    base = std::make_unique<AdaptiveField3D>(initial);
    stage = std::make_unique<AdaptiveField3D>(initial);
  });
  guard([&] { hook.apply(h, *base); });
  // Synchronize local user-hook failures before the next communicating RHS.
  const auto k1 = stageRHS(system, *base, time, hook);
  guard([&] {
    stage->values() = base->values() + (rk4 ? .5 * dt : dt) * k1.values();
  });
  guard([&] { hook.apply(h, *stage); });
  const auto k2 = stageRHS(system, *stage, time + (rk4 ? .5 * dt : dt), hook);
  if (rk4) {
    guard([&] { stage->values() = base->values() + (.5 * dt) * k2.values(); });
    guard([&] { hook.apply(h, *stage); });
    const auto k3 = stageRHS(system, *stage, time + .5 * dt, hook);
    guard([&] { stage->values() = base->values() + dt * k3.values(); });
    guard([&] { hook.apply(h, *stage); });
    const auto k4 = stageRHS(system, *stage, time + dt, hook);
    guard([&] {
      stage->values() =
          base->values() + (dt / 6) * (k1.values() + 2 * k2.values() +
                                       2 * k3.values() + k4.values());
    });
  } else {
    guard([&] {
      stage->values() =
          .75 * base->values() + .25 * (stage->values() + dt * k2.values());
    });
    guard([&] { hook.apply(h, *stage); });
    const auto k3 = stageRHS(system, *stage, time + .5 * dt, hook);
    guard([&] {
      stage->values() = (1. / 3) * base->values() +
                        (2. / 3) * (stage->values() + dt * k3.values());
    });
  }
  guard([&] { hook.apply(h, *stage); });
  return std::move(*stage);
}
template <class System>
AdaptiveAcceptedStep3D retry(const System& system,
                             const DistributedAdaptiveDGSpatialOperator3D& h,
                             const AdaptiveField3D& u, double time, double dt,
                             const DistributedAdaptiveStageHook3D& hook,
                             AdaptivePositivityRetryOptions3D options) {
  adaptiveMPICollectiveTry3D(h.communicator(), "AMR3D retry options", [&] {
    if (options.maximumRetries < 0 || !std::isfinite(options.reductionFactor) ||
        options.reductionFactor <= 0 || options.reductionFactor >= 1 ||
        !std::isfinite(options.minimumDt) || options.minimumDt <= 0)
      throw std::invalid_argument("Invalid distributed retry options");
  });
  const auto r = amr_mpi3d::gatherWords(
      {static_cast<std::uint64_t>(options.maximumRetries)}, h.communicator());
  for (auto n : r)
    if (n != r.front())
      throw std::invalid_argument("Retry budgets differ across AMR3D ranks");
  if (mpiAllReduceMin(options.reductionFactor, h.communicator()) !=
          mpiAllReduceMax(options.reductionFactor, h.communicator()) ||
      mpiAllReduceMin(options.minimumDt, h.communicator()) !=
          mpiAllReduceMax(options.minimumDt, h.communicator()))
    throw std::invalid_argument("Retry factors/floors differ across ranks");
  for (int rejected = 0;; ++rejected)
    try {
      return {advance(system, h, u, time, dt, hook, false), dt, rejected};
    } catch (const HyperbolicPositivityFailure3D&) {
      if (rejected >= options.maximumRetries ||
          dt * options.reductionFactor < options.minimumDt ||
          time + dt * options.reductionFactor == time)
        throw;
      dt *= options.reductionFactor;
    }
}
} // namespace
AdaptiveField3D DistributedAdaptiveRK4Integrator3D::advance(
    const DistributedAdaptiveDGSpatialOperator3D& s, const AdaptiveField3D& u,
    double t, double dt, const DistributedAdaptiveStageHook3D& hook) const {
  return dgsem::advance(s, s, u, t, dt, hook, true);
}
AdaptiveField3D DistributedAdaptiveRK4Integrator3D::advance(
    const DistributedAdaptiveHyperbolicParabolicOperator3D& s,
    const AdaptiveField3D& u, double t, double dt,
    const DistributedAdaptiveStageHook3D& hook) const {
  return dgsem::advance(s, s.hyperbolicOperator(), u, t, dt, hook, true);
}
AdaptiveField3D DistributedAdaptiveSSPRK3Integrator3D::advance(
    const DistributedAdaptiveDGSpatialOperator3D& s, const AdaptiveField3D& u,
    double t, double dt, const DistributedAdaptiveStageHook3D& hook) const {
  return dgsem::advance(s, s, u, t, dt, hook, false);
}
AdaptiveField3D DistributedAdaptiveSSPRK3Integrator3D::advance(
    const DistributedAdaptiveHyperbolicParabolicOperator3D& s,
    const AdaptiveField3D& u, double t, double dt,
    const DistributedAdaptiveStageHook3D& hook) const {
  return dgsem::advance(s, s.hyperbolicOperator(), u, t, dt, hook, false);
}
AdaptiveAcceptedStep3D advanceDistributedAdaptiveSSPRK3WithRetry(
    const DistributedAdaptiveDGSpatialOperator3D& s, const AdaptiveField3D& u,
    double t, double dt, const DistributedAdaptiveStageHook3D& hook,
    AdaptivePositivityRetryOptions3D options) {
  return retry(s, s, u, t, dt, hook, options);
}
AdaptiveAcceptedStep3D advanceDistributedAdaptiveSSPRK3WithRetry(
    const DistributedAdaptiveHyperbolicParabolicOperator3D& s,
    const AdaptiveField3D& u, double t, double dt,
    const DistributedAdaptiveStageHook3D& hook,
    AdaptivePositivityRetryOptions3D options) {
  return retry(s, s.hyperbolicOperator(), u, t, dt, hook, options);
}
} // namespace dgsem
