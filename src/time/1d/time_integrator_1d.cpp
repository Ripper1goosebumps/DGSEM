#include "dgsem/time/1d/time_integrator_1d.hpp"

#include "dgsem/operators/1d/spatial_operator_1d.hpp"

#include <stdexcept>

namespace dgsem {

void NoOpHyperbolicStageHook1D::apply(const DGSpatialOperator1D& spatial,
                                      Field1D& state) const {
  (void)spatial;
  (void)state;
}

void HyperbolicTimeIntegrator1D::stepHyperbolic(const DGSpatialOperator1D& spatial,
                                                Field1D& state, double dt) const {
  static const NoOpHyperbolicStageHook1D noOpStageHook;
  stepHyperbolic(spatial, state, dt, noOpStageHook);
}

void RK4Integrator1D::stepHyperbolic(const DGSpatialOperator1D& spatial,
                                     Field1D& state, double dt,
                                     const HyperbolicStageHook1D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK4Integrator1D::stepHyperbolic requires dt > 0.");
  }

  const Field1D k1 = spatial.computeHyperbolicRHS(state);
  Field1D u1 = state + 0.5 * dt * k1;
  stageHook.apply(spatial, u1);
  const Field1D k2 = spatial.computeHyperbolicRHS(u1);
  Field1D u2 = state + 0.5 * dt * k2;
  stageHook.apply(spatial, u2);
  const Field1D k3 = spatial.computeHyperbolicRHS(u2);
  Field1D u3 = state + dt * k3;
  stageHook.apply(spatial, u3);
  const Field1D k4 = spatial.computeHyperbolicRHS(u3);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  stageHook.apply(spatial, state);
}

void SSPRK3Integrator1D::stepHyperbolic(const DGSpatialOperator1D& spatial,
                                        Field1D& state, double dt,
                                        const HyperbolicStageHook1D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK3Integrator1D::stepHyperbolic requires dt > 0.");
  }

  const Field1D u0 = state;

  Field1D u1 = u0 + dt * spatial.computeHyperbolicRHS(u0);
  stageHook.apply(spatial, u1);
  Field1D u2 =
      0.75 * u0 + 0.25 * (u1 + dt * spatial.computeHyperbolicRHS(u1));
  stageHook.apply(spatial, u2);
  Field1D u3 = (1.0 / 3.0) * u0 +
               (2.0 / 3.0) * (u2 + dt * spatial.computeHyperbolicRHS(u2));
  stageHook.apply(spatial, u3);

  state = std::move(u3);
}

void BackwardEulerParabolicIntegrator1D::stepParabolic(
    const DGSpatialOperator1D& spatial, Field1D& state, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "BackwardEulerParabolicIntegrator1D::stepParabolic requires dt > 0.");
  }

  state = spatial.solveParabolicImplicitSystem(state, dt);
}

}  // namespace dgsem
