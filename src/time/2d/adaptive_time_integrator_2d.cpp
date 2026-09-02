#include "dgsem/time/2d/adaptive_time_integrator_2d.hpp"

#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

constexpr std::array<double, 5> kCarpenterKennedy2N54A = {
    0.0,
    567301805773.0 / 1357537059087.0,
    2404267990393.0 / 2016746695238.0,
    3550918686646.0 / 2091501179385.0,
    1275806237668.0 / 842570457699.0};
constexpr std::array<double, 5> kCarpenterKennedy2N54B = {
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0};
constexpr std::array<double, 5> kCarpenterKennedy2N54C = {
    0.0,
    1432997174477.0 / 9575080441755.0,
    2526269341429.0 / 6820363962896.0,
    2006345519317.0 / 3224310063776.0,
    2802321613138.0 / 2924317926251.0};

void validateTimeStep(double time, double dt, const char* context) {
  if (!std::isfinite(time)) {
    throw std::invalid_argument(std::string(context) +
                                " requires finite time.");
  }
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument(std::string(context) +
                                " requires finite dt > 0.");
  }
}

void applyStageHookChecked(
    const AdaptiveHyperbolicStageHook2D& stageHook,
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    const AdaptiveLeafLayout2D& fixedLayout) {
  stageHook.apply(spatial, state, geometry, connectivity);
  if (state.layout() != fixedLayout ||
      state.numVars() != spatial.numVariables() ||
      state.numNodesPerElement() != spatial.numNodesPerElement() ||
      state.numElements() != fixedLayout.numElements()) {
    throw std::logic_error(
        "Adaptive stage hook changed the fixed Runge--Kutta leaf layout or "
        "field shape.");
  }
  for (int variable = 0; variable < state.numVars(); ++variable) {
    if (state.var(variable).rows() != state.numNodesPerElement() ||
        state.var(variable).cols() != state.numElements()) {
      throw std::logic_error(
          "Adaptive stage hook changed a field matrix shape.");
    }
  }
}

AdaptiveField2D evaluateRHS(
    const AdaptiveDGSpatialOperator2D& spatial,
    const AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time) {
  return spatial.computeHyperbolicRHS(state, geometry, connectivity, time);
}

}  // namespace

void AdaptiveHyperbolicStageHook2D::applyAfterAMRTransfer(
    const AdaptiveDGSpatialOperator2D& spatial,
    const AdaptiveField2D& oldState,
    const AdaptiveLeafGeometry2D& oldGeometry,
    AdaptiveField2D& newState,
    const AdaptiveLeafGeometry2D& newGeometry,
    const QuadForestConnectivity2D& newConnectivity,
    const std::vector<CellId2D>& refinedParents,
    const std::vector<CellId2D>& coarsenedParents) const {
  (void)oldState;
  (void)oldGeometry;
  (void)refinedParents;
  (void)coarsenedParents;
  apply(spatial, newState, newGeometry, newConnectivity);
}

void NoOpAdaptiveHyperbolicStageHook2D::apply(
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity) const {
  (void)spatial;
  (void)state;
  (void)geometry;
  (void)connectivity;
}

void AdaptiveHyperbolicTimeIntegrator2D::stepHyperbolic(
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time, double dt) const {
  static const NoOpAdaptiveHyperbolicStageHook2D noOpStageHook;
  stepHyperbolic(spatial, state, geometry, connectivity, time, dt,
                 noOpStageHook);
}

void AdaptiveRK1Integrator2D::stepHyperbolic(
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time, double dt,
    const AdaptiveHyperbolicStageHook2D& stageHook) const {
  validateTimeStep(time, dt, "AdaptiveRK1Integrator2D");
  const AdaptiveLeafLayout2D fixedLayout = state.layout();
  state.values() +=
      dt * evaluateRHS(spatial, state, geometry, connectivity, time).values();
  applyStageHookChecked(stageHook, spatial, state, geometry, connectivity,
                        fixedLayout);
}

void AdaptiveRK4Integrator2D::stepHyperbolic(
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time, double dt,
    const AdaptiveHyperbolicStageHook2D& stageHook) const {
  validateTimeStep(time, dt, "AdaptiveRK4Integrator2D");
  const AdaptiveLeafLayout2D fixedLayout = state.layout();
  const AdaptiveField2D u0 = state;
  const AdaptiveField2D k1 =
      evaluateRHS(spatial, u0, geometry, connectivity, time);

  AdaptiveField2D u1 = u0;
  u1.values() = u0.values() + 0.5 * dt * k1.values();
  applyStageHookChecked(stageHook, spatial, u1, geometry, connectivity,
                        fixedLayout);
  const AdaptiveField2D k2 =
      evaluateRHS(spatial, u1, geometry, connectivity, time + 0.5 * dt);

  AdaptiveField2D u2 = u0;
  u2.values() = u0.values() + 0.5 * dt * k2.values();
  applyStageHookChecked(stageHook, spatial, u2, geometry, connectivity,
                        fixedLayout);
  const AdaptiveField2D k3 =
      evaluateRHS(spatial, u2, geometry, connectivity, time + 0.5 * dt);

  AdaptiveField2D u3 = u0;
  u3.values() = u0.values() + dt * k3.values();
  applyStageHookChecked(stageHook, spatial, u3, geometry, connectivity,
                        fixedLayout);
  const AdaptiveField2D k4 =
      evaluateRHS(spatial, u3, geometry, connectivity, time + dt);

  state.values() =
      u0.values() +
      (dt / 6.0) * (k1.values() + 2.0 * k2.values() +
                    2.0 * k3.values() + k4.values());
  applyStageHookChecked(stageHook, spatial, state, geometry, connectivity,
                        fixedLayout);
}

void AdaptiveSSPRK3Integrator2D::stepHyperbolic(
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time, double dt,
    const AdaptiveHyperbolicStageHook2D& stageHook) const {
  validateTimeStep(time, dt, "AdaptiveSSPRK3Integrator2D");
  const AdaptiveLeafLayout2D fixedLayout = state.layout();
  const AdaptiveField2D u0 = state;

  AdaptiveField2D u1 = u0;
  u1.values() =
      u0.values() +
      dt * evaluateRHS(spatial, u0, geometry, connectivity, time).values();
  applyStageHookChecked(stageHook, spatial, u1, geometry, connectivity,
                        fixedLayout);

  AdaptiveField2D u2 = u0;
  u2.values() =
      0.75 * u0.values() +
      0.25 *
          (u1.values() +
           dt * evaluateRHS(spatial, u1, geometry, connectivity,
                            time + dt)
                    .values());
  applyStageHookChecked(stageHook, spatial, u2, geometry, connectivity,
                        fixedLayout);

  AdaptiveField2D u3 = u0;
  u3.values() =
      (1.0 / 3.0) * u0.values() +
      (2.0 / 3.0) *
          (u2.values() +
           dt * evaluateRHS(spatial, u2, geometry, connectivity,
                            time + 0.5 * dt)
                    .values());
  applyStageHookChecked(stageHook, spatial, u3, geometry, connectivity,
                        fixedLayout);
  state = std::move(u3);
}

void AdaptiveSSPRK54Integrator2D::stepHyperbolic(
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time, double dt,
    const AdaptiveHyperbolicStageHook2D& stageHook) const {
  validateTimeStep(time, dt, "AdaptiveSSPRK54Integrator2D");
  constexpr double beta10 = 0.39175222657189;
  constexpr double alpha20 = 0.444370493651235;
  constexpr double alpha21 = 0.555629506348765;
  constexpr double beta21 = 0.368410593050371;
  constexpr double alpha30 = 0.620101851488403;
  constexpr double alpha32 = 0.379898148511597;
  constexpr double beta32 = 0.251891774271694;
  constexpr double alpha40 = 0.178079954393132;
  constexpr double alpha43 = 0.821920045606868;
  constexpr double beta43 = 0.544974750228521;
  constexpr double alpha52 = 0.517231671970585;
  constexpr double alpha53 = 0.096059710526147;
  constexpr double beta53 = 0.06369246866629;
  constexpr double alpha54 = 0.386708617503269;
  constexpr double beta54 = 0.226007483236906;
  constexpr double c1 = 0.39175222657189;
  constexpr double c2 = 0.58607968931154;
  constexpr double c3 = 0.4745423631214;
  constexpr double c4 = 0.935010630967653;

  const AdaptiveLeafLayout2D fixedLayout = state.layout();
  const AdaptiveField2D u0 = state;
  AdaptiveField2D u2 = u0;
  u2.values() =
      u0.values() +
      beta10 * dt *
          evaluateRHS(spatial, u0, geometry, connectivity, time).values();
  applyStageHookChecked(stageHook, spatial, u2, geometry, connectivity,
                        fixedLayout);
  u2.values() =
      alpha20 * u0.values() + alpha21 * u2.values() +
      beta21 * dt *
          evaluateRHS(spatial, u2, geometry, connectivity, time + c1 * dt)
              .values();
  applyStageHookChecked(stageHook, spatial, u2, geometry, connectivity,
                        fixedLayout);

  AdaptiveField2D u3 = u0;
  u3.values() =
      alpha30 * u0.values() + alpha32 * u2.values() +
      beta32 * dt *
          evaluateRHS(spatial, u2, geometry, connectivity, time + c2 * dt)
              .values();
  applyStageHookChecked(stageHook, spatial, u3, geometry, connectivity,
                        fixedLayout);
  const AdaptiveField2D k3 =
      evaluateRHS(spatial, u3, geometry, connectivity, time + c3 * dt);

  AdaptiveField2D u4 = u0;
  u4.values() = alpha40 * u0.values() + alpha43 * u3.values() +
                beta43 * dt * k3.values();
  applyStageHookChecked(stageHook, spatial, u4, geometry, connectivity,
                        fixedLayout);

  AdaptiveField2D u5 = u0;
  u5.values() =
      alpha52 * u2.values() + alpha53 * u3.values() +
      beta53 * dt * k3.values() + alpha54 * u4.values() +
      beta54 * dt *
          evaluateRHS(spatial, u4, geometry, connectivity, time + c4 * dt)
              .values();
  applyStageHookChecked(stageHook, spatial, u5, geometry, connectivity,
                        fixedLayout);
  state = std::move(u5);
}

void AdaptiveCarpenterKennedy2N54Integrator2D::stepHyperbolic(
    const AdaptiveDGSpatialOperator2D& spatial,
    AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time, double dt,
    const AdaptiveHyperbolicStageHook2D& stageHook) const {
  validateTimeStep(time, dt,
                   "AdaptiveCarpenterKennedy2N54Integrator2D");
  const AdaptiveLeafLayout2D fixedLayout = state.layout();
  Field2D residual = Field2D::zerosLike(state.values());
  for (std::size_t stage = 0; stage < kCarpenterKennedy2N54A.size();
       ++stage) {
    const AdaptiveField2D rhs = evaluateRHS(
        spatial, state, geometry, connectivity,
        time + kCarpenterKennedy2N54C[stage] * dt);
    for (int variable = 0; variable < state.numVars(); ++variable) {
      residual.var(variable) =
          rhs.var(variable) -
          kCarpenterKennedy2N54A[stage] * residual.var(variable);
      state.var(variable) +=
          kCarpenterKennedy2N54B[stage] * dt * residual.var(variable);
    }
    applyStageHookChecked(stageHook, spatial, state, geometry, connectivity,
                          fixedLayout);
  }
}

}  // namespace dgsem
