#include "dgsem/time/2d/time_integrator_2d.hpp"

#include "dgsem/operators/2d/hyperbolic_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"

#include <stdexcept>

namespace dgsem {

void NoOpHyperbolicStageHook2D::apply(const DGSpatialOperator2D& spatial,
                                      Field2D& state) const {
  (void)spatial;
  (void)state;
}

void HyperbolicTimeIntegrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                                Field2D& state,
                                                double dt) const {
  static const NoOpHyperbolicStageHook2D noOpStageHook;
  stepHyperbolic(spatial, state, 0.0, dt, noOpStageHook);
}

void HyperbolicTimeIntegrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                                Field2D& state, double time,
                                                double dt) const {
  static const NoOpHyperbolicStageHook2D noOpStageHook;
  stepHyperbolic(spatial, state, time, dt, noOpStageHook);
}

void HyperbolicTimeIntegrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                                Field2D& state, double dt,
                                                const HyperbolicStageHook2D& stageHook) const {
  stepHyperbolic(spatial, state, 0.0, dt, stageHook);
}

void HyperbolicTimeIntegrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  static const NoOpHyperbolicStageHook2D noOpStageHook;
  stepHyperbolicWithMPIInterfaceFaces(spatial, state, time, dt, localMesh,
                                      noOpStageHook, communicator);
}

void RK4Integrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                     Field2D& state,
                                     double time, double dt,
                                     const HyperbolicStageHook2D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("RK4Integrator2D::stepHyperbolic requires dt > 0.");
  }

  const Field2D k1 = spatial.computeHyperbolicRHS(state, time);
  Field2D u1 = state + 0.5 * dt * k1;
  stageHook.apply(spatial, u1);
  const Field2D k2 = spatial.computeHyperbolicRHS(u1, time + 0.5 * dt);
  Field2D u2 = state + 0.5 * dt * k2;
  stageHook.apply(spatial, u2);
  const Field2D k3 = spatial.computeHyperbolicRHS(u2, time + 0.5 * dt);
  Field2D u3 = state + dt * k3;
  stageHook.apply(spatial, u3);
  const Field2D k4 = spatial.computeHyperbolicRHS(u3, time + dt);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  stageHook.apply(spatial, state);
}

void RK4Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook, MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK4Integrator2D::stepHyperbolicWithMPIInterfaceFaces requires dt > 0.");
  }

  const Field2D k1 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      state, time, localMesh, communicator);
  Field2D u1 = state + 0.5 * dt * k1;
  stageHook.apply(spatial, u1);
  const Field2D k2 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      u1, time + 0.5 * dt, localMesh, communicator);
  Field2D u2 = state + 0.5 * dt * k2;
  stageHook.apply(spatial, u2);
  const Field2D k3 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      u2, time + 0.5 * dt, localMesh, communicator);
  Field2D u3 = state + dt * k3;
  stageHook.apply(spatial, u3);
  const Field2D k4 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      u3, time + dt, localMesh, communicator);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  stageHook.apply(spatial, state);
}

void SSPRK3Integrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                        Field2D& state,
                                        double time, double dt,
                                        const HyperbolicStageHook2D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("SSPRK3Integrator2D::stepHyperbolic requires dt > 0.");
  }

  const Field2D u0 = state;

  Field2D u1 = u0 + dt * spatial.computeHyperbolicRHS(u0, time);
  stageHook.apply(spatial, u1);
  Field2D u2 =
      0.75 * u0 + 0.25 * (u1 + dt * spatial.computeHyperbolicRHS(u1, time + dt));
  stageHook.apply(spatial, u2);
  Field2D u3 = (1.0 / 3.0) * u0 +
               (2.0 / 3.0) * (u2 + dt * spatial.computeHyperbolicRHS(u2, time + 0.5 * dt));
  stageHook.apply(spatial, u3);

  state = std::move(u3);
}

void SSPRK3Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook, MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK3Integrator2D::stepHyperbolicWithMPIInterfaceFaces requires dt > 0.");
  }

  const Field2D u0 = state;

  Field2D u1 =
      u0 + dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                    u0, time, localMesh, communicator);
  stageHook.apply(spatial, u1);
  Field2D u2 =
      0.75 * u0 +
      0.25 * (u1 + dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                           u1, time + dt, localMesh, communicator));
  stageHook.apply(spatial, u2);
  Field2D u3 =
      (1.0 / 3.0) * u0 +
      (2.0 / 3.0) *
          (u2 + dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                         u2, time + 0.5 * dt, localMesh, communicator));
  stageHook.apply(spatial, u3);

  state = std::move(u3);
}

void HyperbolicParabolicTimeIntegrator2D::step(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double dt) const {
  step(spatial, state, 0.0, dt);
}

void RK4HyperbolicParabolicIntegrator2D::step(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double time, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK4HyperbolicParabolicIntegrator2D::step requires dt > 0.");
  }

  const Field2D k1 = spatial.computeRHS(state, time);
  const Field2D k2 = spatial.computeRHS(state + 0.5 * dt * k1,
                                        time + 0.5 * dt);
  const Field2D k3 = spatial.computeRHS(state + 0.5 * dt * k2,
                                        time + 0.5 * dt);
  const Field2D k4 = spatial.computeRHS(state + dt * k3, time + dt);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

void SSPRK3HyperbolicParabolicIntegrator2D::step(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double time, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK3HyperbolicParabolicIntegrator2D::step requires dt > 0.");
  }

  const Field2D u0 = state;
  const Field2D u1 = u0 + dt * spatial.computeRHS(u0, time);
  const Field2D u2 =
      0.75 * u0 + 0.25 * (u1 + dt * spatial.computeRHS(u1, time + dt));
  state = (1.0 / 3.0) * u0 +
          (2.0 / 3.0) *
              (u2 + dt * spatial.computeRHS(u2, time + 0.5 * dt));
}

}  // namespace dgsem
