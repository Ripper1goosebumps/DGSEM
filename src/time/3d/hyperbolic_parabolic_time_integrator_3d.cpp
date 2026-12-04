#include "dgsem/time/3d/time_integrator_3d.hpp"

#include "dgsem/operators/3d/hyperbolic_parabolic_operator_3d.hpp"
#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"
#include "dgsem/limiters/3d/pressure_equilibrium_positivity_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

void validateStep(const DGHyperbolicParabolicOperator3D& spatial,
                  const Field3D& state, double time, double dt) {
  if (!std::isfinite(time) || !std::isfinite(dt) || !(dt > 0.0) ||
      !std::isfinite(time + dt) || !(time + dt > time)) {
    throw std::invalid_argument("NS3D step: require finite time, dt > 0 and advancing time.");
  }
  if (state.numVars() != spatial.numVariables() ||
      state.numNodesPerElement() != spatial.numNodesPerElement() ||
      state.numElements() != spatial.numElements()) {
    throw std::invalid_argument("NS3D step: field shape mismatch.");
  }
}

void validateStage(const DGHyperbolicParabolicOperator3D& spatial, const Field3D& stage) {
  if (stage.numVars() != spatial.numVariables() ||
      stage.numNodesPerElement() != spatial.numNodesPerElement() ||
      stage.numElements() != spatial.numElements()) {
    throw std::invalid_argument("NS3D stage hook changed the field shape.");
  }
  for (int v = 0; v < stage.numVars(); ++v) {
    if (!stage.var(v).allFinite()) {
      throw std::runtime_error("NS3D time integration produced a non-finite stage.");
    }
  }
}

void applyStage(const DGHyperbolicParabolicOperator3D& spatial,
                const HyperbolicStageHook3D& hook, Field3D& stage) {
  hook.apply(spatial.hyperbolicOperator(),stage);
  validateStage(spatial,stage);
}

void validateMPIStep(const DGHyperbolicParabolicOperator3D& spatial,
    const Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm=exchange.communicator();
  mpiCollectiveTry(comm,"NS3D MPI step validation",[&] {
    validateStep(spatial,state,time,dt);
    exchange.validateFor(localMesh,spatial.reference());
    if (localMesh.meshPtr().get()!=&spatial.mesh()) throw std::invalid_argument("NS3D step mesh mismatch.");
  });
  const double minTime=mpiAllReduceMin(time,comm), maxTime=mpiAllReduceMax(time,comm);
  const double minDt=mpiAllReduceMin(dt,comm), maxDt=mpiAllReduceMax(dt,comm);
  if (minTime!=maxTime || minDt!=maxDt)
    throw std::invalid_argument("NS3D MPI step requires identical time/dt on all ranks.");
}

void applyMPIStage(const DGHyperbolicParabolicOperator3D& spatial,
    const HyperbolicStageHook3D& hook, Field3D& stage, MPI_Comm communicator) {
  if (const auto* sequence=dynamic_cast<const SequentialHyperbolicStageHook3D*>(&hook)) {
    // Guard EACH child before entering another child's collective operations.
    // A local failure in an early hook must not strand peers in positivity MPI.
    for (const auto& child : sequence->hooks()) applyMPIStage(spatial,*child,stage,communicator);
    mpiCollectiveTry(communicator,"NS3D MPI sequential stage",[&] { validateStage(spatial,stage); });
    return;
  }
  bool positivityFailure=false, pressureEquilibriumFailure=false, otherFailure=false;
  try {
    mpiCollectiveTry(communicator,"NS3D MPI stage hook",[&] {
      try {
        hook.applyWithMPI(spatial.hyperbolicOperator(),stage,communicator);
        validateStage(spatial,stage);
      } catch (const HyperbolicPositivityFailure3D& error) {
        positivityFailure=true;
        pressureEquilibriumFailure=dynamic_cast<const PressureEquilibriumPositivityFailure3D*>(&error)!=nullptr;
        throw;
      } catch (...) {
        otherFailure=true;
        throw;
      }
    });
  } catch (const std::exception& error) {
    // The generic collective guard synchronizes the message but erases the
    // exception type. Recover it on EVERY rank, only for positivity failures.
    // A simultaneous programming/input error takes precedence over retry.
    const double anyOther=mpiAllReduceMax(otherFailure ? 1.0:0.0,communicator);
    const double anyPositive=mpiAllReduceMax(positivityFailure ? 1.0:0.0,communicator);
    const double anyPE=mpiAllReduceMax(pressureEquilibriumFailure ? 1.0:0.0,communicator);
    if (!anyOther && anyPositive) {
      if(anyPE)throw PressureEquilibriumPositivityFailure3D(error.what());
      throw EulerPositivityFailure3D(error.what());
    }
    throw;
  }
}

}  // namespace

void HyperbolicParabolicTimeIntegrator3D::step(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state, double dt) const {
  step(spatial, state, 0.0, dt);
}
void HyperbolicParabolicTimeIntegrator3D::step(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
    double time, double dt) const {
  const NoOpHyperbolicStageHook3D hook{};
  step(spatial, state, time, dt, hook);
}
void HyperbolicParabolicTimeIntegrator3D::step(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
    double dt, const HyperbolicStageHook3D& hook) const {
  step(spatial, state, 0.0, dt, hook);
}

void RK4HyperbolicParabolicIntegrator3D::step(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
    double time, double dt, const HyperbolicStageHook3D& hook) const {
  validateStep(spatial, state, time, dt);
  const Field3D k1 = spatial.computeRHS(state, time);
  Field3D first = state + 0.5 * dt * k1;
  applyStage(spatial, hook, first);
  const Field3D k2 = spatial.computeRHS(first, time + 0.5 * dt);
  Field3D second = state + 0.5 * dt * k2;
  applyStage(spatial, hook, second);
  const Field3D k3 = spatial.computeRHS(second, time + 0.5 * dt);
  Field3D third = state + dt * k3;
  applyStage(spatial, hook, third);
  const Field3D k4 = spatial.computeRHS(third, time + dt);
  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  applyStage(spatial, hook, state);
}

void SSPRK3HyperbolicParabolicIntegrator3D::step(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
    double time, double dt, const HyperbolicStageHook3D& hook) const {
  validateStep(spatial, state, time, dt);
  const Field3D initial = state;
  Field3D first = initial + dt * spatial.computeRHS(initial, time);
  applyStage(spatial, hook, first);
  Field3D second = 0.75 * initial +
      0.25 * (first + dt * spatial.computeRHS(first, time + dt));
  applyStage(spatial, hook, second);
  Field3D third = (1.0 / 3.0) * initial +
      (2.0 / 3.0) * (second + dt * spatial.computeRHS(second, time + 0.5 * dt));
  applyStage(spatial, hook, third);
  state = std::move(third);
}

void CarpenterKennedy2N54HyperbolicParabolicIntegrator3D::step(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
    double time, double dt, const HyperbolicStageHook3D& hook) const {
  validateStep(spatial, state, time, dt);
  // Same Solution-3 coefficients as the existing 3D Euler integrator and
  // Trixi's CarpenterKennedy2N54. Residual convention: rhs - A*residual.
  constexpr std::array<double, 5> a = {0.0,
      567301805773.0/1357537059087.0, 2404267990393.0/2016746695238.0,
      3550918686646.0/2091501179385.0, 1275806237668.0/842570457699.0};
  constexpr std::array<double, 5> b = {1432997174477.0/9575080441755.0,
      5161836677717.0/13612068292357.0, 1720146321549.0/2090206949498.0,
      3134564353537.0/4481467310338.0, 2277821191437.0/14882151754819.0};
  constexpr std::array<double, 5> c = {0.0,
      1432997174477.0/9575080441755.0, 2526269341429.0/6820363962896.0,
      2006345519317.0/3224310063776.0, 2802321613138.0/2924317926251.0};
  Field3D residual = Field3D::zerosLike(state);
  for (std::size_t stage = 0; stage < a.size(); ++stage) {
    const Field3D rhs = spatial.computeRHS(state, time + c[stage] * dt);
    for (int v = 0; v < state.numVars(); ++v) {
      residual.var(v) = rhs.var(v) - a[stage] * residual.var(v);
      state.var(v) += b[stage] * dt * residual.var(v);
    }
    applyStage(spatial, hook, state);
  }
}

void HyperbolicParabolicTimeIntegrator3D::stepWithMPIInterfaceFaces(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh, const MPIInterfaceExchangeCache3D& exchange) const {
  const NoOpHyperbolicStageHook3D hook{};
  stepWithMPIInterfaceFaces(spatial,state,time,dt,localMesh,hook,exchange);
}

void RK4HyperbolicParabolicIntegrator3D::stepWithMPIInterfaceFaces(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh, const HyperbolicStageHook3D& hook,
    const MPIInterfaceExchangeCache3D& exchange) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchange);
  const auto rhs=[&](const Field3D& u,double t) { return spatial.computeRHSWithMPIInterfaceFaces(u,t,localMesh,exchange); };
  const auto stage=[&](Field3D& u) { applyMPIStage(spatial,hook,u,exchange.communicator()); };
  const Field3D k1=rhs(state,time);
  Field3D first=state+.5*dt*k1;
  stage(first);
  const Field3D k2=rhs(first,time+.5*dt);
  Field3D second=state+.5*dt*k2;
  stage(second);
  const Field3D k3=rhs(second,time+.5*dt);
  Field3D third=state+dt*k3;
  stage(third);
  const Field3D k4=rhs(third,time+dt);
  state+=(dt/6.0)*(k1+2.0*k2+2.0*k3+k4);
  stage(state);
}

void SSPRK3HyperbolicParabolicIntegrator3D::stepWithMPIInterfaceFaces(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh, const HyperbolicStageHook3D& hook,
    const MPIInterfaceExchangeCache3D& exchange) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchange);
  const auto rhs=[&](const Field3D& u,double t) { return spatial.computeRHSWithMPIInterfaceFaces(u,t,localMesh,exchange); };
  const auto stage=[&](Field3D& u) { applyMPIStage(spatial,hook,u,exchange.communicator()); };
  const Field3D initial=state;
  Field3D first=initial+dt*rhs(initial,time);
  stage(first);
  Field3D second=.75*initial+.25*(first+dt*rhs(first,time+dt));
  stage(second);
  Field3D third=(1.0/3.0)*initial+(2.0/3.0)*(second+dt*rhs(second,time+.5*dt));
  stage(third);
  state=std::move(third);
}

void CarpenterKennedy2N54HyperbolicParabolicIntegrator3D::stepWithMPIInterfaceFaces(
    const DGHyperbolicParabolicOperator3D& spatial, Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh, const HyperbolicStageHook3D& hook,
    const MPIInterfaceExchangeCache3D& exchange) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchange);
  constexpr std::array<double,5> a={0,567301805773.0/1357537059087.0,
      2404267990393.0/2016746695238.0,3550918686646.0/2091501179385.0,1275806237668.0/842570457699.0};
  constexpr std::array<double,5> b={1432997174477.0/9575080441755.0,5161836677717.0/13612068292357.0,
      1720146321549.0/2090206949498.0,3134564353537.0/4481467310338.0,2277821191437.0/14882151754819.0};
  constexpr std::array<double,5> c={0,1432997174477.0/9575080441755.0,2526269341429.0/6820363962896.0,
      2006345519317.0/3224310063776.0,2802321613138.0/2924317926251.0};
  Field3D residual=Field3D::zerosLike(state);
  for (std::size_t s=0; s<a.size(); ++s) {
    const Field3D rhs=spatial.computeRHSWithMPIInterfaceFaces(state,time+c[s]*dt,localMesh,exchange);
    for (int v=0; v<state.numVars(); ++v) {
      residual.var(v)=rhs.var(v)-a[s]*residual.var(v);
      state.var(v)+=b[s]*dt*residual.var(v);
    }
    applyMPIStage(spatial,hook,state,exchange.communicator());
  }
}

}  // namespace dgsem
