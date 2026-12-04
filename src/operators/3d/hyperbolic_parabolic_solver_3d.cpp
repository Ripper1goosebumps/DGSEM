#include "dgsem/operators/3d/hyperbolic_parabolic_solver_3d.hpp"
#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

void validateTimes(double t0, double tEnd) {
  if (!std::isfinite(t0) || !std::isfinite(tEnd) || tEnd < t0) {
    throw std::invalid_argument("NS3D solve: require finite tEnd >= t0.");
  }
}
void positiveFinite(double value) {
  if (!std::isfinite(value) || !(value > 0.0)) {
    throw std::invalid_argument("NS3D solve: require finite positive timestep/CFL.");
  }
}

void validateRetry(const HyperbolicParabolicStepRetryOptions3D& options) {
  if (options.maximumAttempts < 1 || !std::isfinite(options.reductionFactor) ||
      !(options.reductionFactor > 0.0 && options.reductionFactor < 1.0) ||
      !std::isfinite(options.minimumTimeStep) || !(options.minimumTimeStep > 0.0))
    throw std::invalid_argument("NS3D retry: require attempts >= 1, 0 < reduction < 1, minimum dt > 0.");
}

template <class Step>
HyperbolicParabolicStepResult3D retryStep(double time, double dt,
    const HyperbolicParabolicStepRetryOptions3D& options, Step&& step) {
  HyperbolicParabolicStepResult3D result{dt,dt,0};
  for (int attempt=0; attempt<options.maximumAttempts; ++attempt) {
    try {
      step(result.acceptedTimeStep);
      return result;
    } catch (const HyperbolicPositivityFailure3D&) {
      ++result.rejectedAttempts;
      const double reduced=result.acceptedTimeStep*options.reductionFactor;
      if (attempt+1==options.maximumAttempts || reduced<options.minimumTimeStep ||
          !(reduced>0.0) || !(time+reduced>time)) throw;
      result.acceptedTimeStep=reduced;
    }
  }
  throw std::logic_error("Unreachable NS3D retry loop.");
}

}  // namespace

DGHyperbolicParabolicSolver3D::DGHyperbolicParabolicSolver3D(
    DGHyperbolicParabolicOperator3D spatial,
    std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator,
    std::shared_ptr<HyperbolicStageHook3D> hook)
    : spatial_(std::move(spatial)), integrator_(std::move(integrator)), hook_(std::move(hook)) {
  if (!integrator_ || !hook_) {
    throw std::invalid_argument("NS3D solver: integrator and hook must be non-null.");
  }
}
void DGHyperbolicParabolicSolver3D::advanceOneStep(Field3D& state, double dt) const {
  advanceOneStep(state, 0.0, dt);
}
void DGHyperbolicParabolicSolver3D::advanceOneStep(Field3D& state, double time, double dt) const {
  Field3D candidate = state;
  integrator_->step(spatial_, candidate, time, dt, *hook_);
  state = std::move(candidate);
}
HyperbolicParabolicStepResult3D DGHyperbolicParabolicSolver3D::advanceOneStepWithRetry(
    Field3D& state, double time, double dt,
    const HyperbolicParabolicStepRetryOptions3D& options) const {
  validateRetry(options);
  return retryStep(time,dt,options,[&](double step) { advanceOneStep(state,time,step); });
}
HyperbolicParabolicStepResult3D
DGHyperbolicParabolicSolver3D::advanceOneStepWithMPIInterfaceFacesAndRetry(
    Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange,
    const HyperbolicParabolicStepRetryOptions3D& options) const {
  const auto comm=exchange.communicator();
  mpiCollectiveTry(comm,"NS3D retry options",[&] { validateRetry(options); });
  for (double value : {static_cast<double>(options.maximumAttempts),
                      options.reductionFactor,options.minimumTimeStep}) {
    const double minimum=mpiAllReduceMin(value,comm), maximum=mpiAllReduceMax(value,comm);
    if (minimum!=maximum)
      throw std::invalid_argument("NS3D retry options must be identical on all ranks.");
  }
  return retryStep(time,dt,options,[&](double step) {
    advanceOneStepWithMPIInterfaceFaces(state,time,step,localMesh,exchange);
  });
}
double DGHyperbolicParabolicSolver3D::estimateHyperbolicDt(const Field3D& state, double cfl) const {
  return spatial_.estimateHyperbolicDt(state, cfl);
}
double DGHyperbolicParabolicSolver3D::estimateParabolicDt(const Field3D& state, double cfl) const {
  return spatial_.estimateParabolicDt(state, cfl);
}
double DGHyperbolicParabolicSolver3D::estimateHyperbolicParabolicDt(
    const Field3D& state, double cfl, double cflParabolic) const {
  return spatial_.estimateHyperbolicParabolicDt(state, cfl, cflParabolic);
}
Field3D DGHyperbolicParabolicSolver3D::computeRHS(const Field3D& state, double time) const {
  return spatial_.computeRHS(state, time);
}
Field3D DGHyperbolicParabolicSolver3D::solve(
    const Field3D& initial, double t0, double tEnd, double dt) const {
  validateTimes(t0, tEnd);
  positiveFinite(dt);
  if (initial.numVars() != spatial_.numVariables() ||
      initial.numNodesPerElement() != spatial_.numNodesPerElement() ||
      initial.numElements() != spatial_.numElements()) {
    throw std::invalid_argument("NS3D solve: field shape mismatch.");
  }
  for (int v = 0; v < initial.numVars(); ++v) {
    if (!initial.var(v).allFinite()) {
      throw std::invalid_argument("NS3D solve: initial field must be finite.");
    }
  }
  Field3D state = initial;
  double time = t0;
  while (time < tEnd) {
    const double remaining = tEnd - time;
    const double step = std::min(dt, remaining);
    advanceOneStep(state, time, step);
    time = step >= remaining ? tEnd : time + step;
  }
  return state;
}
Field3D DGHyperbolicParabolicSolver3D::solveWithCfl(
    const Field3D& initial, double t0, double tEnd, double cfl, double cflParabolic) const {
  validateTimes(t0, tEnd);
  positiveFinite(cfl);
  positiveFinite(cflParabolic);
  // Also validate state/coefficients for t0 == tEnd.
  estimateHyperbolicParabolicDt(initial, cfl, cflParabolic);
  Field3D state = initial;
  double time = t0;
  while (time < tEnd) {
    const double remaining = tEnd - time;
    const double step = std::min(estimateHyperbolicParabolicDt(state, cfl, cflParabolic), remaining);
    advanceOneStep(state, time, step);
    time = step >= remaining ? tEnd : time + step;
  }
  return state;
}

void DGHyperbolicParabolicSolver3D::advanceOneStepWithMPIInterfaceFaces(
    Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) const {
  Field3D candidate=state;
  integrator_->stepWithMPIInterfaceFaces(spatial_,candidate,time,dt,localMesh,*hook_,exchange);
  state=std::move(candidate);
}
double DGHyperbolicParabolicSolver3D::estimateGlobalHyperbolicDt(
    const Field3D& state, double cfl, MPI_Comm comm) const {
  return spatial_.estimateGlobalHyperbolicDt(state,cfl,comm);
}
double DGHyperbolicParabolicSolver3D::estimateGlobalParabolicDt(
    const Field3D& state, double cfl, MPI_Comm comm) const {
  return spatial_.estimateGlobalParabolicDt(state,cfl,comm);
}
double DGHyperbolicParabolicSolver3D::estimateGlobalHyperbolicParabolicDt(
    const Field3D& state, double cfl, double cflParabolic, MPI_Comm comm) const {
  return spatial_.estimateGlobalHyperbolicParabolicDt(state,cfl,cflParabolic,comm);
}
Field3D DGHyperbolicParabolicSolver3D::computeRHSWithMPIInterfaceFaces(
    const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) const {
  return spatial_.computeRHSWithMPIInterfaceFaces(state,time,localMesh,exchange);
}

namespace {
void validateMPISolve(double t0,double tEnd,double control, MPI_Comm comm) {
  mpiCollectiveTry(comm,"NS3D MPI solve times",[&] { validateTimes(t0,tEnd); positiveFinite(control); });
  const double t0min=mpiAllReduceMin(t0,comm), t0max=mpiAllReduceMax(t0,comm);
  const double endMin=mpiAllReduceMin(tEnd,comm), endMax=mpiAllReduceMax(tEnd,comm);
  const double cmin=mpiAllReduceMin(control,comm), cmax=mpiAllReduceMax(control,comm);
  if (t0min!=t0max || endMin!=endMax || cmin!=cmax)
    throw std::invalid_argument("NS3D MPI solve requires identical times/step controls on all ranks.");
}
}

Field3D DGHyperbolicParabolicSolver3D::solveWithMPIInterfaceFaces(
    const Field3D& initial, double t0, double tEnd, double dt,
    const StaticLocalMesh3D& localMesh, MPI_Comm comm) const {
  validateMPISolve(t0,tEnd,dt,comm);
  const MPIInterfaceExchangeCache3D exchange(localMesh,spatial_.reference(),comm);
  mpiCollectiveTry(comm,"NS3D MPI initial state",[&] {
    exchange.validateFor(localMesh,spatial_.reference());
    if (localMesh.meshPtr().get()!=&spatial_.mesh()) throw std::invalid_argument("NS3D MPI solver mesh mismatch.");
    (void)spatial_.parabolicOperator().computeGradientVariables(initial);
  });
  Field3D state=initial;
  double time=t0;
  while (time<tEnd) {
    const double remaining=tEnd-time, step=std::min(dt,remaining);
    advanceOneStepWithMPIInterfaceFaces(state,time,step,localMesh,exchange);
    time=step>=remaining ? tEnd : time+step;
  }
  return state;
}
Field3D DGHyperbolicParabolicSolver3D::solveWithGlobalCflAndMPIInterfaceFaces(
    const Field3D& initial, double t0, double tEnd, double cfl, double cflParabolic,
    const StaticLocalMesh3D& localMesh, MPI_Comm comm) const {
  validateMPISolve(t0,tEnd,cfl,comm);
  validateMPISolve(t0,tEnd,cflParabolic,comm);
  const MPIInterfaceExchangeCache3D exchange(localMesh,spatial_.reference(),comm);
  mpiCollectiveTry(comm,"NS3D MPI solve context",[&] {
    exchange.validateFor(localMesh,spatial_.reference());
    if (localMesh.meshPtr().get()!=&spatial_.mesh()) throw std::invalid_argument("NS3D MPI solver mesh mismatch.");
  });
  estimateGlobalHyperbolicParabolicDt(initial,cfl,cflParabolic,comm);
  Field3D state=initial;
  double time=t0;
  while (time<tEnd) {
    const double remaining=tEnd-time;
    const double step=std::min(estimateGlobalHyperbolicParabolicDt(state,cfl,cflParabolic,comm),remaining);
    advanceOneStepWithMPIInterfaceFaces(state,time,step,localMesh,exchange);
    time=step>=remaining ? tEnd : time+step;
  }
  return state;
}

}  // namespace dgsem
