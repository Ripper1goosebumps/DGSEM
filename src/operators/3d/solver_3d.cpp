#include "dgsem/operators/3d/solver_3d.hpp"

#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

void validateSolveTimes(double t0, double tEnd, const char* context) {
  if (!std::isfinite(t0) || !std::isfinite(tEnd) || tEnd < t0) {
    throw std::invalid_argument(std::string(context) +
                                " requires finite tEnd >= t0.");
  }
}

void validateRetryOptions(const HyperbolicStepRetryOptions3D& options,
                          const char* context) {
  if (options.maximumAttempts < 1 ||
      !std::isfinite(options.reductionFactor) ||
      !(options.reductionFactor > 0.0) ||
      !(options.reductionFactor < 1.0) ||
      !std::isfinite(options.minimumTimeStep) ||
      !(options.minimumTimeStep > 0.0)) {
    throw std::invalid_argument(
        std::string(context) +
        " requires maximumAttempts >= 1, 0 < reductionFactor < 1, and "
        "minimumTimeStep > 0.");
  }
}

}  // namespace

DGSolver3D::DGSolver3D(
    DGSpatialOperator3D spatial,
    std::shared_ptr<HyperbolicTimeIntegrator3D> hyperbolicIntegrator,
    std::shared_ptr<HyperbolicStageHook3D> hyperbolicStageHook)
    : spatial_(std::move(spatial)),
      hyperbolicIntegrator_(std::move(hyperbolicIntegrator)),
      hyperbolicStageHook_(std::move(hyperbolicStageHook)) {
  if (!hyperbolicIntegrator_) {
    throw std::invalid_argument(
        "DGSolver3D requires a non-null hyperbolic time integrator.");
  }
  if (!hyperbolicStageHook_) {
    throw std::invalid_argument(
        "DGSolver3D requires a non-null hyperbolic stage hook.");
  }
}

void DGSolver3D::advanceOneStepHyperbolic(Field3D& state,
                                          double dt) const {
  advanceOneStepHyperbolic(state, 0.0, dt);
}

void DGSolver3D::advanceOneStepHyperbolic(Field3D& state, double time,
                                          double dt) const {
  hyperbolicIntegrator().stepHyperbolic(spatial_, state, time, dt,
                                        hyperbolicStageHook());
}

void DGSolver3D::advanceOneStepHyperbolicWithMPIInterfaceFaces(
    Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh, MPI_Comm communicator) const {
  hyperbolicIntegrator().stepHyperbolicWithMPIInterfaceFaces(
      spatial_, state, time, dt, localMesh, hyperbolicStageHook(),
      communicator);
}

HyperbolicStepResult3D DGSolver3D::advanceOneStepHyperbolicWithRetry(
    Field3D& state, double time, double dt,
    const HyperbolicStepRetryOptions3D& options) const {
  validateRetryOptions(options,
                       "DGSolver3D::advanceOneStepHyperbolicWithRetry");
  if (!std::isfinite(dt) || !(dt > 0.0)) {
    throw std::invalid_argument(
        "DGSolver3D retry requires a positive finite time step.");
  }
  const Field3D backup = state;
  double attemptedTimeStep = dt;
  for (int attempt = 0; attempt < options.maximumAttempts; ++attempt) {
    state = backup;
    try {
      advanceOneStepHyperbolic(state, time, attemptedTimeStep);
      return {dt, attemptedTimeStep, attempt};
    } catch (const HyperbolicPositivityFailure3D&) {
      if (attempt + 1 >= options.maximumAttempts ||
          attemptedTimeStep * options.reductionFactor <
              options.minimumTimeStep) {
        state = backup;
        throw;
      }
      attemptedTimeStep *= options.reductionFactor;
    } catch (...) {
      state=backup;
      throw;
    }
  }
  throw std::logic_error("Unreachable serial 3D time-step retry state.");
}

HyperbolicStepResult3D
DGSolver3D::advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
    Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh,
    const HyperbolicStepRetryOptions3D& options,
    MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, spatial_.reference(), communicator);
  return advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
      state, time, dt, localMesh, exchangeCache, options);
}

HyperbolicStepResult3D
DGSolver3D::advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
    Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache,
    const HyperbolicStepRetryOptions3D& options) const {
  const auto validate=[&] {
    validateRetryOptions(options,"DGSolver3D::advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry");
    if(!std::isfinite(dt) || !(dt>0)) throw std::invalid_argument("DGSolver3D MPI retry requires finite positive dt.");
  };
  if(dynamic_cast<const NonconservativeEquation3D*>(&spatial_.equation())) {
    const auto comm=exchangeCache.communicator();
    mpiCollectiveTry(comm,"PE3D retry options",validate);
    for(double value:{double(options.maximumAttempts),options.reductionFactor,options.minimumTimeStep}) {
      const double minimum=mpiAllReduceMin(value,comm),maximum=mpiAllReduceMax(value,comm);
      if(minimum!=maximum) throw std::invalid_argument("PE3D retry options must agree on all ranks.");
    }
  } else validate();
  const Field3D backup = state;
  double attemptedTimeStep = dt;
  for (int attempt = 0; attempt < options.maximumAttempts; ++attempt) {
    state = backup;
    try {
      advanceOneStepHyperbolicWithMPIInterfaceFaces(
          state, time, attemptedTimeStep, localMesh, exchangeCache);
      return {dt, attemptedTimeStep, attempt};
    } catch (const HyperbolicPositivityFailure3D&) {
      if (attempt + 1 >= options.maximumAttempts ||
          attemptedTimeStep * options.reductionFactor <
              options.minimumTimeStep) {
        state = backup;
        throw;
      }
      attemptedTimeStep *= options.reductionFactor;
    } catch (...) {
      state=backup;
      throw;
    }
  }
  throw std::logic_error("Unreachable MPI 3D time-step retry state.");
}

void DGSolver3D::advanceOneStepHyperbolicWithMPIInterfaceFaces(
    Field3D& state, double time, double dt,
    const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  hyperbolicIntegrator().stepHyperbolicWithMPIInterfaceFaces(
      spatial_, state, time, dt, localMesh, hyperbolicStageHook(),
      exchangeCache);
}

double DGSolver3D::estimateHyperbolicDt(const Field3D& state,
                                        double cfl) const {
  return spatial_.estimateHyperbolicDt(state, cfl);
}

double DGSolver3D::estimateGlobalHyperbolicDt(
    const Field3D& state, double cfl, MPI_Comm communicator) const {
  return spatial_.estimateGlobalHyperbolicDt(state, cfl, communicator);
}

Field3D DGSolver3D::computeHyperbolicRHS(const Field3D& state) const {
  return spatial_.computeHyperbolicRHS(state);
}

Field3D DGSolver3D::computeHyperbolicRHS(const Field3D& state,
                                         double time) const {
  return spatial_.computeHyperbolicRHS(state, time);
}

double DGSolver3D::variableL2Norm(const Field3D& field,
                                  int variable) const {
  return spatial_.variableL2Norm(field, variable);
}

double DGSolver3D::globalVariableL2Norm(
    const Field3D& field, int variable, MPI_Comm communicator) const {
  return spatial_.globalVariableL2Norm(field, variable, communicator);
}

Field3D DGSolver3D::solveHyperbolic(const Field3D& initialState,
                                    double t0, double tEnd,
                                    double dt) const {
  validateSolveTimes(t0, tEnd, "DGSolver3D::solveHyperbolic");
  if (!std::isfinite(dt) || !(dt > 0.0)) {
    throw std::invalid_argument(
        "DGSolver3D::solveHyperbolic requires finite dt > 0.");
  }

  Field3D state = initialState;
  double time = t0;
  while (time < tEnd) {
    const double step = std::min(dt, tEnd - time);
    advanceOneStepHyperbolic(state, time, step);
    time += step;
  }
  return state;
}

Field3D DGSolver3D::solveHyperbolicWithCfl(
    const Field3D& initialState, double t0, double tEnd, double cfl) const {
  validateSolveTimes(t0, tEnd,
                     "DGSolver3D::solveHyperbolicWithCfl");
  if (!std::isfinite(cfl) || !(cfl > 0.0)) {
    throw std::invalid_argument(
        "DGSolver3D::solveHyperbolicWithCfl requires finite cfl > 0.");
  }

  Field3D state = initialState;
  double time = t0;
  while (time < tEnd) {
    const double estimate = estimateHyperbolicDt(state, cfl);
    const double step = std::min(estimate, tEnd - time);
    if (!std::isfinite(step) || !(step > 0.0)) {
      throw std::runtime_error(
          "DGSolver3D CFL estimate did not produce a usable time step.");
    }
    advanceOneStepHyperbolic(state, time, step);
    time += step;
  }
  return state;
}

Field3D DGSolver3D::solveHyperbolicWithMPIInterfaceFaces(
    const Field3D& initialState, double t0, double tEnd, double dt,
    const StaticLocalMesh3D& localMesh, MPI_Comm communicator) const {
  validateSolveTimes(t0, tEnd,
                     "DGSolver3D::solveHyperbolicWithMPIInterfaceFaces");
  if (!std::isfinite(dt) || !(dt > 0.0)) {
    throw std::invalid_argument(
        "DGSolver3D MPI solve requires finite dt > 0.");
  }
  const MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, spatial_.reference(), communicator);
  Field3D state = initialState;
  double time = t0;
  while (time < tEnd) {
    const double step = std::min(dt, tEnd - time);
    advanceOneStepHyperbolicWithMPIInterfaceFaces(
        state, time, step, localMesh, exchangeCache);
    time += step;
  }
  return state;
}

Field3D DGSolver3D::solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
    const Field3D& initialState, double t0, double tEnd, double cfl,
    const StaticLocalMesh3D& localMesh, MPI_Comm communicator) const {
  validateSolveTimes(
      t0, tEnd,
      "DGSolver3D::solveHyperbolicWithGlobalCflAndMPIInterfaceFaces");
  if (!std::isfinite(cfl) || !(cfl > 0.0)) {
    throw std::invalid_argument(
        "DGSolver3D MPI CFL solve requires finite cfl > 0.");
  }
  const MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, spatial_.reference(), communicator);
  Field3D state = initialState;
  double time = t0;
  while (time < tEnd) {
    const double estimate =
        estimateGlobalHyperbolicDt(state, cfl, communicator);
    const double step = std::min(estimate, tEnd - time);
    if (!std::isfinite(step) || !(step > 0.0)) {
      throw std::runtime_error(
          "DGSolver3D global CFL estimate did not produce a usable step.");
    }
    advanceOneStepHyperbolicWithMPIInterfaceFaces(
        state, time, step, localMesh, exchangeCache);
    time += step;
  }
  return state;
}

}  // namespace dgsem
