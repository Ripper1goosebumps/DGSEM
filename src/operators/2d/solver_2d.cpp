#include "dgsem/operators/2d/solver_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"

#include <algorithm>
#include <stdexcept>

namespace dgsem {

DGSolver2D::DGSolver2D(DGSpatialOperator2D spatial,
                       std::shared_ptr<HyperbolicTimeIntegrator2D> hyperbolicIntegrator,
                       std::shared_ptr<HyperbolicStageHook2D> hyperbolicStageHook)
    : spatial_(std::move(spatial)),
      hyperbolicIntegrator_(std::move(hyperbolicIntegrator)),
      hyperbolicStageHook_(std::move(hyperbolicStageHook)) {
  if (!hyperbolicIntegrator_) {
    throw std::invalid_argument(
        "DGSolver2D requires a non-null hyperbolic time integrator.");
  }
  if (!hyperbolicStageHook_) {
    throw std::invalid_argument(
        "DGSolver2D requires a non-null hyperbolic stage hook.");
  }
}

const TimeIntegrator2D& DGSolver2D::integrator() const noexcept {
  return *hyperbolicIntegrator_;
}

const HyperbolicTimeIntegrator2D& DGSolver2D::hyperbolicIntegrator() const {
  if (!hyperbolicIntegrator_) {
    throw std::logic_error(
        "DGSolver2D does not currently hold a hyperbolic time integrator.");
  }
  return *hyperbolicIntegrator_;
}

const HyperbolicStageHook2D& DGSolver2D::hyperbolicStageHook() const {
  if (!hyperbolicStageHook_) {
    throw std::logic_error(
        "DGSolver2D does not currently hold a hyperbolic stage hook.");
  }
  return *hyperbolicStageHook_;
}

void DGSolver2D::advanceOneStepHyperbolic(Field2D& state, double dt) const {
  advanceOneStepHyperbolic(state, 0.0, dt);
}

void DGSolver2D::advanceOneStepHyperbolic(Field2D& state, double time,
                                          double dt) const {
  hyperbolicIntegrator().stepHyperbolic(spatial_, state, time, dt,
                                        hyperbolicStageHook());
}

void DGSolver2D::advanceOneStepHyperbolicWithMPIInterfaceFaces(
    Field2D& state, double time, double dt, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  hyperbolicIntegrator().stepHyperbolicWithMPIInterfaceFaces(
      spatial_, state, time, dt, localMesh, hyperbolicStageHook(),
      communicator);
}

void DGSolver2D::advanceOneStepHyperbolicWithMPIInterfaceFaces(
    Field2D& state, double time, double dt,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  hyperbolicIntegrator().stepHyperbolicWithMPIInterfaceFaces(
      spatial_, state, time, dt, localMesh, hyperbolicStageHook(),
      exchangeCache);
}

double DGSolver2D::estimateHyperbolicDt(const Field2D& state, double cfl) const {
  return spatial_.estimateHyperbolicDt(state, cfl);
}

double DGSolver2D::estimateGlobalHyperbolicDt(
    const Field2D& state, double cfl, MPI_Comm communicator) const {
  return spatial_.estimateGlobalHyperbolicDt(state, cfl, communicator);
}

Field2D DGSolver2D::computeHyperbolicRHS(const Field2D& state) const {
  return computeHyperbolicRHS(state, 0.0);
}

Field2D DGSolver2D::computeHyperbolicRHS(const Field2D& state, double time) const {
  return spatial_.computeHyperbolicRHS(state, time);
}

double DGSolver2D::variableL2Norm(const Field2D& field, int variable) const {
  return spatial_.variableL2Norm(field, variable);
}

double DGSolver2D::globalVariableL2Norm(
    const Field2D& field, int variable, MPI_Comm communicator) const {
  return spatial_.globalVariableL2Norm(field, variable, communicator);
}

Field2D DGSolver2D::solveHyperbolic(const Field2D& initialState, double t0,
                                    double tEnd, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("DGSolver2D::solveHyperbolic requires dt > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument("DGSolver2D::solveHyperbolic requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;

  while (t < tEnd) {
    const double localDt = std::min(dt, tEnd - t);
    advanceOneStepHyperbolic(state, t, localDt);
    t += localDt;
  }

  return state;
}

Field2D DGSolver2D::solveHyperbolicWithCfl(const Field2D& initialState, double t0,
                                           double tEnd, double cfl) const {
  if (cfl <= 0.0) {
    throw std::invalid_argument(
        "DGSolver2D::solveHyperbolicWithCfl requires cfl > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGSolver2D::solveHyperbolicWithCfl requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;

  while (t < tEnd) {
    const double dtEstimate = estimateHyperbolicDt(state, cfl);
    const double localDt = std::min(dtEstimate, tEnd - t);
    advanceOneStepHyperbolic(state, t, localDt);
    t += localDt;
  }

  return state;
}

Field2D DGSolver2D::solveHyperbolicWithMPIInterfaceFaces(
    const Field2D& initialState, double t0, double tEnd, double dt,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "DGSolver2D::solveHyperbolicWithMPIInterfaceFaces requires dt > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGSolver2D::solveHyperbolicWithMPIInterfaceFaces requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;

  while (t < tEnd) {
    const double localDt = std::min(dt, tEnd - t);
    advanceOneStepHyperbolicWithMPIInterfaceFaces(state, t, localDt,
                                                  localMesh, communicator);
    t += localDt;
  }

  return state;
}

Field2D DGSolver2D::solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
    const Field2D& initialState, double t0, double tEnd, double cfl,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  if (cfl <= 0.0) {
    throw std::invalid_argument(
        "DGSolver2D::solveHyperbolicWithGlobalCflAndMPIInterfaceFaces requires cfl > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGSolver2D::solveHyperbolicWithGlobalCflAndMPIInterfaceFaces requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;

  while (t < tEnd) {
    const double dtEstimate =
        estimateGlobalHyperbolicDt(state, cfl, communicator);
    const double localDt = std::min(dtEstimate, tEnd - t);
    advanceOneStepHyperbolicWithMPIInterfaceFaces(state, t, localDt,
                                                  localMesh, communicator);
    t += localDt;
  }

  return state;
}

}  // namespace dgsem
