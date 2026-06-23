#include "dgsem/operators/2d/hyperbolic_parabolic_solver_2d.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace dgsem {

DGHyperbolicParabolicSolver2D::DGHyperbolicParabolicSolver2D(
    DGHyperbolicParabolicOperator2D spatial,
    std::shared_ptr<HyperbolicParabolicTimeIntegrator2D> integrator)
    : spatial_(std::move(spatial)), integrator_(std::move(integrator)) {
  if (!integrator_) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D requires a non-null time integrator.");
  }
}

const TimeIntegrator2D& DGHyperbolicParabolicSolver2D::integrator()
    const noexcept {
  return *integrator_;
}

const HyperbolicParabolicTimeIntegrator2D&
DGHyperbolicParabolicSolver2D::hyperbolicParabolicIntegrator() const {
  if (!integrator_) {
    throw std::logic_error(
        "DGHyperbolicParabolicSolver2D does not hold a time integrator.");
  }
  return *integrator_;
}

void DGHyperbolicParabolicSolver2D::advanceOneStep(Field2D& state,
                                                   double dt) const {
  advanceOneStep(state, 0.0, dt);
}

void DGHyperbolicParabolicSolver2D::advanceOneStep(Field2D& state,
                                                   double time,
                                                   double dt) const {
  hyperbolicParabolicIntegrator().step(spatial_, state, time, dt);
}

void DGHyperbolicParabolicSolver2D::advanceOneStepWithMPIInterfaceFaces(
    Field2D& state, double time, double dt,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  hyperbolicParabolicIntegrator().stepWithMPIInterfaceFaces(
      spatial_, state, time, dt, localMesh, communicator);
}

double DGHyperbolicParabolicSolver2D::estimateHyperbolicDt(
    const Field2D& state, double cfl) const {
  return spatial_.estimateHyperbolicDt(state, cfl);
}

double DGHyperbolicParabolicSolver2D::estimateParabolicDt(
    const Field2D& state, double cflParabolic) const {
  return spatial_.estimateParabolicDt(state, cflParabolic);
}

double DGHyperbolicParabolicSolver2D::estimateHyperbolicParabolicDt(
    const Field2D& state, double cfl, double cflParabolic) const {
  return spatial_.estimateHyperbolicParabolicDt(state, cfl, cflParabolic);
}

double DGHyperbolicParabolicSolver2D::estimateGlobalHyperbolicParabolicDt(
    const Field2D& state, double cfl, double cflParabolic,
    MPI_Comm communicator) const {
  return spatial_.estimateGlobalHyperbolicParabolicDt(
      state, cfl, cflParabolic, communicator);
}

Field2D DGHyperbolicParabolicSolver2D::computeRHS(
    const Field2D& state) const {
  return computeRHS(state, 0.0);
}

Field2D DGHyperbolicParabolicSolver2D::computeRHS(
    const Field2D& state, double time) const {
  return spatial_.computeRHS(state, time);
}

Field2D DGHyperbolicParabolicSolver2D::computeRHSWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeRHSWithMPIInterfaceFaces(state, 0.0, localMesh,
                                         communicator);
}

Field2D DGHyperbolicParabolicSolver2D::computeRHSWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return spatial_.computeRHSWithMPIInterfaceFaces(state, time, localMesh,
                                                  communicator);
}

Field2D DGHyperbolicParabolicSolver2D::computeHyperbolicRHS(
    const Field2D& state) const {
  return computeHyperbolicRHS(state, 0.0);
}

Field2D DGHyperbolicParabolicSolver2D::computeHyperbolicRHS(
    const Field2D& state, double time) const {
  return spatial_.computeHyperbolicRHS(state, time);
}

Field2D DGHyperbolicParabolicSolver2D::computeParabolicRHS(
    const Field2D& state) const {
  return computeParabolicRHS(state, 0.0);
}

Field2D DGHyperbolicParabolicSolver2D::computeParabolicRHS(
    const Field2D& state, double time) const {
  return spatial_.computeParabolicRHS(state, time);
}

Field2D DGHyperbolicParabolicSolver2D::solve(
    const Field2D& initialState, double t0, double tEnd, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solve requires dt > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solve requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;
  while (t < tEnd) {
    const double localDt = std::min(dt, tEnd - t);
    advanceOneStep(state, t, localDt);
    t += localDt;
  }

  return state;
}

Field2D DGHyperbolicParabolicSolver2D::solveWithCfl(
    const Field2D& initialState, double t0, double tEnd, double cfl,
    double cflParabolic) const {
  if (cfl <= 0.0 || cflParabolic <= 0.0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solveWithCfl requires positive CFLs.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solveWithCfl requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;
  while (t < tEnd) {
    const double dtEstimate =
        estimateHyperbolicParabolicDt(state, cfl, cflParabolic);
    const double localDt = std::min(dtEstimate, tEnd - t);
    advanceOneStep(state, t, localDt);
    t += localDt;
  }

  return state;
}

Field2D DGHyperbolicParabolicSolver2D::solveWithMPIInterfaceFaces(
    const Field2D& initialState, double t0, double tEnd, double dt,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solveWithMPIInterfaceFaces requires dt > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solveWithMPIInterfaceFaces requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;
  while (t < tEnd) {
    const double localDt = std::min(dt, tEnd - t);
    advanceOneStepWithMPIInterfaceFaces(state, t, localDt, localMesh,
                                        communicator);
    t += localDt;
  }

  return state;
}

Field2D
DGHyperbolicParabolicSolver2D::solveWithGlobalCflAndMPIInterfaceFaces(
    const Field2D& initialState, double t0, double tEnd, double cfl,
    double cflParabolic, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  if (cfl <= 0.0 || cflParabolic <= 0.0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solveWithGlobalCflAndMPIInterfaceFaces requires positive CFLs.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicSolver2D::solveWithGlobalCflAndMPIInterfaceFaces requires tEnd >= t0.");
  }

  Field2D state = initialState;
  double t = t0;
  while (t < tEnd) {
    const double dtEstimate =
        estimateGlobalHyperbolicParabolicDt(state, cfl, cflParabolic,
                                            communicator);
    const double localDt = std::min(dtEstimate, tEnd - t);
    advanceOneStepWithMPIInterfaceFaces(state, t, localDt, localMesh,
                                        communicator);
    t += localDt;
  }

  return state;
}

}  // namespace dgsem
