#include "dgsem/operators/1d/solver_1d.hpp"

#include <algorithm>
#include <stdexcept>

namespace dgsem {

DGSolver1D::DGSolver1D(DGSpatialOperator1D spatial,
                       std::shared_ptr<HyperbolicTimeIntegrator1D> hyperbolicIntegrator,
                       std::shared_ptr<HyperbolicStageHook1D> hyperbolicStageHook)
    : spatial_(std::move(spatial)),
      hyperbolicIntegrator_(std::move(hyperbolicIntegrator)),
      hyperbolicStageHook_(std::move(hyperbolicStageHook)),
      parabolicIntegrator_(nullptr) {
  if (!hyperbolicIntegrator_) {
    throw std::invalid_argument(
        "DGSolver1D requires a non-null hyperbolic time integrator.");
  }
  if (!hyperbolicStageHook_) {
    throw std::invalid_argument(
        "DGSolver1D requires a non-null hyperbolic stage hook.");
  }
}

DGSolver1D::DGSolver1D(DGSpatialOperator1D spatial,
                       std::shared_ptr<ParabolicTimeIntegrator1D> parabolicIntegrator)
    : spatial_(std::move(spatial)),
      hyperbolicIntegrator_(nullptr),
      hyperbolicStageHook_(nullptr),
      parabolicIntegrator_(std::move(parabolicIntegrator)) {
  if (!parabolicIntegrator_) {
    throw std::invalid_argument(
        "DGSolver1D requires a non-null parabolic time integrator.");
  }
}

const TimeIntegrator1D& DGSolver1D::integrator() const noexcept {
  if (hyperbolicIntegrator_) {
    return *hyperbolicIntegrator_;
  }
  return *parabolicIntegrator_;
}

const HyperbolicTimeIntegrator1D& DGSolver1D::hyperbolicIntegrator() const {
  if (!hyperbolicIntegrator_) {
    throw std::logic_error(
        "DGSolver1D does not currently hold a hyperbolic time integrator.");
  }
  return *hyperbolicIntegrator_;
}

const HyperbolicStageHook1D& DGSolver1D::hyperbolicStageHook() const {
  if (!hyperbolicStageHook_) {
    throw std::logic_error(
        "DGSolver1D does not currently hold a hyperbolic stage hook.");
  }
  return *hyperbolicStageHook_;
}

const ParabolicTimeIntegrator1D& DGSolver1D::parabolicIntegrator() const {
  if (!parabolicIntegrator_) {
    throw std::logic_error(
        "DGSolver1D does not currently hold a parabolic time integrator.");
  }
  return *parabolicIntegrator_;
}

void DGSolver1D::advanceOneStepHyperbolic(Field1D& state, double dt) const {
  hyperbolicIntegrator().stepHyperbolic(spatial_, state, dt, hyperbolicStageHook());
}

void DGSolver1D::advanceOneStepParabolic(Field1D& state, double dt) const {
  parabolicIntegrator().stepParabolic(spatial_, state, dt);
}

double DGSolver1D::estimateHyperbolicDt(const Field1D& state, double cfl) const {
  return spatial_.estimateHyperbolicDt(state, cfl);
}

Field1D DGSolver1D::computeHyperbolicRHS(const Field1D& state) const {
  return spatial_.computeHyperbolicRHS(state);
}

Field1D DGSolver1D::computeParabolicRHS(const Field1D& state) const {
  return spatial_.computeParabolicRHS(state);
}

Field1D DGSolver1D::solveHyperbolic(const Field1D& initialState, double t0,
                                    double tEnd, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "DGSolver1D::solveHyperbolic requires dt > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGSolver1D::solveHyperbolic requires tEnd >= t0.");
  }

  Field1D state = initialState;
  double t = t0;

  while (t < tEnd) {
    const double localDt = std::min(dt, tEnd - t);
    advanceOneStepHyperbolic(state, localDt);
    t += localDt;
  }

  return state;
}

Field1D DGSolver1D::solveHyperbolicWithCfl(const Field1D& initialState, double t0,
                                           double tEnd, double cfl) const {
  if (cfl <= 0.0) {
    throw std::invalid_argument(
        "DGSolver1D::solveHyperbolicWithCfl requires cfl > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGSolver1D::solveHyperbolicWithCfl requires tEnd >= t0.");
  }

  Field1D state = initialState;
  double t = t0;

  while (t < tEnd) {
    const double dtEstimate = estimateHyperbolicDt(state, cfl);
    const double localDt = std::min(dtEstimate, tEnd - t);
    advanceOneStepHyperbolic(state, localDt);
    t += localDt;
  }

  return state;
}

Field1D DGSolver1D::solveParabolic(const Field1D& initialState, double t0,
                                   double tEnd, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "DGSolver1D::solveParabolic requires dt > 0.");
  }
  if (tEnd < t0) {
    throw std::invalid_argument(
        "DGSolver1D::solveParabolic requires tEnd >= t0.");
  }

  Field1D state = initialState;
  double t = t0;

  while (t < tEnd) {
    const double localDt = std::min(dt, tEnd - t);
    advanceOneStepParabolic(state, localDt);
    t += localDt;
  }

  return state;
}

}  // namespace dgsem
