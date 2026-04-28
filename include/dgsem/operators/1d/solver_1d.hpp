#pragma once

#include <memory>

#include "dgsem/core/1d/field_1d.hpp"
#include "dgsem/operators/1d/spatial_operator_1d.hpp"
#include "dgsem/time/1d/time_integrator_1d.hpp"

namespace dgsem {

class DGSolver1D {
 public:
  DGSolver1D(DGSpatialOperator1D spatial,
             std::shared_ptr<HyperbolicTimeIntegrator1D> hyperbolicIntegrator,
             std::shared_ptr<HyperbolicStageHook1D> hyperbolicStageHook =
                 std::make_shared<NoOpHyperbolicStageHook1D>());
  DGSolver1D(DGSpatialOperator1D spatial,
             std::shared_ptr<ParabolicTimeIntegrator1D> parabolicIntegrator);

  const DGSpatialOperator1D& spatialOperator() const noexcept { return spatial_; }
  bool hasHyperbolicIntegrator() const noexcept {
    return static_cast<bool>(hyperbolicIntegrator_);
  }
  bool hasHyperbolicStageHook() const noexcept {
    return static_cast<bool>(hyperbolicStageHook_);
  }
  bool hasParabolicIntegrator() const noexcept {
    return static_cast<bool>(parabolicIntegrator_);
  }
  const TimeIntegrator1D& integrator() const noexcept;
  const HyperbolicTimeIntegrator1D& hyperbolicIntegrator() const;
  const HyperbolicStageHook1D& hyperbolicStageHook() const;
  const ParabolicTimeIntegrator1D& parabolicIntegrator() const;

  void advanceOneStepHyperbolic(Field1D& state, double dt) const;
  void advanceOneStepParabolic(Field1D& state, double dt) const;
  double estimateHyperbolicDt(const Field1D& state, double cfl) const;
  Field1D computeHyperbolicRHS(const Field1D& state) const;
  Field1D computeParabolicRHS(const Field1D& state) const;

  Field1D solveHyperbolic(const Field1D& initialState, double t0, double tEnd,
                          double dt) const;
  Field1D solveHyperbolicWithCfl(const Field1D& initialState, double t0, double tEnd,
                                 double cfl) const;
  Field1D solveParabolic(const Field1D& initialState, double t0, double tEnd,
                         double dt) const;

 private:
  DGSpatialOperator1D spatial_;
  std::shared_ptr<HyperbolicTimeIntegrator1D> hyperbolicIntegrator_;
  std::shared_ptr<HyperbolicStageHook1D> hyperbolicStageHook_;
  std::shared_ptr<ParabolicTimeIntegrator1D> parabolicIntegrator_;
};

}  // namespace dgsem
