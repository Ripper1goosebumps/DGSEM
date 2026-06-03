#pragma once

#include <memory>

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/operators/2d/hyperbolic_parabolic_operator_2d.hpp"
#include "dgsem/time/2d/time_integrator_2d.hpp"

namespace dgsem {

class DGHyperbolicParabolicSolver2D final {
 public:
  DGHyperbolicParabolicSolver2D(
      DGHyperbolicParabolicOperator2D spatial,
      std::shared_ptr<HyperbolicParabolicTimeIntegrator2D> integrator);

  const DGHyperbolicParabolicOperator2D& spatialOperator() const noexcept {
    return spatial_;
  }
  bool hasIntegrator() const noexcept {
    return static_cast<bool>(integrator_);
  }

  const TimeIntegrator2D& integrator() const noexcept;
  const HyperbolicParabolicTimeIntegrator2D& hyperbolicParabolicIntegrator()
      const;

  void advanceOneStep(Field2D& state, double dt) const;
  void advanceOneStep(Field2D& state, double time, double dt) const;

  double estimateHyperbolicDt(const Field2D& state, double cfl) const;
  double estimateParabolicDt(const Field2D& state, double cflParabolic) const;
  double estimateHyperbolicParabolicDt(const Field2D& state, double cfl,
                                       double cflParabolic) const;

  Field2D computeRHS(const Field2D& state) const;
  Field2D computeRHS(const Field2D& state, double time) const;
  Field2D computeHyperbolicRHS(const Field2D& state) const;
  Field2D computeHyperbolicRHS(const Field2D& state, double time) const;
  Field2D computeParabolicRHS(const Field2D& state) const;
  Field2D computeParabolicRHS(const Field2D& state, double time) const;

  Field2D solve(const Field2D& initialState, double t0, double tEnd,
                double dt) const;
  Field2D solveWithCfl(const Field2D& initialState, double t0, double tEnd,
                       double cfl, double cflParabolic) const;

 private:
  DGHyperbolicParabolicOperator2D spatial_;
  std::shared_ptr<HyperbolicParabolicTimeIntegrator2D> integrator_;
};

}  // namespace dgsem
