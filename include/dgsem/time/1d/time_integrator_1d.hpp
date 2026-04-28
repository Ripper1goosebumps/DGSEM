#pragma once

#include <string>

#include "dgsem/core/1d/field_1d.hpp"

namespace dgsem {

class DGSpatialOperator1D;

class TimeIntegrator1D {
 public:
  virtual ~TimeIntegrator1D() = default;

  virtual std::string name() const = 0;
};

class HyperbolicStageHook1D {
 public:
  virtual ~HyperbolicStageHook1D() = default;

  virtual std::string name() const = 0;
  virtual void apply(const DGSpatialOperator1D& spatial, Field1D& state) const = 0;
};

class NoOpHyperbolicStageHook1D final : public HyperbolicStageHook1D {
 public:
  std::string name() const override { return "NoOp"; }
  void apply(const DGSpatialOperator1D& spatial, Field1D& state) const override;
};

class HyperbolicTimeIntegrator1D : public TimeIntegrator1D {
 public:
  void stepHyperbolic(const DGSpatialOperator1D& spatial, Field1D& state,
                      double dt) const;
  virtual void stepHyperbolic(const DGSpatialOperator1D& spatial, Field1D& state,
                              double dt,
                              const HyperbolicStageHook1D& stageHook) const = 0;
};

class ParabolicTimeIntegrator1D : public TimeIntegrator1D {
 public:
  virtual void stepParabolic(const DGSpatialOperator1D& spatial, Field1D& state,
                             double dt) const = 0;
};

class RK4Integrator1D final : public HyperbolicTimeIntegrator1D {
 public:
  using HyperbolicTimeIntegrator1D::stepHyperbolic;
  std::string name() const override { return "RK4"; }
  void stepHyperbolic(const DGSpatialOperator1D& spatial, Field1D& state,
                      double dt,
                      const HyperbolicStageHook1D& stageHook) const override;
};

class SSPRK3Integrator1D final : public HyperbolicTimeIntegrator1D {
 public:
  using HyperbolicTimeIntegrator1D::stepHyperbolic;
  std::string name() const override { return "SSPRK3"; }
  void stepHyperbolic(const DGSpatialOperator1D& spatial, Field1D& state,
                      double dt,
                      const HyperbolicStageHook1D& stageHook) const override;
};

class BackwardEulerParabolicIntegrator1D final : public ParabolicTimeIntegrator1D {
 public:
  std::string name() const override { return "BackwardEulerParabolic"; }
  void stepParabolic(const DGSpatialOperator1D& spatial, Field1D& state,
                     double dt) const override;
};

}  // namespace dgsem
