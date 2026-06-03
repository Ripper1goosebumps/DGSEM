#pragma once

#include <string>

#include "dgsem/core/2d/field_2d.hpp"

namespace dgsem {

class DGHyperbolicParabolicOperator2D;
class DGSpatialOperator2D;

class TimeIntegrator2D {
 public:
  virtual ~TimeIntegrator2D() = default;

  virtual std::string name() const = 0;
};

class HyperbolicStageHook2D {
 public:
  virtual ~HyperbolicStageHook2D() = default;

  virtual std::string name() const = 0;
  virtual void apply(const DGSpatialOperator2D& spatial, Field2D& state) const = 0;
};

class NoOpHyperbolicStageHook2D final : public HyperbolicStageHook2D {
 public:
  std::string name() const override { return "NoOp"; }
  void apply(const DGSpatialOperator2D& spatial, Field2D& state) const override;
};

class HyperbolicTimeIntegrator2D : public TimeIntegrator2D {
 public:
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double dt) const;
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt) const;
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double dt,
                      const HyperbolicStageHook2D& stageHook) const;
  virtual void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                              double time, double dt,
                              const HyperbolicStageHook2D& stageHook) const = 0;
};

class RK4Integrator2D final : public HyperbolicTimeIntegrator2D {
 public:
  using HyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "RK4"; }
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt,
                      const HyperbolicStageHook2D& stageHook) const override;
};

class SSPRK3Integrator2D final : public HyperbolicTimeIntegrator2D {
 public:
  using HyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "SSPRK3"; }
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt,
                      const HyperbolicStageHook2D& stageHook) const override;
};

class HyperbolicParabolicTimeIntegrator2D : public TimeIntegrator2D {
 public:
  void step(const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
            double dt) const;
  virtual void step(const DGHyperbolicParabolicOperator2D& spatial,
                    Field2D& state, double time, double dt) const = 0;
};

class RK4HyperbolicParabolicIntegrator2D final
    : public HyperbolicParabolicTimeIntegrator2D {
 public:
  using HyperbolicParabolicTimeIntegrator2D::step;
  std::string name() const override { return "RK4HyperbolicParabolic"; }
  void step(const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
            double time, double dt) const override;
};

class SSPRK3HyperbolicParabolicIntegrator2D final
    : public HyperbolicParabolicTimeIntegrator2D {
 public:
  using HyperbolicParabolicTimeIntegrator2D::step;
  std::string name() const override { return "SSPRK3HyperbolicParabolic"; }
  void step(const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
            double time, double dt) const override;
};

}  // namespace dgsem
