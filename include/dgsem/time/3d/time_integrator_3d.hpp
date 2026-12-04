#pragma once

#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <string>

namespace dgsem {

class DGSpatialOperator3D;
class DGHyperbolicParabolicOperator3D;
class MPIInterfaceExchangeCache3D;
class StaticLocalMesh3D;

class TimeIntegrator3D {
 public:
  virtual ~TimeIntegrator3D() = default;
  virtual std::string name() const = 0;
};

class HyperbolicStageHook3D {
 public:
  virtual ~HyperbolicStageHook3D() = default;
  virtual std::string name() const = 0;
  virtual void apply(const DGSpatialOperator3D& spatial,
                     Field3D& state) const = 0;
  // MPI time integrators call this collective-aware overload after every
  // stage. Most hooks remain element-local and can use the default
  // implementation. Hooks that may fail (notably positivity preservation)
  // override it so every rank reaches the same decision before any rank
  // leaves the stage.
  virtual void applyWithMPI(const DGSpatialOperator3D& spatial,
                            Field3D& state,
                            MPI_Comm communicator) const;
};

class NoOpHyperbolicStageHook3D final : public HyperbolicStageHook3D {
 public:
  std::string name() const override { return "NoOp"; }
  void apply(const DGSpatialOperator3D& spatial,
             Field3D& state) const override;
};

class HyperbolicTimeIntegrator3D : public TimeIntegrator3D {
 public:
  void stepHyperbolic(const DGSpatialOperator3D& spatial, Field3D& state,
                      double dt) const;
  void stepHyperbolic(const DGSpatialOperator3D& spatial, Field3D& state,
                      double time, double dt) const;
  void stepHyperbolic(const DGSpatialOperator3D& spatial, Field3D& state,
                      double dt,
                      const HyperbolicStageHook3D& stageHook) const;
  virtual void stepHyperbolic(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const HyperbolicStageHook3D& stageHook) const = 0;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& stageHook,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  virtual void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& stageHook,
      const MPIInterfaceExchangeCache3D& exchangeCache) const = 0;
};

class RK1Integrator3D final : public HyperbolicTimeIntegrator3D {
 public:
  using HyperbolicTimeIntegrator3D::stepHyperbolic;
  using HyperbolicTimeIntegrator3D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "RK1"; }
  void stepHyperbolic(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const HyperbolicStageHook3D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& stageHook,
      const MPIInterfaceExchangeCache3D& exchangeCache) const override;
};

class RK4Integrator3D final : public HyperbolicTimeIntegrator3D {
 public:
  using HyperbolicTimeIntegrator3D::stepHyperbolic;
  using HyperbolicTimeIntegrator3D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "RK4"; }
  void stepHyperbolic(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const HyperbolicStageHook3D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& stageHook,
      const MPIInterfaceExchangeCache3D& exchangeCache) const override;
};

class SSPRK3Integrator3D final : public HyperbolicTimeIntegrator3D {
 public:
  using HyperbolicTimeIntegrator3D::stepHyperbolic;
  using HyperbolicTimeIntegrator3D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "SSPRK3"; }
  void stepHyperbolic(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const HyperbolicStageHook3D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& stageHook,
      const MPIInterfaceExchangeCache3D& exchangeCache) const override;
};

class SSPRK54Integrator3D final : public HyperbolicTimeIntegrator3D {
 public:
  using HyperbolicTimeIntegrator3D::stepHyperbolic;
  using HyperbolicTimeIntegrator3D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "SSPRK54"; }
  void stepHyperbolic(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const HyperbolicStageHook3D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& stageHook,
      const MPIInterfaceExchangeCache3D& exchangeCache) const override;
};

// Five-stage, fourth-order 2N-storage Runge--Kutta method, Solution 3 of
// Carpenter & Kennedy (1994). Coefficients and stage ordering match Trixi's
// CarpenterKennedy2N54 implementation.
class CarpenterKennedy2N54Integrator3D final
    : public HyperbolicTimeIntegrator3D {
 public:
  using HyperbolicTimeIntegrator3D::stepHyperbolic;
  using HyperbolicTimeIntegrator3D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "CarpenterKennedy2N54"; }
  void stepHyperbolic(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const HyperbolicStageHook3D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator3D& spatial, Field3D& state, double time,
      double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& stageHook,
      const MPIInterfaceExchangeCache3D& exchangeCache) const override;
};

// Explicit method-of-lines integration of the unsplit Euler + viscous RHS.
// Hooks reuse the Euler state layout and are applied after every stage.
// MPI uses two additional viscous face exchanges per RHS.
class HyperbolicParabolicTimeIntegrator3D : public TimeIntegrator3D {
 public:
  virtual int order() const noexcept = 0;
  void step(const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
            double dt) const;
  void step(const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
            double time, double dt) const;
  void step(const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
            double dt, const HyperbolicStageHook3D& hook) const;
  virtual void step(const DGHyperbolicParabolicOperator3D& spatial,
                    Field3D& state, double time, double dt,
                    const HyperbolicStageHook3D& hook) const = 0;
  void stepWithMPIInterfaceFaces(const DGHyperbolicParabolicOperator3D& spatial,
      Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchange) const;
  virtual void stepWithMPIInterfaceFaces(const DGHyperbolicParabolicOperator3D& spatial,
      Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& hook, const MPIInterfaceExchangeCache3D& exchange) const = 0;
};

class RK4HyperbolicParabolicIntegrator3D final
    : public HyperbolicParabolicTimeIntegrator3D {
 public:
  using HyperbolicParabolicTimeIntegrator3D::step;
  using HyperbolicParabolicTimeIntegrator3D::stepWithMPIInterfaceFaces;
  std::string name() const override { return "RK4HyperbolicParabolic"; }
  int order() const noexcept override { return 4; }
  void step(const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
            double time, double dt, const HyperbolicStageHook3D& hook) const override;
  void stepWithMPIInterfaceFaces(const DGHyperbolicParabolicOperator3D& spatial,
      Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& hook, const MPIInterfaceExchangeCache3D& exchange) const override;
};

class SSPRK3HyperbolicParabolicIntegrator3D final
    : public HyperbolicParabolicTimeIntegrator3D {
 public:
  using HyperbolicParabolicTimeIntegrator3D::step;
  using HyperbolicParabolicTimeIntegrator3D::stepWithMPIInterfaceFaces;
  std::string name() const override { return "SSPRK3HyperbolicParabolic"; }
  int order() const noexcept override { return 3; }
  void step(const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
            double time, double dt, const HyperbolicStageHook3D& hook) const override;
  void stepWithMPIInterfaceFaces(const DGHyperbolicParabolicOperator3D& spatial,
      Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& hook, const MPIInterfaceExchangeCache3D& exchange) const override;
};

class CarpenterKennedy2N54HyperbolicParabolicIntegrator3D final
    : public HyperbolicParabolicTimeIntegrator3D {
 public:
  using HyperbolicParabolicTimeIntegrator3D::step;
  using HyperbolicParabolicTimeIntegrator3D::stepWithMPIInterfaceFaces;
  std::string name() const override { return "CarpenterKennedy2N54HyperbolicParabolic"; }
  int order() const noexcept override { return 4; }
  void step(const DGHyperbolicParabolicOperator3D& spatial, Field3D& state,
            double time, double dt, const HyperbolicStageHook3D& hook) const override;
  void stepWithMPIInterfaceFaces(const DGHyperbolicParabolicOperator3D& spatial,
      Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
      const HyperbolicStageHook3D& hook, const MPIInterfaceExchangeCache3D& exchange) const override;
};

}  // namespace dgsem
