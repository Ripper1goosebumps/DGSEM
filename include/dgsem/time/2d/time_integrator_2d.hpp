#pragma once

#include <limits>
#include <string>

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class DGHyperbolicParabolicOperator2D;
class DGSpatialOperator2D;
class MPIInterfaceExchangeCache2D;
class StaticLocalMesh2D;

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
  virtual void applyWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  virtual void applyWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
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
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  virtual void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                              double time, double dt,
                              const HyperbolicStageHook2D& stageHook) const = 0;
  virtual void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      MPI_Comm communicator) const = 0;
  virtual void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
};

class RK1Integrator2D final : public HyperbolicTimeIntegrator2D {
 public:
  using HyperbolicTimeIntegrator2D::stepHyperbolic;
  using HyperbolicTimeIntegrator2D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "RK1"; }
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt,
                      const HyperbolicStageHook2D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      MPI_Comm communicator) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;
};

class RK4Integrator2D final : public HyperbolicTimeIntegrator2D {
 public:
  using HyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "RK4"; }
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt,
                      const HyperbolicStageHook2D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      MPI_Comm communicator) const override;
};

class SSPRK3Integrator2D final : public HyperbolicTimeIntegrator2D {
 public:
  using HyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "SSPRK3"; }
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt,
                      const HyperbolicStageHook2D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      MPI_Comm communicator) const override;
};

class SSPRK54Integrator2D final : public HyperbolicTimeIntegrator2D {
 public:
  using HyperbolicTimeIntegrator2D::stepHyperbolic;
  using HyperbolicTimeIntegrator2D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "SSPRK54"; }
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt,
                      const HyperbolicStageHook2D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      MPI_Comm communicator) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;
};

// Five-stage, fourth-order 2N-storage Runge--Kutta method, Solution 3 of
// Carpenter & Kennedy (1994). The coefficients and stage ordering match
// Trixi.jl's CarpenterKennedy2N54 implementation.
class CarpenterKennedy2N54Integrator2D final
    : public HyperbolicTimeIntegrator2D {
 public:
  using HyperbolicTimeIntegrator2D::stepHyperbolic;
  using HyperbolicTimeIntegrator2D::stepHyperbolicWithMPIInterfaceFaces;
  std::string name() const override { return "CarpenterKennedy2N54"; }
  void stepHyperbolic(const DGSpatialOperator2D& spatial, Field2D& state,
                      double time, double dt,
                      const HyperbolicStageHook2D& stageHook) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      MPI_Comm communicator) const override;
  void stepHyperbolicWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state, double time,
      double dt, const StaticLocalMesh2D& localMesh,
      const HyperbolicStageHook2D& stageHook,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;
};

class HyperbolicParabolicTimeIntegrator2D : public TimeIntegrator2D {
 public:
  void step(const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
            double dt) const;
  void stepWithMPIInterfaceFaces(
      const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
      double dt, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  virtual void step(const DGHyperbolicParabolicOperator2D& spatial,
                    Field2D& state, double time, double dt) const = 0;
  virtual void stepWithMPIInterfaceFaces(
      const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
      double time, double dt, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator) const = 0;
};

class RK4HyperbolicParabolicIntegrator2D final
    : public HyperbolicParabolicTimeIntegrator2D {
 public:
  using HyperbolicParabolicTimeIntegrator2D::step;
  using HyperbolicParabolicTimeIntegrator2D::stepWithMPIInterfaceFaces;
  std::string name() const override { return "RK4HyperbolicParabolic"; }
  void step(const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
            double time, double dt) const override;
  void stepWithMPIInterfaceFaces(
      const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
      double time, double dt, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator) const override;
};

class SSPRK3HyperbolicParabolicIntegrator2D final
    : public HyperbolicParabolicTimeIntegrator2D {
 public:
  using HyperbolicParabolicTimeIntegrator2D::step;
  using HyperbolicParabolicTimeIntegrator2D::stepWithMPIInterfaceFaces;
  std::string name() const override { return "SSPRK3HyperbolicParabolic"; }
  void step(const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
            double time, double dt) const override;
  void stepWithMPIInterfaceFaces(
      const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
      double time, double dt, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator) const override;
};

struct RDPK3SpFSAL49Options2D {
  double absoluteTolerance = 1.0e-7;
  double relativeTolerance = 1.0e-7;
  double minTimeStep = 1.0e-12;
  double maxTimeStep = std::numeric_limits<double>::infinity();
  double safetyFactor = 0.9;
  double minFactor = 0.2;
  double maxFactor = 5.0;
  int maxAttempts = 20;

  void validate() const;
};

struct RDPK3SpFSAL49StepResult2D {
  double dtAccepted = 0.0;
  double dtNext = 0.0;
  double errorEstimate = 0.0;
  int attempts = 0;
  int rhsEvaluations = 0;
};

class RDPK3SpFSAL49HyperbolicParabolicIntegrator2D final
    : public TimeIntegrator2D {
 public:
  explicit RDPK3SpFSAL49HyperbolicParabolicIntegrator2D(
      RDPK3SpFSAL49Options2D options = {});

  std::string name() const override {
    return "RDPK3SpFSAL49HyperbolicParabolic";
  }

  const RDPK3SpFSAL49Options2D& options() const noexcept {
    return options_;
  }
  void reset();

  RDPK3SpFSAL49StepResult2D stepAdaptive(
      const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
      double time, double dt);
  RDPK3SpFSAL49StepResult2D stepAdaptiveWithMPIInterfaceFaces(
      const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
      double time, double dt, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD);

 private:
  RDPK3SpFSAL49Options2D options_;
  Field2D fsalFirst_;
  double fsalTime_ = 0.0;
  bool hasFsal_ = false;
};

}  // namespace dgsem
