#pragma once

#include "dgsem/operators/3d/hyperbolic_parabolic_operator_3d.hpp"
#include "dgsem/time/3d/time_integrator_3d.hpp"

namespace dgsem {

struct HyperbolicParabolicStepRetryOptions3D {
  int maximumAttempts = 8;
  double reductionFactor = 0.5;
  double minimumTimeStep = 1.0e-14;
};

struct HyperbolicParabolicStepResult3D {
  double requestedTimeStep = 0.0;
  double acceptedTimeStep = 0.0;
  int rejectedAttempts = 0;
};

// Serial/MPI NS driver; timestep control is explicit, not IMEX or subcycling.
class DGHyperbolicParabolicSolver3D final {
 public:
  DGHyperbolicParabolicSolver3D(
      DGHyperbolicParabolicOperator3D spatial,
      std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator,
      std::shared_ptr<HyperbolicStageHook3D> hook =
          std::make_shared<NoOpHyperbolicStageHook3D>());
  const DGHyperbolicParabolicOperator3D& spatialOperator() const noexcept { return spatial_; }
  const HyperbolicParabolicTimeIntegrator3D& integrator() const noexcept { return *integrator_; }
  const HyperbolicStageHook3D& stageHook() const noexcept { return *hook_; }
  // A failed stage leaves the caller's state unchanged (including 2N54).
  void advanceOneStep(Field3D& state, double dt) const;
  void advanceOneStep(Field3D& state, double time, double dt) const;
  void advanceOneStepWithMPIInterfaceFaces(Field3D& state, double time, double dt,
      const StaticLocalMesh3D& localMesh, const MPIInterfaceExchangeCache3D& exchange) const;
  // Opt-in: retry ONLY HyperbolicPositivityFailure3D from a stage limiter. Every
  // retry recomputes the full hyperbolic + BR1 step from the unchanged input.
  // Advance the caller's time by acceptedTimeStep, not requestedTimeStep.
  HyperbolicParabolicStepResult3D advanceOneStepWithRetry(
      Field3D& state, double time, double dt,
      const HyperbolicParabolicStepRetryOptions3D& options = {}) const;
  HyperbolicParabolicStepResult3D advanceOneStepWithMPIInterfaceFacesAndRetry(
      Field3D& state, double time, double dt, const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchange,
      const HyperbolicParabolicStepRetryOptions3D& options = {}) const;
  double estimateHyperbolicDt(const Field3D& state, double cfl) const;
  double estimateParabolicDt(const Field3D& state, double cflParabolic) const;
  double estimateHyperbolicParabolicDt(const Field3D& state, double cfl,
                                      double cflParabolic) const;
  double estimateGlobalHyperbolicDt(const Field3D& state, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  double estimateGlobalParabolicDt(const Field3D& state, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  double estimateGlobalHyperbolicParabolicDt(const Field3D& state, double cfl,
      double cflParabolic, MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field3D computeRHS(const Field3D& state, double time = 0.0) const;
  Field3D computeRHSWithMPIInterfaceFaces(const Field3D& state, double time,
      const StaticLocalMesh3D& localMesh, const MPIInterfaceExchangeCache3D& exchange) const;
  Field3D solve(const Field3D& initial, double t0, double tEnd, double dt) const;
  Field3D solveWithCfl(const Field3D& initial, double t0, double tEnd,
                       double cfl, double cflParabolic) const;
  Field3D solveWithMPIInterfaceFaces(const Field3D& initial, double t0, double tEnd,
      double dt, const StaticLocalMesh3D& localMesh, MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field3D solveWithGlobalCflAndMPIInterfaceFaces(const Field3D& initial, double t0,
      double tEnd, double cfl, double cflParabolic, const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

 private:
  DGHyperbolicParabolicOperator3D spatial_;
  std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator_;
  std::shared_ptr<HyperbolicStageHook3D> hook_;
};

}  // namespace dgsem
