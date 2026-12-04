#pragma once

#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/operators/3d/spatial_operator_3d.hpp"
#include "dgsem/time/3d/time_integrator_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <memory>

namespace dgsem {

class MPIInterfaceExchangeCache3D;
class StaticLocalMesh3D;

struct HyperbolicStepRetryOptions3D {
  int maximumAttempts = 8;
  double reductionFactor = 0.5;
  double minimumTimeStep = 1.0e-14;
};

struct HyperbolicStepResult3D {
  double requestedTimeStep = 0.0;
  double acceptedTimeStep = 0.0;
  int rejectedAttempts = 0;
};

class DGSolver3D {
 public:
  DGSolver3D(
      DGSpatialOperator3D spatial,
      std::shared_ptr<HyperbolicTimeIntegrator3D> hyperbolicIntegrator,
      std::shared_ptr<HyperbolicStageHook3D> hyperbolicStageHook =
          std::make_shared<NoOpHyperbolicStageHook3D>());

  const DGSpatialOperator3D& spatialOperator() const noexcept {
    return spatial_;
  }
  const TimeIntegrator3D& integrator() const noexcept {
    return *hyperbolicIntegrator_;
  }
  const HyperbolicEquation3D& hyperbolicEquation() const noexcept {
    return spatial_.equation();
  }
  const HyperbolicNumericalFlux3D& numericalFlux() const noexcept {
    return spatial_.numericalFlux();
  }
  const HyperbolicBoundaryRegistry3D& hyperbolicBoundary() const noexcept {
    return spatial_.hyperbolicBoundary();
  }
  const VolumeIntegral3D& volumeIntegral() const noexcept {
    return spatial_.volumeIntegral();
  }
  const HyperbolicTimeIntegrator3D& hyperbolicIntegrator() const noexcept {
    return *hyperbolicIntegrator_;
  }
  const HyperbolicStageHook3D& hyperbolicStageHook() const noexcept {
    return *hyperbolicStageHook_;
  }

  void advanceOneStepHyperbolic(Field3D& state, double dt) const;
  void advanceOneStepHyperbolic(Field3D& state, double time,
                                double dt) const;
  void advanceOneStepHyperbolicWithMPIInterfaceFaces(
      Field3D& state, double time, double dt,
      const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  void advanceOneStepHyperbolicWithMPIInterfaceFaces(
      Field3D& state, double time, double dt,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache) const;
  HyperbolicStepResult3D advanceOneStepHyperbolicWithRetry(
      Field3D& state, double time, double dt,
      const HyperbolicStepRetryOptions3D& options = {}) const;
  HyperbolicStepResult3D
  advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
      Field3D& state, double time, double dt,
      const StaticLocalMesh3D& localMesh,
      const HyperbolicStepRetryOptions3D& options = {},
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  HyperbolicStepResult3D
  advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
      Field3D& state, double time, double dt,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache,
      const HyperbolicStepRetryOptions3D& options = {}) const;
  double estimateHyperbolicDt(const Field3D& state, double cfl) const;
  double estimateGlobalHyperbolicDt(
      const Field3D& state, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field3D computeHyperbolicRHS(const Field3D& state) const;
  Field3D computeHyperbolicRHS(const Field3D& state, double time) const;
  double variableL2Norm(const Field3D& field, int variable) const;
  double globalVariableL2Norm(
      const Field3D& field, int variable,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

  Field3D solveHyperbolic(const Field3D& initialState, double t0,
                          double tEnd, double dt) const;
  Field3D solveHyperbolicWithCfl(const Field3D& initialState, double t0,
                                 double tEnd, double cfl) const;
  Field3D solveHyperbolicWithMPIInterfaceFaces(
      const Field3D& initialState, double t0, double tEnd, double dt,
      const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field3D solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
      const Field3D& initialState, double t0, double tEnd, double cfl,
      const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

 private:
  DGSpatialOperator3D spatial_;
  std::shared_ptr<HyperbolicTimeIntegrator3D> hyperbolicIntegrator_;
  std::shared_ptr<HyperbolicStageHook3D> hyperbolicStageHook_;
};

}  // namespace dgsem
