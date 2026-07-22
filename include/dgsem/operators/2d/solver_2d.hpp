#pragma once

#include <memory>

#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"
#include "dgsem/time/2d/time_integrator_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;
class StaticLocalMesh2D;

class DGSolver2D {
 public:
  DGSolver2D(DGSpatialOperator2D spatial,
             std::shared_ptr<HyperbolicTimeIntegrator2D> hyperbolicIntegrator,
             std::shared_ptr<HyperbolicStageHook2D> hyperbolicStageHook =
                 std::make_shared<NoOpHyperbolicStageHook2D>());

  const DGSpatialOperator2D& spatialOperator() const noexcept { return spatial_; }
  bool hasHyperbolicIntegrator() const noexcept {
    return static_cast<bool>(hyperbolicIntegrator_);
  }
  bool hasHyperbolicStageHook() const noexcept {
    return static_cast<bool>(hyperbolicStageHook_);
  }

  const TimeIntegrator2D& integrator() const noexcept;
  const HyperbolicEquation2D& hyperbolicEquation() const noexcept {
    return spatial_.equation();
  }
  const HyperbolicNumericalFlux2D& numericalFlux() const noexcept {
    return spatial_.numericalFlux();
  }
  const HyperbolicBoundaryRegistry2D& hyperbolicBoundary() const noexcept {
    return spatial_.hyperbolicBoundary();
  }
  const VolumeIntegral2D& volumeIntegral() const noexcept {
    return spatial_.volumeIntegral();
  }
  const HyperbolicTimeIntegrator2D& hyperbolicIntegrator() const;
  const HyperbolicStageHook2D& hyperbolicStageHook() const;

  void advanceOneStepHyperbolic(Field2D& state, double dt) const;
  void advanceOneStepHyperbolic(Field2D& state, double time, double dt) const;
  void advanceOneStepHyperbolicWithMPIInterfaceFaces(
      Field2D& state, double time, double dt,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  void advanceOneStepHyperbolicWithMPIInterfaceFaces(
      Field2D& state, double time, double dt,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  double estimateHyperbolicDt(const Field2D& state, double cfl) const;
  double estimateGlobalHyperbolicDt(
      const Field2D& state, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeHyperbolicRHS(const Field2D& state) const;
  Field2D computeHyperbolicRHS(const Field2D& state, double time) const;
  double variableL2Norm(const Field2D& field, int variable) const;
  double globalVariableL2Norm(
      const Field2D& field, int variable,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

  Field2D solveHyperbolic(const Field2D& initialState, double t0, double tEnd,
                          double dt) const;
  Field2D solveHyperbolicWithCfl(const Field2D& initialState, double t0, double tEnd,
                                 double cfl) const;
  Field2D solveHyperbolicWithMPIInterfaceFaces(
      const Field2D& initialState, double t0, double tEnd, double dt,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
      const Field2D& initialState, double t0, double tEnd, double cfl,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

 private:
  DGSpatialOperator2D spatial_;
  std::shared_ptr<HyperbolicTimeIntegrator2D> hyperbolicIntegrator_;
  std::shared_ptr<HyperbolicStageHook2D> hyperbolicStageHook_;
};

}  // namespace dgsem
