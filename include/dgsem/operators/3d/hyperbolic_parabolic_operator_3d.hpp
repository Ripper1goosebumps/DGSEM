#pragma once

#include "dgsem/operators/3d/parabolic_operator_3d.hpp"
#include "dgsem/operators/3d/spatial_operator_3d.hpp"

namespace dgsem {

// Serial/MPI spatial composition. Existing Euler operators, flux choices and sources
// are reused without modifying the inviscid path.
class DGHyperbolicParabolicOperator3D {
 public:
  DGHyperbolicParabolicOperator3D(DGSpatialOperator3D hyperbolic,
                                 std::shared_ptr<ParabolicOperator3D> parabolic);
  const DGSpatialOperator3D& hyperbolicOperator() const noexcept { return hyperbolic_; }
  const ParabolicOperator3D& parabolicOperator() const noexcept { return *parabolic_; }
  const OrthonormalLegendre3D& reference() const noexcept { return hyperbolic_.reference(); }
  const Mesh3D& mesh() const noexcept { return hyperbolic_.mesh(); }
  const HyperbolicEquation3D& equation() const noexcept { return hyperbolic_.equation(); }
  int numVariables() const noexcept { return hyperbolic_.numVariables(); }
  int numNodesPerElement() const noexcept { return hyperbolic_.numNodesPerElement(); }
  int numFaceNodes() const noexcept { return hyperbolic_.numFaceNodes(); }
  int numElements() const noexcept { return hyperbolic_.numElements(); }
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
  Field3D computeHyperbolicRHS(const Field3D& state, double time = 0.0) const;
  Field3D computeParabolicRHS(const Field3D& state, double time = 0.0) const;
  Field3D computeRHS(const Field3D& state, double time = 0.0) const;
  Field3D computeRHSWithMPIInterfaceFaces(const Field3D& state, double time,
      const StaticLocalMesh3D& localMesh, const MPIInterfaceExchangeCache3D& exchange) const;
  Field3D computeHyperbolicRHSWithMPIInterfaceFaces(const Field3D& state, double time,
      const StaticLocalMesh3D& localMesh, const MPIInterfaceExchangeCache3D& exchange) const;
  Field3D computeParabolicRHSWithMPIInterfaceFaces(const Field3D& state, double time,
      const StaticLocalMesh3D& localMesh, const MPIInterfaceExchangeCache3D& exchange) const;

 private:
  DGSpatialOperator3D hyperbolic_;
  std::shared_ptr<ParabolicOperator3D> parabolic_;
};

}  // namespace dgsem
