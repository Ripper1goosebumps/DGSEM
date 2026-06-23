#pragma once

#include <memory>

#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/navier_stokes_2d.hpp"
#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;

class BR1ParabolicOperator2D final {
 public:
  BR1ParabolicOperator2D(
      OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
      std::shared_ptr<CompressibleNavierStokesDiffusion2D> diffusion);
  BR1ParabolicOperator2D(
      OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
      std::shared_ptr<CompressibleNavierStokesDiffusion2D> diffusion,
      std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary);

  int numVariables() const noexcept { return diffusion_->numVars(); }
  int numGradientVariables() const noexcept {
    return diffusion_->numGradientVars();
  }
  int numNodesPerElement() const noexcept { return reference_.numNodes(); }
  int numFaceNodes() const noexcept { return reference_.numFaceNodes(); }
  int numElements() const noexcept { return mesh_->numElements(); }

  const OrthonormalLegendre2D& reference() const noexcept { return reference_; }
  const Mesh2D& mesh() const noexcept { return *mesh_; }
  const CompressibleNavierStokesDiffusion2D& diffusion() const noexcept {
    return *diffusion_;
  }
  const ParabolicBoundaryCondition2D& parabolicBoundary() const noexcept {
    return *parabolicBoundary_;
  }
  const MeshComputationCache2D& meshCache() const noexcept { return meshCache_; }

  Field2D computeGradientVariables(const Field2D& conservativeState) const;
  double estimateParabolicDt(const Field2D& conservativeState,
                             double cflParabolic) const;
  ParabolicGradient2D computeGradient(const Field2D& conservativeState) const;
  ParabolicGradient2D computeGradient(const Field2D& conservativeState,
                                      double time) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeParabolicRHS(const Field2D& conservativeState) const;
  Field2D computeParabolicRHS(const Field2D& conservativeState,
                              double time) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

 private:
  void validateConservativeField(const Field2D& conservativeState) const;
  void validateGradientVariableField(const Field2D& gradientVariables) const;
  ParabolicFaceGeometry2D boundaryFaceGeometry(
      const BoundaryFaceCache2D& boundaryCache, int localNode) const;

  ParabolicGradient2D computeGradientFromVariables(
      const Field2D& gradientVariables, double time) const;
  ParabolicGradient2D computeGradientFromVariablesWithMPIInterfaceFaces(
      const Field2D& gradientVariables, double time,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

  OrthonormalLegendre2D reference_;
  std::shared_ptr<Mesh2D> mesh_;
  std::shared_ptr<CompressibleNavierStokesDiffusion2D> diffusion_;
  std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary_;
  MeshComputationCache2D meshCache_;
};

}  // namespace dgsem
