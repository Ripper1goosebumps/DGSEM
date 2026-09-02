#pragma once

#include <memory>

#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"
#include "dgsem/operators/2d/parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;

class BR2ParabolicOperator2D final : public ParabolicOperator2D {
 public:
  BR2ParabolicOperator2D(
      OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
      std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion,
      double stabilizationFactor = 1.0);
  BR2ParabolicOperator2D(
      OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
      std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion,
      std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary,
      double stabilizationFactor = 1.0);

  int numVariables() const noexcept override { return diffusion_->numVars(); }
  int numGradientVariables() const noexcept override {
    return diffusion_->numGradientVars();
  }
  int numNodesPerElement() const noexcept override {
    return reference_.numNodes();
  }
  int numFaceNodes() const noexcept override { return reference_.numFaceNodes(); }
  int numElements() const noexcept override { return mesh_->numElements(); }

  const OrthonormalLegendre2D& reference() const noexcept override {
    return reference_;
  }
  const Mesh2D& mesh() const noexcept override { return *mesh_; }
  const CompressibleViscousDiffusionModel2D& diffusion()
      const noexcept override {
    return *diffusion_;
  }
  const ParabolicBoundaryCondition2D& parabolicBoundary()
      const noexcept override {
    return *parabolicBoundary_;
  }
  const MeshComputationCache2D& meshCache() const noexcept override {
    return meshCache_;
  }
  double stabilizationFactor() const noexcept { return stabilizationFactor_; }

  Field2D computeGradientVariables(
      const Field2D& conservativeState) const override;
  double estimateParabolicDt(const Field2D& conservativeState,
                             double cflParabolic) const override;
  ParabolicGradient2D computeGradient(
      const Field2D& conservativeState) const override;
  ParabolicGradient2D computeGradient(const Field2D& conservativeState,
                                      double time) const override;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;
  Field2D computeParabolicRHS(
      const Field2D& conservativeState) const override;
  Field2D computeParabolicRHS(const Field2D& conservativeState,
                              double time) const override;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;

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
  std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion_;
  std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary_;
  MeshComputationCache2D meshCache_;
  double stabilizationFactor_ = 1.0;
};

}  // namespace dgsem
