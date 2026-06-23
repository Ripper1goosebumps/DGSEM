#pragma once

#include <Eigen/Dense>

#include <functional>
#include <memory>

#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/operators/2d/volume_integral_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;

class DGSpatialOperator2D {
 public:
  DGSpatialOperator2D(OrthonormalLegendre2D reference,
                      std::shared_ptr<Mesh2D> mesh,
                      std::shared_ptr<HyperbolicEquation2D> hyperbolicEquation,
                      std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux,
                      std::shared_ptr<HyperbolicBoundaryRegistry2D> hyperbolicBoundary,
                      std::shared_ptr<VolumeIntegral2D> volumeIntegral =
                          std::make_shared<StandardVolumeIntegral2D>());

  int numVariables() const noexcept { return hyperbolicEquation_->numVars(); }
  int numNodesPerElement() const noexcept { return reference_.numNodes(); }
  int numFaceNodes() const noexcept { return reference_.numFaceNodes(); }
  int numElements() const noexcept { return mesh_->numElements(); }

  const OrthonormalLegendre2D& reference() const noexcept { return reference_; }
  const Mesh2D& mesh() const noexcept { return *mesh_; }
  const HyperbolicEquation2D& equation() const noexcept { return *hyperbolicEquation_; }
  const HyperbolicNumericalFlux2D& numericalFlux() const noexcept { return *numericalFlux_; }
  const HyperbolicBoundaryRegistry2D& hyperbolicBoundary() const noexcept {
    return *hyperbolicBoundary_;
  }
  const VolumeIntegral2D& volumeIntegral() const noexcept { return *volumeIntegral_; }
  const MeshComputationCache2D& meshCache() const noexcept { return meshCache_; }

  const Eigen::MatrixXd& physicalNodesX() const noexcept { return mesh_->x(); }
  const Eigen::MatrixXd& physicalNodesY() const noexcept { return mesh_->y(); }

  Field2D sample(const std::function<Eigen::VectorXd(double, double)>& initializer) const;
  Field2D sampleScalar(const std::function<double(double, double)>& initializer) const;

  double estimateHyperbolicDt(const Field2D& state, double cfl) const;
  double estimateGlobalHyperbolicDt(
      const Field2D& state, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  double variableL2Norm(const Field2D& field, int variable) const;
  double globalVariableL2Norm(
      const Field2D& field, int variable,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeHyperbolicRHS(const Field2D& U) const;
  Field2D computeHyperbolicRHS(const Field2D& U, double time) const;
  Field2D computeHyperbolicRHSWithInteriorFaces(const Field2D& U) const;
  Field2D computeHyperbolicRHSWithInteriorFaces(const Field2D& U,
                                                double time) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& U, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& U, double time, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& U, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& U, double time, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

 private:
  enum class HyperbolicBoundaryAssembly2D {
    kNone,
    kAll,
    kPhysicalOnly,
  };

  void validateField(const Field2D& U) const;
  void validateVariableIndex(int variable, const char* context) const;
  double weightedVariableSquareIntegral(const Field2D& field,
                                        int variable) const;
  double domainAreaIntegral() const;
  HyperbolicFaceGeometry2D boundaryFaceGeometry(const BoundaryFaceCache2D& boundaryCache,
                                                int localNode) const;
  Field2D computeHyperbolicRHS(const Field2D& U, double time,
                               HyperbolicBoundaryAssembly2D boundaryAssembly) const;
  Field2D computeHyperbolicRHSFromVolume(
      const Field2D& U, double time,
      HyperbolicBoundaryAssembly2D boundaryAssembly, Field2D rhs) const;

  OrthonormalLegendre2D reference_;
  std::shared_ptr<Mesh2D> mesh_;
  std::shared_ptr<HyperbolicEquation2D> hyperbolicEquation_;
  std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux_;
  std::shared_ptr<HyperbolicBoundaryRegistry2D> hyperbolicBoundary_;
  std::shared_ptr<VolumeIntegral2D> volumeIntegral_;
  MeshComputationCache2D meshCache_;
};

}  // namespace dgsem
