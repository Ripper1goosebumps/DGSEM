#pragma once

#include "dgsem/boundaries/3d/hyperbolic_boundary_3d.hpp"
#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/mesh_cache_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/equations/3d/equation_3d.hpp"
#include "dgsem/fluxes/3d/hyperbolic_numerical_flux_3d.hpp"
#include "dgsem/operators/3d/surface_integral_3d.hpp"
#include "dgsem/operators/3d/volume_integral_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <functional>
#include <memory>

namespace dgsem {

class MPIInterfaceExchangeCache3D;
class StaticLocalMesh3D;

// Pointwise balance-law source evaluated at every Runge--Kutta stage. The
// callback receives the equation, conservative state, physical coordinate,
// and stage time, and returns a conservative source vector.
using SourceTermFunction3D = std::function<Eigen::VectorXd(
    const HyperbolicEquation3D& equation, const Eigen::VectorXd& state,
    const Eigen::Vector3d& coordinate, double time)>;

class DGSpatialOperator3D {
 public:
  DGSpatialOperator3D(
      OrthonormalLegendre3D reference, std::shared_ptr<Mesh3D> mesh,
      std::shared_ptr<HyperbolicEquation3D> hyperbolicEquation,
      std::shared_ptr<HyperbolicNumericalFlux3D> numericalFlux,
      std::shared_ptr<HyperbolicBoundaryRegistry3D> hyperbolicBoundary,
      std::shared_ptr<VolumeIntegral3D> volumeIntegral =
          std::make_shared<StandardVolumeIntegral3D>(),
      SourceTermFunction3D sourceTerm = {});

  int numVariables() const noexcept { return hyperbolicEquation_->numVars(); }
  int numNodesPerElement() const noexcept { return reference_.numNodes(); }
  int numFaceNodes() const noexcept { return reference_.numFaceNodes(); }
  int numElements() const noexcept { return mesh_->numElements(); }

  const OrthonormalLegendre3D& reference() const noexcept {
    return reference_;
  }
  const Mesh3D& mesh() const noexcept { return *mesh_; }
  const HyperbolicEquation3D& equation() const noexcept {
    return *hyperbolicEquation_;
  }
  const HyperbolicNumericalFlux3D& numericalFlux() const noexcept {
    return *numericalFlux_;
  }
  const HyperbolicBoundaryRegistry3D& hyperbolicBoundary() const noexcept {
    return *hyperbolicBoundary_;
  }
  const VolumeIntegral3D& volumeIntegral() const noexcept {
    return *volumeIntegral_;
  }
  const HyperbolicSurfaceIntegral3D& surfaceIntegral() const noexcept {
    return surfaceIntegral_;
  }
  const MeshComputationCache3D& meshCache() const noexcept {
    return meshCache_;
  }
  bool hasSourceTerm() const noexcept {
    return static_cast<bool>(sourceTerm_);
  }

  const Eigen::MatrixXd& physicalNodesX() const noexcept { return mesh_->x(); }
  const Eigen::MatrixXd& physicalNodesY() const noexcept { return mesh_->y(); }
  const Eigen::MatrixXd& physicalNodesZ() const noexcept { return mesh_->z(); }

  Field3D sample(
      const std::function<Eigen::VectorXd(double, double, double)>&
          initializer) const;
  Field3D sampleScalar(
      const std::function<double(double, double, double)>& initializer) const;
  Field3D evaluateSourceTerm(const Field3D& state, double time) const;
  Eigen::VectorXd localSourceIntegral(const Field3D& state,
                                      double time) const;
  Eigen::VectorXd globalSourceIntegral(
      const Field3D& state, double time,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

  double estimateHyperbolicDt(const Field3D& state, double cfl) const;
  double estimateGlobalHyperbolicDt(
      const Field3D& state, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  double variableL2Norm(const Field3D& field, int variable) const;
  double globalVariableL2Norm(
      const Field3D& field, int variable,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field3D computeHyperbolicRHS(const Field3D& state) const;
  Field3D computeHyperbolicRHS(const Field3D& state, double time) const;
  Field3D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field3D& state, const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field3D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field3D& state, double time,
      const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field3D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field3D& state, const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache) const;
  Field3D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field3D& state, double time,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache) const;

 private:
  void validateField(const Field3D& field) const;
  void validateVariableIndex(int variable, const char* context) const;
  double weightedVariableSquareIntegral(const Field3D& field,
                                        int variable) const;
  double domainVolumeIntegral() const;

  OrthonormalLegendre3D reference_;
  std::shared_ptr<Mesh3D> mesh_;
  std::shared_ptr<HyperbolicEquation3D> hyperbolicEquation_;
  std::shared_ptr<HyperbolicNumericalFlux3D> numericalFlux_;
  std::shared_ptr<HyperbolicBoundaryRegistry3D> hyperbolicBoundary_;
  std::shared_ptr<VolumeIntegral3D> volumeIntegral_;
  SourceTermFunction3D sourceTerm_;
  HyperbolicSurfaceIntegral3D surfaceIntegral_;
  MeshComputationCache3D meshCache_;
};

}  // namespace dgsem
