#pragma once

#include <Eigen/Dense>

#include <functional>
#include <memory>

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"
#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"
#include "dgsem/operators/2d/parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;

class DGHyperbolicParabolicOperator2D final {
 public:
  DGHyperbolicParabolicOperator2D(DGSpatialOperator2D hyperbolicOperator,
                                  std::shared_ptr<ParabolicOperator2D>
                                      parabolicOperator);

  int numVariables() const noexcept { return hyperbolicOperator_.numVariables(); }
  int numGradientVariables() const noexcept {
    return parabolicOperator_->numGradientVariables();
  }
  int numNodesPerElement() const noexcept {
    return hyperbolicOperator_.numNodesPerElement();
  }
  int numFaceNodes() const noexcept { return hyperbolicOperator_.numFaceNodes(); }
  int numElements() const noexcept { return hyperbolicOperator_.numElements(); }

  const DGSpatialOperator2D& hyperbolicOperator() const noexcept {
    return hyperbolicOperator_;
  }
  const ParabolicOperator2D& parabolicOperator() const noexcept {
    return *parabolicOperator_;
  }
  const OrthonormalLegendre2D& reference() const noexcept {
    return hyperbolicOperator_.reference();
  }
  const Mesh2D& mesh() const noexcept { return hyperbolicOperator_.mesh(); }
  const HyperbolicEquation2D& equation() const noexcept {
    return hyperbolicOperator_.equation();
  }
  const CompressibleViscousDiffusionModel2D& diffusion() const noexcept {
    return parabolicOperator_->diffusion();
  }

  const Eigen::MatrixXd& physicalNodesX() const noexcept {
    return hyperbolicOperator_.physicalNodesX();
  }
  const Eigen::MatrixXd& physicalNodesY() const noexcept {
    return hyperbolicOperator_.physicalNodesY();
  }

  Field2D sample(const std::function<Eigen::VectorXd(double, double)>& initializer) const;
  Field2D sampleScalar(const std::function<double(double, double)>& initializer) const;

  double estimateHyperbolicDt(const Field2D& state, double cfl) const;
  double estimateParabolicDt(const Field2D& state, double cflParabolic) const;
  double estimateHyperbolicParabolicDt(const Field2D& state, double cfl,
                                       double cflParabolic) const;
  double estimateGlobalHyperbolicParabolicDt(
      const Field2D& state, double cfl, double cflParabolic,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

  Field2D computeHyperbolicRHS(const Field2D& state) const;
  Field2D computeHyperbolicRHS(const Field2D& state, double time) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeHyperbolicRHSWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeParabolicRHS(const Field2D& state) const;
  Field2D computeParabolicRHS(const Field2D& state, double time) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeRHS(const Field2D& state) const;
  Field2D computeRHS(const Field2D& state, double time) const;
  Field2D computeRHSWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeRHSWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Field2D computeRHSWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  Field2D computeRHSWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

  Field2D computeGradientVariables(const Field2D& state) const;
  ParabolicGradient2D computeGradient(const Field2D& state) const;
  ParabolicGradient2D computeGradient(const Field2D& state, double time) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& state, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
  ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

 private:
  void validateCompatibility() const;

  DGSpatialOperator2D hyperbolicOperator_;
  std::shared_ptr<ParabolicOperator2D> parabolicOperator_;
};

}  // namespace dgsem
