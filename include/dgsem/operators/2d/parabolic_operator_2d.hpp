#pragma once

#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"
#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;

class ParabolicOperator2D {
 public:
  virtual ~ParabolicOperator2D() = default;

  virtual int numVariables() const noexcept = 0;
  virtual int numGradientVariables() const noexcept = 0;
  virtual int numNodesPerElement() const noexcept = 0;
  virtual int numFaceNodes() const noexcept = 0;
  virtual int numElements() const noexcept = 0;

  virtual const OrthonormalLegendre2D& reference() const noexcept = 0;
  virtual const Mesh2D& mesh() const noexcept = 0;
  virtual const CompressibleViscousDiffusionModel2D& diffusion()
      const noexcept = 0;
  virtual const ParabolicBoundaryCondition2D& parabolicBoundary()
      const noexcept = 0;
  virtual const MeshComputationCache2D& meshCache() const noexcept = 0;

  virtual Field2D computeGradientVariables(
      const Field2D& conservativeState) const = 0;
  virtual double estimateParabolicDt(const Field2D& conservativeState,
                                     double cflParabolic) const = 0;
  virtual ParabolicGradient2D computeGradient(
      const Field2D& conservativeState) const = 0;
  virtual ParabolicGradient2D computeGradient(
      const Field2D& conservativeState, double time) const = 0;
  virtual ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const = 0;
  virtual ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const = 0;
  virtual ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const = 0;
  virtual ParabolicGradient2D computeGradientWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const = 0;
  virtual Field2D computeParabolicRHS(
      const Field2D& conservativeState) const = 0;
  virtual Field2D computeParabolicRHS(const Field2D& conservativeState,
                                      double time) const = 0;
  virtual Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const = 0;
  virtual Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const = 0;
  virtual Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const = 0;
  virtual Field2D computeParabolicRHSWithMPIInterfaceFaces(
      const Field2D& conservativeState, double time,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const = 0;
};

}  // namespace dgsem
