#pragma once

#include "dgsem/boundaries/3d/parabolic_boundary_3d.hpp"
#include "dgsem/core/3d/mesh_cache_3d.hpp"
#include "dgsem/operators/3d/parabolic_local_kernels_3d.hpp"

namespace dgsem {
class StaticLocalMesh3D;
class MPIInterfaceExchangeCache3D;

// Serial and distributed interfaces. MPI gradients and fluxes require two exchanges.
class ParabolicOperator3D {
 public:
  virtual ~ParabolicOperator3D() = default;
  virtual int numVariables() const noexcept = 0;
  virtual int numGradientVariables() const noexcept = 0;
  virtual int numNodesPerElement() const noexcept = 0;
  virtual int numFaceNodes() const noexcept = 0;
  virtual int numElements() const noexcept = 0;
  virtual const OrthonormalLegendre3D& reference() const noexcept = 0;
  virtual const Mesh3D& mesh() const noexcept = 0;
  virtual const CompressibleViscousDiffusionModel3D& diffusion() const noexcept = 0;
  virtual const ParabolicBoundaryCondition3D& parabolicBoundary() const noexcept = 0;
  virtual const MeshComputationCache3D& meshCache() const noexcept = 0;
  virtual Field3D computeGradientVariables(const Field3D& state) const = 0;
  virtual double estimateParabolicDt(const Field3D& state, double cflParabolic) const = 0;
  virtual ParabolicGradient3D computeGradient(const Field3D& state, double time = 0.0) const = 0;
  virtual Field3D computeParabolicRHS(const Field3D& state, double time = 0.0) const = 0;
  virtual ParabolicGradient3D computeGradientWithMPIInterfaceFaces(
      const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchange) const = 0;
  virtual Field3D computeParabolicRHSWithMPIInterfaceFaces(
      const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchange) const = 0;
};

}  // namespace dgsem
