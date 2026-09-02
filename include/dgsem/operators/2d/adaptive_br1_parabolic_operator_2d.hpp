#pragma once

#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/adaptive_mpi_trace_exchange_2d.hpp"
#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/amr/distributed_adaptive_mesh_storage_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"
#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"

#include <memory>

namespace dgsem {

// Adaptive BR1 operator. Serial and owner-local MPI assembly both include
// conforming interfaces, physical boundaries, and 2:1 mortars. The MPI path
// exchanges gradient variables first and physical viscous fluxes second.
class AdaptiveBR1ParabolicOperator2D final {
 public:
  AdaptiveBR1ParabolicOperator2D(
      OrthonormalLegendre2D reference,
      std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion);
  AdaptiveBR1ParabolicOperator2D(
      OrthonormalLegendre2D reference,
      std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion,
      std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary);

  int numVariables() const noexcept { return diffusion_->numVars(); }
  int numGradientVariables() const noexcept {
    return diffusion_->numGradientVars();
  }
  int numNodesPerElement() const noexcept {
    return reference_.numNodes();
  }
  int numFaceNodes() const noexcept {
    return reference_.numFaceNodes();
  }

  const OrthonormalLegendre2D& reference() const noexcept {
    return reference_;
  }
  const CompressibleViscousDiffusionModel2D& diffusion()
      const noexcept {
    return *diffusion_;
  }
  const ParabolicBoundaryCondition2D& parabolicBoundary()
      const noexcept {
    return *parabolicBoundary_;
  }

  AdaptiveField2D computeGradientVariables(
      const AdaptiveField2D& conservativeState) const;

  ParabolicGradient2D computeVolumeGradient(
      const AdaptiveField2D& conservativeState,
      const AdaptiveLeafGeometry2D& geometry) const;

  ParabolicGradient2D computeGradient(
      const AdaptiveField2D& conservativeState,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time = 0.0) const;

  AdaptiveField2D computeParabolicRHS(
      const AdaptiveField2D& conservativeState,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time = 0.0) const;

  ParabolicGradient2D computeDistributedGradient(
      const Field2D& localConservativeState,
      const AdaptiveLeafGeometry2D& globalGeometry,
      const QuadForestConnectivity2D& globalConnectivity,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange,
      double time = 0.0) const;
  ParabolicGradient2D computeDistributedGradient(
      const Field2D& localConservativeState,
      const DistributedAdaptiveMeshStorage2D& localMesh,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange,
      double time = 0.0) const;

  Field2D computeDistributedParabolicRHS(
      const Field2D& localConservativeState,
      const AdaptiveLeafGeometry2D& globalGeometry,
      const QuadForestConnectivity2D& globalConnectivity,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange,
      double time = 0.0) const;
  Field2D computeDistributedParabolicRHS(
      const Field2D& localConservativeState,
      const DistributedAdaptiveMeshStorage2D& localMesh,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange,
      double time = 0.0) const;

  double estimateDistributedParabolicDt(
      const Field2D& localConservativeState,
      const ElementGeometryCache2D& localGeometry,
      const DistributedLeafDirectory2D& directory,
      double cflParabolic,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

  // Returns div(Fv) formed from volume derivatives only. It is not a complete
  // BR1 residual until face, boundary, and mortar lifting terms are included.
  AdaptiveField2D computeVolumeParabolicRHS(
      const AdaptiveField2D& conservativeState,
      const AdaptiveLeafGeometry2D& geometry) const;

  double estimateParabolicDt(
      const AdaptiveField2D& conservativeState,
      const AdaptiveLeafGeometry2D& geometry,
      double cflParabolic) const;

 private:
  void validateStateAndGeometry(
      const AdaptiveField2D& conservativeState,
      const AdaptiveLeafGeometry2D& geometry) const;
  void validateConnectivity(
      const AdaptiveField2D& conservativeState,
      const QuadForestConnectivity2D& connectivity) const;
  ParabolicGradient2D computeGradientFromVariables(
      const AdaptiveField2D& gradientVariables,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time) const;
  ParabolicGradient2D computeDistributedGradientFromVariables(
      const Field2D& localGradientVariables,
      const DistributedAdaptiveMeshStorage2D& localMesh,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange,
      double time) const;

  OrthonormalLegendre2D reference_;
  std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion_;
  std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary_;
  DGSEMAMRTransfer2D mortarTransfer_;
};

}  // namespace dgsem
