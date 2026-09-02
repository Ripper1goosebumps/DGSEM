#pragma once

#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"
#include "dgsem/core/2d/amr/adaptive_mpi_trace_exchange_2d.hpp"
#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"
#include "dgsem/core/2d/amr/distributed_adaptive_mesh_storage_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/operators/2d/volume_integral_2d.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace dgsem {

struct AdaptiveRHSContext2D {
  std::string stage = "external-rhs";
  std::size_t step = 0;
};

// Pointwise balance-law source evaluated at every Runge--Kutta stage. The
// callback receives the equation, conservative state, physical coordinates,
// and stage time, and returns a conservative source vector.
using AdaptiveSourceTermFunction2D = std::function<Eigen::VectorXd(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& state, double x, double y, double time)>;

// Serial hyperbolic DGSEM operator over an AdaptiveAMRState2D leaf partition.
// Static DGSpatialOperator2D remains unchanged; this class owns the
// nonconforming face/mortar path.
class AdaptiveDGSpatialOperator2D final {
 public:
  AdaptiveDGSpatialOperator2D(
      OrthonormalLegendre2D reference,
      std::shared_ptr<HyperbolicEquation2D> hyperbolicEquation,
      std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux,
      std::shared_ptr<HyperbolicBoundaryRegistry2D> hyperbolicBoundary,
      std::shared_ptr<VolumeIntegral2D> volumeIntegral =
          std::make_shared<StandardVolumeIntegral2D>(),
      AdaptiveSourceTermFunction2D sourceTerm = {});

  int numVariables() const noexcept {
    return hyperbolicEquation_->numVars();
  }
  int numNodesPerElement() const noexcept { return reference_.numNodes(); }
  int numFaceNodes() const noexcept { return reference_.numFaceNodes(); }

  const OrthonormalLegendre2D& reference() const noexcept {
    return reference_;
  }
  const HyperbolicEquation2D& equation() const noexcept {
    return *hyperbolicEquation_;
  }
  const HyperbolicNumericalFlux2D& numericalFlux() const noexcept {
    return *numericalFlux_;
  }
  const HyperbolicBoundaryRegistry2D& hyperbolicBoundary() const noexcept {
    return *hyperbolicBoundary_;
  }
  const VolumeIntegral2D& volumeIntegral() const noexcept {
    return *volumeIntegral_;
  }
  bool hasSourceTerm() const noexcept {
    return static_cast<bool>(sourceTerm_);
  }

  AdaptiveField2D sample(
      const AdaptiveAMRState2D& state,
      const std::function<Eigen::VectorXd(double, double)>& initializer) const;
  AdaptiveField2D sampleScalar(
      const AdaptiveAMRState2D& state,
      const std::function<double(double, double)>& initializer) const;

  AdaptiveField2D computeHyperbolicRHS(
      const AdaptiveAMRState2D& state, double time = 0.0) const;
  AdaptiveField2D computeHyperbolicRHS(
      const AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time = 0.0) const;

  // Distributed bootstrap path: solution/RHS columns contain only owned
  // leaves, while geometry and connectivity are still globally replicated.
  // HG shock-capturing volume integration exchanges the owner-local raw alpha
  // as a one-variable trace and smooths across conforming and mortar ghosts.
  Field2D computeDistributedHyperbolicRHS(
      const Field2D& localState,
      const AdaptiveLeafGeometry2D& globalGeometry,
      const QuadForestConnectivity2D& globalConnectivity,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange,
      double time = 0.0,
      const AdaptiveRHSContext2D& rhsContext = {}) const;
  Field2D computeDistributedHyperbolicRHS(
      const Field2D& localState,
      const DistributedAdaptiveMeshStorage2D& localMesh,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange,
      double time = 0.0,
      const AdaptiveRHSContext2D& rhsContext = {}) const;

  double estimateHyperbolicDt(const AdaptiveAMRState2D& state,
                              double cfl) const;
  double estimateHyperbolicDt(
      const AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double cfl) const;

  // Owner-local CFL estimate over a replicated adaptive geometry. Empty ranks
  // contribute +infinity, while the returned step is the communicator-wide
  // minimum and is therefore identical on every rank.
  double estimateDistributedHyperbolicDt(
      const Field2D& localState,
      const AdaptiveLeafGeometry2D& globalGeometry,
      const DistributedLeafDirectory2D& directory, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  double estimateDistributedHyperbolicDt(
      const Field2D& localState,
      const ElementGeometryCache2D& localGeometry,
      const DistributedLeafDirectory2D& directory, double cfl,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

 private:
  void validateState(const AdaptiveField2D& state,
                     const AdaptiveLeafGeometry2D& geometry,
                     const QuadForestConnectivity2D& connectivity) const;
  void addSourceTerm(Field2D& rhs, const Field2D& state,
                     const ElementGeometryCache2D& geometry,
                     double time) const;

  OrthonormalLegendre2D reference_;
  std::shared_ptr<HyperbolicEquation2D> hyperbolicEquation_;
  std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux_;
  std::shared_ptr<HyperbolicBoundaryRegistry2D> hyperbolicBoundary_;
  std::shared_ptr<VolumeIntegral2D> volumeIntegral_;
  AdaptiveSourceTermFunction2D sourceTerm_;
  DGSEMAMRTransfer2D mortarTransfer_;
};

}  // namespace dgsem
