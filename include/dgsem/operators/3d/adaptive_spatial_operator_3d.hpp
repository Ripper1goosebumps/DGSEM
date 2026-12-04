#pragma once

#include "dgsem/core/3d/amr/oct_forest_connectivity_3d.hpp"
#include "dgsem/operators/3d/spatial_operator_3d.hpp"
#include <memory>

namespace dgsem {
struct AdaptiveRHSStatistics3D {
  std::uint64_t limitedEulerMortarPatches = 0;
  std::uint64_t limitedPressureEquilibriumMortarPatches = 0;
  double alphaMin = 0, alphaMax = 0, alphaMean = 0;
  std::uint64_t activeBlendedElements = 0;
};
struct AdaptiveErrorNorms3D {
  Eigen::VectorXd rmsL2, linf;
  int analysisDegree = 0;
};

// Immutable, serial, complete leaf snapshot. Geometry/face plans are built
// once. DG/FV kernels are reused through a geometry-only Mesh3D view.
// Pressure-equilibrium theta fluctuations are assembled on each mortar side.
// BR1 binds to this snapshot. MPI communication and dynamic adaptation follow.
class AdaptiveDGSpatialOperator3D final {
 public:
  AdaptiveDGSpatialOperator3D(
      OrthonormalLegendre3D reference, AdaptiveLeafGeometry3D geometry,
      OctForestConnectivity3D connectivity,
      std::shared_ptr<HyperbolicEquation3D> equation,
      std::shared_ptr<HyperbolicNumericalFlux3D> numericalFlux,
      std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary =
          std::make_shared<HyperbolicBoundaryRegistry3D>(),
      std::shared_ptr<VolumeIntegral3D> volume =
          std::make_shared<StandardVolumeIntegral3D>(),
      SourceTermFunction3D source = {});
  ~AdaptiveDGSpatialOperator3D();
  AdaptiveDGSpatialOperator3D(AdaptiveDGSpatialOperator3D&&) noexcept;
  AdaptiveDGSpatialOperator3D&
  operator=(AdaptiveDGSpatialOperator3D&&) noexcept;
  AdaptiveDGSpatialOperator3D(const AdaptiveDGSpatialOperator3D&) = delete;
  AdaptiveDGSpatialOperator3D&
  operator=(const AdaptiveDGSpatialOperator3D&) = delete;

  int numVariables() const noexcept;
  int numNodesPerElement() const noexcept;
  int numElements() const noexcept;
  const OrthonormalLegendre3D& reference() const noexcept;
  const AdaptiveLeafGeometry3D& geometry() const noexcept;
  const AdaptiveLeafLayout3D& layout() const noexcept;
  const OctForestConnectivity3D& connectivity() const noexcept;
  const HyperbolicEquation3D& equation() const noexcept;
  const VolumeIntegral3D& volumeIntegral() const noexcept;
  const HyperbolicNumericalFlux3D& numericalFlux() const noexcept;

  AdaptiveField3D
  sample(const std::function<Eigen::VectorXd(double, double, double)>& initial)
      const;
  AdaptiveField3D sampleScalar(
      const std::function<double(double, double, double)>& initial) const;
  AdaptiveField3D
  computeRHS(const AdaptiveField3D& state, double time = 0,
             AdaptiveRHSStatistics3D* statistics = nullptr) const;
  AdaptiveField3D computeVolumeRHS(const AdaptiveField3D& state) const;
  Eigen::VectorXd computeBlendingWeights(const AdaptiveField3D& state) const;
  // Explicit HG weights, useful for isolating DG, mixed and FV branches.
  AdaptiveField3D computeRHSWithBlendingWeights(
      const AdaptiveField3D&, const Eigen::VectorXd&, double time = 0,
      AdaptiveRHSStatistics3D* statistics = nullptr) const;
  AdaptiveField3D evaluateSourceTerm(const AdaptiveField3D& state,
                                     double time) const;
  Eigen::VectorXd integral(const AdaptiveField3D& state) const;
  double domainVolume() const noexcept;
  double estimateHyperbolicDt(const AdaptiveField3D& state, double cfl) const;
  // Overintegrated LGL analysis, default degree 2N+3. Linf is the sampled
  // pointwise maximum, while L2 is normalized by physical domain volume.
  AdaptiveErrorNorms3D errorNorms(
      const AdaptiveField3D& state,
      const std::function<Eigen::VectorXd(double, double, double)>& exact,
      int analysisDegree = 0) const;
  // Interpolate Q first, then transform both numerical/exact states at the
  // analysis points. This avoids measuring an interpolant of nodal primitives.
  AdaptiveErrorNorms3D transformedErrorNorms(
      const AdaptiveField3D&,
      const std::function<Eigen::VectorXd(double, double, double)>& exact,
      const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& transform,
      int components, int analysisDegree = 0) const;

 private:
  friend class DistributedAdaptiveDGSpatialOperator3D;
  friend class AdaptiveBR1ParabolicOperator3D;
  AdaptiveDGSpatialOperator3D(OrthonormalLegendre3D, AdaptiveLeafGeometry3D,
                              OctForestConnectivity3D,
                              std::shared_ptr<HyperbolicEquation3D>,
                              std::shared_ptr<HyperbolicNumericalFlux3D>,
                              std::shared_ptr<HyperbolicBoundaryRegistry3D>,
                              std::shared_ptr<VolumeIntegral3D>,
                              SourceTermFunction3D, std::vector<bool> owned);
  bool ownsElement(int) const noexcept;
  Eigen::VectorXd rawBlendingWeights(const AdaptiveField3D&) const;
  Eigen::VectorXd smoothBlendingWeights(const Eigen::VectorXd&) const;
  double estimateDt(const AdaptiveField3D&, double,
                    const Eigen::MatrixXd*) const;
  AdaptiveField3D assemble(const AdaptiveField3D&, const Eigen::VectorXd&,
                           double, AdaptiveRHSStatistics3D*,
                           const Eigen::MatrixXd* means = nullptr) const;
  struct Storage;
  std::unique_ptr<Storage> storage_;
};
} // namespace dgsem
