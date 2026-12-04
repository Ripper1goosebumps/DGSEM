#pragma once
#include "dgsem/operators/3d/adaptive_spatial_operator_3d.hpp"
#include "dgsem/core/3d/amr/distributed_oct_forest_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_trace_exchange_3d.hpp"

namespace dgsem {
// All public evaluation/analysis methods are collective on communicator().
// Public fields contain OWNED cells only; halo working fields stay internal.
class DistributedAdaptiveDGSpatialOperator3D final {
 public:
  DistributedAdaptiveDGSpatialOperator3D(
      OrthonormalLegendre3D, const Mesh3D& roots, DistributedLocalLeafForest3D,
      std::shared_ptr<HyperbolicEquation3D>,
      std::shared_ptr<HyperbolicNumericalFlux3D>,
      std::shared_ptr<HyperbolicBoundaryRegistry3D> =
          std::make_shared<HyperbolicBoundaryRegistry3D>(),
      std::shared_ptr<VolumeIntegral3D> =
          std::make_shared<StandardVolumeIntegral3D>(),
      SourceTermFunction3D = {}, MPI_Comm = MPI_COMM_WORLD,
      std::size_t chunkEntries = 1u << 20);
  ~DistributedAdaptiveDGSpatialOperator3D();
  DistributedAdaptiveDGSpatialOperator3D(
      const DistributedAdaptiveDGSpatialOperator3D&) = delete;
  DistributedAdaptiveDGSpatialOperator3D&
  operator=(const DistributedAdaptiveDGSpatialOperator3D&) = delete;
  MPI_Comm communicator() const noexcept;
  const OrthonormalLegendre3D& reference() const noexcept;
  const HyperbolicEquation3D& equation() const noexcept;
  const DistributedLocalLeafForest3D& forest() const noexcept;
  const AdaptiveLeafLayout3D& layout() const noexcept;
  const Eigen::MatrixXd& ownedJacobians() const noexcept;
  int numVariables() const noexcept;
  int numElements() const noexcept;
  double domainVolume() const noexcept;
  std::size_t numFaceMessages() const noexcept;
  AdaptiveField3D
  sample(const std::function<Eigen::VectorXd(double, double, double)>&) const;
  AdaptiveField3D
  computeRHS(const AdaptiveField3D&, double time = 0,
             AdaptiveRHSStatistics3D* localStatistics = nullptr) const;
  Eigen::VectorXd computeBlendingWeights(const AdaptiveField3D&) const;
  Eigen::VectorXd integral(const AdaptiveField3D&) const;
  double estimateHyperbolicDt(const AdaptiveField3D&, double cfl) const;
  AdaptiveErrorNorms3D
  errorNorms(const AdaptiveField3D&,
             const std::function<Eigen::VectorXd(double, double, double)>&,
             int analysisDegree = 0) const;
  AdaptiveErrorNorms3D transformedErrorNorms(
      const AdaptiveField3D&,
      const std::function<Eigen::VectorXd(double, double, double)>& exact,
      const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& transform,
      int components, int analysisDegree = 0) const;
  // Diagnostics/output geometry contains owned + face ghosts, never topology
  // halo geometry. Use localKnownIndex() to read coordinates for owned cells.
  const AdaptiveLeafGeometry3D& localGeometry() const noexcept;
  int localKnownIndex(int ownedElement) const;

 private:
  friend class DistributedAdaptiveBR1ParabolicOperator3D;
  struct Stage {
    AdaptiveField3D state;
    Eigen::MatrixXd means;
    Eigen::VectorXd alpha;
  };
  std::unique_ptr<Stage> prepare(const AdaptiveField3D&) const;
  AdaptiveField3D extract(const Field3D&) const;
  double localHyperbolicDt(const Stage&, double) const;
  AdaptiveField3D localRHS(const Stage&, double,
                           AdaptiveRHSStatistics3D*) const;
  std::shared_ptr<const AdaptiveDGSpatialOperator3D> localOperator() const;
  const AdaptiveMPITraceExchange3D& exchange() const;
  struct Storage;
  std::unique_ptr<Storage> storage_;
};
} // namespace dgsem
