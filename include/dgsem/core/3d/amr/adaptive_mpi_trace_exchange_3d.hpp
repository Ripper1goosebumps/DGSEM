#pragma once
#include "dgsem/core/3d/amr/distributed_adaptive_mesh_storage_3d.hpp"
#include "dgsem/core/3d/amr/oct_forest_connectivity_3d.hpp"
#include "dgsem/operators/3d/parabolic_local_kernels_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {
struct AdaptiveRemoteStateTrace3D {
  AdaptiveFace3D face;
  Eigen::MatrixXd values;
  Eigen::VectorXd mean;
  double rawAlpha = 0;
};
struct AdaptiveRemoteViscousTrace3D {
  AdaptiveFace3D face;
  std::array<Eigen::MatrixXd, 3> flux;
};
// Compiled request ordering; runtime exchanges only requested face nodes,
// one physical mean and raw HG coefficient. No Alltoall in a stage exchange.
class AdaptiveMPITraceExchange3D final {
 public:
  AdaptiveMPITraceExchange3D(OrthonormalLegendre3D,
                             const DistributedLocalLeafForest3D&,
                             const OctForestConnectivity3D&, int variables,
                             MPI_Comm, std::size_t chunkEntries = 1u << 20);
  std::vector<AdaptiveRemoteStateTrace3D>
  exchangeState(const AdaptiveField3D& owned,
                const Eigen::MatrixXd& ownedJacobians,
                const Eigen::VectorXd& rawAlpha) const;
  std::vector<AdaptiveRemoteViscousTrace3D>
  exchangeViscousFlux(const ViscousFluxField3D&,
                      const AdaptiveLeafLayout3D& knownLayout) const;
  std::size_t numReceiveFaces() const noexcept;

 private:
  OrthonormalLegendre3D reference_;
  AdaptiveLeafLayout3D owned_;
  int variables_;
  MPI_Comm comm_;
  std::size_t chunk_;
  std::vector<std::vector<AdaptiveFace3D>> send_, receive_;
};
} // namespace dgsem
