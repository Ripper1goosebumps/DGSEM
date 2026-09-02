#pragma once

#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace dgsem {

using AdaptiveMPITraceStateTransform2D = std::function<Eigen::MatrixXd(
    const DistributedLeafNeighbor2D& neighbor, int localElement,
    const Eigen::MatrixXd& rawLocalFaceState)>;

// MPI exchange cache for adaptive leaf traces. Results follow
// DistributedLeafDirectory2D::remoteNeighbors() ordering. For conforming
// relations rows follow the local face nodes. For mortar relations rows live
// on the fine-half evaluation grid: local-coarse rows follow the coarse face
// orientation, while local-fine rows follow the fine face's local direction.
class AdaptiveMPITraceExchangeCache2D final {
 public:
  AdaptiveMPITraceExchangeCache2D(
      const DistributedLeafDirectory2D& directory,
      const OrthonormalLegendre2D& reference,
      MPI_Comm communicator = MPI_COMM_WORLD);

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  int numLocalLeaves() const noexcept { return numLocalLeaves_; }
  int numRemoteRelations() const noexcept { return numRemoteRelations_; }
  int numVolumeNodes() const noexcept { return numVolumeNodes_; }
  int numFaceNodes() const noexcept { return numFaceNodes_; }
  MPI_Comm communicator() const noexcept { return communicator_; }

  const DistributedLeafDirectory2D& directory() const noexcept {
    return *directory_;
  }

  // localField columns follow directory.localRecords()/ownerLocalIndex.
  // Each returned matrix has [numFaceNodes, numVars] shape.
  // When outgoingTransform is supplied, it is called for every relation
  // before packing. In particular, a local-coarse relation may project and
  // positivity-limit its trace onto the requested half mortar. The matching
  // local-fine receiver then treats that trace as already projected.
  std::vector<Eigen::MatrixXd> exchangeFaceStates(
      const Field2D& localField,
      const AdaptiveMPITraceStateTransform2D& outgoingTransform = {}) const;

  // Exactly one side owns each cross-rank metric numerical flux: the
  // canonical smaller face for a conforming relation and the fine side for a
  // mortar relation. Only owners may provide a nonempty matrix. Returned
  // matrices are signed with the local outward orientation. A local-coarse
  // mortar result remains on its half grid and is ready for +2*reverseHalf()
  // accumulation onto the full coarse face.
  bool ownsAuthoritativeFlux(int relationIndex) const;
  std::vector<Eigen::MatrixXd> exchangeAuthoritativeFluxes(
      const std::vector<Eigen::MatrixXd>& locallyComputedFluxes,
      int numVariables) const;

 private:
  static constexpr std::size_t kKeyWords = 12;

  struct ExchangeEntry2D {
    int neighborRank = -1;
    int relationIndex = -1;
    int localElement = -1;
    int localFace = -1;
    std::array<std::uint64_t, kKeyWords> key{};
  };

  static std::array<std::uint64_t, kKeyWords> canonicalRelationKey(
      const DistributedLeafNeighbor2D& neighbor);
  static bool entryLess(const ExchangeEntry2D& lhs,
                        const ExchangeEntry2D& rhs);

  MPI_Comm communicator_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
  int numLocalLeaves_ = 0;
  int numRemoteRelations_ = 0;
  int numVolumeNodes_ = 0;
  int numFaceNodes_ = 0;
  const DistributedLeafDirectory2D* directory_ = nullptr;
  Eigen::MatrixXi faceNodeIndices_;
  DGSEMAMRTransfer2D mortarTransfer_;
  std::vector<ExchangeEntry2D> entries_;
  std::vector<int> sendCounts_;
  std::vector<int> receiveCounts_;
  std::vector<int> sendDisplacements_;
  std::vector<int> receiveDisplacements_;
  std::vector<int> neighborRanks_;
};

std::vector<Eigen::MatrixXd> exchangeAdaptiveMPITraceStates2D(
    const Field2D& localField,
    const AdaptiveMPITraceExchangeCache2D& exchangeCache);

std::vector<Eigen::MatrixXd> exchangeAdaptiveMPIAuthoritativeFluxes2D(
    const std::vector<Eigen::MatrixXd>& locallyComputedFluxes,
    int numVariables,
    const AdaptiveMPITraceExchangeCache2D& exchangeCache);

}  // namespace dgsem
