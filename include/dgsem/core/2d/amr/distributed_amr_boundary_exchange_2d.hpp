#pragma once

#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace dgsem {

struct DistributedBoundaryBalanceResult2D {
  std::vector<CellId2D> requestedRefinedParents;
  std::vector<CellId2D> balanceRefinedParents;
  int balanceIterations = 0;
  int exchangeRounds = 0;
};

// Cached communicator-synchronized sparse exchange for distributed AMR
// metadata. Entries use the same canonical face-relation ordering as the
// adaptive trace exchange. Counts/keys establish one collective publication
// epoch, while a balance round communicates only one proposed integer level
// per actual MPI boundary relation; no global AMR decision array is formed.
class DistributedAMRBoundaryExchange2D final {
 public:
  explicit DistributedAMRBoundaryExchange2D(
      const DistributedLeafDirectory2D& directory,
      MPI_Comm communicator = MPI_COMM_WORLD);

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  int numRemoteRelations() const noexcept {
    return static_cast<int>(entries_.size());
  }
  MPI_Comm communicator() const noexcept { return communicator_; }

  const DistributedLeafDirectory2D& directory() const noexcept {
    return *directory_;
  }

  // proposedLocalLevels follows directory.localRecords(). The returned vector
  // follows directory.remoteNeighbors().
  std::vector<int> exchangeProposedLevels(
      const std::vector<int>& proposedLocalLevels) const;

  // Close owner-local refinement requests under face-wise 2:1 balance. Local
  // faces are handled without MPI; remote faces exchange only proposed levels.
  DistributedBoundaryBalanceResult2D completeRefinementRequests(
      const QuadForestConnectivity2D& localConnectivity,
      const std::vector<CellId2D>& locallyRequestedLeaves,
      int maxLevel = CellId2D::kMaxLevel) const;

 private:
  static constexpr std::size_t kKeyWords = 12;

  struct ExchangeEntry2D {
    int neighborRank = -1;
    int relationIndex = -1;
    int localElement = -1;
    std::array<std::uint64_t, kKeyWords> key{};
  };

  static std::array<std::uint64_t, kKeyWords> canonicalRelationKey(
      const DistributedLeafNeighbor2D& neighbor);
  static bool entryLess(const ExchangeEntry2D& lhs,
                        const ExchangeEntry2D& rhs);

  MPI_Comm communicator_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
  const DistributedLeafDirectory2D* directory_ = nullptr;
  std::vector<ExchangeEntry2D> entries_;
  std::vector<int> sendCounts_;
  std::vector<int> receiveCounts_;
  std::vector<int> sendDisplacements_;
  std::vector<int> receiveDisplacements_;
};

}  // namespace dgsem
