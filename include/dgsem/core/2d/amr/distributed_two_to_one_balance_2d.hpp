#pragma once

#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <cstddef>
#include <vector>

namespace dgsem {

// Result of one distributed refinement transaction. ownerRanks is aligned
// with the final forest's root-major Morton leaf ordering. Newly created
// children retain their parent's owner until a later load-balancing phase
// explicitly repartitions them.
struct DistributedBalancedRefinementResult2D {
  std::vector<CellId2D> requestedRefinedParents;
  std::vector<CellId2D> balanceRefinedParents;
  std::vector<CellId2D> leafCells;
  std::vector<int> ownerRanks;
  std::size_t numGlobalRequestedRefinedParents = 0;
  std::size_t numGlobalBalanceRefinedParents = 0;
  int balanceIterations = 0;
  int balanceExchangeRounds = 0;

  bool meshChanged() const noexcept {
    return numGlobalRequestedRefinedParents != 0 ||
           numGlobalBalanceRefinedParents != 0 ||
           !requestedRefinedParents.empty() ||
           !balanceRefinedParents.empty();
  }
};

struct DistributedCoarseningCoordinationResult2D {
  // Globally published parent list after exactly one coordinator has observed
  // requests for all four leaf children.
  std::vector<CellId2D> completeFamilyParents;
  std::size_t numGlobalRequestedLeaves = 0;
};

// Distributed 2:1 balance driver. A rank may request refinement only for
// leaves it owns. Proposed levels propagate through cached MPI face neighbors
// until a scalar global convergence check succeeds. The production path
// transforms owner-local leaves and publishes the resulting temporary catalog;
// only compatibility overloads still gather parent request lists.
//
// The leaf transaction is atomic: invalid ownership or a max-level failure
// does not publish a partially transformed layout.
class DistributedTwoToOneBalancer2D final {
 public:
  explicit DistributedTwoToOneBalancer2D(
      const MeshTopology2D& rootTopology,
      MPI_Comm communicator = MPI_COMM_WORLD);

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }

  DistributedBalancedRefinementResult2D refineAndBalance(
      QuadForest2D& replicatedForest,
      const DistributedLeafDirectory2D& currentDirectory,
      const std::vector<CellId2D>& locallyRequestedLeaves,
      int maxLevel = CellId2D::kMaxLevel) const;

  // Transitional replicated-forest publication path used after the
  // neighbor-only boundary exchange has already closed local requests under
  // 2:1 balance. Only the two sparse stable-ID parent lists are gathered.
  DistributedBalancedRefinementResult2D refineLocallyBalanced(
      QuadForest2D& replicatedForest,
      const DistributedLeafCatalog2D& currentCatalog,
      const DistributedLeafDirectory2D& currentDirectory,
      const std::vector<CellId2D>& locallyRequestedLeaves,
      const std::vector<CellId2D>& locallyBalanceRequiredLeaves,
      int balanceIterations, int balanceExchangeRounds,
      int maxLevel = CellId2D::kMaxLevel) const;

  // Production owner-local publication. The two parent lists remain local;
  // ranks exchange only boundary levels before this call, then collectively
  // publish their resulting owned leaf records. No global request list is
  // formed.
  DistributedBalancedRefinementResult2D refineOwnedLocallyBalanced(
      const DistributedLeafCatalog2D& currentCatalog,
      const DistributedLeafDirectory2D& currentDirectory,
      const std::vector<CellId2D>& locallyRequestedLeaves,
      const std::vector<CellId2D>& locallyBalanceRequiredLeaves,
      int balanceIterations, int balanceExchangeRounds,
      int maxLevel = CellId2D::kMaxLevel) const;

  // Compatibility leaf-layout transaction. It avoids QuadForest2D but still
  // gathers sparse parent request lists; production uses
  // refineOwnedLocallyBalanced().
  DistributedBalancedRefinementResult2D refineLocallyBalanced(
      const DistributedLeafCatalog2D& currentCatalog,
      const DistributedLeafDirectory2D& currentDirectory,
      const std::vector<CellId2D>& locallyRequestedLeaves,
      const std::vector<CellId2D>& locallyBalanceRequiredLeaves,
      int balanceIterations, int balanceExchangeRounds,
      int maxLevel = CellId2D::kMaxLevel) const;

  // Compatibility helper for callers that still require a replicated request
  // list. Production coarsening uses coordinateCoarseningRequests().
  std::vector<CellId2D> gatherOwnedLeafRequests(
      const DistributedLeafCatalog2D& currentCatalog,
      const DistributedLeafDirectory2D& currentDirectory,
      const std::vector<CellId2D>& locallyRequestedLeaves) const;

  // Send each owner-local coarsening request only to the deterministic
  // coordinator of its four-child family. Only complete parent families are
  // then published globally as topology changes.
  DistributedCoarseningCoordinationResult2D coordinateCoarseningRequests(
      const DistributedLeafCatalog2D& currentCatalog,
      const DistributedLeafDirectory2D& currentDirectory,
      const std::vector<CellId2D>& locallyRequestedLeaves) const;

 private:
  QuadForestConnectivityBuilder2D connectivityBuilder_;
  MPI_Comm communicator_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
};

}  // namespace dgsem
