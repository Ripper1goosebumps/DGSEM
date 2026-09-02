#pragma once

#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <vector>

namespace dgsem {

// Deterministic contiguous weighted partition of the root-major Morton leaf
// ordering. Every weight must be finite and positive. If all weights are
// equal, this is identical to makeUniformMortonLeafOwners2D.
std::vector<int> makeWeightedMortonLeafOwners2D(
    const std::vector<double>& globalLeafWeights, int numRanks);

// Estimate owner-local per-step work from local adaptive topology. Every leaf
// receives unit base cost. Remote face relations and nonconforming mortars
// add independently configurable costs.
std::vector<double> makeTopologyWeightedLeafCosts2D(
    const DistributedLeafDirectory2D& directory,
    const QuadForestConnectivity2D& localConnectivity,
    double remoteFaceWeight, double mortarWeight);

struct DistributedMortonLoadBalanceStatistics2D {
  std::vector<double> rankWeightsBefore;
  std::vector<double> rankWeightsAfter;
  double totalWeight = 0.0;
  double maximumToAverageWeightBefore = 0.0;
  double maximumToAverageWeightAfter = 0.0;
  int migratedLeaves = 0;
  double migratedWeight = 0.0;
  int locallySentLeaves = 0;
  int locallyReceivedLeaves = 0;
};

// The returned localCells and localField use the new directory's compact
// owner-local ordering. ownerRanks is aligned with globalLayout's Morton leaf
// ordering and can be passed directly to DistributedLeafDirectory2D.
struct DistributedMortonLoadBalanceResult2D {
  std::vector<int> ownerRanks;
  std::vector<CellId2D> localCells;
  Field2D localField;
  DistributedMortonLoadBalanceStatistics2D statistics;

  bool ownershipChanged() const noexcept {
    return statistics.migratedLeaves > 0;
  }
};

// Dynamic repartitioning of stable Morton-ordered leaves. Migration sends
// stable CellId2D metadata and solution degrees of freedom; topology and
// geometry are rebuilt rank-locally by the caller after ownership changes.
class DistributedMortonLoadBalancer2D final {
 public:
  explicit DistributedMortonLoadBalancer2D(
      MPI_Comm communicator = MPI_COMM_WORLD);

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }

  // Unit-cost partitioning.
  DistributedMortonLoadBalanceResult2D rebalanceAndMigrate(
      const AdaptiveLeafLayout2D& globalLayout,
      const DistributedLeafDirectory2D& oldDirectory,
      const Field2D& oldLocalField) const;

  // Weighted partitioning. localLeafWeights is aligned with
  // oldDirectory.localRecords(); empty vectors are valid on empty ranks.
  DistributedMortonLoadBalanceResult2D rebalanceAndMigrate(
      const AdaptiveLeafLayout2D& globalLayout,
      const DistributedLeafDirectory2D& oldDirectory,
      const Field2D& oldLocalField,
      const std::vector<double>& localLeafWeights) const;

  // Migrate to an explicitly supplied replicated owner table without
  // repartitioning. This is used by distributed coarsening to gather a
  // sibling family on one rank before conservative restriction.
  DistributedMortonLoadBalanceResult2D migrateToOwners(
      const AdaptiveLeafLayout2D& globalLayout,
      const DistributedLeafDirectory2D& oldDirectory,
      const Field2D& oldLocalField,
      const std::vector<int>& targetOwnerRanks) const;

 private:
  DistributedMortonLoadBalanceResult2D rebalanceAndMigrateImpl(
      const AdaptiveLeafLayout2D& globalLayout,
      const DistributedLeafDirectory2D& oldDirectory,
      const Field2D& oldLocalField,
      const std::vector<double>* localLeafWeights,
      const std::vector<int>* targetOwnerRanks) const;

  MPI_Comm communicator_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
};

}  // namespace dgsem
