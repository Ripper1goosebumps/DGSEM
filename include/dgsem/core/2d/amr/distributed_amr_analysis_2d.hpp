#pragma once

#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <cstdint>
#include <vector>

namespace dgsem {

// Conservative integrals are unnormalized. L1 and L2 are normalized by the
// physical domain measure, while Linf is the global nodal maximum magnitude.
struct AdaptiveConservationAnalysis2D {
  int globalLeafCount = 0;
  double domainMeasure = 0.0;
  Eigen::VectorXd conservativeIntegrals;
  Eigen::VectorXd l1Norms;
  Eigen::VectorXd l2Norms;
  Eigen::VectorXd linfNorms;
};

AdaptiveConservationAnalysis2D analyzeAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry);

AdaptiveConservationAnalysis2D analyzeAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const AdaptiveAMRState2D& state);

AdaptiveConservationAnalysis2D analyzeDistributedAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const Field2D& localState,
    const ElementGeometryCache2D& localGeometry,
    const DistributedLeafDirectory2D& directory,
    MPI_Comm communicator = MPI_COMM_WORLD);

// Compatibility overload for callers that still own a replicated geometry.
AdaptiveConservationAnalysis2D analyzeDistributedAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const Field2D& localState,
    const AdaptiveLeafGeometry2D& globalGeometry,
    const DistributedLeafDirectory2D& directory,
    MPI_Comm communicator = MPI_COMM_WORLD);

// Per-rank counters supplied by the distributed AMR driver after a cycle.
// Keeping them local avoids multiplying globally replicated forest counters.
struct DistributedAMRRankStatistics2D {
  std::uint64_t ownedLeaves = 0;
  std::uint64_t requestedRefinedParents = 0;
  std::uint64_t balanceRefinedParents = 0;
  std::uint64_t coarsenedParents = 0;
  std::uint64_t migratedLeavesSent = 0;
  std::uint64_t migratedLeavesReceived = 0;
  double computeWeight = 0.0;
  double migratedWeightSent = 0.0;
};

// Only rootRank receives perRank and aggregate values. Other ranks return a
// summary with availableOnThisRank=false after participating in the gather.
struct DistributedAMRStatisticsSummary2D {
  bool availableOnThisRank = false;
  int rootRank = 0;
  int communicatorSize = 1;
  std::vector<DistributedAMRRankStatistics2D> perRank;
  std::uint64_t totalOwnedLeaves = 0;
  std::uint64_t totalRequestedRefinedParents = 0;
  std::uint64_t totalBalanceRefinedParents = 0;
  std::uint64_t totalCoarsenedParents = 0;
  std::uint64_t totalMigratedLeavesSent = 0;
  std::uint64_t totalMigratedLeavesReceived = 0;
  double totalComputeWeight = 0.0;
  double totalMigratedWeightSent = 0.0;
  double maximumToAverageOwnedLeaves = 0.0;
  double maximumToAverageComputeWeight = 0.0;
};

DistributedAMRStatisticsSummary2D gatherDistributedAMRStatistics2D(
    const DistributedAMRRankStatistics2D& localStatistics,
    int rootRank = 0, MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
