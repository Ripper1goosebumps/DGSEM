#include "dgsem/core/2d/amr/distributed_amr_analysis_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

struct AnalysisAccumulator2D {
  double measure = 0.0;
  Eigen::VectorXd integrals;
  Eigen::VectorXd absoluteIntegrals;
  Eigen::VectorXd squareIntegrals;
  Eigen::VectorXd maxima;
};

AnalysisAccumulator2D makeAccumulator(int numVariables) {
  AnalysisAccumulator2D result;
  result.integrals = Eigen::VectorXd::Zero(numVariables);
  result.absoluteIntegrals = Eigen::VectorXd::Zero(numVariables);
  result.squareIntegrals = Eigen::VectorXd::Zero(numVariables);
  result.maxima = Eigen::VectorXd::Zero(numVariables);
  return result;
}

void accumulateElement(AnalysisAccumulator2D& accumulator,
                       const Field2D& field, int localElement,
                       const ElementGeometryCache2D& geometry,
                       int geometryElement,
                       const OrthonormalLegendre2D& reference) {
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double jacobian = geometry.jacobian(node, geometryElement);
    const double measure = reference.weights()(node) * jacobian;
    if (!(jacobian > 0.0) || !std::isfinite(jacobian) ||
        !(measure > 0.0) || !std::isfinite(measure)) {
      throw std::invalid_argument(
          "Adaptive analysis requires positive finite geometry measures.");
    }
    accumulator.measure += measure;
    for (int variable = 0; variable < field.numVars(); ++variable) {
      const double value = field.var(variable)(node, localElement);
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "Adaptive analysis requires finite state values.");
      }
      accumulator.integrals(variable) += measure * value;
      accumulator.absoluteIntegrals(variable) += measure * std::abs(value);
      accumulator.squareIntegrals(variable) += measure * value * value;
      accumulator.maxima(variable) =
          std::max(accumulator.maxima(variable), std::abs(value));
    }
  }
}

AdaptiveConservationAnalysis2D finalizeAnalysis(
    int globalLeafCount, AnalysisAccumulator2D accumulator) {
  if (!(accumulator.measure > 0.0) ||
      !std::isfinite(accumulator.measure)) {
    throw std::runtime_error(
        "Adaptive analysis requires positive finite domain measure.");
  }
  AdaptiveConservationAnalysis2D result;
  result.globalLeafCount = globalLeafCount;
  result.domainMeasure = accumulator.measure;
  result.conservativeIntegrals = std::move(accumulator.integrals);
  result.l1Norms =
      accumulator.absoluteIntegrals / accumulator.measure;
  result.l2Norms =
      (accumulator.squareIntegrals / accumulator.measure)
          .array()
          .sqrt()
          .matrix();
  result.linfNorms = std::move(accumulator.maxima);
  return result;
}

void validateGlobalOrdering(
    const AdaptiveLeafGeometry2D& globalGeometry,
    const DistributedLeafDirectory2D& directory,
    const char* context) {
  if (globalGeometry.layout().numElements() !=
      directory.numGlobalLeaves()) {
    throw std::invalid_argument(std::string(context) +
                                " geometry/directory size mismatch.");
  }
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    if (leaf.globalLeafIndex < 0 ||
        leaf.globalLeafIndex >= directory.numGlobalLeaves() ||
        globalGeometry.layout().cell(leaf.globalLeafIndex) != leaf.cell) {
      throw std::invalid_argument(std::string(context) +
                                  " changed global Morton ordering.");
    }
  }
}

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

void communicatorRankAndSize(MPI_Comm communicator, int& rank, int& size) {
  checkMpiError(MPI_Comm_rank(communicator, &rank), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator, &size), "MPI_Comm_size");
}

Eigen::VectorXd allReduceVector(const Eigen::VectorXd& local,
                                MPI_Op operation,
                                MPI_Comm communicator,
                                const char* context) {
  Eigen::VectorXd global(local.size());
  checkMpiError(MPI_Allreduce(local.data(), global.data(),
                              static_cast<int>(local.size()), MPI_DOUBLE,
                              operation, communicator),
                context);
  return global;
}

#else

void communicatorRankAndSize(MPI_Comm, int& rank, int& size) {
  rank = 0;
  size = 1;
}

#endif

double allReduceSum(double local, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  double global = 0.0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                              communicator),
                "MPI_Allreduce adaptive analysis sum");
  return global;
#else
  (void)communicator;
  return local;
#endif
}

bool allRanksTrue(bool local, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int localValue = local ? 1 : 0;
  int globalValue = 0;
  checkMpiError(MPI_Allreduce(&localValue, &globalValue, 1, MPI_INT,
                              MPI_MIN, communicator),
                "MPI_Allreduce AMR statistics validation");
  return globalValue != 0;
#else
  (void)communicator;
  return local;
#endif
}

int allReduceInteger(int local, bool minimum, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int global = 0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_INT,
                              minimum ? MPI_MIN : MPI_MAX,
                              communicator),
                "MPI_Allreduce AMR statistics integer");
  return global;
#else
  (void)minimum;
  (void)communicator;
  return local;
#endif
}

double ratioToAverage(double maximum, double total, int size) {
  if (!(total > 0.0) || size <= 0) {
    return 0.0;
  }
  return maximum / (total / static_cast<double>(size));
}

}  // namespace

AdaptiveConservationAnalysis2D analyzeAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry) {
  if (state.layout() != geometry.layout() ||
      state.numVars() != spatial.numVariables() ||
      state.numNodesPerElement() != spatial.numNodesPerElement()) {
    throw std::invalid_argument(
        "Serial adaptive analysis state/geometry/spatial mismatch.");
  }
  AnalysisAccumulator2D accumulator =
      makeAccumulator(spatial.numVariables());
  for (int element = 0; element < state.numElements(); ++element) {
    accumulateElement(accumulator, state.values(), element,
                      geometry.elements(), element, spatial.reference());
  }
  return finalizeAnalysis(state.numElements(), std::move(accumulator));
}

AdaptiveConservationAnalysis2D analyzeAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const AdaptiveAMRState2D& state) {
  return analyzeAdaptiveState2D(spatial, state.solution(), state.geometry());
}

AdaptiveConservationAnalysis2D analyzeDistributedAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const Field2D& localState,
    const ElementGeometryCache2D& localGeometry,
    const DistributedLeafDirectory2D& directory,
    MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
  communicatorRankAndSize(communicator, rank, size);
  if (rank != directory.rank() || size != directory.size()) {
    throw std::invalid_argument(
        "Distributed adaptive analysis communicator/directory mismatch.");
  }
  if (localGeometry.jacobian.rows() != spatial.numNodesPerElement() ||
      localGeometry.jacobian.cols() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive analysis local geometry shape mismatch.");
  }
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive analysis expected an empty local field.");
    }
  } else if (localState.numVars() != spatial.numVariables() ||
             localState.numNodesPerElement() !=
                 spatial.numNodesPerElement() ||
             localState.numElements() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive analysis local field shape mismatch.");
  }

  AnalysisAccumulator2D local = makeAccumulator(spatial.numVariables());
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    accumulateElement(local, localState, leaf.ownerLocalIndex,
                      localGeometry, leaf.ownerLocalIndex,
                      spatial.reference());
  }

  AnalysisAccumulator2D global = makeAccumulator(spatial.numVariables());
  global.measure = allReduceSum(local.measure, communicator);
#if DGSEM_USE_MPI
  global.integrals = allReduceVector(local.integrals, MPI_SUM, communicator,
                                     "MPI_Allreduce conservative integrals");
  global.absoluteIntegrals = allReduceVector(
      local.absoluteIntegrals, MPI_SUM, communicator,
      "MPI_Allreduce adaptive L1 integrals");
  global.squareIntegrals = allReduceVector(
      local.squareIntegrals, MPI_SUM, communicator,
      "MPI_Allreduce adaptive L2 integrals");
  global.maxima = allReduceVector(local.maxima, MPI_MAX, communicator,
                                  "MPI_Allreduce adaptive Linf maxima");
#else
  global.integrals = local.integrals;
  global.absoluteIntegrals = local.absoluteIntegrals;
  global.squareIntegrals = local.squareIntegrals;
  global.maxima = local.maxima;
#endif
  return finalizeAnalysis(directory.numGlobalLeaves(), std::move(global));
}

AdaptiveConservationAnalysis2D analyzeDistributedAdaptiveState2D(
    const AdaptiveDGSpatialOperator2D& spatial,
    const Field2D& localState,
    const AdaptiveLeafGeometry2D& globalGeometry,
    const DistributedLeafDirectory2D& directory,
    MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
  communicatorRankAndSize(communicator, rank, size);
  if (rank != directory.rank() || size != directory.size()) {
    throw std::invalid_argument(
        "Distributed adaptive analysis communicator/directory mismatch.");
  }
  validateGlobalOrdering(globalGeometry, directory,
                         "Distributed adaptive analysis");
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive analysis expected an empty local field.");
    }
  } else if (localState.numVars() != spatial.numVariables() ||
             localState.numNodesPerElement() !=
                 spatial.numNodesPerElement() ||
             localState.numElements() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive analysis local field shape mismatch.");
  }

  AnalysisAccumulator2D local = makeAccumulator(spatial.numVariables());
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    accumulateElement(local, localState, leaf.ownerLocalIndex,
                      globalGeometry.elements(), leaf.globalLeafIndex,
                      spatial.reference());
  }

  AnalysisAccumulator2D global = makeAccumulator(spatial.numVariables());
  global.measure = allReduceSum(local.measure, communicator);
#if DGSEM_USE_MPI
  global.integrals = allReduceVector(local.integrals, MPI_SUM, communicator,
                                     "MPI_Allreduce conservative integrals");
  global.absoluteIntegrals = allReduceVector(
      local.absoluteIntegrals, MPI_SUM, communicator,
      "MPI_Allreduce adaptive L1 integrals");
  global.squareIntegrals = allReduceVector(
      local.squareIntegrals, MPI_SUM, communicator,
      "MPI_Allreduce adaptive L2 integrals");
  global.maxima = allReduceVector(local.maxima, MPI_MAX, communicator,
                                  "MPI_Allreduce adaptive Linf maxima");
#else
  global.integrals = local.integrals;
  global.absoluteIntegrals = local.absoluteIntegrals;
  global.squareIntegrals = local.squareIntegrals;
  global.maxima = local.maxima;
#endif
  return finalizeAnalysis(directory.numGlobalLeaves(), std::move(global));
}

DistributedAMRStatisticsSummary2D gatherDistributedAMRStatistics2D(
    const DistributedAMRRankStatistics2D& localStatistics,
    int rootRank, MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
  communicatorRankAndSize(communicator, rank, size);
  const int minimumRoot = allReduceInteger(rootRank, true, communicator);
  const int maximumRoot = allReduceInteger(rootRank, false, communicator);
  if (minimumRoot != maximumRoot) {
    throw std::invalid_argument(
        "Distributed AMR statistics ranks disagree on the root rank.");
  }
  if (rootRank < 0 || rootRank >= size) {
    throw std::invalid_argument(
        "Distributed AMR statistics root rank is outside the communicator.");
  }
  const bool locallyValid =
      std::isfinite(localStatistics.computeWeight) &&
      localStatistics.computeWeight >= 0.0 &&
      std::isfinite(localStatistics.migratedWeightSent) &&
      localStatistics.migratedWeightSent >= 0.0;
  if (!allRanksTrue(locallyValid, communicator)) {
    throw std::invalid_argument(
        "Distributed AMR statistics weights must be finite and nonnegative.");
  }

  constexpr int kIntegerFields = 6;
  constexpr int kFloatingFields = 2;
  const std::array<std::uint64_t, kIntegerFields> localIntegers = {
      localStatistics.ownedLeaves,
      localStatistics.requestedRefinedParents,
      localStatistics.balanceRefinedParents,
      localStatistics.coarsenedParents,
      localStatistics.migratedLeavesSent,
      localStatistics.migratedLeavesReceived};
  const std::array<double, kFloatingFields> localFloating = {
      localStatistics.computeWeight,
      localStatistics.migratedWeightSent};
  std::vector<std::uint64_t> gatheredIntegers;
  std::vector<double> gatheredFloating;
  if (rank == rootRank) {
    gatheredIntegers.resize(
        static_cast<std::size_t>(kIntegerFields * size), 0);
    gatheredFloating.resize(
        static_cast<std::size_t>(kFloatingFields * size), 0.0);
  }
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Gather(localIntegers.data(), kIntegerFields, MPI_UINT64_T,
                 gatheredIntegers.empty() ? nullptr
                                          : gatheredIntegers.data(),
                 kIntegerFields, MPI_UINT64_T, rootRank, communicator),
      "MPI_Gather AMR integer statistics");
  checkMpiError(
      MPI_Gather(localFloating.data(), kFloatingFields, MPI_DOUBLE,
                 gatheredFloating.empty() ? nullptr
                                          : gatheredFloating.data(),
                 kFloatingFields, MPI_DOUBLE, rootRank, communicator),
      "MPI_Gather AMR floating statistics");
#else
  gatheredIntegers.assign(localIntegers.begin(), localIntegers.end());
  gatheredFloating.assign(localFloating.begin(), localFloating.end());
#endif

  DistributedAMRStatisticsSummary2D summary;
  summary.rootRank = rootRank;
  summary.communicatorSize = size;
  if (rank != rootRank) {
    return summary;
  }
  summary.availableOnThisRank = true;
  summary.perRank.resize(static_cast<std::size_t>(size));
  double maximumComputeWeight = 0.0;
  std::uint64_t maximumOwnedLeaves = 0;
  for (int source = 0; source < size; ++source) {
    const std::size_t integerOffset =
        static_cast<std::size_t>(kIntegerFields * source);
    const std::size_t floatingOffset =
        static_cast<std::size_t>(kFloatingFields * source);
    DistributedAMRRankStatistics2D& rankStatistics =
        summary.perRank[static_cast<std::size_t>(source)];
    rankStatistics.ownedLeaves = gatheredIntegers[integerOffset];
    rankStatistics.requestedRefinedParents =
        gatheredIntegers[integerOffset + 1];
    rankStatistics.balanceRefinedParents =
        gatheredIntegers[integerOffset + 2];
    rankStatistics.coarsenedParents = gatheredIntegers[integerOffset + 3];
    rankStatistics.migratedLeavesSent =
        gatheredIntegers[integerOffset + 4];
    rankStatistics.migratedLeavesReceived =
        gatheredIntegers[integerOffset + 5];
    rankStatistics.computeWeight = gatheredFloating[floatingOffset];
    rankStatistics.migratedWeightSent =
        gatheredFloating[floatingOffset + 1];

    summary.totalOwnedLeaves += rankStatistics.ownedLeaves;
    summary.totalRequestedRefinedParents +=
        rankStatistics.requestedRefinedParents;
    summary.totalBalanceRefinedParents +=
        rankStatistics.balanceRefinedParents;
    summary.totalCoarsenedParents += rankStatistics.coarsenedParents;
    summary.totalMigratedLeavesSent += rankStatistics.migratedLeavesSent;
    summary.totalMigratedLeavesReceived +=
        rankStatistics.migratedLeavesReceived;
    summary.totalComputeWeight += rankStatistics.computeWeight;
    summary.totalMigratedWeightSent +=
        rankStatistics.migratedWeightSent;
    maximumOwnedLeaves =
        std::max(maximumOwnedLeaves, rankStatistics.ownedLeaves);
    maximumComputeWeight =
        std::max(maximumComputeWeight, rankStatistics.computeWeight);
  }
  summary.maximumToAverageOwnedLeaves = ratioToAverage(
      static_cast<double>(maximumOwnedLeaves),
      static_cast<double>(summary.totalOwnedLeaves), size);
  summary.maximumToAverageComputeWeight = ratioToAverage(
      maximumComputeWeight, summary.totalComputeWeight, size);
  return summary;
}

}  // namespace dgsem
