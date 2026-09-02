#include "dgsem/core/2d/amr/distributed_morton_load_balancer_2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

constexpr int kCellWords = 3;

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

#endif

bool allRanksTrue(bool localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int local = localValue ? 1 : 0;
  int global = 0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                              communicator),
                "MPI_Allreduce load-balance validation");
  return global != 0;
#else
  (void)communicator;
  return localValue;
#endif
}

int allReduceMinimum(int localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int global = 0;
  checkMpiError(MPI_Allreduce(&localValue, &global, 1, MPI_INT, MPI_MIN,
                              communicator),
                "MPI_Allreduce load-balance minimum");
  return global;
#else
  (void)communicator;
  return localValue;
#endif
}

int allReduceMaximum(int localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int global = 0;
  checkMpiError(MPI_Allreduce(&localValue, &global, 1, MPI_INT, MPI_MAX,
                              communicator),
                "MPI_Allreduce load-balance maximum");
  return global;
#else
  (void)communicator;
  return localValue;
#endif
}

int allReduceSum(int localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int global = 0;
  checkMpiError(MPI_Allreduce(&localValue, &global, 1, MPI_INT, MPI_SUM,
                              communicator),
                "MPI_Allreduce load-balance integer sum");
  return global;
#else
  (void)communicator;
  return localValue;
#endif
}

double allReduceSum(double localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  double global = 0.0;
  checkMpiError(MPI_Allreduce(&localValue, &global, 1, MPI_DOUBLE, MPI_SUM,
                              communicator),
                "MPI_Allreduce load-balance floating sum");
  return global;
#else
  (void)communicator;
  return localValue;
#endif
}

std::vector<int> displacementsFromCounts(const std::vector<int>& counts) {
  std::vector<int> result(counts.size(), 0);
  for (int rank = 1; rank < static_cast<int>(counts.size()); ++rank) {
    result[static_cast<std::size_t>(rank)] =
        result[static_cast<std::size_t>(rank - 1)] +
        counts[static_cast<std::size_t>(rank - 1)];
  }
  return result;
}

int totalCount(const std::vector<int>& counts) {
  int result = 0;
  for (const int count : counts) {
    if (count < 0 || result > std::numeric_limits<int>::max() - count) {
      throw std::overflow_error(
          "Distributed load-balance count exceeds the MPI int range.");
    }
    result += count;
  }
  return result;
}

std::vector<int> scaledCounts(const std::vector<int>& counts, int factor) {
  if (factor < 0) {
    throw std::invalid_argument(
        "Distributed load-balance count scale must be nonnegative.");
  }
  std::vector<int> result(counts.size(), 0);
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    if (factor != 0 &&
        counts[rank] > std::numeric_limits<int>::max() / factor) {
      throw std::overflow_error(
          "Distributed load-balance message exceeds the MPI int range.");
    }
    result[rank] = factor * counts[rank];
  }
  return result;
}

void exchangeCounts(const std::vector<int>& sendCounts,
                    std::vector<int>& receiveCounts,
                    MPI_Comm communicator) {
#if DGSEM_USE_MPI
  checkMpiError(MPI_Alltoall(sendCounts.data(), 1, MPI_INT,
                             receiveCounts.data(), 1, MPI_INT,
                             communicator),
                "MPI_Alltoall load-balance counts");
#else
  (void)communicator;
  receiveCounts = sendCounts;
#endif
}

void exchangeWords(const std::vector<std::uint64_t>& send,
                   std::vector<std::uint64_t>& receive,
                   const std::vector<int>& sendCounts,
                   const std::vector<int>& receiveCounts,
                   MPI_Comm communicator) {
  const std::vector<int> sendDisplacements =
      displacementsFromCounts(sendCounts);
  const std::vector<int> receiveDisplacements =
      displacementsFromCounts(receiveCounts);
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Alltoallv(send.empty() ? nullptr : send.data(), sendCounts.data(),
                    sendDisplacements.data(), MPI_UINT64_T,
                    receive.empty() ? nullptr : receive.data(),
                    receiveCounts.data(), receiveDisplacements.data(),
                    MPI_UINT64_T, communicator),
      "MPI_Alltoallv load-balance CellId data");
#else
  (void)communicator;
  receive = send;
#endif
}

void exchangeValues(const std::vector<double>& send,
                    std::vector<double>& receive,
                    const std::vector<int>& sendCounts,
                    const std::vector<int>& receiveCounts,
                    MPI_Comm communicator) {
  const std::vector<int> sendDisplacements =
      displacementsFromCounts(sendCounts);
  const std::vector<int> receiveDisplacements =
      displacementsFromCounts(receiveCounts);
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Alltoallv(send.empty() ? nullptr : send.data(), sendCounts.data(),
                    sendDisplacements.data(), MPI_DOUBLE,
                    receive.empty() ? nullptr : receive.data(),
                    receiveCounts.data(), receiveDisplacements.data(),
                    MPI_DOUBLE, communicator),
      "MPI_Alltoallv load-balance solution data");
#else
  (void)communicator;
  receive = send;
#endif
}

std::vector<double> rankWeights(
    const std::vector<double>& globalWeights,
    const std::vector<int>& owners, int size) {
  if (globalWeights.size() != owners.size()) {
    throw std::invalid_argument(
        "Distributed load-balance owner/weight size mismatch.");
  }
  std::vector<double> result(static_cast<std::size_t>(size), 0.0);
  for (std::size_t leaf = 0; leaf < globalWeights.size(); ++leaf) {
    const int owner = owners[leaf];
    if (owner < 0 || owner >= size) {
      throw std::invalid_argument(
          "Distributed load-balance owner is outside the communicator.");
    }
    result[static_cast<std::size_t>(owner)] += globalWeights[leaf];
  }
  return result;
}

double maximumToAverage(const std::vector<double>& weights) {
  if (weights.empty()) {
    return 0.0;
  }
  const double total =
      std::accumulate(weights.begin(), weights.end(), 0.0);
  if (!(total > 0.0)) {
    return 0.0;
  }
  return *std::max_element(weights.begin(), weights.end()) /
         (total / static_cast<double>(weights.size()));
}

struct FieldShape2D {
  int numVariables = 0;
  int numNodesPerElement = 0;
};

FieldShape2D validateAndCollectFieldShape(
    const Field2D& localField, int numLocalLeaves,
    MPI_Comm communicator) {
  const bool localShapeValid =
      numLocalLeaves == 0
          ? localField.empty()
          : !localField.empty() &&
                localField.numElements() == numLocalLeaves &&
                localField.numVars() > 0 &&
                localField.numNodesPerElement() > 0;
  if (!allRanksTrue(localShapeValid, communicator)) {
    throw std::invalid_argument(
        "Distributed load-balance local field shape mismatch.");
  }

  const int sentinel = std::numeric_limits<int>::max();
  const int localVariables =
      numLocalLeaves > 0 ? localField.numVars() : sentinel;
  const int localNodes =
      numLocalLeaves > 0 ? localField.numNodesPerElement() : sentinel;
  const int minimumVariables =
      allReduceMinimum(localVariables, communicator);
  const int maximumVariables = allReduceMaximum(
      numLocalLeaves > 0 ? localField.numVars() : 0, communicator);
  const int minimumNodes = allReduceMinimum(localNodes, communicator);
  const int maximumNodes = allReduceMaximum(
      numLocalLeaves > 0 ? localField.numNodesPerElement() : 0,
      communicator);
  if (minimumVariables == sentinel || minimumNodes == sentinel ||
      minimumVariables != maximumVariables || minimumNodes != maximumNodes) {
    throw std::invalid_argument(
        "Distributed load-balance ranks disagree on field shape.");
  }
  return {maximumVariables, maximumNodes};
}

std::vector<double> collectGlobalWeights(
    const AdaptiveLeafLayout2D& globalLayout,
    const DistributedLeafDirectory2D& oldDirectory,
    const std::vector<double>* localLeafWeights,
    MPI_Comm communicator) {
  const int localMode = localLeafWeights == nullptr ? 0 : 1;
  if (allReduceMinimum(localMode, communicator) !=
      allReduceMaximum(localMode, communicator)) {
    throw std::invalid_argument(
        "Distributed load-balance ranks disagree on weighting mode.");
  }

  if (localLeafWeights == nullptr) {
    return std::vector<double>(
        static_cast<std::size_t>(globalLayout.numElements()), 1.0);
  }

  bool locallyValid =
      localLeafWeights->size() == oldDirectory.localRecords().size();
  if (locallyValid) {
    for (const double weight : *localLeafWeights) {
      locallyValid = locallyValid && std::isfinite(weight) && weight > 0.0;
    }
  }
  if (!allRanksTrue(locallyValid, communicator)) {
    throw std::invalid_argument(
        "Distributed load-balance weights must be finite, positive, and "
        "aligned with local leaves.");
  }

  std::vector<double> localGlobalWeights(
      static_cast<std::size_t>(globalLayout.numElements()), 0.0);
  for (std::size_t local = 0;
       local < oldDirectory.localRecords().size(); ++local) {
    const DistributedLeafRecord2D& record =
        oldDirectory.localRecords()[local];
    localGlobalWeights[static_cast<std::size_t>(record.globalLeafIndex)] =
        (*localLeafWeights)[local];
  }

  std::vector<double> globalWeights(localGlobalWeights.size(), 0.0);
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Allreduce(localGlobalWeights.data(), globalWeights.data(),
                    globalLayout.numElements(), MPI_DOUBLE, MPI_SUM,
                    communicator),
      "MPI_Allreduce load-balance leaf weights");
#else
  globalWeights = std::move(localGlobalWeights);
#endif
  if (std::any_of(globalWeights.begin(), globalWeights.end(),
                  [](double weight) {
                    return !std::isfinite(weight) || weight <= 0.0;
                  })) {
    throw std::logic_error(
        "Distributed load-balance did not receive one positive leaf weight.");
  }
  return globalWeights;
}

std::vector<int> validateTargetOwners(
    const std::vector<int>& targetOwners, int numGlobalLeaves, int size,
    MPI_Comm communicator) {
  bool locallyValid =
      static_cast<int>(targetOwners.size()) == numGlobalLeaves;
  if (locallyValid) {
    for (const int owner : targetOwners) {
      locallyValid = locallyValid && owner >= 0 && owner < size;
    }
  }
  if (!allRanksTrue(locallyValid, communicator)) {
    throw std::invalid_argument(
        "Distributed migration target owner table is invalid.");
  }

  std::vector<int> minimumOwners(targetOwners.size(), 0);
  std::vector<int> maximumOwners(targetOwners.size(), 0);
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Allreduce(targetOwners.empty() ? nullptr : targetOwners.data(),
                    minimumOwners.empty() ? nullptr : minimumOwners.data(),
                    numGlobalLeaves, MPI_INT, MPI_MIN, communicator),
      "MPI_Allreduce migration target owner minimum");
  checkMpiError(
      MPI_Allreduce(targetOwners.empty() ? nullptr : targetOwners.data(),
                    maximumOwners.empty() ? nullptr : maximumOwners.data(),
                    numGlobalLeaves, MPI_INT, MPI_MAX, communicator),
      "MPI_Allreduce migration target owner maximum");
#else
  minimumOwners = targetOwners;
  maximumOwners = targetOwners;
#endif
  if (minimumOwners != maximumOwners) {
    throw std::invalid_argument(
        "Distributed migration ranks disagree on target owners.");
  }
  return minimumOwners;
}

Field2D makePossiblyEmptyField(int numVariables, int numNodesPerElement,
                               int numElements) {
  return numElements == 0
             ? Field2D{}
             : Field2D(numVariables, numNodesPerElement, numElements);
}

}  // namespace

std::vector<int> makeWeightedMortonLeafOwners2D(
    const std::vector<double>& globalLeafWeights, int numRanks) {
  if (numRanks <= 0) {
    throw std::invalid_argument(
        "Weighted Morton partition requires a positive rank count.");
  }
  for (const double weight : globalLeafWeights) {
    if (!std::isfinite(weight) || weight <= 0.0) {
      throw std::invalid_argument(
          "Weighted Morton partition requires finite positive weights.");
    }
  }
  if (globalLeafWeights.empty()) {
    return {};
  }
  if (globalLeafWeights.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "Weighted Morton leaf count exceeds the compact index range.");
  }
  const double totalWeight = std::accumulate(
      globalLeafWeights.begin(), globalLeafWeights.end(), 0.0);
  if (!std::isfinite(totalWeight)) {
    throw std::overflow_error(
        "Weighted Morton total compute weight is not finite.");
  }
  if (std::all_of(globalLeafWeights.begin(), globalLeafWeights.end(),
                  [&](double weight) {
                    return weight == globalLeafWeights.front();
                  })) {
    return makeUniformMortonLeafOwners2D(
        static_cast<int>(globalLeafWeights.size()), numRanks);
  }

  const int numLeaves = static_cast<int>(globalLeafWeights.size());
  std::vector<int> owners(globalLeafWeights.size(), -1);
  int begin = 0;
  double remainingWeight = totalWeight;
  for (int rank = 0; rank < numRanks && begin < numLeaves; ++rank) {
    const int remainingRanks = numRanks - rank;
    const int remainingLeaves = numLeaves - begin;
    int end = begin;
    double assignedWeight = 0.0;

    if (remainingRanks == 1) {
      end = numLeaves;
      assignedWeight = remainingWeight;
    } else if (remainingLeaves <= remainingRanks) {
      end = begin + 1;
      assignedWeight = globalLeafWeights[static_cast<std::size_t>(begin)];
    } else {
      const double target =
          remainingWeight / static_cast<double>(remainingRanks);
      const int maximumEnd = numLeaves - (remainingRanks - 1);
      while (end < maximumEnd) {
        const double candidate =
            assignedWeight +
            globalLeafWeights[static_cast<std::size_t>(end)];
        if (end > begin &&
            std::abs(assignedWeight - target) <=
                std::abs(candidate - target)) {
          break;
        }
        assignedWeight = candidate;
        ++end;
      }
    }

    std::fill(owners.begin() + begin, owners.begin() + end, rank);
    begin = end;
    remainingWeight -= assignedWeight;
  }
  if (begin != numLeaves ||
      std::find(owners.begin(), owners.end(), -1) != owners.end()) {
    throw std::logic_error(
        "Weighted Morton partition failed to assign every leaf.");
  }
  return owners;
}

std::vector<double> makeTopologyWeightedLeafCosts2D(
    const DistributedLeafDirectory2D& directory,
    const QuadForestConnectivity2D& localConnectivity,
    double remoteFaceWeight, double mortarWeight) {
  if (!std::isfinite(remoteFaceWeight) || remoteFaceWeight < 0.0 ||
      !std::isfinite(mortarWeight) || mortarWeight < 0.0) {
    throw std::invalid_argument(
        "Topology load weights must be finite and nonnegative.");
  }
  std::vector<double> weights(
      static_cast<std::size_t>(directory.numLocalLeaves()), 1.0);
  for (const DistributedLeafNeighbor2D& neighbor :
       directory.remoteNeighbors()) {
    if (!directory.owns(neighbor.localFace.cell)) {
      throw std::logic_error(
          "Remote load-weight relation does not belong to this rank.");
    }
    weights[static_cast<std::size_t>(
        directory.localIndex(neighbor.localFace.cell))] +=
        remoteFaceWeight;
  }
  const auto addMortarCost = [&](const CellId2D& cell) {
    if (directory.owns(cell)) {
      weights[static_cast<std::size_t>(directory.localIndex(cell))] +=
          mortarWeight;
    }
  };
  for (const AdaptiveMortar2D& mortar : localConnectivity.mortars) {
    addMortarCost(mortar.coarse.cell);
    addMortarCost(mortar.fineFaces[0].cell);
    addMortarCost(mortar.fineFaces[1].cell);
  }
  if (std::any_of(weights.begin(), weights.end(),
                  [](double weight) {
                    return !std::isfinite(weight) || weight <= 0.0;
                  })) {
    throw std::overflow_error(
        "Topology load-weight accumulation is not finite.");
  }
  return weights;
}

DistributedMortonLoadBalancer2D::DistributedMortonLoadBalancer2D(
    MPI_Comm communicator)
    : communicator_(communicator) {
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");
#else
  (void)communicator_;
#endif
}

DistributedMortonLoadBalanceResult2D
DistributedMortonLoadBalancer2D::rebalanceAndMigrate(
    const AdaptiveLeafLayout2D& globalLayout,
    const DistributedLeafDirectory2D& oldDirectory,
    const Field2D& oldLocalField) const {
  return rebalanceAndMigrateImpl(globalLayout, oldDirectory, oldLocalField,
                                 nullptr, nullptr);
}

DistributedMortonLoadBalanceResult2D
DistributedMortonLoadBalancer2D::rebalanceAndMigrate(
    const AdaptiveLeafLayout2D& globalLayout,
    const DistributedLeafDirectory2D& oldDirectory,
    const Field2D& oldLocalField,
    const std::vector<double>& localLeafWeights) const {
  return rebalanceAndMigrateImpl(globalLayout, oldDirectory, oldLocalField,
                                 &localLeafWeights, nullptr);
}

DistributedMortonLoadBalanceResult2D
DistributedMortonLoadBalancer2D::migrateToOwners(
    const AdaptiveLeafLayout2D& globalLayout,
    const DistributedLeafDirectory2D& oldDirectory,
    const Field2D& oldLocalField,
    const std::vector<int>& targetOwnerRanks) const {
  return rebalanceAndMigrateImpl(globalLayout, oldDirectory, oldLocalField,
                                 nullptr, &targetOwnerRanks);
}

DistributedMortonLoadBalanceResult2D
DistributedMortonLoadBalancer2D::rebalanceAndMigrateImpl(
    const AdaptiveLeafLayout2D& globalLayout,
    const DistributedLeafDirectory2D& oldDirectory,
    const Field2D& oldLocalField,
    const std::vector<double>* localLeafWeights,
    const std::vector<int>* targetOwnerRanks) const {
  if (oldDirectory.rank() != rank_ || oldDirectory.size() != size_) {
    throw std::invalid_argument(
        "Distributed load-balance communicator/directory mismatch.");
  }
  // Repartitioning is a topology transaction, so form the global ownership
  // catalog here and discard it with the migration plan.
  const DistributedLeafCatalog2D oldCatalog =
      gatherDistributedLeafCatalog2D(oldDirectory, communicator_);
  oldCatalog.validate(globalLayout);
  const FieldShape2D fieldShape = validateAndCollectFieldShape(
      oldLocalField, oldDirectory.numLocalLeaves(), communicator_);
  const std::vector<double> globalWeights = collectGlobalWeights(
      globalLayout, oldDirectory, localLeafWeights, communicator_);
  const std::vector<int> newOwners =
      targetOwnerRanks == nullptr
          ? makeWeightedMortonLeafOwners2D(globalWeights, size_)
          : validateTargetOwners(*targetOwnerRanks,
                                 globalLayout.numElements(), size_,
                                 communicator_);
  const DistributedLeafCatalog2D newCatalog(globalLayout, size_, newOwners);
  int numNewLocalLeaves = 0;
  for (const DistributedLeafRecord2D& record :
       newCatalog.globalRecords()) {
    if (record.ownerRank == rank_) {
      ++numNewLocalLeaves;
    }
  }

  std::vector<std::vector<const DistributedLeafRecord2D*>> sendRecords(
      static_cast<std::size_t>(size_));
  std::vector<int> sendCounts(static_cast<std::size_t>(size_), 0);
  int locallySentLeaves = 0;
  double locallyMigratedWeight = 0.0;
  for (const DistributedLeafRecord2D& record :
       oldDirectory.localRecords()) {
    const int destination =
        newOwners[static_cast<std::size_t>(record.globalLeafIndex)];
    sendRecords[static_cast<std::size_t>(destination)].push_back(&record);
    ++sendCounts[static_cast<std::size_t>(destination)];
    if (destination != rank_) {
      ++locallySentLeaves;
      locallyMigratedWeight +=
          globalWeights[static_cast<std::size_t>(record.globalLeafIndex)];
    }
  }

  std::vector<int> receiveCounts(static_cast<std::size_t>(size_), 0);
  exchangeCounts(sendCounts, receiveCounts, communicator_);
  const int numReceivedLeaves = totalCount(receiveCounts);
  if (numReceivedLeaves != numNewLocalLeaves) {
    throw std::logic_error(
        "Distributed load-balance receive count does not match new owner "
        "directory.");
  }

  if (fieldShape.numVariables >
      std::numeric_limits<int>::max() / fieldShape.numNodesPerElement) {
    throw std::overflow_error(
        "Distributed load-balance state stride exceeds the MPI int range.");
  }
  const int stateStride =
      fieldShape.numVariables * fieldShape.numNodesPerElement;
  const std::vector<int> sendKeyCounts =
      scaledCounts(sendCounts, kCellWords);
  const std::vector<int> receiveKeyCounts =
      scaledCounts(receiveCounts, kCellWords);
  const std::vector<int> sendStateCounts =
      scaledCounts(sendCounts, stateStride);
  const std::vector<int> receiveStateCounts =
      scaledCounts(receiveCounts, stateStride);

  std::vector<std::uint64_t> sendKeys(
      static_cast<std::size_t>(totalCount(sendKeyCounts)), 0);
  std::vector<double> sendValues(
      static_cast<std::size_t>(totalCount(sendStateCounts)), 0.0);
  std::size_t keyOffset = 0;
  std::size_t valueOffset = 0;
  for (int destination = 0; destination < size_; ++destination) {
    for (const DistributedLeafRecord2D* record :
         sendRecords[static_cast<std::size_t>(destination)]) {
      sendKeys[keyOffset++] = record->cell.rootId();
      sendKeys[keyOffset++] = record->cell.mortonPath();
      sendKeys[keyOffset++] =
          static_cast<std::uint64_t>(record->cell.level());
      for (int variable = 0; variable < fieldShape.numVariables;
           ++variable) {
        for (int node = 0; node < fieldShape.numNodesPerElement; ++node) {
          sendValues[valueOffset++] = oldLocalField.var(variable)(
              node, record->ownerLocalIndex);
        }
      }
    }
  }
  if (keyOffset != sendKeys.size() || valueOffset != sendValues.size()) {
    throw std::logic_error(
        "Distributed load-balance message packing count mismatch.");
  }

  std::vector<std::uint64_t> receiveKeys(
      static_cast<std::size_t>(totalCount(receiveKeyCounts)),
      std::numeric_limits<std::uint64_t>::max());
  std::vector<double> receiveValues(
      static_cast<std::size_t>(totalCount(receiveStateCounts)),
      std::numeric_limits<double>::quiet_NaN());
  exchangeWords(sendKeys, receiveKeys, sendKeyCounts, receiveKeyCounts,
                communicator_);
  exchangeValues(sendValues, receiveValues, sendStateCounts,
                 receiveStateCounts, communicator_);

  Field2D migratedField = makePossiblyEmptyField(
      fieldShape.numVariables, fieldShape.numNodesPerElement,
      numNewLocalLeaves);
  std::vector<bool> receivedLeaf(
      static_cast<std::size_t>(numNewLocalLeaves), false);
  keyOffset = 0;
  valueOffset = 0;
  for (int received = 0; received < numReceivedLeaves; ++received) {
    const auto root =
        static_cast<CellId2D::RootId>(receiveKeys[keyOffset++]);
    const CellId2D::MortonPath path = receiveKeys[keyOffset++];
    const std::uint64_t levelWord = receiveKeys[keyOffset++];
    if (levelWord > static_cast<std::uint64_t>(CellId2D::kMaxLevel)) {
      throw std::logic_error(
          "Distributed load-balance received an invalid cell level.");
    }
    const CellId2D cell(root, path, static_cast<int>(levelWord));
    if (!newCatalog.contains(cell) ||
        newCatalog.ownerOf(cell) != rank_) {
      throw std::logic_error(
          "Distributed load-balance received a cell owned by another rank.");
    }
    const int localElement = newCatalog.record(cell).ownerLocalIndex;
    if (receivedLeaf[static_cast<std::size_t>(localElement)]) {
      throw std::logic_error(
          "Distributed load-balance received a duplicate stable CellId.");
    }
    receivedLeaf[static_cast<std::size_t>(localElement)] = true;
    for (int variable = 0; variable < fieldShape.numVariables; ++variable) {
      for (int node = 0; node < fieldShape.numNodesPerElement; ++node) {
        migratedField.var(variable)(node, localElement) =
            receiveValues[valueOffset++];
      }
    }
  }
  for (int variable = 0; variable < migratedField.numVars(); ++variable) {
    if (!migratedField.var(variable).allFinite()) {
      throw std::runtime_error(
          "Distributed load-balance received an incomplete or non-finite "
          "solution payload on rank " + std::to_string(rank_) + ".");
    }
  }
  if (keyOffset != receiveKeys.size() ||
      valueOffset != receiveValues.size() ||
      std::find(receivedLeaf.begin(), receivedLeaf.end(), false) !=
          receivedLeaf.end()) {
    throw std::logic_error(
        "Distributed load-balance did not reconstruct every local leaf.");
  }

  DistributedMortonLoadBalanceResult2D result;
  result.ownerRanks = newOwners;
  result.localField = std::move(migratedField);
  result.localCells.reserve(static_cast<std::size_t>(numNewLocalLeaves));
  for (const DistributedLeafRecord2D& record :
       newCatalog.globalRecords()) {
    if (record.ownerRank == rank_) {
      result.localCells.push_back(record.cell);
    }
  }

  std::vector<int> oldOwners;
  oldOwners.reserve(oldCatalog.globalRecords().size());
  for (const DistributedLeafRecord2D& record :
       oldCatalog.globalRecords()) {
    oldOwners.push_back(record.ownerRank);
  }
  auto& statistics = result.statistics;
  statistics.rankWeightsBefore =
      rankWeights(globalWeights, oldOwners, size_);
  statistics.rankWeightsAfter =
      rankWeights(globalWeights, newOwners, size_);
  statistics.totalWeight = std::accumulate(
      globalWeights.begin(), globalWeights.end(), 0.0);
  statistics.maximumToAverageWeightBefore =
      maximumToAverage(statistics.rankWeightsBefore);
  statistics.maximumToAverageWeightAfter =
      maximumToAverage(statistics.rankWeightsAfter);
  statistics.locallySentLeaves = locallySentLeaves;
  statistics.locallyReceivedLeaves =
      numReceivedLeaves - receiveCounts[static_cast<std::size_t>(rank_)];
  statistics.migratedLeaves =
      allReduceSum(locallySentLeaves, communicator_);
  statistics.migratedWeight =
      allReduceSum(locallyMigratedWeight, communicator_);
  return result;
}

}  // namespace dgsem
