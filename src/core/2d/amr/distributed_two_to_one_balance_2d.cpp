#include "dgsem/core/2d/amr/distributed_two_to_one_balance_2d.hpp"

#include "dgsem/core/2d/amr/distributed_amr_boundary_exchange_2d.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

constexpr int kCellWords = 3;

std::vector<CellId2D> sortedUniqueCells(
    const std::vector<CellId2D>& cells) {
  std::vector<CellId2D> result = cells;
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

std::vector<int> displacementsFromCounts(const std::vector<int>& counts) {
  std::vector<int> displacements(counts.size(), 0);
  for (int rank = 1; rank < static_cast<int>(counts.size()); ++rank) {
    displacements[static_cast<std::size_t>(rank)] =
        displacements[static_cast<std::size_t>(rank - 1)] +
        counts[static_cast<std::size_t>(rank - 1)];
  }
  return displacements;
}

int totalCount(const std::vector<int>& counts) {
  int total = 0;
  for (const int count : counts) {
    if (count < 0 || total > std::numeric_limits<int>::max() - count) {
      throw std::overflow_error(
          "Distributed AMR collective count exceeds the MPI int range.");
    }
    total += count;
  }
  return total;
}

std::vector<int> scaledCounts(const std::vector<int>& counts, int factor) {
  std::vector<int> result(counts.size(), 0);
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    if (counts[rank] > std::numeric_limits<int>::max() / factor) {
      throw std::overflow_error(
          "Distributed AMR serialized request exceeds the MPI int range.");
    }
    result[rank] = factor * counts[rank];
  }
  return result;
}

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

#endif

std::vector<int> allGatherCounts(int localCount, int size,
                                 MPI_Comm communicator) {
  std::vector<int> counts(static_cast<std::size_t>(size), 0);
#if DGSEM_USE_MPI
  checkMpiError(MPI_Allgather(&localCount, 1, MPI_INT, counts.data(), 1,
                              MPI_INT, communicator),
                "MPI_Allgather distributed AMR counts");
#else
  (void)communicator;
  counts[0] = localCount;
#endif
  return counts;
}

std::vector<std::uint64_t> allGatherWords(
    const std::vector<std::uint64_t>& localWords,
    const std::vector<int>& wordCounts, MPI_Comm communicator) {
  const std::vector<int> displacements =
      displacementsFromCounts(wordCounts);
  std::vector<std::uint64_t> gathered(
      static_cast<std::size_t>(totalCount(wordCounts)), std::uint64_t{0});
#if DGSEM_USE_MPI
  const int localCount = static_cast<int>(localWords.size());
  checkMpiError(
      MPI_Allgatherv(localWords.empty() ? nullptr : localWords.data(),
                     localCount, MPI_UINT64_T,
                     gathered.empty() ? nullptr : gathered.data(),
                     wordCounts.data(), displacements.data(), MPI_UINT64_T,
                     communicator),
      "MPI_Allgatherv distributed AMR words");
#else
  (void)communicator;
  gathered = localWords;
#endif
  return gathered;
}

bool allRanksTrue(bool localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  int local = localValue ? 1 : 0;
  int global = 0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                              communicator),
                "MPI_Allreduce distributed AMR validation");
  return global != 0;
#else
  (void)communicator;
  return localValue;
#endif
}

std::array<std::size_t, 2> globalRefinementCounts(
    std::size_t locallyRequested, std::size_t locallyBalanced,
    MPI_Comm communicator) {
#if DGSEM_USE_MPI
  const std::array<std::uint64_t, 2> local = {
      static_cast<std::uint64_t>(locallyRequested),
      static_cast<std::uint64_t>(locallyBalanced)};
  std::array<std::uint64_t, 2> global = {0, 0};
  checkMpiError(MPI_Allreduce(local.data(), global.data(), 2,
                              MPI_UINT64_T, MPI_SUM, communicator),
                "MPI_Allreduce distributed refinement counts");
  if (global[0] >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max()) ||
      global[1] >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error(
        "Distributed refinement count exceeds size_t range.");
  }
  return {static_cast<std::size_t>(global[0]),
          static_cast<std::size_t>(global[1])};
#else
  (void)communicator;
  return {locallyRequested, locallyBalanced};
#endif
}

struct GatheredCellRecord {
  CellId2D cell;
  int sourceRank = -1;
};

std::vector<GatheredCellRecord> allGatherCellsWithSources(
    const std::vector<CellId2D>& localCells, int size,
    MPI_Comm communicator) {
  const std::vector<CellId2D> local = sortedUniqueCells(localCells);
  if (local.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "Distributed AMR local request count exceeds the MPI int range.");
  }

  std::vector<std::uint64_t> localWords;
  localWords.reserve(kCellWords * local.size());
  for (const CellId2D& cell : local) {
    localWords.push_back(static_cast<std::uint64_t>(cell.rootId()));
    localWords.push_back(cell.mortonPath());
    localWords.push_back(static_cast<std::uint64_t>(cell.level()));
  }

  const std::vector<int> cellCounts = allGatherCounts(
      static_cast<int>(local.size()), size, communicator);
  const std::vector<int> wordCounts = scaledCounts(cellCounts, kCellWords);
  const std::vector<int> wordDisplacements =
      displacementsFromCounts(wordCounts);
  const std::vector<std::uint64_t> gatheredWords =
      allGatherWords(localWords, wordCounts, communicator);

  std::vector<GatheredCellRecord> result;
  result.reserve(static_cast<std::size_t>(totalCount(cellCounts)));
  for (int source = 0; source < size; ++source) {
    std::size_t offset = static_cast<std::size_t>(
        wordDisplacements[static_cast<std::size_t>(source)]);
    for (int index = 0;
         index < cellCounts[static_cast<std::size_t>(source)]; ++index) {
      const auto root = static_cast<CellId2D::RootId>(
          gatheredWords[offset]);
      const CellId2D::MortonPath path = gatheredWords[offset + 1];
      const std::uint64_t levelWord = gatheredWords[offset + 2];
      if (levelWord > static_cast<std::uint64_t>(CellId2D::kMaxLevel)) {
        throw std::invalid_argument(
            "Distributed AMR received an invalid CellId2D level.");
      }
      result.push_back(
          {CellId2D(root, path, static_cast<int>(levelWord)), source});
      offset += kCellWords;
    }
  }
  return result;
}

std::vector<CellId2D> validateOwnedRequests(
    const std::vector<GatheredCellRecord>& gathered,
    const std::map<CellId2D, int>& owners,
    const std::set<CellId2D>* eligibleCells = nullptr) {
  std::vector<CellId2D> cells;
  cells.reserve(gathered.size());
  for (const GatheredCellRecord& request : gathered) {
    const auto owner = owners.find(request.cell);
    if (owner == owners.end()) {
      throw std::invalid_argument(
          "Distributed AMR refinement request is not a current leaf.");
    }
    if (owner->second != request.sourceRank) {
      throw std::invalid_argument(
          "Distributed AMR rank requested refinement of an unowned leaf.");
    }
    if (eligibleCells != nullptr &&
        eligibleCells->find(request.cell) == eligibleCells->end()) {
      throw std::logic_error(
          "Distributed AMR owner proposed an unnecessary balance refinement.");
    }
    cells.push_back(request.cell);
  }
  return sortedUniqueCells(cells);
}

std::vector<GatheredCellRecord> exchangeCellsToCoordinators(
    const std::vector<std::vector<CellId2D>>& cellsByDestination,
    const std::set<int>& sendPeers,
    const std::set<int>& receivePeers,
    int rank, int size, MPI_Comm communicator) {
  if (static_cast<int>(cellsByDestination.size()) != size) {
    throw std::invalid_argument(
        "Distributed coarsening destination table size mismatch.");
  }
  std::vector<int> sendRanks(sendPeers.begin(), sendPeers.end());
  std::vector<int> receiveRanks(receivePeers.begin(), receivePeers.end());
  std::vector<std::vector<CellId2D>> sendCells(sendRanks.size());
  std::vector<int> sendCounts(sendRanks.size(), 0);
  for (std::size_t peer = 0; peer < sendRanks.size(); ++peer) {
    const int destination = sendRanks[peer];
    if (destination < 0 || destination >= size || destination == rank) {
      throw std::invalid_argument(
          "Distributed coarsening send peer is invalid.");
    }
    sendCells[peer] = sortedUniqueCells(
        cellsByDestination[static_cast<std::size_t>(destination)]);
    const std::vector<CellId2D>& cells = sendCells[peer];
    if (cells.size() >
        static_cast<std::size_t>(
            std::numeric_limits<int>::max() / kCellWords)) {
      throw std::overflow_error(
          "Distributed coarsening send count exceeds the MPI int range.");
    }
    sendCounts[peer] = static_cast<int>(cells.size());
  }
  for (const int source : receiveRanks) {
    if (source < 0 || source >= size || source == rank) {
      throw std::invalid_argument(
          "Distributed coarsening receive peer is invalid.");
    }
  }

  std::vector<int> receiveCounts(receiveRanks.size(), 0);
#if DGSEM_USE_MPI
  std::vector<MPI_Request> requests;
  requests.reserve(sendRanks.size() + receiveRanks.size());
  for (std::size_t peer = 0; peer < receiveRanks.size(); ++peer) {
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Irecv(&receiveCounts[peer], 1, MPI_INT, receiveRanks[peer],
                  27311, communicator, &request),
        "MPI_Irecv coarsening coordinator count");
    requests.push_back(request);
  }
  for (std::size_t peer = 0; peer < sendRanks.size(); ++peer) {
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Isend(&sendCounts[peer], 1, MPI_INT, sendRanks[peer], 27311,
                  communicator, &request),
        "MPI_Isend coarsening coordinator count");
    requests.push_back(request);
  }
  if (!requests.empty()) {
    checkMpiError(
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                    MPI_STATUSES_IGNORE),
        "MPI_Waitall coarsening coordinator counts");
  }
#else
  (void)communicator;
  if (!sendRanks.empty() || !receiveRanks.empty()) {
    throw std::logic_error(
        "Distributed coarsening peers require MPI support.");
  }
#endif

  std::vector<std::vector<std::uint64_t>> sendWords(sendRanks.size());
  for (std::size_t peer = 0; peer < sendRanks.size(); ++peer) {
    sendWords[peer].reserve(kCellWords * sendCells[peer].size());
    for (const CellId2D& cell : sendCells[peer]) {
      sendWords[peer].push_back(
          static_cast<std::uint64_t>(cell.rootId()));
      sendWords[peer].push_back(cell.mortonPath());
      sendWords[peer].push_back(
          static_cast<std::uint64_t>(cell.level()));
    }
  }
  std::vector<std::vector<std::uint64_t>> receiveWords(
      receiveRanks.size());
#if DGSEM_USE_MPI
  requests.clear();
  for (std::size_t peer = 0; peer < receiveRanks.size(); ++peer) {
    if (receiveCounts[peer] < 0 ||
        receiveCounts[peer] >
            std::numeric_limits<int>::max() / kCellWords) {
      throw std::overflow_error(
          "Distributed coarsening receive count is invalid.");
    }
    receiveWords[peer].resize(
        static_cast<std::size_t>(kCellWords * receiveCounts[peer]));
    if (receiveWords[peer].empty()) {
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Irecv(receiveWords[peer].data(),
                  static_cast<int>(receiveWords[peer].size()),
                  MPI_UINT64_T, receiveRanks[peer], 27312,
                  communicator, &request),
        "MPI_Irecv coarsening coordinator cells");
    requests.push_back(request);
  }
  for (std::size_t peer = 0; peer < sendRanks.size(); ++peer) {
    if (sendWords[peer].empty()) {
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    checkMpiError(
        MPI_Isend(sendWords[peer].data(),
                  static_cast<int>(sendWords[peer].size()),
                  MPI_UINT64_T, sendRanks[peer], 27312,
                  communicator, &request),
        "MPI_Isend coarsening coordinator cells");
    requests.push_back(request);
  }
  if (!requests.empty()) {
    checkMpiError(
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                    MPI_STATUSES_IGNORE),
        "MPI_Waitall coarsening coordinator cells");
  }
#endif

  std::vector<GatheredCellRecord> result;
  result.reserve(
      static_cast<std::size_t>(totalCount(receiveCounts)) +
      cellsByDestination[static_cast<std::size_t>(rank)].size());
  for (const CellId2D& cell :
       sortedUniqueCells(
           cellsByDestination[static_cast<std::size_t>(rank)])) {
    result.push_back({cell, rank});
  }
  for (std::size_t peer = 0; peer < receiveRanks.size(); ++peer) {
    std::size_t word = 0;
    for (int record = 0; record < receiveCounts[peer]; ++record) {
      const auto root =
          static_cast<CellId2D::RootId>(receiveWords[peer][word++]);
      const CellId2D::MortonPath path = receiveWords[peer][word++];
      const std::uint64_t levelWord = receiveWords[peer][word++];
      if (levelWord >
          static_cast<std::uint64_t>(CellId2D::kMaxLevel)) {
        throw std::logic_error(
            "Distributed coarsening received an invalid cell level.");
      }
      result.push_back(
          {CellId2D(root, path, static_cast<int>(levelWord)),
           receiveRanks[peer]});
    }
  }
  return result;
}

void refineAndInheritOwners(AdaptiveLeafLayout2D& layout,
                            std::map<CellId2D, int>& owners,
                            const std::vector<CellId2D>& parents,
                            int maxLevel) {
  const std::vector<CellId2D> uniqueParents = sortedUniqueCells(parents);
  for (const CellId2D& parent : uniqueParents) {
    if (!layout.contains(parent)) {
      throw std::invalid_argument(
          "Distributed AMR refinement request is not a current leaf.");
    }
    if (parent.level() >= maxLevel) {
      throw std::out_of_range(
          "Distributed AMR refinement would exceed maxLevel.");
    }
  }

  for (const CellId2D& parent : uniqueParents) {
    const auto found = owners.find(parent);
    if (found == owners.end()) {
      throw std::logic_error(
          "Distributed AMR refined parent is missing ownership metadata.");
    }
    const int owner = found->second;
    owners.erase(found);
    for (const QuadChild2D childPosition : {
             QuadChild2D::kLowerLeft, QuadChild2D::kLowerRight,
             QuadChild2D::kUpperLeft, QuadChild2D::kUpperRight}) {
      if (!owners.emplace(parent.child(childPosition), owner).second) {
        throw std::logic_error(
            "Distributed AMR child ownership already exists.");
      }
    }
  }

  std::vector<CellId2D> leaves;
  leaves.reserve(owners.size());
  for (const auto& owner : owners) {
    leaves.push_back(owner.first);
  }
  layout = AdaptiveLeafLayout2D(layout.numRoots(), std::move(leaves));
}

std::vector<int> ownersInLeafOrder(
    const AdaptiveLeafLayout2D& layout,
    const std::map<CellId2D, int>& owners) {
  std::vector<int> result;
  result.reserve(static_cast<std::size_t>(layout.numElements()));
  for (const CellId2D& leaf : layout.leafCells()) {
    result.push_back(owners.at(leaf));
  }
  return result;
}

}  // namespace

DistributedTwoToOneBalancer2D::DistributedTwoToOneBalancer2D(
    const MeshTopology2D& rootTopology, MPI_Comm communicator)
    : connectivityBuilder_(rootTopology), communicator_(communicator) {
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");
#else
  (void)communicator_;
#endif
}

DistributedBalancedRefinementResult2D
DistributedTwoToOneBalancer2D::refineAndBalance(
    QuadForest2D& replicatedForest,
    const DistributedLeafDirectory2D& currentDirectory,
    const std::vector<CellId2D>& locallyRequestedLeaves,
    int maxLevel) const {
  const QuadForestConnectivity2D currentConnectivity =
      connectivityBuilder_.build(replicatedForest);
  const DistributedAMRBoundaryExchange2D boundaryExchange(
      currentDirectory, communicator_);
  const DistributedBoundaryBalanceResult2D boundary =
      boundaryExchange.completeRefinementRequests(
          currentConnectivity, locallyRequestedLeaves, maxLevel);
  const DistributedLeafCatalog2D currentCatalog =
      gatherDistributedLeafCatalog2D(currentDirectory, communicator_);
  return refineLocallyBalanced(
      replicatedForest, currentCatalog, currentDirectory,
      boundary.requestedRefinedParents,
      boundary.balanceRefinedParents, boundary.balanceIterations,
      boundary.exchangeRounds, maxLevel);
}

std::vector<CellId2D>
DistributedTwoToOneBalancer2D::gatherOwnedLeafRequests(
    const DistributedLeafCatalog2D& currentCatalog,
    const DistributedLeafDirectory2D& currentDirectory,
    const std::vector<CellId2D>& locallyRequestedLeaves) const {
  if (currentDirectory.rank() != rank_ ||
      currentDirectory.size() != size_) {
    throw std::invalid_argument(
        "Distributed AMR communicator does not match the leaf directory.");
  }
  std::map<CellId2D, int> owners;
  for (const DistributedLeafRecord2D& record :
       currentCatalog.globalRecords()) {
    owners.emplace(record.cell, record.ownerRank);
  }
  return validateOwnedRequests(
      allGatherCellsWithSources(
          locallyRequestedLeaves, size_, communicator_),
      owners);
}

DistributedCoarseningCoordinationResult2D
DistributedTwoToOneBalancer2D::coordinateCoarseningRequests(
    const DistributedLeafCatalog2D& currentCatalog,
    const DistributedLeafDirectory2D& currentDirectory,
    const std::vector<CellId2D>& locallyRequestedLeaves) const {
  if (currentDirectory.rank() != rank_ ||
      currentDirectory.size() != size_ ||
      currentCatalog.size() != size_) {
    throw std::invalid_argument(
        "Distributed coarsening communicator/catalog mismatch.");
  }

  const std::vector<CellId2D> localRequests =
      sortedUniqueCells(locallyRequestedLeaves);
  bool locallyValid =
      localRequests.size() == locallyRequestedLeaves.size();
  for (const CellId2D& leaf : localRequests) {
    locallyValid =
        locallyValid && currentDirectory.owns(leaf) &&
        currentCatalog.contains(leaf) &&
        currentCatalog.ownerOf(leaf) == rank_;
  }
  if (!allRanksTrue(locallyValid, communicator_)) {
    throw std::invalid_argument(
        "Distributed coarsening request is invalid or not owner-local.");
  }

  DistributedCoarseningCoordinationResult2D result;
  result.numGlobalRequestedLeaves =
      globalRefinementCounts(localRequests.size(), 0, communicator_)[0];

  const auto familyChildren = [](const CellId2D& parent) {
    return std::array<CellId2D, 4>{
        parent.child(QuadChild2D::kLowerLeft),
        parent.child(QuadChild2D::kLowerRight),
        parent.child(QuadChild2D::kUpperLeft),
        parent.child(QuadChild2D::kUpperRight)};
  };
  const auto completeFamily =
      [&](const CellId2D& parent) {
        const std::array<CellId2D, 4> children =
            familyChildren(parent);
        return std::all_of(
            children.begin(), children.end(),
            [&currentCatalog](const CellId2D& child) {
              return currentCatalog.contains(child);
            });
      };
  const auto coordinatorOf =
      [&](const CellId2D& parent) {
        int coordinator = size_;
        for (const CellId2D& child : familyChildren(parent)) {
          coordinator =
              std::min(coordinator, currentCatalog.ownerOf(child));
        }
        return coordinator;
      };

  std::set<CellId2D> possibleParents;
  for (const DistributedLeafRecord2D& record :
       currentCatalog.globalRecords()) {
    if (!record.cell.isRoot()) {
      possibleParents.insert(record.cell.parent().value());
    }
  }
  std::set<int> sendPeers;
  std::set<int> receivePeers;
  for (const CellId2D& parent : possibleParents) {
    if (!completeFamily(parent)) {
      continue;
    }
    const int coordinator = coordinatorOf(parent);
    std::set<int> familyOwners;
    for (const CellId2D& child : familyChildren(parent)) {
      familyOwners.insert(currentCatalog.ownerOf(child));
    }
    if (coordinator != rank_ && familyOwners.count(rank_) != 0) {
      sendPeers.insert(coordinator);
    }
    if (coordinator == rank_) {
      for (const int owner : familyOwners) {
        if (owner != rank_) {
          receivePeers.insert(owner);
        }
      }
    }
  }

  std::vector<std::vector<CellId2D>> requestsByCoordinator(
      static_cast<std::size_t>(size_));
  for (const CellId2D& leaf : localRequests) {
    if (leaf.isRoot()) {
      continue;
    }
    const CellId2D parent = leaf.parent().value();
    if (!completeFamily(parent)) {
      continue;
    }
    const int coordinator = coordinatorOf(parent);
    requestsByCoordinator[static_cast<std::size_t>(coordinator)]
        .push_back(leaf);
  }

  const std::vector<GatheredCellRecord> received =
      exchangeCellsToCoordinators(
          requestsByCoordinator, sendPeers, receivePeers,
          rank_, size_, communicator_);
  std::map<CellId2D, std::set<CellId2D>> requestedChildrenByParent;
  for (const GatheredCellRecord& record : received) {
    if (record.cell.isRoot() ||
        !currentCatalog.contains(record.cell) ||
        currentCatalog.ownerOf(record.cell) != record.sourceRank) {
      throw std::logic_error(
          "Distributed coarsening coordinator received an invalid request.");
    }
    const CellId2D parent = record.cell.parent().value();
    if (!completeFamily(parent) || coordinatorOf(parent) != rank_ ||
        !requestedChildrenByParent[parent].insert(record.cell).second) {
      throw std::logic_error(
          "Distributed coarsening request reached the wrong coordinator.");
    }
  }

  std::vector<CellId2D> locallyCompleteParents;
  for (const auto& family : requestedChildrenByParent) {
    if (family.second.size() != 4) {
      continue;
    }
    const std::array<CellId2D, 4> children =
        familyChildren(family.first);
    if (!std::all_of(
            children.begin(), children.end(),
            [&family](const CellId2D& child) {
              return family.second.count(child) == 1;
            })) {
      throw std::logic_error(
          "Distributed coarsening coordinator formed an invalid family.");
    }
    locallyCompleteParents.push_back(family.first);
  }

  const std::vector<GatheredCellRecord> published =
      allGatherCellsWithSources(
          locallyCompleteParents, size_, communicator_);
  result.completeFamilyParents.reserve(published.size());
  for (const GatheredCellRecord& record : published) {
    if (record.cell.level() >= CellId2D::kMaxLevel ||
        !completeFamily(record.cell) ||
        coordinatorOf(record.cell) != record.sourceRank) {
      throw std::logic_error(
          "Distributed coarsening published a noncoordinator parent.");
    }
    result.completeFamilyParents.push_back(record.cell);
  }
  std::sort(result.completeFamilyParents.begin(),
            result.completeFamilyParents.end());
  if (std::adjacent_find(result.completeFamilyParents.begin(),
                         result.completeFamilyParents.end()) !=
      result.completeFamilyParents.end()) {
    throw std::logic_error(
        "Distributed coarsening parent was published more than once.");
  }
  return result;
}

DistributedBalancedRefinementResult2D
DistributedTwoToOneBalancer2D::refineOwnedLocallyBalanced(
    const DistributedLeafCatalog2D& currentCatalog,
    const DistributedLeafDirectory2D& currentDirectory,
    const std::vector<CellId2D>& locallyRequestedLeaves,
    const std::vector<CellId2D>& locallyBalanceRequiredLeaves,
    int balanceIterations, int balanceExchangeRounds,
    int maxLevel) const {
  if (currentDirectory.rank() != rank_ ||
      currentDirectory.size() != size_ ||
      currentCatalog.size() != size_ ||
      maxLevel < 0 || maxLevel > CellId2D::kMaxLevel ||
      balanceIterations < 0 || balanceExchangeRounds < 1) {
    throw std::invalid_argument(
        "Distributed owner-local refinement metadata is invalid.");
  }

  const AdaptiveLeafLayout2D initialLayout(
      connectivityBuilder_.numRoots(), currentCatalog.leafCells());
  bool locallyConsistent =
      initialLayout.maximumLeafLevel() <= maxLevel &&
      currentCatalog.numGlobalLeaves() ==
          currentDirectory.numGlobalLeaves();
  for (const DistributedLeafRecord2D& record :
       currentDirectory.localRecords()) {
    locallyConsistent =
        locallyConsistent && record.ownerRank == rank_ &&
        currentCatalog.contains(record.cell) &&
        currentCatalog.ownerOf(record.cell) == rank_;
  }

  DistributedBalancedRefinementResult2D result;
  result.balanceIterations = balanceIterations;
  result.balanceExchangeRounds = balanceExchangeRounds;
  result.requestedRefinedParents =
      sortedUniqueCells(locallyRequestedLeaves);
  result.balanceRefinedParents =
      sortedUniqueCells(locallyBalanceRequiredLeaves);
  std::set<CellId2D> requested(
      result.requestedRefinedParents.begin(),
      result.requestedRefinedParents.end());
  std::set<CellId2D> balanced(
      result.balanceRefinedParents.begin(),
      result.balanceRefinedParents.end());
  for (const CellId2D& cell : result.requestedRefinedParents) {
    locallyConsistent =
        locallyConsistent && currentDirectory.owns(cell) &&
        cell.level() < maxLevel && balanced.count(cell) == 0;
  }
  for (const CellId2D& cell : result.balanceRefinedParents) {
    locallyConsistent =
        locallyConsistent && currentDirectory.owns(cell) &&
        cell.level() < maxLevel;
  }
  if (!allRanksTrue(locallyConsistent, communicator_)) {
    throw std::invalid_argument(
        "Distributed owner-local refinement does not match its catalog.");
  }
  if (!connectivityBuilder_.isTwoToOneBalanced(initialLayout)) {
    throw std::invalid_argument(
        "Distributed owner-local refinement requires initial 2:1 balance.");
  }

  const std::array<std::size_t, 2> globalCounts =
      globalRefinementCounts(result.requestedRefinedParents.size(),
                             result.balanceRefinedParents.size(),
                             communicator_);
  result.numGlobalRequestedRefinedParents = globalCounts[0];
  result.numGlobalBalanceRefinedParents = globalCounts[1];
  if (globalCounts[0] == 0 && globalCounts[1] == 0) {
    result.leafCells = currentCatalog.leafCells();
    result.ownerRanks = currentCatalog.ownerRanks();
    return result;
  }
  if (globalCounts[0] >
      (std::numeric_limits<std::size_t>::max() - globalCounts[1])) {
    throw std::overflow_error(
        "Distributed refinement parent count overflowed.");
  }
  const std::size_t numRefinedParents =
      globalCounts[0] + globalCounts[1];

  std::vector<CellId2D> locallyOwnedLeaves;
  locallyOwnedLeaves.reserve(
      currentDirectory.localRecords().size() +
      3 * (result.requestedRefinedParents.size() +
           result.balanceRefinedParents.size()));
  for (const DistributedLeafRecord2D& record :
       currentDirectory.localRecords()) {
    if (requested.count(record.cell) == 0 &&
        balanced.count(record.cell) == 0) {
      locallyOwnedLeaves.push_back(record.cell);
      continue;
    }
    for (const QuadChild2D child : {
             QuadChild2D::kLowerLeft, QuadChild2D::kLowerRight,
             QuadChild2D::kUpperLeft, QuadChild2D::kUpperRight}) {
      locallyOwnedLeaves.push_back(record.cell.child(child));
    }
  }

  const DistributedLeafCatalog2D refinedCatalog =
      gatherDistributedLeafCatalogFromOwnedCells2D(
          locallyOwnedLeaves, communicator_);
  if (numRefinedParents >
      (std::numeric_limits<std::size_t>::max() -
       static_cast<std::size_t>(currentCatalog.numGlobalLeaves())) /
          3) {
    throw std::overflow_error(
        "Distributed refined leaf count overflowed.");
  }
  const std::size_t expectedLeaves =
      static_cast<std::size_t>(currentCatalog.numGlobalLeaves()) +
      3 * numRefinedParents;
  if (static_cast<std::size_t>(refinedCatalog.numGlobalLeaves()) !=
      expectedLeaves) {
    throw std::logic_error(
        "Distributed owner-local refinement published a wrong leaf count.");
  }

  const AdaptiveLeafLayout2D refinedLayout(
      connectivityBuilder_.numRoots(), refinedCatalog.leafCells());
  if (!connectivityBuilder_.isTwoToOneBalanced(refinedLayout)) {
    throw std::logic_error(
        "Distributed boundary-level exchange failed global 2:1 validation.");
  }
  result.leafCells = refinedCatalog.leafCells();
  result.ownerRanks = refinedCatalog.ownerRanks();
  return result;
}

DistributedBalancedRefinementResult2D
DistributedTwoToOneBalancer2D::refineLocallyBalanced(
    const DistributedLeafCatalog2D& currentCatalog,
    const DistributedLeafDirectory2D& currentDirectory,
    const std::vector<CellId2D>& locallyRequestedLeaves,
    const std::vector<CellId2D>& locallyBalanceRequiredLeaves,
    int balanceIterations, int balanceExchangeRounds,
    int maxLevel) const {
  if (currentDirectory.rank() != rank_ ||
      currentDirectory.size() != size_) {
    throw std::invalid_argument(
        "Distributed AMR communicator does not match the leaf directory.");
  }
  if (maxLevel < 0 || maxLevel > CellId2D::kMaxLevel ||
      balanceIterations < 0 || balanceExchangeRounds < 1) {
    throw std::invalid_argument(
        "Distributed AMR locally balanced refinement metadata is invalid.");
  }

  std::vector<CellId2D> initialLeaves;
  initialLeaves.reserve(currentCatalog.globalRecords().size());
  for (const DistributedLeafRecord2D& record :
       currentCatalog.globalRecords()) {
    initialLeaves.push_back(record.cell);
  }
  const AdaptiveLeafLayout2D initialLayout(
      connectivityBuilder_.numRoots(), initialLeaves);
  bool locallyConsistent =
      initialLayout.maximumLeafLevel() <= maxLevel &&
      initialLeaves.size() == currentCatalog.globalRecords().size();
  std::map<CellId2D, int> initialOwners;
  if (locallyConsistent) {
    for (std::size_t index = 0; index < initialLeaves.size(); ++index) {
      const DistributedLeafRecord2D& record =
          currentCatalog.globalRecords()[index];
      locallyConsistent =
          locallyConsistent && initialLeaves[index] == record.cell &&
          record.ownerRank >= 0 && record.ownerRank < size_;
      initialOwners.emplace(record.cell, record.ownerRank);
    }
  }
  if (!allRanksTrue(locallyConsistent, communicator_)) {
    throw std::invalid_argument(
        "Distributed AMR leaf catalog does not match its directory.");
  }
  if (!connectivityBuilder_.isTwoToOneBalanced(initialLayout)) {
    throw std::invalid_argument(
        "Distributed AMR requires an initially 2:1-balanced leaf layout.");
  }

  DistributedBalancedRefinementResult2D result;
  result.balanceIterations = balanceIterations;
  result.balanceExchangeRounds = balanceExchangeRounds;
  result.requestedRefinedParents = validateOwnedRequests(
      allGatherCellsWithSources(
          locallyRequestedLeaves, size_, communicator_),
      initialOwners);
  const std::vector<CellId2D> gatheredBalance = validateOwnedRequests(
      allGatherCellsWithSources(
          locallyBalanceRequiredLeaves, size_, communicator_),
      initialOwners);

  std::set<CellId2D> requestedSet(result.requestedRefinedParents.begin(),
                                  result.requestedRefinedParents.end());
  for (const CellId2D& cell : gatheredBalance) {
    if (requestedSet.count(cell) != 0) {
      throw std::logic_error(
          "Distributed AMR user and balance refinement sets overlap.");
    }
  }

  AdaptiveLeafLayout2D stagedLayout = initialLayout;
  std::map<CellId2D, int> stagedOwners = initialOwners;
  refineAndInheritOwners(stagedLayout, stagedOwners,
                         result.requestedRefinedParents, maxLevel);

  std::set<CellId2D> pendingBalance(gatheredBalance.begin(),
                                    gatheredBalance.end());
  while (true) {
    const std::vector<CellId2D> required =
        connectivityBuilder_.requiredBalanceRefinements(stagedLayout);
    if (required.empty()) {
      break;
    }
    for (const CellId2D& cell : required) {
      if (pendingBalance.erase(cell) != 1) {
        throw std::logic_error(
            "Distributed boundary-level exchange missed a 2:1 refinement.");
      }
    }
    refineAndInheritOwners(stagedLayout, stagedOwners, required, maxLevel);
    result.balanceRefinedParents.insert(
        result.balanceRefinedParents.end(), required.begin(), required.end());
  }
  if (!pendingBalance.empty()) {
    throw std::logic_error(
        "Distributed boundary-level exchange proposed an unnecessary 2:1 "
        "refinement.");
  }
  if (!connectivityBuilder_.isTwoToOneBalanced(stagedLayout)) {
    throw std::logic_error(
        "Distributed boundary-level exchange failed to establish global "
        "2:1 balance.");
  }

  result.leafCells = stagedLayout.leafCells();
  result.ownerRanks = ownersInLeafOrder(stagedLayout, stagedOwners);
  result.numGlobalRequestedRefinedParents =
      result.requestedRefinedParents.size();
  result.numGlobalBalanceRefinedParents =
      result.balanceRefinedParents.size();
  return result;
}

DistributedBalancedRefinementResult2D
DistributedTwoToOneBalancer2D::refineLocallyBalanced(
    QuadForest2D& replicatedForest,
    const DistributedLeafCatalog2D& currentCatalog,
    const DistributedLeafDirectory2D& currentDirectory,
    const std::vector<CellId2D>& locallyRequestedLeaves,
    const std::vector<CellId2D>& locallyBalanceRequiredLeaves,
    int balanceIterations, int balanceExchangeRounds,
    int maxLevel) const {
  std::vector<CellId2D> catalogLeaves;
  catalogLeaves.reserve(currentCatalog.globalRecords().size());
  for (const DistributedLeafRecord2D& record :
       currentCatalog.globalRecords()) {
    catalogLeaves.push_back(record.cell);
  }
  if (!allRanksTrue(replicatedForest.numRoots() ==
                        connectivityBuilder_.numRoots() &&
                    replicatedForest.leafCells() == catalogLeaves,
                    communicator_)) {
    throw std::invalid_argument(
        "Distributed AMR replicated forest does not match its catalog.");
  }

  DistributedBalancedRefinementResult2D result = refineLocallyBalanced(
      currentCatalog, currentDirectory, locallyRequestedLeaves,
      locallyBalanceRequiredLeaves, balanceIterations,
      balanceExchangeRounds, maxLevel);
  QuadForest2D stagedForest = replicatedForest;
  stagedForest.refineUnbalanced(result.requestedRefinedParents, maxLevel);
  for (const CellId2D& parent : result.balanceRefinedParents) {
    stagedForest.refineUnbalanced(parent, maxLevel);
  }
  if (stagedForest.leafCells() != result.leafCells) {
    throw std::logic_error(
        "Distributed AMR forest compatibility publication diverged from "
        "the leaf transaction.");
  }
  replicatedForest = std::move(stagedForest);
  return result;
}

}  // namespace dgsem
