#include "dgsem/core/2d/amr/distributed_amr_boundary_exchange_2d.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

bool anyRankTrue(bool localValue, MPI_Comm communicator) {
  const int local = localValue ? 1 : 0;
  int global = 0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX,
                              communicator),
                "MPI_Allreduce distributed AMR balance convergence");
  return global != 0;
}

#else

bool anyRankTrue(bool localValue, MPI_Comm) { return localValue; }

#endif

std::vector<CellId2D> sortedUniqueCells(
    const std::vector<CellId2D>& cells) {
  std::vector<CellId2D> result = cells;
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

std::vector<int> displacementsFromCounts(
    const std::vector<int>& counts) {
  std::vector<int> displacements(counts.size(), 0);
  for (int rank = 1; rank < static_cast<int>(counts.size()); ++rank) {
    const int previous =
        displacements[static_cast<std::size_t>(rank - 1)];
    const int count = counts[static_cast<std::size_t>(rank - 1)];
    if (count < 0 ||
        previous > std::numeric_limits<int>::max() - count) {
      throw std::overflow_error(
          "Distributed AMR boundary relation displacement overflow.");
    }
    displacements[static_cast<std::size_t>(rank)] = previous + count;
  }
  return displacements;
}

int totalCount(const std::vector<int>& counts) {
  int total = 0;
  for (const int count : counts) {
    if (count < 0 ||
        total > std::numeric_limits<int>::max() - count) {
      throw std::overflow_error(
          "Distributed AMR boundary relation count overflow.");
    }
    total += count;
  }
  return total;
}

std::vector<int> scaledCounts(const std::vector<int>& counts,
                              int factor) {
  std::vector<int> result(counts.size(), 0);
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    if (counts[rank] < 0 ||
        counts[rank] > std::numeric_limits<int>::max() / factor) {
      throw std::overflow_error(
          "Distributed AMR boundary key count overflow.");
    }
    result[rank] = factor * counts[rank];
  }
  return result;
}

std::string relationKeyText(
    const std::uint64_t* key, std::size_t words) {
  std::ostringstream output;
  output << '{';
  for (std::size_t word = 0; word < words; ++word) {
    if (word != 0) {
      output << ',';
    }
    output << key[word];
  }
  output << '}';
  return output.str();
}

}  // namespace

std::array<std::uint64_t,
           DistributedAMRBoundaryExchange2D::kKeyWords>
DistributedAMRBoundaryExchange2D::canonicalRelationKey(
    const DistributedLeafNeighbor2D& neighbor) {
  AdaptiveFace2D first;
  AdaptiveFace2D second;
  std::uint64_t relationKind = 0;
  std::uint64_t mortarHalf = 0;

  if (neighbor.relation ==
      DistributedLeafFaceRelation2D::kConforming) {
    first = std::min(neighbor.localFace, neighbor.remoteFace);
    second = std::max(neighbor.localFace, neighbor.remoteFace);
  } else {
    relationKind = 1;
    mortarHalf = static_cast<std::uint64_t>(neighbor.mortarHalf + 1);
    if (neighbor.relation ==
        DistributedLeafFaceRelation2D::kLocalCoarse) {
      first = neighbor.localFace;
      second = neighbor.remoteFace;
    } else {
      first = neighbor.remoteFace;
      second = neighbor.localFace;
    }
  }

  return {relationKind,
          first.cell.rootId(),
          first.cell.mortonPath(),
          static_cast<std::uint64_t>(first.cell.level()),
          static_cast<std::uint64_t>(first.localFace),
          second.cell.rootId(),
          second.cell.mortonPath(),
          static_cast<std::uint64_t>(second.cell.level()),
          static_cast<std::uint64_t>(second.localFace),
          mortarHalf,
          static_cast<std::uint64_t>(neighbor.remoteNodesReversed),
          static_cast<std::uint64_t>(neighbor.periodic)};
}

bool DistributedAMRBoundaryExchange2D::entryLess(
    const ExchangeEntry2D& lhs, const ExchangeEntry2D& rhs) {
  if (lhs.neighborRank != rhs.neighborRank) {
    return lhs.neighborRank < rhs.neighborRank;
  }
  if (lhs.key != rhs.key) {
    return lhs.key < rhs.key;
  }
  return lhs.relationIndex < rhs.relationIndex;
}

DistributedAMRBoundaryExchange2D::DistributedAMRBoundaryExchange2D(
    const DistributedLeafDirectory2D& directory,
    MPI_Comm communicator)
    : communicator_(communicator), directory_(&directory) {
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");
#else
  rank_ = directory.rank();
  size_ = directory.size();
#endif
  if (rank_ != directory.rank() || size_ != directory.size()) {
    throw std::invalid_argument(
        "Distributed AMR boundary communicator does not match directory.");
  }

  entries_.reserve(directory.remoteNeighbors().size());
  for (int relationIndex = 0;
       relationIndex < static_cast<int>(directory.remoteNeighbors().size());
       ++relationIndex) {
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[static_cast<std::size_t>(relationIndex)];
    entries_.push_back(
        {neighbor.neighborRank, relationIndex,
         directory.localIndex(neighbor.localFace.cell),
         canonicalRelationKey(neighbor)});
  }
  std::sort(entries_.begin(), entries_.end(), entryLess);

#if DGSEM_USE_MPI
  sendCounts_.assign(static_cast<std::size_t>(size_), 0);
  receiveCounts_.assign(static_cast<std::size_t>(size_), 0);
  for (const ExchangeEntry2D& entry : entries_) {
    ++sendCounts_[static_cast<std::size_t>(entry.neighborRank)];
  }
  checkMpiError(
      MPI_Alltoall(sendCounts_.data(), 1, MPI_INT,
                   receiveCounts_.data(), 1, MPI_INT, communicator_),
      "MPI_Alltoall distributed AMR boundary relation counts");
  for (int sourceRank = 0; sourceRank < size_; ++sourceRank) {
    if (receiveCounts_[static_cast<std::size_t>(sourceRank)] !=
        sendCounts_[static_cast<std::size_t>(sourceRank)]) {
      throw std::invalid_argument(
          "Distributed AMR boundary relation count mismatch on rank " +
          std::to_string(rank_) + " with rank " +
          std::to_string(sourceRank) + ": local=" +
          std::to_string(
              sendCounts_[static_cast<std::size_t>(sourceRank)]) +
          ", remote=" +
          std::to_string(
              receiveCounts_[static_cast<std::size_t>(sourceRank)]) +
          '.');
    }
  }
  sendDisplacements_ = displacementsFromCounts(sendCounts_);
  receiveDisplacements_ =
      displacementsFromCounts(receiveCounts_);

  std::vector<std::uint64_t> sendKeys(
      kKeyWords * entries_.size(), std::uint64_t{0});
  for (std::size_t entryIndex = 0; entryIndex < entries_.size();
       ++entryIndex) {
    std::copy(entries_[entryIndex].key.begin(),
              entries_[entryIndex].key.end(),
              sendKeys.begin() +
                  static_cast<std::ptrdiff_t>(
                      kKeyWords * entryIndex));
  }
  const std::vector<int> sendKeyCounts = scaledCounts(
      sendCounts_, static_cast<int>(kKeyWords));
  const std::vector<int> receiveKeyCounts = scaledCounts(
      receiveCounts_, static_cast<int>(kKeyWords));
  const std::vector<int> sendKeyDisplacements = scaledCounts(
      sendDisplacements_, static_cast<int>(kKeyWords));
  const std::vector<int> receiveKeyDisplacements = scaledCounts(
      receiveDisplacements_, static_cast<int>(kKeyWords));
  std::vector<std::uint64_t> receivedKeys(
      static_cast<std::size_t>(totalCount(receiveKeyCounts)),
      std::uint64_t{0});
  checkMpiError(
      MPI_Alltoallv(
          sendKeys.empty() ? nullptr : sendKeys.data(),
          sendKeyCounts.data(), sendKeyDisplacements.data(),
          MPI_UINT64_T,
          receivedKeys.empty() ? nullptr : receivedKeys.data(),
          receiveKeyCounts.data(), receiveKeyDisplacements.data(),
          MPI_UINT64_T, communicator_),
      "MPI_Alltoallv distributed AMR boundary relation keys");
  for (std::size_t word = 0; word < sendKeys.size(); ++word) {
    if (receivedKeys[word] == sendKeys[word]) {
      continue;
    }
    const std::size_t entryIndex = word / kKeyWords;
    const int neighborRank =
        entries_[entryIndex].neighborRank;
    const std::size_t keyBegin = entryIndex * kKeyWords;
    throw std::invalid_argument(
        "Distributed AMR boundary canonical relation key mismatch on rank " +
        std::to_string(rank_) + " with rank " +
        std::to_string(neighborRank) + " at sorted relation " +
        std::to_string(entryIndex) + ": local=" +
        relationKeyText(sendKeys.data() + keyBegin, kKeyWords) +
        ", remote=" +
        relationKeyText(receivedKeys.data() + keyBegin, kKeyWords) +
        '.');
  }
#else
  if (!entries_.empty()) {
    throw std::logic_error(
        "Distributed AMR boundary exchange requires MPI for remote faces.");
  }
#endif
}

std::vector<int>
DistributedAMRBoundaryExchange2D::exchangeProposedLevels(
    const std::vector<int>& proposedLocalLevels) const {
  if (static_cast<int>(proposedLocalLevels.size()) !=
      directory_->numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed AMR proposed level count does not match local leaves.");
  }
  for (int local = 0; local < directory_->numLocalLeaves(); ++local) {
    const int proposed = proposedLocalLevels[static_cast<std::size_t>(local)];
    const int current = directory_->localRecords()[
        static_cast<std::size_t>(local)].cell.level();
    if (proposed < current || proposed > current + 1 ||
        proposed > CellId2D::kMaxLevel) {
      throw std::invalid_argument(
          "Distributed AMR proposed level is outside one refinement step.");
    }
  }
#if DGSEM_USE_MPI
  std::vector<int> sendLevels(entries_.size(), 0);
  for (std::size_t entryIndex = 0; entryIndex < entries_.size();
       ++entryIndex) {
    sendLevels[entryIndex] = proposedLocalLevels[static_cast<std::size_t>(
        entries_[entryIndex].localElement)];
  }
  std::vector<int> receivedLevels(
      static_cast<std::size_t>(totalCount(receiveCounts_)), -1);
  checkMpiError(
      MPI_Alltoallv(
          sendLevels.empty() ? nullptr : sendLevels.data(),
          sendCounts_.data(), sendDisplacements_.data(), MPI_INT,
          receivedLevels.empty() ? nullptr : receivedLevels.data(),
          receiveCounts_.data(), receiveDisplacements_.data(), MPI_INT,
          communicator_),
      "MPI_Alltoallv distributed AMR boundary levels");

  std::vector<int> byRelation(entries_.size(), -1);
  for (std::size_t entryIndex = 0; entryIndex < entries_.size();
       ++entryIndex) {
    const int remoteLevel = receivedLevels[entryIndex];
    const DistributedLeafNeighbor2D& neighbor =
        directory_->remoteNeighbors()[static_cast<std::size_t>(
            entries_[entryIndex].relationIndex)];
    const int currentRemoteLevel = neighbor.remoteFace.cell.level();
    if (remoteLevel < currentRemoteLevel ||
        remoteLevel > currentRemoteLevel + 1 ||
        remoteLevel > CellId2D::kMaxLevel) {
      throw std::logic_error(
          "Distributed AMR received an invalid boundary level.");
    }
    byRelation[static_cast<std::size_t>(
        entries_[entryIndex].relationIndex)] = remoteLevel;
  }
  return byRelation;
#else
  return {};
#endif
}

DistributedBoundaryBalanceResult2D
DistributedAMRBoundaryExchange2D::completeRefinementRequests(
    const QuadForestConnectivity2D& localConnectivity,
    const std::vector<CellId2D>& locallyRequestedLeaves,
    int maxLevel) const {
  if (maxLevel < 0 || maxLevel > CellId2D::kMaxLevel) {
    throw std::invalid_argument(
        "Distributed AMR boundary maxLevel is outside the encoding range.");
  }

  DistributedBoundaryBalanceResult2D result;
  result.requestedRefinedParents =
      sortedUniqueCells(locallyRequestedLeaves);
  std::vector<int> proposedLevels(
      static_cast<std::size_t>(directory_->numLocalLeaves()), 0);
  std::vector<bool> willRefine(proposedLevels.size(), false);
  for (int local = 0; local < directory_->numLocalLeaves(); ++local) {
    proposedLevels[static_cast<std::size_t>(local)] =
        directory_->localRecords()[static_cast<std::size_t>(local)]
            .cell.level();
  }
  for (const CellId2D& cell : result.requestedRefinedParents) {
    if (!directory_->owns(cell)) {
      throw std::invalid_argument(
          "Distributed AMR rank requested an unowned boundary leaf.");
    }
    if (cell.level() >= maxLevel) {
      throw std::invalid_argument(
          "Distributed AMR requested refinement at maxLevel.");
    }
    const int local = directory_->localIndex(cell);
    willRefine[static_cast<std::size_t>(local)] = true;
    proposedLevels[static_cast<std::size_t>(local)] = cell.level() + 1;
  }

  const auto forceLocalRefinement =
      [&](const CellId2D& cell) -> bool {
    if (!directory_->owns(cell)) {
      return false;
    }
    const int local = directory_->localIndex(cell);
    if (willRefine[static_cast<std::size_t>(local)]) {
      return false;
    }
    if (cell.level() >= maxLevel) {
      throw std::logic_error(
          "Distributed AMR cannot restore 2:1 balance within maxLevel.");
    }
    willRefine[static_cast<std::size_t>(local)] = true;
    proposedLevels[static_cast<std::size_t>(local)] = cell.level() + 1;
    result.balanceRefinedParents.push_back(cell);
    return true;
  };

  const auto balanceOwnedPair =
      [&](const CellId2D& lhs, const CellId2D& rhs) -> bool {
    if (!directory_->owns(lhs) || !directory_->owns(rhs)) {
      return false;
    }
    bool changed = false;
    const int lhsLevel = proposedLevels[static_cast<std::size_t>(
        directory_->localIndex(lhs))];
    const int rhsLevel = proposedLevels[static_cast<std::size_t>(
        directory_->localIndex(rhs))];
    if (lhsLevel + 1 < rhsLevel) {
      changed = forceLocalRefinement(lhs) || changed;
    } else if (rhsLevel + 1 < lhsLevel) {
      changed = forceLocalRefinement(rhs) || changed;
    }
    return changed;
  };

  const int maximumRounds = maxLevel + 2;
  while (true) {
    ++result.exchangeRounds;
    const std::vector<int> remoteLevels =
        exchangeProposedLevels(proposedLevels);
    bool locallyChanged = false;
    for (const AdaptiveInterface2D& interface :
         localConnectivity.interfaces) {
      locallyChanged =
          balanceOwnedPair(interface.primary.cell,
                           interface.secondary.cell) ||
          locallyChanged;
    }
    for (const AdaptiveMortar2D& mortar : localConnectivity.mortars) {
      for (const AdaptiveFace2D& fine : mortar.fineFaces) {
        locallyChanged =
            balanceOwnedPair(mortar.coarse.cell, fine.cell) ||
            locallyChanged;
      }
    }
    for (int relationIndex = 0;
         relationIndex <
         static_cast<int>(directory_->remoteNeighbors().size());
         ++relationIndex) {
      const DistributedLeafNeighbor2D& neighbor =
          directory_->remoteNeighbors()[static_cast<std::size_t>(
              relationIndex)];
      const int local = directory_->localIndex(neighbor.localFace.cell);
      if (proposedLevels[static_cast<std::size_t>(local)] + 1 <
          remoteLevels[static_cast<std::size_t>(relationIndex)]) {
        locallyChanged = forceLocalRefinement(neighbor.localFace.cell) ||
                         locallyChanged;
      }
    }

    if (!anyRankTrue(locallyChanged, communicator_)) {
      break;
    }
    ++result.balanceIterations;
    if (result.exchangeRounds >= maximumRounds) {
      throw std::logic_error(
          "Distributed AMR boundary-level balance did not converge.");
    }
  }

  result.balanceRefinedParents =
      sortedUniqueCells(result.balanceRefinedParents);
  return result;
}

}  // namespace dgsem
