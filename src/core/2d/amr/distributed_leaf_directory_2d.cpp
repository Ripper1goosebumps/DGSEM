#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

constexpr int kCatalogWords = 6;

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

#endif

int localBeginForRank(int numGlobalLeaves, int rank, int size) {
  const int base = numGlobalLeaves / size;
  const int remainder = numGlobalLeaves % size;
  return rank * base + std::min(rank, remainder);
}

int localCountForRank(int numGlobalLeaves, int rank, int size) {
  const int base = numGlobalLeaves / size;
  const int remainder = numGlobalLeaves % size;
  return base + (rank < remainder ? 1 : 0);
}

bool neighborLess(const DistributedLeafNeighbor2D& lhs,
                  const DistributedLeafNeighbor2D& rhs) {
  if (lhs.neighborRank != rhs.neighborRank) {
    return lhs.neighborRank < rhs.neighborRank;
  }
  if (lhs.localFace != rhs.localFace) {
    return lhs.localFace < rhs.localFace;
  }
  if (lhs.remoteFace != rhs.remoteFace) {
    return lhs.remoteFace < rhs.remoteFace;
  }
  if (lhs.relation != rhs.relation) {
    return static_cast<int>(lhs.relation) <
           static_cast<int>(rhs.relation);
  }
  return lhs.mortarHalf < rhs.mortarHalf;
}

std::vector<int> wordCounts(const std::vector<int>& recordCounts) {
  std::vector<int> result(recordCounts.size(), 0);
  for (std::size_t rank = 0; rank < recordCounts.size(); ++rank) {
    const int count = recordCounts[rank];
    if (count < 0 ||
        count > std::numeric_limits<int>::max() / kCatalogWords) {
      throw std::overflow_error(
          "Distributed leaf catalog exceeds the MPI int range.");
    }
    result[rank] = kCatalogWords * count;
  }
  return result;
}

std::vector<int> displacements(const std::vector<int>& counts) {
  std::vector<int> result(counts.size(), 0);
  for (std::size_t rank = 1; rank < counts.size(); ++rank) {
    if (result[rank - 1] >
        std::numeric_limits<int>::max() - counts[rank - 1]) {
      throw std::overflow_error(
          "Distributed leaf catalog displacement exceeds the MPI int range.");
    }
    result[rank] = result[rank - 1] + counts[rank - 1];
  }
  return result;
}

int totalCount(const std::vector<int>& counts,
               const std::vector<int>& displacementsValue) {
  if (counts.empty()) {
    return 0;
  }
  const int last = static_cast<int>(counts.size()) - 1;
  if (displacementsValue[static_cast<std::size_t>(last)] >
      std::numeric_limits<int>::max() -
          counts[static_cast<std::size_t>(last)]) {
    throw std::overflow_error(
        "Distributed leaf catalog size exceeds the MPI int range.");
  }
  return displacementsValue[static_cast<std::size_t>(last)] +
         counts[static_cast<std::size_t>(last)];
}

}  // namespace

std::vector<int> makeUniformMortonLeafOwners2D(int numGlobalLeaves,
                                               int numRanks) {
  if (numGlobalLeaves < 0) {
    throw std::invalid_argument(
        "Uniform Morton leaf partition requires a nonnegative leaf count.");
  }
  if (numRanks <= 0) {
    throw std::invalid_argument(
        "Uniform Morton leaf partition requires a positive rank count.");
  }

  std::vector<int> owners(static_cast<std::size_t>(numGlobalLeaves), -1);
  for (int rank = 0; rank < numRanks; ++rank) {
    const int begin = localBeginForRank(numGlobalLeaves, rank, numRanks);
    const int count = localCountForRank(numGlobalLeaves, rank, numRanks);
    std::fill(owners.begin() + begin, owners.begin() + begin + count, rank);
  }
  return owners;
}

DistributedLeafCatalog2D::DistributedLeafCatalog2D(
    const AdaptiveLeafLayout2D& globalLayout, int size,
    std::vector<int> ownerRanks)
    : size_(size) {
  if (size_ <= 0) {
    throw std::invalid_argument(
        "Distributed leaf catalog requires a positive communicator size.");
  }
  const int numLeaves = globalLayout.numElements();
  if (ownerRanks.empty()) {
    ownerRanks = makeUniformMortonLeafOwners2D(numLeaves, size_);
  }
  if (static_cast<int>(ownerRanks.size()) != numLeaves) {
    throw std::invalid_argument(
        "Distributed leaf owner table size does not match the global layout.");
  }

  globalRecords_.reserve(static_cast<std::size_t>(numLeaves));
  std::vector<int> ownerLocalCounts(static_cast<std::size_t>(size_), 0);
  for (int globalIndexValue = 0; globalIndexValue < numLeaves;
       ++globalIndexValue) {
    const int owner = ownerRanks[static_cast<std::size_t>(globalIndexValue)];
    if (owner < 0 || owner >= size_) {
      throw std::invalid_argument(
          "Distributed leaf owner rank is outside the communicator.");
    }
    DistributedLeafRecord2D record;
    record.cell = globalLayout.cell(globalIndexValue);
    record.ownerRank = owner;
    record.globalLeafIndex = globalIndexValue;
    record.ownerLocalIndex =
        ownerLocalCounts[static_cast<std::size_t>(owner)]++;
    if (!globalIndexByCell_.emplace(record.cell, globalIndexValue).second) {
      throw std::invalid_argument(
          "Distributed leaf catalog contains a duplicate stable CellId.");
    }
    globalRecords_.push_back(record);
  }
  validate(globalLayout);
}

DistributedLeafCatalog2D::DistributedLeafCatalog2D(
    int size, std::vector<DistributedLeafRecord2D> globalRecords)
    : size_(size), globalRecords_(std::move(globalRecords)) {
  if (size_ <= 0) {
    throw std::invalid_argument(
        "Distributed leaf catalog requires a positive communicator size.");
  }
  std::vector<int> expectedOwnerLocal(static_cast<std::size_t>(size_), 0);
  globalIndexByCell_.reserve(globalRecords_.size());
  for (int global = 0; global < numGlobalLeaves(); ++global) {
    const DistributedLeafRecord2D& record =
        globalRecords_[static_cast<std::size_t>(global)];
    if (!record.cell.valid() || record.ownerRank < 0 ||
        record.ownerRank >= size_ || record.globalLeafIndex != global ||
        record.ownerLocalIndex !=
            expectedOwnerLocal[static_cast<std::size_t>(record.ownerRank)]++ ||
        !globalIndexByCell_.emplace(record.cell, global).second) {
      throw std::invalid_argument(
          "Gathered distributed leaf catalog is inconsistent.");
    }
  }
}

bool DistributedLeafCatalog2D::contains(
    const CellId2D& cell) const noexcept {
  return globalIndexByCell_.find(cell) != globalIndexByCell_.end();
}

int DistributedLeafCatalog2D::ownerOf(const CellId2D& cell) const {
  return record(cell).ownerRank;
}

int DistributedLeafCatalog2D::globalIndex(const CellId2D& cell) const {
  const auto found = globalIndexByCell_.find(cell);
  if (found == globalIndexByCell_.end()) {
    throw std::out_of_range(
        "Distributed leaf catalog does not contain the requested cell.");
  }
  return found->second;
}

const DistributedLeafRecord2D& DistributedLeafCatalog2D::record(
    const CellId2D& cell) const {
  return globalRecords_[static_cast<std::size_t>(globalIndex(cell))];
}

std::vector<int> DistributedLeafCatalog2D::ownerRanks() const {
  std::vector<int> result;
  result.reserve(globalRecords_.size());
  for (const DistributedLeafRecord2D& record : globalRecords_) {
    result.push_back(record.ownerRank);
  }
  return result;
}

std::vector<CellId2D> DistributedLeafCatalog2D::leafCells() const {
  std::vector<CellId2D> result;
  result.reserve(globalRecords_.size());
  for (const DistributedLeafRecord2D& record : globalRecords_) {
    result.push_back(record.cell);
  }
  return result;
}

void DistributedLeafCatalog2D::validate(
    const AdaptiveLeafLayout2D& globalLayout) const {
  if (numGlobalLeaves() != globalLayout.numElements() ||
      static_cast<int>(globalIndexByCell_.size()) != numGlobalLeaves()) {
    throw std::logic_error(
        "Distributed leaf catalog global layout size mismatch.");
  }
  std::vector<int> expectedOwnerLocal(static_cast<std::size_t>(size_), 0);
  for (int global = 0; global < numGlobalLeaves(); ++global) {
    const DistributedLeafRecord2D& record =
        globalRecords_[static_cast<std::size_t>(global)];
    if (record.cell != globalLayout.cell(global) ||
        record.globalLeafIndex != global || record.ownerRank < 0 ||
        record.ownerRank >= size_ ||
        record.ownerLocalIndex !=
            expectedOwnerLocal[static_cast<std::size_t>(record.ownerRank)]++) {
      throw std::logic_error(
          "Distributed leaf catalog record invariant failed.");
    }
  }
}

DistributedLeafCatalog2D gatherDistributedLeafCatalog2D(
    const DistributedLeafDirectory2D& directory, MPI_Comm communicator) {
  int rank = 0;
  int size = 1;
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_rank(communicator, &rank),
                "MPI_Comm_rank leaf catalog");
  checkMpiError(MPI_Comm_size(communicator, &size),
                "MPI_Comm_size leaf catalog");
#else
  (void)communicator;
#endif
  if (rank != directory.rank() || size != directory.size()) {
    throw std::invalid_argument(
        "Distributed leaf catalog communicator/directory mismatch.");
  }
  if (directory.localRecords().size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "Distributed leaf catalog local count exceeds the MPI int range.");
  }

  const int localCount = directory.numLocalLeaves();
  std::vector<int> recordCounts(static_cast<std::size_t>(size), 0);
#if DGSEM_USE_MPI
  checkMpiError(MPI_Allgather(&localCount, 1, MPI_INT, recordCounts.data(), 1,
                              MPI_INT, communicator),
                "MPI_Allgather leaf catalog counts");
#else
  recordCounts[0] = localCount;
#endif
  const std::vector<int> counts = wordCounts(recordCounts);
  const std::vector<int> offsets = displacements(counts);
  const int totalWords = totalCount(counts, offsets);
  if (totalWords / kCatalogWords != directory.numGlobalLeaves()) {
    throw std::logic_error(
        "Distributed leaf catalog owned counts do not match global count.");
  }

  std::vector<std::uint64_t> localWords;
  localWords.reserve(static_cast<std::size_t>(counts[rank]));
  for (const DistributedLeafRecord2D& record : directory.localRecords()) {
    localWords.push_back(static_cast<std::uint64_t>(record.cell.rootId()));
    localWords.push_back(record.cell.mortonPath());
    localWords.push_back(static_cast<std::uint64_t>(record.cell.level()));
    localWords.push_back(static_cast<std::uint64_t>(record.ownerRank));
    localWords.push_back(static_cast<std::uint64_t>(record.globalLeafIndex));
    localWords.push_back(static_cast<std::uint64_t>(record.ownerLocalIndex));
  }
  std::vector<std::uint64_t> gatheredWords(
      static_cast<std::size_t>(totalWords), 0);
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Allgatherv(localWords.empty() ? nullptr : localWords.data(),
                     static_cast<int>(localWords.size()), MPI_UINT64_T,
                     gatheredWords.empty() ? nullptr : gatheredWords.data(),
                     counts.data(), offsets.data(), MPI_UINT64_T,
                     communicator),
      "MPI_Allgatherv leaf catalog records");
#else
  gatheredWords = std::move(localWords);
#endif

  std::vector<DistributedLeafRecord2D> records(
      static_cast<std::size_t>(directory.numGlobalLeaves()));
  std::vector<bool> seen(records.size(), false);
  for (int owner = 0; owner < size; ++owner) {
    std::size_t word = static_cast<std::size_t>(offsets[owner]);
    for (int local = 0; local < recordCounts[owner]; ++local) {
      const auto root =
          static_cast<CellId2D::RootId>(gatheredWords[word++]);
      const CellId2D::MortonPath path = gatheredWords[word++];
      const std::uint64_t levelWord = gatheredWords[word++];
      const std::uint64_t ownerWord = gatheredWords[word++];
      const std::uint64_t globalWord = gatheredWords[word++];
      const std::uint64_t localWord = gatheredWords[word++];
      if (levelWord > static_cast<std::uint64_t>(CellId2D::kMaxLevel) ||
          ownerWord != static_cast<std::uint64_t>(owner) ||
          globalWord >= records.size() ||
          localWord != static_cast<std::uint64_t>(local) ||
          seen[static_cast<std::size_t>(globalWord)]) {
        throw std::logic_error(
            "Distributed leaf catalog received an invalid owned record.");
      }
      seen[static_cast<std::size_t>(globalWord)] = true;
      records[static_cast<std::size_t>(globalWord)] = {
          CellId2D(root, path, static_cast<int>(levelWord)), owner,
          static_cast<int>(globalWord), local};
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
    throw std::logic_error(
        "Distributed leaf catalog is missing an owned record.");
  }
  return DistributedLeafCatalog2D(size, std::move(records));
}

DistributedLeafCatalog2D gatherDistributedLeafCatalogFromOwnedCells2D(
    const std::vector<CellId2D>& locallyOwnedCells,
    MPI_Comm communicator) {
  constexpr int kCellWords = 3;
  int size = 1;
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_size(communicator, &size),
                "MPI_Comm_size refined leaf catalog");
#else
  (void)communicator;
#endif
  if (locallyOwnedCells.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "Refined leaf catalog local count exceeds the MPI int range.");
  }

  std::vector<CellId2D> localCells = locallyOwnedCells;
  std::sort(localCells.begin(), localCells.end());
  if (std::adjacent_find(localCells.begin(), localCells.end()) !=
      localCells.end() ||
      std::any_of(localCells.begin(), localCells.end(),
                  [](const CellId2D& cell) { return !cell.valid(); })) {
    throw std::invalid_argument(
        "Refined leaf catalog contains invalid or duplicate local cells.");
  }

  const int localCount = static_cast<int>(localCells.size());
  std::vector<int> cellCounts(static_cast<std::size_t>(size), 0);
#if DGSEM_USE_MPI
  checkMpiError(MPI_Allgather(&localCount, 1, MPI_INT, cellCounts.data(), 1,
                              MPI_INT, communicator),
                "MPI_Allgather refined leaf counts");
#else
  cellCounts[0] = localCount;
#endif
  std::vector<int> cellOffsets = displacements(cellCounts);
  const int numGlobalLeaves = totalCount(cellCounts, cellOffsets);
  std::vector<int> cellWordCounts(cellCounts.size(), 0);
  for (std::size_t owner = 0; owner < cellCounts.size(); ++owner) {
    if (cellCounts[owner] >
        std::numeric_limits<int>::max() / kCellWords) {
      throw std::overflow_error(
          "Refined leaf catalog word count exceeds the MPI int range.");
    }
    cellWordCounts[owner] = kCellWords * cellCounts[owner];
  }
  const std::vector<int> cellWordOffsets =
      displacements(cellWordCounts);

  std::vector<std::uint64_t> localWords;
  localWords.reserve(kCellWords * localCells.size());
  for (const CellId2D& cell : localCells) {
    localWords.push_back(static_cast<std::uint64_t>(cell.rootId()));
    localWords.push_back(cell.mortonPath());
    localWords.push_back(static_cast<std::uint64_t>(cell.level()));
  }
  std::vector<std::uint64_t> gatheredWords(
      static_cast<std::size_t>(kCellWords * numGlobalLeaves), 0);
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Allgatherv(localWords.empty() ? nullptr : localWords.data(),
                     static_cast<int>(localWords.size()), MPI_UINT64_T,
                     gatheredWords.empty() ? nullptr : gatheredWords.data(),
                     cellWordCounts.data(), cellWordOffsets.data(),
                     MPI_UINT64_T, communicator),
      "MPI_Allgatherv refined owned leaves");
#else
  gatheredWords = std::move(localWords);
#endif

  struct OwnedCell {
    CellId2D cell;
    int ownerRank = -1;
  };
  std::vector<OwnedCell> ownedCells;
  ownedCells.reserve(static_cast<std::size_t>(numGlobalLeaves));
  for (int owner = 0; owner < size; ++owner) {
    std::size_t word =
        static_cast<std::size_t>(cellWordOffsets[
            static_cast<std::size_t>(owner)]);
    for (int local = 0;
         local < cellCounts[static_cast<std::size_t>(owner)]; ++local) {
      const auto root =
          static_cast<CellId2D::RootId>(gatheredWords[word++]);
      const CellId2D::MortonPath path = gatheredWords[word++];
      const std::uint64_t levelWord = gatheredWords[word++];
      if (levelWord >
          static_cast<std::uint64_t>(CellId2D::kMaxLevel)) {
        throw std::logic_error(
            "Refined leaf catalog received an invalid cell level.");
      }
      ownedCells.push_back(
          {CellId2D(root, path, static_cast<int>(levelWord)), owner});
    }
  }
  std::sort(ownedCells.begin(), ownedCells.end(),
            [](const OwnedCell& lhs, const OwnedCell& rhs) {
              return lhs.cell < rhs.cell;
            });
  for (std::size_t index = 1; index < ownedCells.size(); ++index) {
    if (ownedCells[index - 1].cell == ownedCells[index].cell) {
      throw std::logic_error(
          "Refined leaf catalog has multiple owners for one stable cell.");
    }
  }

  std::vector<int> ownerLocalCounts(static_cast<std::size_t>(size), 0);
  std::vector<DistributedLeafRecord2D> records;
  records.reserve(ownedCells.size());
  for (int global = 0; global < numGlobalLeaves; ++global) {
    const OwnedCell& owned =
        ownedCells[static_cast<std::size_t>(global)];
    records.push_back(
        {owned.cell, owned.ownerRank, global,
         ownerLocalCounts[
             static_cast<std::size_t>(owned.ownerRank)]++});
  }
  return DistributedLeafCatalog2D(size, std::move(records));
}

DistributedLeafDirectory2D::DistributedLeafDirectory2D(
    const AdaptiveLeafLayout2D& globalLayout,
    const QuadForestConnectivity2D& globalConnectivity, int rank, int size,
    std::vector<int> ownerRanks)
    : DistributedLeafDirectory2D(
          DistributedLeafCatalog2D(globalLayout, size,
                                   std::move(ownerRanks)),
          globalConnectivity, rank, size) {}

DistributedLeafDirectory2D::DistributedLeafDirectory2D(
    const DistributedLeafCatalog2D& catalog,
    const QuadForestConnectivity2D& globalConnectivity, int rank, int size)
    : rank_(rank), size_(size),
      numGlobalLeaves_(catalog.numGlobalLeaves()) {
  if (size_ <= 0 || rank_ < 0 || rank_ >= size_ ||
      catalog.size() != size_) {
    throw std::invalid_argument(
        "Distributed leaf directory requires a matching rank and catalog.");
  }

  for (const DistributedLeafRecord2D& record : catalog.globalRecords()) {
    maximumGlobalLeafLevel_ =
        std::max(maximumGlobalLeafLevel_, record.cell.level());
  }

  for (const DistributedLeafRecord2D& record : catalog.globalRecords()) {
    if (record.ownerRank == rank_) {
      localIndexByCell_.emplace(record.cell, record.ownerLocalIndex);
      localRecords_.push_back(record);
    }
  }

  const auto appendConformingNeighbor =
      [&](const AdaptiveInterface2D& interface) {
        const int primaryOwner = catalog.ownerOf(interface.primary.cell);
        const int secondaryOwner = catalog.ownerOf(interface.secondary.cell);
        if (primaryOwner == secondaryOwner) {
          return;
        }
        if (primaryOwner == rank_) {
          remoteNeighbors_.push_back(
              {interface.primary, interface.secondary, secondaryOwner, -1,
               DistributedLeafFaceRelation2D::kConforming, -1,
               interface.secondaryNodesReversed, interface.periodic});
        }
        if (secondaryOwner == rank_) {
          remoteNeighbors_.push_back(
              {interface.secondary, interface.primary, primaryOwner, -1,
               DistributedLeafFaceRelation2D::kConforming, -1,
               interface.secondaryNodesReversed, interface.periodic});
        }
      };
  for (const AdaptiveInterface2D& interface :
       globalConnectivity.interfaces) {
    appendConformingNeighbor(interface);
  }

  for (const AdaptiveMortar2D& mortar : globalConnectivity.mortars) {
    const int coarseOwner = catalog.ownerOf(mortar.coarse.cell);
    for (int half = 0; half < 2; ++half) {
      const AdaptiveFace2D& fine =
          mortar.fineFaces[static_cast<std::size_t>(half)];
      const int fineOwner = catalog.ownerOf(fine.cell);
      if (coarseOwner == fineOwner) {
        continue;
      }
      if (coarseOwner == rank_) {
        remoteNeighbors_.push_back(
            {mortar.coarse, fine, fineOwner, -1,
             DistributedLeafFaceRelation2D::kLocalCoarse, half,
             mortar.fineNodesReversed, mortar.periodic});
      }
      if (fineOwner == rank_) {
        remoteNeighbors_.push_back(
            {fine, mortar.coarse, coarseOwner, -1,
             DistributedLeafFaceRelation2D::kLocalFine, half,
             mortar.fineNodesReversed, mortar.periodic});
      }
    }
  }
  std::sort(remoteNeighbors_.begin(), remoteNeighbors_.end(), neighborLess);

  std::vector<CellId2D> ghostCells;
  ghostCells.reserve(remoteNeighbors_.size());
  for (const DistributedLeafNeighbor2D& neighbor : remoteNeighbors_) {
    ghostCells.push_back(neighbor.remoteFace.cell);
  }
  std::sort(ghostCells.begin(), ghostCells.end(),
            [&](const CellId2D& lhs, const CellId2D& rhs) {
              const int lhsOwner = catalog.ownerOf(lhs);
              const int rhsOwner = catalog.ownerOf(rhs);
              return lhsOwner != rhsOwner ? lhsOwner < rhsOwner : lhs < rhs;
            });
  ghostCells.erase(std::unique(ghostCells.begin(), ghostCells.end()),
                   ghostCells.end());

  ghostRecords_.reserve(ghostCells.size());
  for (int ghost = 0; ghost < static_cast<int>(ghostCells.size()); ++ghost) {
    const DistributedLeafRecord2D& record =
        catalog.record(ghostCells[static_cast<std::size_t>(ghost)]);
    ghostIndexByCell_.emplace(record.cell, ghost);
    ghostRecords_.push_back({record.cell, record.ownerRank,
                             record.globalLeafIndex,
                             record.ownerLocalIndex, ghost});
  }
  for (DistributedLeafNeighbor2D& neighbor : remoteNeighbors_) {
    neighbor.ghostIndex = ghostIndex(neighbor.remoteFace.cell);
  }
  for (const GhostLeafRecord2D& ghost : ghostRecords_) {
    if (neighborRanks_.empty() || neighborRanks_.back() != ghost.ownerRank) {
      neighborRanks_.push_back(ghost.ownerRank);
    }
  }

  std::set<CellId2D> haloCells;
  const auto appendHalo = [&](const CellId2D& cell) {
    if (!owns(cell) && !isGhost(cell)) {
      haloCells.insert(cell);
    }
  };
  for (const AdaptiveMortar2D& mortar : globalConnectivity.mortars) {
    if (!owns(mortar.coarse.cell) &&
        !owns(mortar.fineFaces[0].cell) &&
        !owns(mortar.fineFaces[1].cell)) {
      continue;
    }
    appendHalo(mortar.coarse.cell);
    appendHalo(mortar.fineFaces[0].cell);
    appendHalo(mortar.fineFaces[1].cell);
  }
  std::vector<CellId2D> sortedHalo(haloCells.begin(), haloCells.end());
  std::sort(sortedHalo.begin(), sortedHalo.end(),
            [&](const CellId2D& lhs, const CellId2D& rhs) {
              const int lhsOwner = catalog.ownerOf(lhs);
              const int rhsOwner = catalog.ownerOf(rhs);
              return lhsOwner != rhsOwner ? lhsOwner < rhsOwner : lhs < rhs;
            });
  haloRecords_.reserve(sortedHalo.size());
  for (int halo = 0; halo < static_cast<int>(sortedHalo.size()); ++halo) {
    const DistributedLeafRecord2D& record =
        catalog.record(sortedHalo[static_cast<std::size_t>(halo)]);
    haloIndexByCell_.emplace(record.cell, halo);
    haloRecords_.push_back({record.cell, record.ownerRank,
                            record.globalLeafIndex,
                            record.ownerLocalIndex, halo});
  }

  validate(catalog, globalConnectivity);
}

bool DistributedLeafDirectory2D::contains(
    const CellId2D& cell) const noexcept {
  return owns(cell) || isGhost(cell) || isHalo(cell);
}

bool DistributedLeafDirectory2D::owns(
    const CellId2D& cell) const noexcept {
  return localIndexByCell_.find(cell) != localIndexByCell_.end();
}

bool DistributedLeafDirectory2D::isGhost(
    const CellId2D& cell) const noexcept {
  return ghostIndexByCell_.find(cell) != ghostIndexByCell_.end();
}

bool DistributedLeafDirectory2D::isHalo(
    const CellId2D& cell) const noexcept {
  return haloIndexByCell_.find(cell) != haloIndexByCell_.end();
}

int DistributedLeafDirectory2D::ownerOf(const CellId2D& cell) const {
  if (owns(cell)) {
    return localRecords_[static_cast<std::size_t>(localIndex(cell))].ownerRank;
  }
  if (isGhost(cell)) {
    return ghostRecords_[static_cast<std::size_t>(ghostIndex(cell))].ownerRank;
  }
  if (isHalo(cell)) {
    return haloRecords_[static_cast<std::size_t>(haloIndex(cell))].ownerRank;
  }
  throw std::out_of_range(
      "Distributed leaf directory does not contain the requested cell.");
}

int DistributedLeafDirectory2D::globalIndex(const CellId2D& cell) const {
  if (owns(cell)) {
    return localRecords_[static_cast<std::size_t>(localIndex(cell))]
        .globalLeafIndex;
  }
  if (isGhost(cell)) {
    return ghostRecords_[static_cast<std::size_t>(ghostIndex(cell))]
        .globalLeafIndex;
  }
  if (isHalo(cell)) {
    return haloRecords_[static_cast<std::size_t>(haloIndex(cell))]
        .globalLeafIndex;
  }
  throw std::out_of_range(
      "Distributed leaf directory has no global index for the cell.");
}

int DistributedLeafDirectory2D::localIndex(const CellId2D& cell) const {
  const auto found = localIndexByCell_.find(cell);
  if (found == localIndexByCell_.end()) {
    throw std::out_of_range(
        "Distributed leaf local index requested for an unowned cell.");
  }
  return found->second;
}

int DistributedLeafDirectory2D::ghostIndex(const CellId2D& cell) const {
  const auto found = ghostIndexByCell_.find(cell);
  if (found == ghostIndexByCell_.end()) {
    throw std::out_of_range(
        "Distributed leaf ghost index requested for a nonghost cell.");
  }
  return found->second;
}

int DistributedLeafDirectory2D::haloIndex(const CellId2D& cell) const {
  const auto found = haloIndexByCell_.find(cell);
  if (found == haloIndexByCell_.end()) {
    throw std::out_of_range(
        "Distributed leaf halo index requested for a nonhalo cell.");
  }
  return found->second;
}

void DistributedLeafDirectory2D::validate(
    const DistributedLeafCatalog2D& catalog,
    const QuadForestConnectivity2D& globalConnectivity) const {
  if (catalog.size() != size_ ||
      catalog.numGlobalLeaves() != numGlobalLeaves_ ||
      static_cast<int>(localIndexByCell_.size()) != numLocalLeaves() ||
      static_cast<int>(ghostIndexByCell_.size()) != numGhostLeaves() ||
      static_cast<int>(haloIndexByCell_.size()) != numHaloLeaves()) {
    throw std::logic_error(
        "Distributed leaf directory compact view size mismatch.");
  }

  for (int local = 0; local < numLocalLeaves(); ++local) {
    const DistributedLeafRecord2D& leaf =
        localRecords_[static_cast<std::size_t>(local)];
    const DistributedLeafRecord2D& global = catalog.record(leaf.cell);
    if (leaf.ownerRank != rank_ || leaf.ownerLocalIndex != local ||
        leaf.globalLeafIndex != global.globalLeafIndex ||
        global.ownerRank != leaf.ownerRank || !owns(leaf.cell)) {
      throw std::logic_error(
          "Distributed leaf directory owned record invariant failed.");
    }
  }

  std::set<CellId2D> referencedGhosts;
  for (const DistributedLeafNeighbor2D& neighbor : remoteNeighbors_) {
    if (!owns(neighbor.localFace.cell) || owns(neighbor.remoteFace.cell) ||
        !isGhost(neighbor.remoteFace.cell) ||
        neighbor.neighborRank != catalog.ownerOf(neighbor.remoteFace.cell) ||
        neighbor.neighborRank == rank_ ||
        neighbor.ghostIndex != ghostIndex(neighbor.remoteFace.cell)) {
      throw std::logic_error(
          "Distributed leaf directory remote neighbor invariant failed.");
    }
    if (neighbor.relation == DistributedLeafFaceRelation2D::kConforming) {
      if (neighbor.mortarHalf != -1 ||
          neighbor.localFace.cell.level() !=
              neighbor.remoteFace.cell.level()) {
        throw std::logic_error(
            "Distributed conforming leaf neighbor metadata is inconsistent.");
      }
    } else if (neighbor.mortarHalf < 0 || neighbor.mortarHalf > 1 ||
               std::abs(neighbor.localFace.cell.level() -
                        neighbor.remoteFace.cell.level()) != 1) {
      throw std::logic_error(
          "Distributed mortar leaf neighbor metadata is inconsistent.");
    }
    referencedGhosts.insert(neighbor.remoteFace.cell);
  }
  if (referencedGhosts.size() != ghostRecords_.size()) {
    throw std::logic_error(
        "Distributed leaf directory contains an unreferenced ghost.");
  }
  for (int ghost = 0; ghost < numGhostLeaves(); ++ghost) {
    const GhostLeafRecord2D& leaf =
        ghostRecords_[static_cast<std::size_t>(ghost)];
    const DistributedLeafRecord2D& global = catalog.record(leaf.cell);
    if (leaf.ownerRank == rank_ || leaf.ghostIndex != ghost ||
        leaf.ownerRank != global.ownerRank ||
        leaf.ownerLocalIndex != global.ownerLocalIndex ||
        leaf.globalLeafIndex != global.globalLeafIndex ||
        owns(leaf.cell) || !isGhost(leaf.cell)) {
      throw std::logic_error(
          "Distributed leaf directory ghost record invariant failed.");
    }
  }

  std::set<CellId2D> referencedHalos;
  for (const AdaptiveMortar2D& mortar : globalConnectivity.mortars) {
    if (!owns(mortar.coarse.cell) &&
        !owns(mortar.fineFaces[0].cell) &&
        !owns(mortar.fineFaces[1].cell)) {
      continue;
    }
    for (const CellId2D& cell :
         {mortar.coarse.cell, mortar.fineFaces[0].cell,
          mortar.fineFaces[1].cell}) {
      if (!owns(cell) && !isGhost(cell)) {
        referencedHalos.insert(cell);
      }
    }
  }
  if (referencedHalos.size() != haloRecords_.size()) {
    throw std::logic_error(
        "Distributed leaf directory contains an unreferenced halo.");
  }
  for (int halo = 0; halo < numHaloLeaves(); ++halo) {
    const HaloLeafRecord2D& leaf =
        haloRecords_[static_cast<std::size_t>(halo)];
    const DistributedLeafRecord2D& global = catalog.record(leaf.cell);
    if (leaf.ownerRank == rank_ || leaf.haloIndex != halo ||
        leaf.ownerRank != global.ownerRank ||
        leaf.ownerLocalIndex != global.ownerLocalIndex ||
        leaf.globalLeafIndex != global.globalLeafIndex ||
        owns(leaf.cell) || isGhost(leaf.cell) || !isHalo(leaf.cell)) {
      throw std::logic_error(
          "Distributed leaf directory halo record invariant failed.");
    }
  }

  for (const AdaptiveInterface2D& interface : globalConnectivity.interfaces) {
    if (!catalog.contains(interface.primary.cell) ||
        !catalog.contains(interface.secondary.cell)) {
      throw std::logic_error(
          "Distributed connectivity references an unknown catalog leaf.");
    }
  }
  for (const AdaptiveMortar2D& mortar : globalConnectivity.mortars) {
    if (!catalog.contains(mortar.coarse.cell) ||
        !catalog.contains(mortar.fineFaces[0].cell) ||
        !catalog.contains(mortar.fineFaces[1].cell)) {
      throw std::logic_error(
          "Distributed mortar references an unknown catalog leaf.");
    }
  }
}

}  // namespace dgsem
