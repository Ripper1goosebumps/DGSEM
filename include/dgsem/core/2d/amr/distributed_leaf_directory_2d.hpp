#pragma once

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace dgsem {

// Ownership metadata remains separate from AdaptiveLeafLayout2D so serial AMR
// stays rank agnostic. The global leaf index follows the stable root-major
// Morton ordering; ownerLocalIndex is the compact element index on ownerRank.
struct DistributedLeafRecord2D {
  CellId2D cell;
  int ownerRank = -1;
  int globalLeafIndex = -1;
  int ownerLocalIndex = -1;
};

struct GhostLeafRecord2D {
  CellId2D cell;
  int ownerRank = -1;
  int globalLeafIndex = -1;
  int ownerLocalIndex = -1;
  int ghostIndex = -1;
};

// A topology halo has no solution trace or geometry column on this rank. It
// is retained only when a locally relevant coarse/fine mortar needs the third
// leaf stable ID to describe the complete mortar topology.
struct HaloLeafRecord2D {
  CellId2D cell;
  int ownerRank = -1;
  int globalLeafIndex = -1;
  int ownerLocalIndex = -1;
  int haloIndex = -1;
};

enum class DistributedLeafFaceRelation2D {
  kConforming,
  kLocalCoarse,
  kLocalFine,
};

// One locally owned face-to-ghost relation. A coarse/fine mortar contributes
// one relation per fine face, allowing its two fine leaves to live on
// different ranks. remoteNodesReversed preserves the orientation metadata of
// the global adaptive connectivity for the later trace exchange layer.
struct DistributedLeafNeighbor2D {
  AdaptiveFace2D localFace;
  AdaptiveFace2D remoteFace;
  int neighborRank = -1;
  int ghostIndex = -1;
  DistributedLeafFaceRelation2D relation =
      DistributedLeafFaceRelation2D::kConforming;
  int mortarHalf = -1;
  bool remoteNodesReversed = false;
  bool periodic = false;
};

// Produce a deterministic contiguous partition of the global Morton leaf
// ordering. Counts differ by at most one and empty ranks are supported.
std::vector<int> makeUniformMortonLeafOwners2D(int numGlobalLeaves,
                                               int numRanks);

// Temporary, globally replicated stable-ID/ownership publication. A catalog
// is formed only while publishing a new mesh (initialization, AMR,
// repartitioning, or restart) and is not retained by the time-stepping state.
class DistributedLeafCatalog2D final {
 public:
  DistributedLeafCatalog2D(
      const AdaptiveLeafLayout2D& globalLayout, int size,
      std::vector<int> ownerRanks = {});

  int size() const noexcept { return size_; }
  int numGlobalLeaves() const noexcept {
    return static_cast<int>(globalRecords_.size());
  }
  const std::vector<DistributedLeafRecord2D>& globalRecords() const noexcept {
    return globalRecords_;
  }
  bool contains(const CellId2D& cell) const noexcept;
  int ownerOf(const CellId2D& cell) const;
  int globalIndex(const CellId2D& cell) const;
  const DistributedLeafRecord2D& record(const CellId2D& cell) const;
  std::vector<int> ownerRanks() const;
  std::vector<CellId2D> leafCells() const;
  void validate(const AdaptiveLeafLayout2D& globalLayout) const;

 private:
  DistributedLeafCatalog2D(
      int size, std::vector<DistributedLeafRecord2D> globalRecords);

  int size_ = 1;
  std::vector<DistributedLeafRecord2D> globalRecords_;
  std::unordered_map<CellId2D, int, CellId2DHash> globalIndexByCell_;

  friend DistributedLeafCatalog2D gatherDistributedLeafCatalog2D(
      const class DistributedLeafDirectory2D& directory,
      MPI_Comm communicator);
  friend DistributedLeafCatalog2D
  gatherDistributedLeafCatalogFromOwnedCells2D(
      const std::vector<CellId2D>& locallyOwnedCells,
      MPI_Comm communicator);
};

// Collective transaction helper. Only owned records are communicated; the
// persistent ghost/halo views are deliberately excluded from the catalog.
DistributedLeafCatalog2D gatherDistributedLeafCatalog2D(
    const class DistributedLeafDirectory2D& directory,
    MPI_Comm communicator = MPI_COMM_WORLD);

// Transaction publication after owner-local refinement. Each rank supplies
// only its new owned leaves; the collective reconstructs stable global Morton
// indices and owner-local indices. No AMR request/decision array is exchanged.
DistributedLeafCatalog2D gatherDistributedLeafCatalogFromOwnedCells2D(
    const std::vector<CellId2D>& locallyOwnedCells,
    MPI_Comm communicator = MPI_COMM_WORLD);

// Persistent rank-local directory. It contains owned leaves, face ghosts and
// topology-only halo leaves, plus the face-exchange relations between them.
// It intentionally stores no replicated global record vector.
class DistributedLeafDirectory2D final {
 public:
  DistributedLeafDirectory2D(
      const AdaptiveLeafLayout2D& globalLayout,
      const QuadForestConnectivity2D& globalConnectivity,
      int rank, int size, std::vector<int> ownerRanks = {});
  DistributedLeafDirectory2D(
      const DistributedLeafCatalog2D& catalog,
      const QuadForestConnectivity2D& globalConnectivity,
      int rank, int size);

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  int numGlobalLeaves() const noexcept { return numGlobalLeaves_; }
  int maximumGlobalLeafLevel() const noexcept {
    return maximumGlobalLeafLevel_;
  }
  int numLocalLeaves() const noexcept {
    return static_cast<int>(localRecords_.size());
  }
  int numOwnedLeaves() const noexcept { return numLocalLeaves(); }
  int numGhostLeaves() const noexcept {
    return static_cast<int>(ghostRecords_.size());
  }
  int numHaloLeaves() const noexcept {
    return static_cast<int>(haloRecords_.size());
  }

  const std::vector<DistributedLeafRecord2D>& localRecords() const noexcept {
    return localRecords_;
  }
  const std::vector<DistributedLeafRecord2D>& ownedRecords() const noexcept {
    return localRecords_;
  }
  const std::vector<GhostLeafRecord2D>& ghostRecords() const noexcept {
    return ghostRecords_;
  }
  const std::vector<HaloLeafRecord2D>& haloRecords() const noexcept {
    return haloRecords_;
  }
  const std::vector<DistributedLeafNeighbor2D>& remoteNeighbors()
      const noexcept {
    return remoteNeighbors_;
  }
  const std::vector<int>& neighborRanks() const noexcept {
    return neighborRanks_;
  }

  bool contains(const CellId2D& cell) const noexcept;
  bool owns(const CellId2D& cell) const noexcept;
  bool isGhost(const CellId2D& cell) const noexcept;
  bool isHalo(const CellId2D& cell) const noexcept;
  int ownerOf(const CellId2D& cell) const;
  int globalIndex(const CellId2D& cell) const;
  int localIndex(const CellId2D& cell) const;
  int ghostIndex(const CellId2D& cell) const;
  int haloIndex(const CellId2D& cell) const;

  void validate(
      const DistributedLeafCatalog2D& catalog,
      const QuadForestConnectivity2D& globalConnectivity) const;

 private:
  int rank_ = 0;
  int size_ = 1;
  int numGlobalLeaves_ = 0;
  int maximumGlobalLeafLevel_ = 0;
  std::vector<DistributedLeafRecord2D> localRecords_;
  std::vector<GhostLeafRecord2D> ghostRecords_;
  std::vector<HaloLeafRecord2D> haloRecords_;
  std::vector<DistributedLeafNeighbor2D> remoteNeighbors_;
  std::vector<int> neighborRanks_;
  std::unordered_map<CellId2D, int, CellId2DHash> localIndexByCell_;
  std::unordered_map<CellId2D, int, CellId2DHash> ghostIndexByCell_;
  std::unordered_map<CellId2D, int, CellId2DHash> haloIndexByCell_;
};

}  // namespace dgsem
