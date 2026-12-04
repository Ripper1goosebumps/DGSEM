#pragma once
#include "dgsem/core/3d/amr/adaptive_leaf_data_3d.hpp"
#include <cstdint>
#include <unordered_map>

namespace dgsem {
// Root-major lower-corner Morton key, using 63 path bits (21 levels).
// {numRoots,0} is the global end sentinel; repeated boundaries allow empty
// ranks.
struct MortonBoundary3D {
  CellId3D::RootId root = 0;
  std::uint64_t anchor = 0;
  friend bool operator<(const MortonBoundary3D& a, const MortonBoundary3D& b) {
    return a.root != b.root ? a.root < b.root : a.anchor < b.anchor;
  }
  friend bool operator==(const MortonBoundary3D& a, const MortonBoundary3D& b) {
    return a.root == b.root && a.anchor == b.anchor;
  }
};
MortonBoundary3D mortonBegin3D(const CellId3D& cell);
MortonBoundary3D mortonEnd3D(const CellId3D& cell);
class MortonPartition3D final {
 public:
  MortonPartition3D(std::size_t roots,
                    std::vector<MortonBoundary3D> boundaries);
  int numRanks() const noexcept {
    return static_cast<int>(boundaries_.size() - 1);
  }
  const std::vector<MortonBoundary3D>& boundaries() const noexcept {
    return boundaries_;
  }
  // A queried leaf must lie wholly in one rank interval. A parent spanning
  // multiple ranks is rejected; its anchor alone is not its ownership.
  int ownerOf(const CellId3D& leaf) const;

 private:
  std::size_t roots_;
  std::vector<MortonBoundary3D> boundaries_;
};
enum class DistributedLocalLeafKind3D { kOwned, kFaceGhost, kTopologyHalo };
struct DistributedLocalLeaf3D {
  CellId3D cell;
  int ownerRank = -1;
  DistributedLocalLeafKind3D kind = DistributedLocalLeafKind3D::kTopologyHalo;
};
// Persistent owner-local storage contract; no global leaf or owner vector.
// This first batch performs no MPI exchange, partition construction or
// migration.
class DistributedLocalLeafForest3D final {
 public:
  DistributedLocalLeafForest3D(std::size_t roots, std::uint64_t globalLeaves,
                               int rank, int size,
                               std::vector<DistributedLocalLeaf3D> leaves);
  std::size_t numRoots() const noexcept { return roots_; }
  std::uint64_t numGlobalLeaves() const noexcept { return globalLeaves_; }
  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  const std::vector<CellId3D>& ownedCells() const noexcept { return owned_; }
  const std::vector<CellId3D>& faceGhostCells() const noexcept {
    return ghosts_;
  }
  const std::vector<CellId3D>& topologyHaloCells() const noexcept {
    return halos_;
  }
  const AdaptiveLeafLayout3D& knownLayout() const noexcept { return layout_; }
  AdaptiveLeafLayout3D ownedLayout() const { return {roots_, owned_}; }
  bool owns(const CellId3D& id) const noexcept;
  int ownerOf(const CellId3D& id) const;

 private:
  std::size_t roots_;
  std::uint64_t globalLeaves_;
  int rank_, size_;
  AdaptiveLeafLayout3D layout_;
  std::vector<CellId3D> owned_, ghosts_, halos_;
  std::unordered_map<CellId3D, int, CellId3DHash> owners_;
};
class DistributedAdaptiveMeshStorage3D final {
 public:
  DistributedAdaptiveMeshStorage3D(const Mesh3D& roots,
                                   const OrthonormalLegendre3D& reference,
                                   DistributedLocalLeafForest3D forest);
  const DistributedLocalLeafForest3D& forest() const noexcept {
    return forest_;
  }
  const AdaptiveLeafGeometry3D& ownedGeometry() const noexcept {
    return ownedGeometry_;
  }
  const AdaptiveLeafGeometry3D& faceGhostGeometry() const noexcept {
    return ghostGeometry_;
  }

 private:
  DistributedLocalLeafForest3D forest_;
  AdaptiveLeafGeometry3D ownedGeometry_, ghostGeometry_;
};
} // namespace dgsem
