#pragma once

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace dgsem {

enum class DistributedLocalLeafKind2D {
  kOwned,
  kFaceGhost,
  kTopologyHalo,
};

struct DistributedLocalLeaf2D {
  CellId2D cell;
  int ownerRank = -1;
  DistributedLocalLeafKind2D kind =
      DistributedLocalLeafKind2D::kTopologyHalo;
};

// Rank-local leaf set. Face ghosts share an interface or mortar half with an
// owned leaf. Topology-halo leaves are additional stable IDs needed to retain
// a complete three-face mortar record, but have no solution or geometry
// storage on this rank.
class DistributedLocalLeafForest2D final {
 public:
  DistributedLocalLeafForest2D() = default;
  DistributedLocalLeafForest2D(
      std::size_t numRoots, int numGlobalLeaves,
      std::vector<DistributedLocalLeaf2D> leaves);

  std::size_t numRoots() const noexcept { return numRoots_; }
  int numGlobalLeaves() const noexcept { return numGlobalLeaves_; }
  int numOwnedLeaves() const noexcept {
    return static_cast<int>(ownedCells_.size());
  }
  int numFaceGhostLeaves() const noexcept {
    return static_cast<int>(faceGhostCells_.size());
  }
  int numTopologyHaloLeaves() const noexcept {
    return static_cast<int>(topologyHaloCells_.size());
  }

  const std::vector<CellId2D>& ownedCells() const noexcept {
    return ownedCells_;
  }
  const std::vector<CellId2D>& faceGhostCells() const noexcept {
    return faceGhostCells_;
  }
  const std::vector<CellId2D>& topologyHaloCells() const noexcept {
    return topologyHaloCells_;
  }

  bool contains(const CellId2D& cell) const noexcept;
  bool owns(const CellId2D& cell) const noexcept;
  bool isFaceGhost(const CellId2D& cell) const noexcept;
  bool isTopologyHalo(const CellId2D& cell) const noexcept;
  int ownerOf(const CellId2D& cell) const;
  DistributedLocalLeafKind2D kindOf(const CellId2D& cell) const;
  int minimumKnownLeafLevel() const noexcept;
  int maximumKnownLeafLevel() const noexcept;
  void validate(int rank, int size) const;

 private:
  std::size_t numRoots_ = 0;
  int numGlobalLeaves_ = 0;
  std::vector<CellId2D> ownedCells_;
  std::vector<CellId2D> faceGhostCells_;
  std::vector<CellId2D> topologyHaloCells_;
  std::unordered_map<CellId2D, DistributedLocalLeaf2D, CellId2DHash>
      leafByCell_;
};

// Rank-local mesh storage. The root-mesh constructor generates only owned and
// face-ghost geometry columns. The replicated-geometry constructor remains as
// a compatibility adapter for older distributed operator call sites.
class DistributedAdaptiveMeshStorage2D final {
 public:
  DistributedAdaptiveMeshStorage2D(
      const AdaptiveLeafGeometry2D& globalGeometry,
      const QuadForestConnectivity2D& globalConnectivity,
      const DistributedLeafDirectory2D& directory);
  DistributedAdaptiveMeshStorage2D(
      const Mesh2D& rootMesh,
      const OrthonormalLegendre2D& reference,
      const DGSEMAMRTransfer2D& transfer,
      const QuadForestConnectivity2D& globalConnectivity,
      const DistributedLeafDirectory2D& directory);

  const DistributedLocalLeafForest2D& forest() const noexcept {
    return forest_;
  }
  const ElementGeometryCache2D& ownedGeometry() const noexcept {
    return ownedGeometry_;
  }
  const ElementGeometryCache2D& faceGhostGeometry() const noexcept {
    return faceGhostGeometry_;
  }
  const QuadForestConnectivity2D& connectivity() const noexcept {
    return connectivity_;
  }

  std::size_t numCoveredOwnedFaces() const noexcept {
    return numCoveredOwnedFaces_;
  }
  void validate(const DistributedLeafDirectory2D& directory) const;

 private:
  DistributedLocalLeafForest2D forest_;
  ElementGeometryCache2D ownedGeometry_;
  ElementGeometryCache2D faceGhostGeometry_;
  QuadForestConnectivity2D connectivity_;
  std::size_t numCoveredOwnedFaces_ = 0;
};

}  // namespace dgsem
