#include "dgsem/core/2d/amr/distributed_adaptive_mesh_storage_2d.hpp"

#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

Eigen::MatrixXd extractColumns(const Eigen::MatrixXd& global,
                               const std::vector<int>& columns) {
  Eigen::MatrixXd local(global.rows(), static_cast<int>(columns.size()));
  for (int localColumn = 0;
       localColumn < static_cast<int>(columns.size()); ++localColumn) {
    const int globalColumn = columns[static_cast<std::size_t>(localColumn)];
    if (globalColumn < 0 || globalColumn >= global.cols()) {
      throw std::out_of_range(
          "Distributed local geometry column is outside global storage.");
    }
    local.col(localColumn) = global.col(globalColumn);
  }
  return local;
}

ElementGeometryCache2D extractGeometry(
    const ElementGeometryCache2D& global,
    const std::vector<int>& columns) {
  ElementGeometryCache2D local;
  local.x = extractColumns(global.x, columns);
  local.y = extractColumns(global.y, columns);
  local.xr = extractColumns(global.xr, columns);
  local.xs = extractColumns(global.xs, columns);
  local.yr = extractColumns(global.yr, columns);
  local.ys = extractColumns(global.ys, columns);
  local.jacobian = extractColumns(global.jacobian, columns);
  local.rx = extractColumns(global.rx, columns);
  local.sx = extractColumns(global.sx, columns);
  local.ry = extractColumns(global.ry, columns);
  local.sy = extractColumns(global.sy, columns);
  local.faceNodeX = extractColumns(global.faceNodeX, columns);
  local.faceNodeY = extractColumns(global.faceNodeY, columns);
  local.faceNormalsX = extractColumns(global.faceNormalsX, columns);
  local.faceNormalsY = extractColumns(global.faceNormalsY, columns);
  local.faceJacobians = extractColumns(global.faceJacobians, columns);
  return local;
}

void requireGeometryColumns(const ElementGeometryCache2D& geometry,
                            int expectedColumns, const char* context) {
  const auto require = [&](const Eigen::MatrixXd& values,
                           const char* name) {
    if (values.cols() != expectedColumns) {
      throw std::logic_error(std::string(context) + " " + name +
                             " column count mismatch.");
    }
  };
  require(geometry.x, "x");
  require(geometry.y, "y");
  require(geometry.xr, "xr");
  require(geometry.xs, "xs");
  require(geometry.yr, "yr");
  require(geometry.ys, "ys");
  require(geometry.jacobian, "jacobian");
  require(geometry.rx, "rx");
  require(geometry.sx, "sx");
  require(geometry.ry, "ry");
  require(geometry.sy, "sy");
  require(geometry.faceNodeX, "faceNodeX");
  require(geometry.faceNodeY, "faceNodeY");
  require(geometry.faceNormalsX, "faceNormalsX");
  require(geometry.faceNormalsY, "faceNormalsY");
  require(geometry.faceJacobians, "faceJacobians");
}

bool mortarTouchesOwned(const AdaptiveMortar2D& mortar,
                        const DistributedLeafDirectory2D& directory) {
  return directory.owns(mortar.coarse.cell) ||
         directory.owns(mortar.fineFaces[0].cell) ||
         directory.owns(mortar.fineFaces[1].cell);
}

struct LocalTopologyData2D {
  DistributedLocalLeafForest2D forest;
  QuadForestConnectivity2D connectivity;
};

LocalTopologyData2D buildLocalTopology(
    std::size_t numRoots,
    const QuadForestConnectivity2D& globalConnectivity,
    const DistributedLeafDirectory2D& directory) {
  std::vector<DistributedLocalLeaf2D> localLeaves;
  localLeaves.reserve(static_cast<std::size_t>(
      directory.numLocalLeaves() + directory.numGhostLeaves()));
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    localLeaves.push_back(
        {leaf.cell, leaf.ownerRank, DistributedLocalLeafKind2D::kOwned});
  }

  std::set<CellId2D> faceGhostCells;
  for (const GhostLeafRecord2D& ghost : directory.ghostRecords()) {
    faceGhostCells.insert(ghost.cell);
    localLeaves.push_back({ghost.cell, ghost.ownerRank,
                           DistributedLocalLeafKind2D::kFaceGhost});
  }

  LocalTopologyData2D result;
  for (const AdaptiveInterface2D& interface :
       globalConnectivity.interfaces) {
    if (directory.owns(interface.primary.cell) ||
        directory.owns(interface.secondary.cell)) {
      result.connectivity.interfaces.push_back(interface);
    }
  }
  for (const AdaptiveBoundaryFace2D& boundary :
       globalConnectivity.boundaryFaces) {
    if (directory.owns(boundary.face.cell)) {
      result.connectivity.boundaryFaces.push_back(boundary);
    }
  }
  for (const AdaptiveMortar2D& mortar : globalConnectivity.mortars) {
    if (mortarTouchesOwned(mortar, directory)) {
      result.connectivity.mortars.push_back(mortar);
    }
  }

  for (const HaloLeafRecord2D& halo : directory.haloRecords()) {
    localLeaves.push_back({halo.cell, halo.ownerRank,
                           DistributedLocalLeafKind2D::kTopologyHalo});
  }

  result.forest = DistributedLocalLeafForest2D(
      numRoots, directory.numGlobalLeaves(), std::move(localLeaves));
  return result;
}

}  // namespace

DistributedLocalLeafForest2D::DistributedLocalLeafForest2D(
    std::size_t numRoots, int numGlobalLeaves,
    std::vector<DistributedLocalLeaf2D> leaves)
    : numRoots_(numRoots), numGlobalLeaves_(numGlobalLeaves) {
  if (numRoots_ == 0 ||
      numRoots_ > static_cast<std::size_t>(CellId2D::kInvalidRootId) ||
      numGlobalLeaves_ < 0) {
    throw std::invalid_argument(
        "Distributed local forest root/global count is invalid.");
  }
  leafByCell_.reserve(leaves.size());
  for (const DistributedLocalLeaf2D& leaf : leaves) {
    if (!leaf.cell.valid() || leaf.cell.rootId() >= numRoots_ ||
        leaf.ownerRank < 0 ||
        !leafByCell_.emplace(leaf.cell, leaf).second) {
      throw std::invalid_argument(
          "Distributed local forest contains invalid or duplicate leaves.");
    }
    switch (leaf.kind) {
      case DistributedLocalLeafKind2D::kOwned:
        ownedCells_.push_back(leaf.cell);
        break;
      case DistributedLocalLeafKind2D::kFaceGhost:
        faceGhostCells_.push_back(leaf.cell);
        break;
      case DistributedLocalLeafKind2D::kTopologyHalo:
        topologyHaloCells_.push_back(leaf.cell);
        break;
    }
  }
}

bool DistributedLocalLeafForest2D::contains(
    const CellId2D& cell) const noexcept {
  return leafByCell_.find(cell) != leafByCell_.end();
}

bool DistributedLocalLeafForest2D::owns(
    const CellId2D& cell) const noexcept {
  const auto found = leafByCell_.find(cell);
  return found != leafByCell_.end() &&
         found->second.kind == DistributedLocalLeafKind2D::kOwned;
}

bool DistributedLocalLeafForest2D::isFaceGhost(
    const CellId2D& cell) const noexcept {
  const auto found = leafByCell_.find(cell);
  return found != leafByCell_.end() &&
         found->second.kind == DistributedLocalLeafKind2D::kFaceGhost;
}

bool DistributedLocalLeafForest2D::isTopologyHalo(
    const CellId2D& cell) const noexcept {
  const auto found = leafByCell_.find(cell);
  return found != leafByCell_.end() &&
         found->second.kind == DistributedLocalLeafKind2D::kTopologyHalo;
}

int DistributedLocalLeafForest2D::ownerOf(const CellId2D& cell) const {
  const auto found = leafByCell_.find(cell);
  if (found == leafByCell_.end()) {
    throw std::out_of_range(
        "Distributed local forest does not contain the requested leaf.");
  }
  return found->second.ownerRank;
}

DistributedLocalLeafKind2D DistributedLocalLeafForest2D::kindOf(
    const CellId2D& cell) const {
  const auto found = leafByCell_.find(cell);
  if (found == leafByCell_.end()) {
    throw std::out_of_range(
        "Distributed local forest does not contain the requested leaf.");
  }
  return found->second.kind;
}

int DistributedLocalLeafForest2D::minimumKnownLeafLevel() const noexcept {
  if (leafByCell_.empty()) {
    return 0;
  }
  int minimum = CellId2D::kMaxLevel;
  for (const auto& entry : leafByCell_) {
    minimum = std::min(minimum, entry.first.level());
  }
  return minimum;
}

int DistributedLocalLeafForest2D::maximumKnownLeafLevel() const noexcept {
  int maximum = 0;
  for (const auto& entry : leafByCell_) {
    maximum = std::max(maximum, entry.first.level());
  }
  return maximum;
}

void DistributedLocalLeafForest2D::validate(int rank, int size) const {
  if (size <= 0 || rank < 0 || rank >= size || numRoots_ == 0 ||
      numGlobalLeaves_ < numOwnedLeaves()) {
    throw std::logic_error(
        "Distributed local forest communicator/count invariant failed.");
  }
  std::size_t counted = 0;
  for (const auto& entry : leafByCell_) {
    const DistributedLocalLeaf2D& leaf = entry.second;
    if (leaf.cell != entry.first || leaf.ownerRank < 0 ||
        leaf.ownerRank >= size ||
        (leaf.kind == DistributedLocalLeafKind2D::kOwned) !=
            (leaf.ownerRank == rank)) {
      throw std::logic_error(
          "Distributed local forest ownership invariant failed.");
    }
    ++counted;
  }
  if (counted != ownedCells_.size() + faceGhostCells_.size() +
                     topologyHaloCells_.size()) {
    throw std::logic_error(
        "Distributed local forest leaf category count mismatch.");
  }
}

DistributedAdaptiveMeshStorage2D::DistributedAdaptiveMeshStorage2D(
    const AdaptiveLeafGeometry2D& globalGeometry,
    const QuadForestConnectivity2D& globalConnectivity,
    const DistributedLeafDirectory2D& directory) {
  std::vector<int> ownedColumns;
  ownedColumns.reserve(
      static_cast<std::size_t>(directory.numLocalLeaves()));
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    ownedColumns.push_back(leaf.globalLeafIndex);
  }

  std::vector<int> ghostColumns;
  ghostColumns.reserve(
      static_cast<std::size_t>(directory.numGhostLeaves()));
  for (const GhostLeafRecord2D& ghost : directory.ghostRecords()) {
    ghostColumns.push_back(ghost.globalLeafIndex);
  }
  LocalTopologyData2D topology = buildLocalTopology(
      globalGeometry.layout().numRoots(), globalConnectivity, directory);
  forest_ = std::move(topology.forest);
  connectivity_ = std::move(topology.connectivity);
  ownedGeometry_ = extractGeometry(globalGeometry.elements(), ownedColumns);
  faceGhostGeometry_ =
      extractGeometry(globalGeometry.elements(), ghostColumns);
  numCoveredOwnedFaces_ =
      4 * static_cast<std::size_t>(directory.numLocalLeaves());
  validate(directory);
}

DistributedAdaptiveMeshStorage2D::DistributedAdaptiveMeshStorage2D(
    const Mesh2D& rootMesh,
    const OrthonormalLegendre2D& reference,
    const DGSEMAMRTransfer2D& transfer,
    const QuadForestConnectivity2D& globalConnectivity,
    const DistributedLeafDirectory2D& directory) {
  std::vector<CellId2D> ownedCells;
  ownedCells.reserve(directory.localRecords().size());
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    ownedCells.push_back(leaf.cell);
  }
  std::vector<CellId2D> ghostCells;
  ghostCells.reserve(directory.ghostRecords().size());
  for (const GhostLeafRecord2D& ghost : directory.ghostRecords()) {
    ghostCells.push_back(ghost.cell);
  }

  LocalTopologyData2D topology = buildLocalTopology(
      static_cast<std::size_t>(rootMesh.numElements()),
      globalConnectivity, directory);
  forest_ = std::move(topology.forest);
  connectivity_ = std::move(topology.connectivity);
  ownedGeometry_ = buildAdaptiveCellGeometry2D(
      rootMesh, ownedCells, reference, transfer);
  faceGhostGeometry_ = buildAdaptiveCellGeometry2D(
      rootMesh, ghostCells, reference, transfer);
  numCoveredOwnedFaces_ =
      4 * static_cast<std::size_t>(directory.numLocalLeaves());
  validate(directory);
}

void DistributedAdaptiveMeshStorage2D::validate(
    const DistributedLeafDirectory2D& directory) const {
  forest_.validate(directory.rank(), directory.size());
  if (forest_.numGlobalLeaves() != directory.numGlobalLeaves() ||
      forest_.numOwnedLeaves() != directory.numLocalLeaves() ||
      forest_.numFaceGhostLeaves() != directory.numGhostLeaves() ||
      forest_.numTopologyHaloLeaves() != directory.numHaloLeaves()) {
    throw std::logic_error(
        "Distributed local mesh forest/directory count mismatch.");
  }
  requireGeometryColumns(ownedGeometry_, directory.numLocalLeaves(),
                         "Distributed owned geometry");
  requireGeometryColumns(faceGhostGeometry_, directory.numGhostLeaves(),
                         "Distributed face-ghost geometry");

  for (int local = 0; local < directory.numLocalLeaves(); ++local) {
    const CellId2D& cell = directory.localRecords()[
        static_cast<std::size_t>(local)].cell;
    if (!forest_.owns(cell)) {
      throw std::logic_error(
          "Distributed local mesh is missing an owned leaf.");
    }
  }
  for (const GhostLeafRecord2D& ghost : directory.ghostRecords()) {
    if (!forest_.isFaceGhost(ghost.cell)) {
      throw std::logic_error(
          "Distributed local mesh is missing a face ghost.");
    }
  }

  std::map<AdaptiveFace2D, int> ownedFaceCounts;
  const auto countOwnedFace = [&](const AdaptiveFace2D& face) {
    if (forest_.owns(face.cell)) {
      ++ownedFaceCounts[face];
    }
  };
  for (const AdaptiveInterface2D& interface : connectivity_.interfaces) {
    if (!forest_.contains(interface.primary.cell) ||
        !forest_.contains(interface.secondary.cell) ||
        (!forest_.owns(interface.primary.cell) &&
         !forest_.owns(interface.secondary.cell))) {
      throw std::logic_error(
          "Distributed local interface does not touch an owned leaf.");
    }
    countOwnedFace(interface.primary);
    countOwnedFace(interface.secondary);
  }
  for (const AdaptiveBoundaryFace2D& boundary :
       connectivity_.boundaryFaces) {
    if (!forest_.owns(boundary.face.cell)) {
      throw std::logic_error(
          "Distributed local boundary does not belong to this rank.");
    }
    countOwnedFace(boundary.face);
  }
  for (const AdaptiveMortar2D& mortar : connectivity_.mortars) {
    if (!forest_.contains(mortar.coarse.cell) ||
        !forest_.contains(mortar.fineFaces[0].cell) ||
        !forest_.contains(mortar.fineFaces[1].cell) ||
        (!forest_.owns(mortar.coarse.cell) &&
         !forest_.owns(mortar.fineFaces[0].cell) &&
         !forest_.owns(mortar.fineFaces[1].cell))) {
      throw std::logic_error(
          "Distributed local mortar does not touch an owned leaf.");
    }
    countOwnedFace(mortar.coarse);
    countOwnedFace(mortar.fineFaces[0]);
    countOwnedFace(mortar.fineFaces[1]);
  }

  std::size_t coveredOwnedFaces = 0;
  for (const CellId2D& cell : forest_.ownedCells()) {
    for (int localFace = 0; localFace < 4; ++localFace) {
      const AdaptiveFace2D face{cell, localFace};
      const auto found = ownedFaceCounts.find(face);
      if (found == ownedFaceCounts.end() || found->second != 1) {
        throw std::logic_error(
            "Distributed local connectivity must cover every owned face "
            "exactly once.");
      }
      ++coveredOwnedFaces;
    }
  }
  if (coveredOwnedFaces != numCoveredOwnedFaces_) {
    throw std::logic_error(
        "Distributed local connectivity owned-face count mismatch.");
  }
}

}  // namespace dgsem
