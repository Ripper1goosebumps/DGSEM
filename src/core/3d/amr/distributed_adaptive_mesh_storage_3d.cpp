#include "dgsem/core/3d/amr/distributed_adaptive_mesh_storage_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace dgsem {
MortonBoundary3D mortonBegin3D(const CellId3D& id) {
  if (!id.valid())
    throw std::invalid_argument("Invalid Morton cell.");
  return {id.rootId(), id.mortonPath()
                           << (3 * (CellId3D::kMaxLevel - id.level()))};
}
MortonBoundary3D mortonEnd3D(const CellId3D& id) {
  auto end = mortonBegin3D(id);
  end.anchor += std::uint64_t{1} << (3 * (CellId3D::kMaxLevel - id.level()));
  if (end.anchor == (std::uint64_t{1} << 63)) {
    ++end.root;
    end.anchor = 0;
  }
  return end;
}
MortonPartition3D::MortonPartition3D(std::size_t roots,
                                     std::vector<MortonBoundary3D> boundaries)
    : roots_(roots), boundaries_(std::move(boundaries)) {
  if (roots == 0 || roots > CellId3D::kInvalidRootId ||
      boundaries_.size() < 2 ||
      boundaries_.size() - 1 >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      !(boundaries_.front() == MortonBoundary3D{0, 0}) ||
      !(boundaries_.back() ==
        MortonBoundary3D{static_cast<CellId3D::RootId>(roots), 0}) ||
      !std::is_sorted(boundaries_.begin(), boundaries_.end()))
    throw std::invalid_argument("Invalid Morton rank partition.");
  for (const auto& key : boundaries_)
    if (key.root > roots || key.anchor >= (std::uint64_t{1} << 63) ||
        (key.root == roots && key.anchor != 0))
      throw std::invalid_argument("Invalid Morton rank boundary key.");
}
int MortonPartition3D::ownerOf(const CellId3D& id) const {
  if (!id.valid() || id.rootId() >= roots_)
    throw std::out_of_range("Morton owner root.");
  const auto first = mortonBegin3D(id), last = mortonEnd3D(id);
  const auto next =
      std::upper_bound(boundaries_.begin(), boundaries_.end(), first);
  const int owner = static_cast<int>(next - boundaries_.begin()) - 1;
  if (owner < 0 || owner >= numRanks() || boundaries_[owner + 1] < last)
    throw std::invalid_argument("Cell spans multiple Morton owner intervals.");
  return owner;
}
namespace {
AdaptiveLeafLayout3D
makeKnownLayout(std::size_t roots,
                const std::vector<DistributedLocalLeaf3D>& leaves) {
  std::vector<CellId3D> ids;
  ids.reserve(leaves.size());
  for (const auto& leaf : leaves)
    ids.push_back(leaf.cell);
  std::sort(ids.begin(), ids.end());
  return {roots, std::move(ids)};
}
} // namespace
DistributedLocalLeafForest3D::DistributedLocalLeafForest3D(
    std::size_t roots, std::uint64_t globalLeaves, int rank, int size,
    std::vector<DistributedLocalLeaf3D> leaves)
    : roots_(roots), globalLeaves_(globalLeaves), rank_(rank), size_(size),
      layout_(makeKnownLayout(roots, leaves)) {
  if (size < 1 || rank < 0 || rank >= size || globalLeaves < roots ||
      globalLeaves < leaves.size())
    throw std::invalid_argument(
        "Invalid distributed adaptive leaf counts/rank.");
  std::sort(leaves.begin(), leaves.end(),
            [](const auto& a, const auto& b) { return a.cell < b.cell; });
  for (const auto& leaf : leaves) {
    if (leaf.ownerRank < 0 || leaf.ownerRank >= size)
      throw std::invalid_argument("Invalid adaptive leaf owner.");
    owners_.emplace(leaf.cell, leaf.ownerRank);
    switch (leaf.kind) {
    case DistributedLocalLeafKind3D::kOwned:
      if (leaf.ownerRank != rank)
        throw std::invalid_argument("Owned leaf has remote owner.");
      owned_.push_back(leaf.cell);
      break;
    case DistributedLocalLeafKind3D::kFaceGhost:
      if (leaf.ownerRank == rank)
        throw std::invalid_argument("Ghost leaf has local owner.");
      ghosts_.push_back(leaf.cell);
      break;
    case DistributedLocalLeafKind3D::kTopologyHalo:
      if (leaf.ownerRank == rank)
        throw std::invalid_argument("Topology halo has local owner.");
      halos_.push_back(leaf.cell);
      break;
    default:
      throw std::invalid_argument("Invalid adaptive leaf kind.");
    }
  }
}
bool DistributedLocalLeafForest3D::owns(const CellId3D& id) const noexcept {
  const auto found = owners_.find(id);
  return found != owners_.end() && found->second == rank_;
}
int DistributedLocalLeafForest3D::ownerOf(const CellId3D& id) const {
  const auto found = owners_.find(id);
  if (found == owners_.end())
    throw std::out_of_range("Unknown local adaptive neighbor owner.");
  return found->second;
}
DistributedAdaptiveMeshStorage3D::DistributedAdaptiveMeshStorage3D(
    const Mesh3D& roots, const OrthonormalLegendre3D& reference,
    DistributedLocalLeafForest3D forest)
    : forest_(std::move(forest)),
      ownedGeometry_(
          forest_.ownedLayout(),
          buildAdaptiveCellGeometry3D(roots, forest_.ownedCells(), reference)),
      ghostGeometry_(
          AdaptiveLeafLayout3D(forest_.numRoots(), forest_.faceGhostCells()),
          buildAdaptiveCellGeometry3D(roots, forest_.faceGhostCells(),
                                      reference)) {
  if (forest_.numRoots() != static_cast<std::size_t>(roots.numElements()))
    throw std::invalid_argument("Owner-local mesh/root count mismatch.");
}
} // namespace dgsem
