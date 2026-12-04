#include "dgsem/core/3d/amr/oct_forest_connectivity_3d.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace dgsem {
namespace {
using Coordinate = std::uint64_t;
constexpr Coordinate extent = Coordinate{1} << CellId3D::kMaxLevel;
struct Rect {
  Coordinate u, v, width;
  friend bool operator<(const Rect& a, const Rect& b) {
    return std::tie(a.u, a.v, a.width) < std::tie(b.u, b.v, b.width);
  }
};
struct Patch {
  AdaptiveFace3D face;
  Rect rect;
};
struct Sides {
  std::vector<Patch> primary, secondary;
};
struct Plane {
  CellId3D::RootId root;
  int axis;
  Coordinate normal;
  friend bool operator<(const Plane& a, const Plane& b) {
    return std::tie(a.root, a.axis, a.normal) <
           std::tie(b.root, b.axis, b.normal);
  }
};
FacePermutation3D inversePermutation(FacePermutation3D p) {
  return p.swapUV ? FacePermutation3D{true, p.flipV, p.flipU} : p;
}
Rect mapRect(Rect r, FacePermutation3D p) {
  if (p.swapUV)
    std::swap(r.u, r.v);
  if (p.flipU)
    r.u = extent - r.u - r.width;
  if (p.flipV)
    r.v = extent - r.v - r.width;
  return r;
}
Rect parentRect(Rect r) {
  r.width *= 2;
  r.u = r.u / r.width * r.width;
  r.v = r.v / r.width * r.width;
  return r;
}
struct Connection {
  Patch primary, secondary; // Both rectangles are in the primary root frame.
  Rect overlap;
  FacePermutation3D permutation;
  Eigen::Vector3d translation;
  bool periodic;
};
struct Index {
  std::map<Rect, Patch> patches;
  std::set<Rect> prefixes;
  explicit Index(const std::vector<Patch>& input,
                 FacePermutation3D toFrame = {}) {
    for (auto patch : input) {
      patch.rect = mapRect(patch.rect, toFrame);
      if (!patches.emplace(patch.rect, patch).second)
        throw std::invalid_argument("Duplicate adaptive face rectangle.");
      Rect r = patch.rect;
      while (true) {
        prefixes.insert(r);
        if (r.width == extent)
          break;
        r = parentRect(r);
      }
    }
  }
  template <class Callback>
  void overlaps(Rect query, Callback&& callback) const {
    Rect ancestor = query;
    while (true) {
      const auto found = patches.find(ancestor);
      if (found != patches.end()) {
        callback(found->second, query);
        return;
      }
      if (ancestor.width == extent)
        break;
      ancestor = parentRect(ancestor);
    }
    std::function<void(Rect)> descend = [&](Rect r) {
      const auto found = patches.find(r);
      if (found != patches.end()) {
        callback(found->second, r);
        return;
      }
      if (r.width == 1 || prefixes.find(r) == prefixes.end())
        throw std::invalid_argument("Missing neighbor or topology-halo leaf at "
                                    "an owned adaptive face.");
      const auto half = r.width / 2;
      for (int child = 0; child < 4; ++child)
        descend(Rect{r.u + (child & 1) * half, r.v + ((child >> 1) & 1) * half,
                     half});
    };
    descend(query);
  }
};
using Connections =
    std::map<std::pair<AdaptiveFace3D, AdaptiveFace3D>, Connection>;
void match(const Sides& sides, FacePermutation3D permutation,
           const Eigen::Vector3d& translation, bool periodic,
           const std::function<bool(const CellId3D&)>& owns,
           Connections& output) {
  bool relevant = false;
  for (const auto& p : sides.primary)
    relevant = relevant || owns(p.face.cell);
  for (const auto& p : sides.secondary)
    relevant = relevant || owns(p.face.cell);
  if (!relevant)
    return;
  const Index primary(sides.primary),
      secondary(sides.secondary, inversePermutation(permutation));
  std::map<AdaptiveFace3D, std::pair<Patch, bool>> completeCoarseFaces;
  auto append = [&](const Patch& a, const Patch& b, Rect overlap) {
    output.emplace(
        std::make_pair(a.face, b.face),
        Connection{a, b, overlap, permutation, translation, periodic});
    if (a.face.cell.level() < b.face.cell.level())
      completeCoarseFaces.emplace(a.face, std::make_pair(a, true));
    if (b.face.cell.level() < a.face.cell.level())
      completeCoarseFaces.emplace(b.face, std::make_pair(b, false));
  };
  for (const auto& entry : primary.patches)
    if (owns(entry.second.face.cell))
      secondary.overlaps(entry.first, [&](const Patch& p, Rect r) {
        append(entry.second, p, r);
      });
  for (const auto& entry : secondary.patches)
    if (owns(entry.second.face.cell))
      primary.overlaps(entry.first, [&](const Patch& p, Rect r) {
        append(p, entry.second, r);
      });
  // When only a fine leaf is owned, complete its remote coarse face's four
  // children from topology halos; these siblings carry no local solution.
  for (const auto& entry : completeCoarseFaces) {
    const Patch& coarse = entry.second.first;
    if (entry.second.second)
      secondary.overlaps(coarse.rect,
                         [&](const Patch& p, Rect r) { append(coarse, p, r); });
    else
      primary.overlaps(coarse.rect,
                       [&](const Patch& p, Rect r) { append(p, coarse, r); });
  }
}
struct RawConnectivity {
  Connections connections;
  std::vector<AdaptiveBoundaryFace3D> boundaries;
};
RawConnectivity connect(const AdaptiveLeafLayout3D& layout,
                        const MeshComputationCache3D& roots,
                        std::size_t rootCount,
                        const std::function<bool(const CellId3D&)>& owns) {
  if (layout.numRoots() != rootCount || !owns)
    throw std::invalid_argument(
        "Adaptive connectivity root count or ownership predicate mismatch.");
  std::map<Plane, Sides> planes;
  std::map<std::pair<CellId3D::RootId, int>, std::vector<Patch>> rootFaces;
  for (const auto& cell : layout.leafCells()) {
    const auto loc = logicalLocation3D(cell);
    const Coordinate width = Coordinate{1}
                             << (CellId3D::kMaxLevel - cell.level());
    const Coordinate xyz[3] = {loc.x * width, loc.y * width, loc.z * width};
    for (int face = 0; face < 6; ++face) {
      const int axis = face / 2;
      const Coordinate coordinate = xyz[axis] + (face % 2) * width;
      const int u = axis == 0 ? 1 : 0, v = axis == 2 ? 1 : 2;
      Patch patch{{cell, face}, {xyz[u], xyz[v], width}};
      if (coordinate == 0 || coordinate == extent)
        rootFaces[{cell.rootId(), face}].push_back(patch);
      else {
        auto& sides = planes[{cell.rootId(), axis, coordinate}];
        (face % 2 ? sides.primary : sides.secondary).push_back(patch);
      }
    }
  }
  RawConnectivity result;
  for (const auto& p : planes)
    match(p.second, {}, Eigen::Vector3d::Zero(), false, owns,
          result.connections);
  for (const auto& face : roots.interfaces) {
    const Sides sides{
        rootFaces[{static_cast<CellId3D::RootId>(face.primaryElement),
                   face.primaryLocalFace}],
        rootFaces[{static_cast<CellId3D::RootId>(face.secondaryElement),
                   face.secondaryLocalFace}]};
    match(sides, face.secondaryPermutation, face.translation, face.periodic,
          owns, result.connections);
  }
  for (const auto& boundary : roots.boundaryFaces)
    for (const auto& patch :
         rootFaces[{static_cast<CellId3D::RootId>(boundary.element),
                    boundary.localFace}])
      if (owns(patch.face.cell))
        result.boundaries.push_back({patch.face, boundary.boundaryName});
  return result;
}
std::vector<CellId3D> violations(const RawConnectivity& raw) {
  std::set<CellId3D> ids;
  for (const auto& item : raw.connections) {
    const auto& a = item.second.primary.face.cell;
    const auto& b = item.second.secondary.face.cell;
    if (std::abs(a.level() - b.level()) > 1)
      ids.insert(a.level() < b.level() ? a : b);
  }
  return {ids.begin(), ids.end()};
}
void checkLevels(const OctForest3D& forest, int maxLevel) {
  if (maxLevel < 0 || maxLevel > CellId3D::kMaxLevel ||
      forest.maximumLeafLevel() > maxLevel)
    throw std::invalid_argument("Invalid adaptive maximum level.");
}
} // namespace

OctForestConnectivityBuilder3D::OctForestConnectivityBuilder3D(
    const MeshTopology3D& topology)
    : numRoots_(static_cast<std::size_t>(topology.numElements)),
      roots_(buildMeshComputationCache3D(topology)) {
  std::vector<int> coverage(6 * numRoots_, 0);
  auto mark = [&](int element, int face) {
    if (element < 0 || static_cast<std::size_t>(element) >= numRoots_ ||
        face < 0 || face >= 6)
      throw std::invalid_argument("Invalid adaptive root face.");
    if (++coverage[6 * element + face] != 1)
      throw std::invalid_argument("Duplicate adaptive root face.");
  };
  for (const auto& f : roots_.interfaces) {
    mark(f.primaryElement, f.primaryLocalFace);
    mark(f.secondaryElement, f.secondaryLocalFace);
  }
  for (const auto& f : roots_.boundaryFaces)
    mark(f.element, f.localFace);
  for (int count : coverage)
    if (count != 1)
      throw std::invalid_argument("Uncovered adaptive root face.");
}
std::vector<AdaptiveFace3D> OctForestConnectivityBuilder3D::candidateNeighbors(
    const AdaptiveFace3D& source) const {
  const auto id = source.cell;
  const int f = source.localFace;
  if (!id.valid() || id.rootId() >= numRoots_ || f < 0 || f >= 6)
    throw std::invalid_argument("Invalid distributed face query.");
  const int level = id.level(), count = 1 << level;
  const auto location = logicalLocation3D(id);
  int xyz[3] = {static_cast<int>(location.x), static_cast<int>(location.y),
                static_cast<int>(location.z)};
  const int axis = f / 2;
  int root = id.rootId(), otherFace = f ^ 1;
  if ((f % 2 == 0 && xyz[axis] == 0) ||
      (f % 2 == 1 && xyz[axis] == count - 1)) {
    bool found = false;
    for (const auto& link : roots_.interfaces) {
      bool primary = link.primaryElement == root && link.primaryLocalFace == f;
      bool secondary =
          link.secondaryElement == root && link.secondaryLocalFace == f;
      if (!primary && !secondary)
        continue;
      auto permutation = link.secondaryPermutation;
      if (secondary)
        permutation =
            permutation.swapUV
                ? FacePermutation3D{true, permutation.flipV, permutation.flipU}
                : permutation;
      const int u = axis == 0 ? 1 : 0, v = axis == 2 ? 1 : 2;
      const auto uv =
          permutation.matchedSecondaryCoordinates(xyz[u], xyz[v], count);
      root = primary ? link.secondaryElement : link.primaryElement;
      otherFace = primary ? link.secondaryLocalFace : link.primaryLocalFace;
      const int a = otherFace / 2, tu = a == 0 ? 1 : 0, tv = a == 2 ? 1 : 2;
      xyz[a] = otherFace % 2 ? count - 1 : 0;
      xyz[tu] = uv.first;
      xyz[tv] = uv.second;
      found = true;
      break;
    }
    if (!found)
      return {};
  } else
    xyz[axis] += f % 2 ? 1 : -1;
  std::uint64_t path = 0;
  for (int bit = level - 1; bit >= 0; --bit)
    path = (path << 3) | ((xyz[0] >> bit) & 1) | (((xyz[1] >> bit) & 1) << 1) |
           (((xyz[2] >> bit) & 1) << 2);
  CellId3D same(static_cast<CellId3D::RootId>(root), path, level);
  std::vector<AdaptiveFace3D> candidates{{same, otherFace}};
  if (level > 0 && (xyz[otherFace / 2] & 1) == otherFace % 2)
    candidates.push_back({*same.parent(), otherFace});
  if (level < CellId3D::kMaxLevel)
    for (int c = 0; c < 8; ++c)
      if (((c >> (otherFace / 2)) & 1) == otherFace % 2)
        candidates.push_back(
            {same.child(static_cast<OctChild3D>(c)), otherFace});
  return candidates;
}
OctForestConnectivity3D
OctForestConnectivityBuilder3D::build(const OctForest3D& forest) const {
  return build(AdaptiveLeafLayout3D(forest));
}
OctForestConnectivity3D OctForestConnectivityBuilder3D::build(
    const AdaptiveLeafLayout3D& layout) const {
  layout.validateCompletePartition();
  return buildLocal(layout, [](const CellId3D&) { return true; });
}
OctForestConnectivity3D OctForestConnectivityBuilder3D::buildLocal(
    const AdaptiveLeafLayout3D& layout,
    const std::function<bool(const CellId3D&)>& owns) const {
  const auto raw = connect(layout, roots_, numRoots_, owns);
  if (!violations(raw).empty())
    throw std::invalid_argument(
        "Adaptive connectivity violates face-wise 2:1 balance.");
  OctForestConnectivity3D result;
  result.boundaryFaces = raw.boundaries;
  struct Accumulator {
    AdaptiveMortar3D mortar;
    std::array<bool, 4> present{};
  };
  std::map<AdaptiveFace3D, Accumulator> mortars;
  for (const auto& entry : raw.connections) {
    const auto& c = entry.second;
    if (c.primary.face.cell.level() == c.secondary.face.cell.level()) {
      result.interfaces.push_back({c.primary.face, c.secondary.face,
                                   c.permutation, c.translation, c.periodic});
      continue;
    }
    const bool coarsePrimary =
        c.primary.face.cell.level() < c.secondary.face.cell.level();
    const auto& coarse = coarsePrimary ? c.primary : c.secondary;
    const auto& fine = coarsePrimary ? c.secondary : c.primary;
    const Rect full =
        coarsePrimary ? coarse.rect : mapRect(coarse.rect, c.permutation);
    const Rect part =
        coarsePrimary ? c.overlap : mapRect(c.overlap, c.permutation);
    const auto half = full.width / 2;
    if (part.width != half || part.u < full.u || part.v < full.v ||
        part.u + half > full.u + full.width ||
        part.v + half > full.v + full.width)
      throw std::logic_error("Invalid adaptive mortar quadrant.");
    const int quadrant = static_cast<int>((part.u - full.u) / half +
                                          2 * ((part.v - full.v) / half));
    auto& acc = mortars[coarse.face];
    if (acc.present[quadrant])
      throw std::logic_error("Duplicate adaptive mortar quadrant.");
    acc.present[quadrant] = true;
    acc.mortar.coarse = coarse.face;
    acc.mortar.coarseIsPrimary = coarsePrimary;
    acc.mortar.periodic = c.periodic;
    acc.mortar.coarseToFineTranslation =
        coarsePrimary ? c.translation : Eigen::Vector3d(-c.translation);
    acc.mortar.fineFaces[quadrant] = fine.face;
    acc.mortar.finePermutations[quadrant] =
        coarsePrimary ? c.permutation : inversePermutation(c.permutation);
  }
  for (const auto& entry : mortars) {
    for (bool present : entry.second.present)
      if (!present)
        throw std::logic_error("Incomplete four-face mortar.");
    result.mortars.push_back(entry.second.mortar);
  }
  std::set<AdaptiveFace3D> covered;
  auto cover = [&](const AdaptiveFace3D& face) {
    if (owns(face.cell) && !covered.insert(face).second)
      throw std::logic_error("Duplicate owned adaptive face.");
  };
  for (const auto& f : result.interfaces) {
    cover(f.primary);
    cover(f.secondary);
  }
  for (const auto& f : result.boundaryFaces)
    cover(f.face);
  for (const auto& m : result.mortars) {
    cover(m.coarse);
    for (const auto& f : m.fineFaces)
      cover(f);
  }
  for (const auto& id : layout.leafCells())
    if (owns(id))
      for (int face = 0; face < 6; ++face)
        if (covered.find({id, face}) == covered.end())
          throw std::logic_error("Uncovered owned adaptive face.");
  return result;
}
std::vector<CellId3D>
OctForestConnectivityBuilder3D::requiredBalanceRefinements(
    const OctForest3D& forest) const {
  AdaptiveLeafLayout3D layout(forest);
  return violations(
      connect(layout, roots_, numRoots_, [](const CellId3D&) { return true; }));
}
bool OctForestConnectivityBuilder3D::isTwoToOneBalanced(
    const OctForest3D& forest) const {
  return requiredBalanceRefinements(forest).empty();
}
std::vector<CellId3D>
OctForestConnectivityBuilder3D::enforceTwoToOneBalance(OctForest3D& forest,
                                                       int maxLevel) const {
  checkLevels(forest, maxLevel);
  auto staged = forest;
  std::vector<CellId3D> all;
  while (true) {
    const auto required = requiredBalanceRefinements(staged);
    if (required.empty())
      break;
    const auto refined = staged.refineUnbalanced(required, maxLevel);
    all.insert(all.end(), refined.begin(), refined.end());
  }
  forest = std::move(staged);
  return all;
}
BalancedRefinementResult3D OctForestConnectivityBuilder3D::refineBalanced(
    OctForest3D& forest, const std::vector<CellId3D>& requested,
    int maxLevel) const {
  checkLevels(forest, maxLevel);
  auto staged = forest;
  BalancedRefinementResult3D result;
  result.requestedRefinedParents = staged.refineUnbalanced(requested, maxLevel);
  result.balanceRefinedParents = enforceTwoToOneBalance(staged, maxLevel);
  forest = std::move(staged);
  return result;
}
BalancedCoarseningResult3D OctForestConnectivityBuilder3D::coarsenBalanced(
    OctForest3D& forest, const std::vector<CellId3D>& requested,
    int minLevel) const {
  if (minLevel < 0 || minLevel > CellId3D::kMaxLevel)
    throw std::invalid_argument("Invalid AMR minimum level.");
  if (!isTwoToOneBalanced(forest))
    throw std::invalid_argument(
        "Coarsening requires an initially balanced forest.");
  auto staged = forest;
  auto order = requested;
  for (const auto& id : order)
    if (!forest.contains(id))
      throw std::invalid_argument("Unknown coarsening parent.");
  std::sort(order.begin(), order.end(),
            [](const CellId3D& a, const CellId3D& b) {
              return a.level() != b.level() ? a.level() > b.level() : a < b;
            });
  order.erase(std::unique(order.begin(), order.end()), order.end());
  BalancedCoarseningResult3D result;
  for (const auto& parent : order) {
    if (!staged.canCoarsen(parent, minLevel)) {
      result.skippedParents.push_back(parent);
      continue;
    }
    auto candidate = staged;
    candidate.coarsenUnbalanced(parent, minLevel);
    if (isTwoToOneBalanced(candidate)) {
      staged = std::move(candidate);
      result.coarsenedParents.push_back(parent);
    } else
      result.skippedParents.push_back(parent);
  }
  forest = std::move(staged);
  return result;
}
} // namespace dgsem
