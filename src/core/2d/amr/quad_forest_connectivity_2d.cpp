#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"

#include "dgsem/core/2d/reference_element_2d.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

using LogicalCoordinate = std::uint64_t;

struct FaceSegment {
  AdaptiveFace2D face;
  LogicalCoordinate begin = 0;
  LogicalCoordinate end = 0;
};

struct InternalLineKey {
  CellId2D::RootId rootId = 0;
  int axis = 0;
  LogicalCoordinate coordinate = 0;

  friend bool operator<(const InternalLineKey& lhs,
                        const InternalLineKey& rhs) noexcept {
    return std::tie(lhs.rootId, lhs.axis, lhs.coordinate) <
           std::tie(rhs.rootId, rhs.axis, rhs.coordinate);
  }
};

struct LineSegments {
  std::vector<FaceSegment> negativeSide;
  std::vector<FaceSegment> positiveSide;
};

struct MappedSegment {
  AdaptiveFace2D face;
  LogicalCoordinate begin = 0;
  LogicalCoordinate end = 0;
  std::size_t sourceIndex = 0;
};

struct LeafFaceConnection {
  AdaptiveFace2D primary;
  AdaptiveFace2D secondary;
  LogicalCoordinate overlapBegin = 0;
  LogicalCoordinate overlapEnd = 0;
  bool secondaryNodesReversed = false;
  bool periodic = false;
};

struct LeafConnectivityData {
  int coordinateLevel = 0;
  LogicalCoordinate scale = 1;
  std::vector<std::vector<FaceSegment>> rootFaceSegments;
  std::vector<LeafFaceConnection> connections;
};

struct MortarPart {
  AdaptiveFace2D fine;
  LogicalCoordinate begin = 0;
  LogicalCoordinate end = 0;
};

struct MortarAccumulator {
  bool initialized = false;
  bool coarseIsPrimary = false;
  bool fineNodesReversed = false;
  bool periodic = false;
  std::vector<MortarPart> parts;
};

bool isValidLocalFace(int localFace) noexcept {
  return localFace >= OrthonormalLegendre2D::kLeftFace &&
         localFace <= OrthonormalLegendre2D::kTopFace;
}

bool faceUsesYCoordinate(int localFace) {
  if (localFace == OrthonormalLegendre2D::kLeftFace ||
      localFace == OrthonormalLegendre2D::kRightFace) {
    return true;
  }
  if (localFace == OrthonormalLegendre2D::kBottomFace ||
      localFace == OrthonormalLegendre2D::kTopFace) {
    return false;
  }
  throw std::out_of_range("Adaptive quadrilateral local face is invalid.");
}

std::size_t rootFaceIndex(std::size_t rootIndex, int localFace) {
  if (!isValidLocalFace(localFace)) {
    throw std::out_of_range("Adaptive root local face is invalid.");
  }
  return 4 * rootIndex + static_cast<std::size_t>(localFace);
}

FaceSegment cellFaceSegment(const AdaptiveFace2D& face, int coordinateLevel) {
  if (coordinateLevel < face.cell.level() ||
      coordinateLevel > CellId2D::kMaxLevel) {
    throw std::logic_error(
        "Adaptive face coordinate level is inconsistent with its cell.");
  }

  const CellLogicalLocation2D location = logicalLocation2D(face.cell);
  const int levelDifference = coordinateLevel - face.cell.level();
  const LogicalCoordinate width = LogicalCoordinate{1} << levelDifference;
  const LogicalCoordinate tangentialIndex =
      faceUsesYCoordinate(face.localFace) ? location.y : location.x;
  const LogicalCoordinate begin = tangentialIndex * width;
  return FaceSegment{face, begin, begin + width};
}

std::vector<MappedSegment> mappedSegments(
    const std::vector<FaceSegment>& source, LogicalCoordinate scale,
    bool reversed) {
  std::vector<MappedSegment> result;
  result.reserve(source.size());
  for (std::size_t index = 0; index < source.size(); ++index) {
    const FaceSegment& segment = source[index];
    if (segment.begin >= segment.end || segment.end > scale) {
      throw std::logic_error(
          "Adaptive connectivity contains an invalid dyadic face segment.");
    }
    const LogicalCoordinate begin =
        reversed ? scale - segment.end : segment.begin;
    const LogicalCoordinate end =
        reversed ? scale - segment.begin : segment.end;
    result.push_back(MappedSegment{segment.face, begin, end, index});
  }

  std::sort(result.begin(), result.end(),
            [](const MappedSegment& lhs, const MappedSegment& rhs) {
              return std::tie(lhs.begin, lhs.end, lhs.face) <
                     std::tie(rhs.begin, rhs.end, rhs.face);
            });
  return result;
}

void appendOverlaps(const std::vector<FaceSegment>& primarySegments,
                    const std::vector<FaceSegment>& secondarySegments,
                    LogicalCoordinate scale, bool secondaryNodesReversed,
                    bool periodic,
                    std::vector<LeafFaceConnection>& connections) {
  if (primarySegments.empty() || secondarySegments.empty()) {
    throw std::logic_error(
        "Adaptive interface is missing faces on one of its two sides.");
  }

  const std::vector<MappedSegment> primary =
      mappedSegments(primarySegments, scale, false);
  const std::vector<MappedSegment> secondary =
      mappedSegments(secondarySegments, scale, secondaryNodesReversed);
  std::vector<LogicalCoordinate> primaryCoverage(primarySegments.size(), 0);
  std::vector<LogicalCoordinate> secondaryCoverage(secondarySegments.size(), 0);

  std::size_t primaryIndex = 0;
  std::size_t secondaryIndex = 0;
  while (primaryIndex < primary.size() && secondaryIndex < secondary.size()) {
    const MappedSegment& primarySegment = primary[primaryIndex];
    const MappedSegment& secondarySegment = secondary[secondaryIndex];
    const LogicalCoordinate overlapBegin =
        std::max(primarySegment.begin, secondarySegment.begin);
    const LogicalCoordinate overlapEnd =
        std::min(primarySegment.end, secondarySegment.end);

    if (overlapBegin < overlapEnd) {
      connections.push_back(
          LeafFaceConnection{primarySegment.face, secondarySegment.face,
                             overlapBegin, overlapEnd,
                             secondaryNodesReversed, periodic});
      const LogicalCoordinate overlapLength = overlapEnd - overlapBegin;
      primaryCoverage[primarySegment.sourceIndex] += overlapLength;
      secondaryCoverage[secondarySegment.sourceIndex] += overlapLength;
    }

    if (primarySegment.end <= secondarySegment.end) {
      ++primaryIndex;
    }
    if (secondarySegment.end <= primarySegment.end) {
      ++secondaryIndex;
    }
  }

  for (std::size_t index = 0; index < primarySegments.size(); ++index) {
    if (primaryCoverage[index] !=
        primarySegments[index].end - primarySegments[index].begin) {
      throw std::logic_error(
          "Adaptive interface does not cover a complete primary leaf face.");
    }
  }
  for (std::size_t index = 0; index < secondarySegments.size(); ++index) {
    if (secondaryCoverage[index] !=
        secondarySegments[index].end - secondarySegments[index].begin) {
      throw std::logic_error(
          "Adaptive interface does not cover a complete secondary leaf face.");
    }
  }
}

void validateRootFace(int element, int localFace, std::size_t numRoots,
                      const char* context) {
  if (element < 0 || static_cast<std::size_t>(element) >= numRoots) {
    throw std::invalid_argument(std::string(context) +
                                " has an invalid root element.");
  }
  if (!isValidLocalFace(localFace)) {
    throw std::invalid_argument(std::string(context) +
                                " has an invalid root local face.");
  }
}

void validateCompatibleForest(const QuadForest2D& forest,
                              std::size_t numRoots) {
  forest.validate();
  if (forest.numRoots() != numRoots) {
    throw std::invalid_argument(
        "Adaptive forest root count does not match its root topology.");
  }
}

void validateCompatibleLayout(const AdaptiveLeafLayout2D& layout,
                              std::size_t numRoots) {
  if (layout.numRoots() != numRoots) {
    throw std::invalid_argument(
        "Adaptive leaf layout root count does not match its root topology.");
  }
}

void validateMaximumLevel(const QuadForest2D& forest, int maxLevel) {
  if (maxLevel < 0 || maxLevel > CellId2D::kMaxLevel) {
    throw std::invalid_argument(
        "Adaptive balance maxLevel is outside the encoding range.");
  }
  if (forest.maximumLeafLevel() > maxLevel) {
    throw std::out_of_range(
        "Adaptive forest already contains a leaf above maxLevel.");
  }
}

void validateMinimumLevel(int minLevel) {
  if (minLevel < 0 || minLevel > CellId2D::kMaxLevel) {
    throw std::invalid_argument(
        "Adaptive coarsening minLevel is outside the encoding range.");
  }
}

std::vector<CellId2D> sortedUniqueCells(
    const std::vector<CellId2D>& cells) {
  std::vector<CellId2D> result = cells;
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

LeafConnectivityData buildLeafConnectivityData(
    const AdaptiveLeafLayout2D& layout, std::size_t numRoots,
    const MeshComputationCache2D& rootConnectivity) {
  validateCompatibleLayout(layout, numRoots);

  LeafConnectivityData result;
  result.coordinateLevel = layout.maximumLeafLevel();
  result.scale = LogicalCoordinate{1} << result.coordinateLevel;
  result.rootFaceSegments.resize(4 * numRoots);
  std::map<InternalLineKey, LineSegments> internalLines;

  for (const CellId2D& cell : layout.leafCells()) {
    const CellLogicalLocation2D location = logicalLocation2D(cell);
    const int levelDifference = result.coordinateLevel - cell.level();
    const LogicalCoordinate width = LogicalCoordinate{1} << levelDifference;
    const LogicalCoordinate xBegin = location.x * width;
    const LogicalCoordinate xEnd = xBegin + width;
    const LogicalCoordinate yBegin = location.y * width;
    const LogicalCoordinate yEnd = yBegin + width;
    const std::size_t rootIndex = static_cast<std::size_t>(cell.rootId());

    const FaceSegment left{
        AdaptiveFace2D{cell, OrthonormalLegendre2D::kLeftFace}, yBegin,
        yEnd};
    if (xBegin == 0) {
      result.rootFaceSegments[rootFaceIndex(
          rootIndex, OrthonormalLegendre2D::kLeftFace)]
          .push_back(left);
    } else {
      internalLines[InternalLineKey{cell.rootId(), 0, xBegin}]
          .positiveSide.push_back(left);
    }

    const FaceSegment right{
        AdaptiveFace2D{cell, OrthonormalLegendre2D::kRightFace}, yBegin,
        yEnd};
    if (xEnd == result.scale) {
      result.rootFaceSegments[rootFaceIndex(
          rootIndex, OrthonormalLegendre2D::kRightFace)]
          .push_back(right);
    } else {
      internalLines[InternalLineKey{cell.rootId(), 0, xEnd}]
          .negativeSide.push_back(right);
    }

    const FaceSegment bottom{
        AdaptiveFace2D{cell, OrthonormalLegendre2D::kBottomFace}, xBegin,
        xEnd};
    if (yBegin == 0) {
      result.rootFaceSegments[rootFaceIndex(
          rootIndex, OrthonormalLegendre2D::kBottomFace)]
          .push_back(bottom);
    } else {
      internalLines[InternalLineKey{cell.rootId(), 1, yBegin}]
          .positiveSide.push_back(bottom);
    }

    const FaceSegment top{
        AdaptiveFace2D{cell, OrthonormalLegendre2D::kTopFace}, xBegin, xEnd};
    if (yEnd == result.scale) {
      result.rootFaceSegments[rootFaceIndex(
          rootIndex, OrthonormalLegendre2D::kTopFace)]
          .push_back(top);
    } else {
      internalLines[InternalLineKey{cell.rootId(), 1, yEnd}]
          .negativeSide.push_back(top);
    }
  }

  result.connections.reserve(
      2 * static_cast<std::size_t>(layout.numElements()));
  for (const auto& lineEntry : internalLines) {
    appendOverlaps(lineEntry.second.negativeSide,
                   lineEntry.second.positiveSide, result.scale, false, false,
                   result.connections);
  }
  for (const InterfaceCache2D& rootInterface : rootConnectivity.interfaces) {
    const std::vector<FaceSegment>& primary =
        result.rootFaceSegments[rootFaceIndex(
            static_cast<std::size_t>(rootInterface.primaryElement),
            rootInterface.primaryLocalFace)];
    const std::vector<FaceSegment>& secondary =
        result.rootFaceSegments[rootFaceIndex(
            static_cast<std::size_t>(rootInterface.secondaryElement),
            rootInterface.secondaryLocalFace)];
    appendOverlaps(primary, secondary, result.scale,
                   rootInterface.hasReversedSecondaryNodes(),
                   rootInterface.periodic, result.connections);
  }
  return result;
}

std::vector<CellId2D> coarseLeavesViolatingTwoToOneBalance(
    const std::vector<LeafFaceConnection>& connections) {
  std::vector<CellId2D> coarseLeaves;
  for (const LeafFaceConnection& connection : connections) {
    const int primaryLevel = connection.primary.cell.level();
    const int secondaryLevel = connection.secondary.cell.level();
    if (std::abs(primaryLevel - secondaryLevel) <= 1) {
      continue;
    }
    coarseLeaves.push_back(primaryLevel < secondaryLevel
                               ? connection.primary.cell
                               : connection.secondary.cell);
  }
  return sortedUniqueCells(coarseLeaves);
}

}  // namespace

QuadForestConnectivityBuilder2D::QuadForestConnectivityBuilder2D(
    const MeshTopology2D& rootTopology) {
  if (rootTopology.empty() || rootTopology.numElements <= 0) {
    throw std::invalid_argument(
        "Adaptive connectivity requires a nonempty root topology.");
  }
  if (rootTopology.numFacesPerElement !=
      OrthonormalLegendre2D::kNumFaces) {
    throw std::invalid_argument(
        "Adaptive connectivity requires quadrilateral root elements.");
  }
  if (static_cast<std::size_t>(rootTopology.numElements) >
      static_cast<std::size_t>(CellId2D::kInvalidRootId)) {
    throw std::invalid_argument(
        "Adaptive root topology exceeds the CellId2D root-ID range.");
  }

  numRoots_ = static_cast<std::size_t>(rootTopology.numElements);
  rootConnectivity_ = buildMeshComputationCache2D(rootTopology);

  std::vector<int> rootFaceOwners(4 * numRoots_, 0);
  for (const InterfaceCache2D& interface : rootConnectivity_.interfaces) {
    validateRootFace(interface.primaryElement, interface.primaryLocalFace,
                     numRoots_, "Adaptive root interface primary side");
    validateRootFace(interface.secondaryElement, interface.secondaryLocalFace,
                     numRoots_, "Adaptive root interface secondary side");
    if (interface.secondaryNodeIncrement != 1 &&
        interface.secondaryNodeIncrement != -1) {
      throw std::invalid_argument(
          "Adaptive root interface requires unit-stride node orientation.");
    }
    ++rootFaceOwners[rootFaceIndex(
        static_cast<std::size_t>(interface.primaryElement),
        interface.primaryLocalFace)];
    ++rootFaceOwners[rootFaceIndex(
        static_cast<std::size_t>(interface.secondaryElement),
        interface.secondaryLocalFace)];
  }
  for (const BoundaryFaceCache2D& boundary :
       rootConnectivity_.boundaryFaces) {
    validateRootFace(boundary.element, boundary.localFace, numRoots_,
                     "Adaptive root boundary");
    if (boundary.boundaryName.empty()) {
      throw std::invalid_argument(
          "Adaptive root boundary requires a nonempty name.");
    }
    ++rootFaceOwners[rootFaceIndex(
        static_cast<std::size_t>(boundary.element), boundary.localFace)];
  }

  if (std::any_of(rootFaceOwners.begin(), rootFaceOwners.end(),
                  [](int owners) { return owners != 1; })) {
    throw std::invalid_argument(
        "Every adaptive root face must belong to exactly one interface or "
        "physical boundary.");
  }
}

QuadForestConnectivity2D QuadForestConnectivityBuilder2D::build(
    const QuadForest2D& forest) const {
  validateCompatibleForest(forest, numRoots_);
  return build(AdaptiveLeafLayout2D(forest));
}

QuadForestConnectivity2D QuadForestConnectivityBuilder2D::build(
    const AdaptiveLeafLayout2D& layout) const {
  return buildLocal(layout, [](const CellId2D&) { return true; });
}

QuadForestConnectivity2D QuadForestConnectivityBuilder2D::buildLocal(
    const AdaptiveLeafLayout2D& layout,
    const std::function<bool(const CellId2D&)>& ownsLeaf) const {
  if (!ownsLeaf) {
    throw std::invalid_argument(
        "Adaptive local connectivity requires an ownership predicate.");
  }
  const LeafConnectivityData leafConnectivity =
      buildLeafConnectivityData(layout, numRoots_, rootConnectivity_);
  const int coordinateLevel = leafConnectivity.coordinateLevel;
  const LogicalCoordinate scale = leafConnectivity.scale;

  QuadForestConnectivity2D result;
  for (const BoundaryFaceCache2D& rootBoundary :
       rootConnectivity_.boundaryFaces) {
    const std::vector<FaceSegment>& segments =
        leafConnectivity.rootFaceSegments[rootFaceIndex(
            static_cast<std::size_t>(rootBoundary.element),
            rootBoundary.localFace)];
    for (const FaceSegment& segment : segments) {
      if (ownsLeaf(segment.face.cell)) {
        result.boundaryFaces.push_back(
            AdaptiveBoundaryFace2D{segment.face, rootBoundary.boundaryName});
      }
    }
  }

  std::map<AdaptiveFace2D, MortarAccumulator> mortarAccumulators;
  for (const LeafFaceConnection& connection : leafConnectivity.connections) {
    const int primaryLevel = connection.primary.cell.level();
    const int secondaryLevel = connection.secondary.cell.level();
    const int levelDifference = std::abs(primaryLevel - secondaryLevel);
    if (levelDifference > 1) {
      throw std::logic_error(
          "Adaptive connectivity requires face-wise 2:1 balance.");
    }

    if (levelDifference == 0) {
      if (ownsLeaf(connection.primary.cell) ||
          ownsLeaf(connection.secondary.cell)) {
        result.interfaces.push_back(AdaptiveInterface2D{
            connection.primary, connection.secondary,
            connection.secondaryNodesReversed, connection.periodic});
      }
      continue;
    }

    const bool coarseIsPrimary = primaryLevel < secondaryLevel;
    const AdaptiveFace2D& coarse =
        coarseIsPrimary ? connection.primary : connection.secondary;
    const AdaptiveFace2D& fine =
        coarseIsPrimary ? connection.secondary : connection.primary;
    LogicalCoordinate coarseBegin = connection.overlapBegin;
    LogicalCoordinate coarseEnd = connection.overlapEnd;
    if (!coarseIsPrimary && connection.secondaryNodesReversed) {
      coarseBegin = scale - connection.overlapEnd;
      coarseEnd = scale - connection.overlapBegin;
    }

    MortarAccumulator& accumulator = mortarAccumulators[coarse];
    if (!accumulator.initialized) {
      accumulator.initialized = true;
      accumulator.coarseIsPrimary = coarseIsPrimary;
      accumulator.fineNodesReversed =
          connection.secondaryNodesReversed;
      accumulator.periodic = connection.periodic;
    } else if (accumulator.coarseIsPrimary != coarseIsPrimary ||
               accumulator.fineNodesReversed !=
                   connection.secondaryNodesReversed ||
               accumulator.periodic != connection.periodic) {
      throw std::logic_error(
          "Adaptive mortar inherited inconsistent root-interface metadata.");
    }
    accumulator.parts.push_back(MortarPart{fine, coarseBegin, coarseEnd});
  }

  for (auto& accumulatorEntry : mortarAccumulators) {
    const AdaptiveFace2D& coarse = accumulatorEntry.first;
    MortarAccumulator& accumulator = accumulatorEntry.second;
    std::sort(accumulator.parts.begin(), accumulator.parts.end(),
              [](const MortarPart& lhs, const MortarPart& rhs) {
                return std::tie(lhs.begin, lhs.end, lhs.fine) <
                       std::tie(rhs.begin, rhs.end, rhs.fine);
              });
    if (accumulator.parts.size() != 2) {
      throw std::logic_error(
          "A 2:1 adaptive mortar must contain exactly two fine faces.");
    }

    const FaceSegment coarseSegment =
        cellFaceSegment(coarse, coordinateLevel);
    const MortarPart& lower = accumulator.parts[0];
    const MortarPart& upper = accumulator.parts[1];
    if (lower.begin != coarseSegment.begin || lower.end != upper.begin ||
        upper.end != coarseSegment.end ||
        lower.end - lower.begin != upper.end - upper.begin) {
      throw std::logic_error(
          "Adaptive mortar fine faces do not form the complete coarse face.");
    }

    if (ownsLeaf(coarse.cell) || ownsLeaf(lower.fine.cell) ||
        ownsLeaf(upper.fine.cell)) {
      result.mortars.push_back(AdaptiveMortar2D{
          coarse, {lower.fine, upper.fine}, accumulator.coarseIsPrimary,
          accumulator.fineNodesReversed, accumulator.periodic});
    }
  }

  std::sort(result.interfaces.begin(), result.interfaces.end(),
            [](const AdaptiveInterface2D& lhs,
               const AdaptiveInterface2D& rhs) {
              return std::tie(lhs.primary, lhs.secondary, lhs.periodic,
                              lhs.secondaryNodesReversed) <
                     std::tie(rhs.primary, rhs.secondary, rhs.periodic,
                              rhs.secondaryNodesReversed);
            });
  std::sort(result.boundaryFaces.begin(), result.boundaryFaces.end(),
            [](const AdaptiveBoundaryFace2D& lhs,
               const AdaptiveBoundaryFace2D& rhs) {
              return std::tie(lhs.face, lhs.boundaryName) <
                     std::tie(rhs.face, rhs.boundaryName);
            });
  std::sort(result.mortars.begin(), result.mortars.end(),
            [](const AdaptiveMortar2D& lhs, const AdaptiveMortar2D& rhs) {
              return lhs.coarse < rhs.coarse;
            });

  std::map<AdaptiveFace2D, int> ownedFaceCounts;
  const auto countOwnedFace = [&](const AdaptiveFace2D& face) {
    if (ownsLeaf(face.cell)) {
      ++ownedFaceCounts[face];
    }
  };
  for (const AdaptiveInterface2D& interface : result.interfaces) {
    countOwnedFace(interface.primary);
    countOwnedFace(interface.secondary);
  }
  for (const AdaptiveBoundaryFace2D& boundary : result.boundaryFaces) {
    countOwnedFace(boundary.face);
  }
  for (const AdaptiveMortar2D& mortar : result.mortars) {
    countOwnedFace(mortar.coarse);
    countOwnedFace(mortar.fineFaces[0]);
    countOwnedFace(mortar.fineFaces[1]);
  }
  for (const CellId2D& leaf : layout.leafCells()) {
    if (!ownsLeaf(leaf)) {
      continue;
    }
    for (int localFace = 0; localFace < 4; ++localFace) {
      const auto found =
          ownedFaceCounts.find(AdaptiveFace2D{leaf, localFace});
      if (found == ownedFaceCounts.end() || found->second != 1) {
        throw std::logic_error(
            "Adaptive local connectivity does not cover every owned face "
            "exactly once.");
      }
    }
  }
  return result;
}

bool QuadForestConnectivityBuilder2D::isTwoToOneBalanced(
    const QuadForest2D& forest) const {
  validateCompatibleForest(forest, numRoots_);
  return isTwoToOneBalanced(AdaptiveLeafLayout2D(forest));
}

bool QuadForestConnectivityBuilder2D::isTwoToOneBalanced(
    const AdaptiveLeafLayout2D& layout) const {
  return requiredBalanceRefinements(layout).empty();
}

std::vector<CellId2D>
QuadForestConnectivityBuilder2D::requiredBalanceRefinements(
    const QuadForest2D& forest) const {
  validateCompatibleForest(forest, numRoots_);
  return requiredBalanceRefinements(AdaptiveLeafLayout2D(forest));
}

std::vector<CellId2D>
QuadForestConnectivityBuilder2D::requiredBalanceRefinements(
    const AdaptiveLeafLayout2D& layout) const {
  const LeafConnectivityData leafConnectivity =
      buildLeafConnectivityData(layout, numRoots_, rootConnectivity_);
  return coarseLeavesViolatingTwoToOneBalance(
      leafConnectivity.connections);
}

std::vector<CellId2D>
QuadForestConnectivityBuilder2D::enforceTwoToOneBalance(
    QuadForest2D& forest, int maxLevel) const {
  validateCompatibleForest(forest, numRoots_);
  validateMaximumLevel(forest, maxLevel);

  QuadForest2D stagedForest = forest;
  std::vector<CellId2D> balanceRefinedParents;
  while (true) {
    const std::vector<CellId2D> coarseLeaves =
        requiredBalanceRefinements(stagedForest);
    if (coarseLeaves.empty()) {
      break;
    }

    const std::vector<CellId2D> refined =
        stagedForest.refineUnbalanced(coarseLeaves, maxLevel);
    balanceRefinedParents.insert(balanceRefinedParents.end(), refined.begin(),
                                 refined.end());
  }

  if (!isTwoToOneBalanced(stagedForest)) {
    throw std::logic_error(
        "Adaptive rebalance failed to establish face-wise 2:1 balance.");
  }
  forest = std::move(stagedForest);
  return balanceRefinedParents;
}

BalancedRefinementResult2D
QuadForestConnectivityBuilder2D::refineBalanced(
    QuadForest2D& forest,
    const std::vector<CellId2D>& requestedLeafCells, int maxLevel) const {
  validateCompatibleForest(forest, numRoots_);
  validateMaximumLevel(forest, maxLevel);

  QuadForest2D stagedForest = forest;
  BalancedRefinementResult2D result;
  result.requestedRefinedParents =
      stagedForest.refineUnbalanced(requestedLeafCells, maxLevel);
  result.balanceRefinedParents =
      enforceTwoToOneBalance(stagedForest, maxLevel);
  forest = std::move(stagedForest);
  return result;
}

BalancedRefinementResult2D
QuadForestConnectivityBuilder2D::refineBalanced(
    QuadForest2D& forest, const CellId2D& requestedLeafCell,
    int maxLevel) const {
  return refineBalanced(forest, std::vector<CellId2D>{requestedLeafCell},
                        maxLevel);
}

BalancedCoarseningResult2D
QuadForestConnectivityBuilder2D::coarsenBalanced(
    QuadForest2D& forest,
    const std::vector<CellId2D>& requestedParentCells, int minLevel) const {
  validateCompatibleForest(forest, numRoots_);
  validateMinimumLevel(minLevel);
  if (!isTwoToOneBalanced(forest)) {
    throw std::logic_error(
        "Balanced coarsening requires an initially 2:1-balanced forest.");
  }

  std::vector<CellId2D> processingOrder =
      sortedUniqueCells(requestedParentCells);
  for (const CellId2D& parent : processingOrder) {
    if (!forest.contains(parent)) {
      throw std::invalid_argument(
          "Balanced coarsening requires parents contained in the forest.");
    }
    if (parent.level() < minLevel) {
      throw std::out_of_range(
          "Balanced coarsening would go below minLevel.");
    }
  }
  std::sort(processingOrder.begin(), processingOrder.end(),
            [](const CellId2D& lhs, const CellId2D& rhs) {
              if (lhs.level() != rhs.level()) {
                return lhs.level() > rhs.level();
              }
              return lhs < rhs;
            });

  QuadForest2D stagedForest = forest;
  BalancedCoarseningResult2D result;
  for (const CellId2D& parent : processingOrder) {
    if (!stagedForest.canCoarsen(parent, minLevel)) {
      throw std::logic_error(
          "Balanced coarsening requires a complete family of leaf children.");
    }

    QuadForest2D candidateForest = stagedForest;
    candidateForest.coarsenUnbalanced(parent, minLevel);
    if (isTwoToOneBalanced(candidateForest)) {
      stagedForest = std::move(candidateForest);
      result.coarsenedParents.push_back(parent);
    } else {
      result.skippedParents.push_back(parent);
    }
  }

  forest = std::move(stagedForest);
  return result;
}

BalancedCoarseningResult2D
QuadForestConnectivityBuilder2D::coarsenBalanced(
    QuadForest2D& forest, const CellId2D& requestedParentCell,
    int minLevel) const {
  return coarsenBalanced(
      forest, std::vector<CellId2D>{requestedParentCell}, minLevel);
}

BalancedCoarseningResult2D
QuadForestConnectivityBuilder2D::coarsenBalanced(
    AdaptiveLeafLayout2D& layout,
    const std::vector<CellId2D>& requestedParentCells,
    int minLevel) const {
  validateCompatibleLayout(layout, numRoots_);
  validateMinimumLevel(minLevel);
  if (!isTwoToOneBalanced(layout)) {
    throw std::logic_error(
        "Balanced coarsening requires an initially 2:1-balanced layout.");
  }

  std::vector<CellId2D> processingOrder =
      sortedUniqueCells(requestedParentCells);
  for (const CellId2D& parent : processingOrder) {
    if (!parent.valid() ||
        static_cast<std::size_t>(parent.rootId()) >= numRoots_) {
      throw std::invalid_argument(
          "Balanced coarsening received an invalid parent cell.");
    }
    if (parent.level() < minLevel) {
      throw std::out_of_range(
          "Balanced coarsening would go below minLevel.");
    }
  }
  std::sort(processingOrder.begin(), processingOrder.end(),
            [](const CellId2D& lhs, const CellId2D& rhs) {
              if (lhs.level() != rhs.level()) {
                return lhs.level() > rhs.level();
              }
              return lhs < rhs;
            });

  AdaptiveLeafLayout2D stagedLayout = layout;
  BalancedCoarseningResult2D result;
  for (const CellId2D& parent : processingOrder) {
    const std::array<CellId2D, 4> children = {
        parent.child(QuadChild2D::kLowerLeft),
        parent.child(QuadChild2D::kLowerRight),
        parent.child(QuadChild2D::kUpperLeft),
        parent.child(QuadChild2D::kUpperRight)};
    if (std::any_of(children.begin(), children.end(),
                    [&stagedLayout](const CellId2D& child) {
                      return !stagedLayout.contains(child);
                    })) {
      throw std::logic_error(
          "Balanced coarsening requires a complete family of leaf children.");
    }

    std::vector<CellId2D> candidateLeaves;
    candidateLeaves.reserve(
        static_cast<std::size_t>(stagedLayout.numElements()) - 3);
    for (const CellId2D& leaf : stagedLayout.leafCells()) {
      if (std::find(children.begin(), children.end(), leaf) ==
          children.end()) {
        candidateLeaves.push_back(leaf);
      }
    }
    candidateLeaves.push_back(parent);
    std::sort(candidateLeaves.begin(), candidateLeaves.end());
    AdaptiveLeafLayout2D candidateLayout(numRoots_,
                                         std::move(candidateLeaves));
    if (isTwoToOneBalanced(candidateLayout)) {
      stagedLayout = std::move(candidateLayout);
      result.coarsenedParents.push_back(parent);
    } else {
      result.skippedParents.push_back(parent);
    }
  }

  layout = std::move(stagedLayout);
  return result;
}

}  // namespace dgsem
