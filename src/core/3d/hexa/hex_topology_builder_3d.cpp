#include "dgsem/core/3d/hexa/hex_topology_builder_3d.hpp"

#include "dgsem/core/3d/reference_element_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

struct QuadKey3D {
  std::array<int, 4> nodes{};

  bool operator==(const QuadKey3D& other) const noexcept {
    return nodes == other.nodes;
  }
};

struct QuadKeyHash3D {
  std::size_t operator()(const QuadKey3D& key) const noexcept {
    std::size_t result = 0;
    for (int node : key.nodes) {
      const std::size_t value = std::hash<int>{}(node);
      result ^= value + 0x9e3779b9u + (result << 6) + (result >> 2);
    }
    return result;
  }
};

struct FaceRecord3D {
  std::array<int, 4> primaryNodes{};
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  std::string boundaryName;
  FacePermutation3D secondaryPermutation;
};

QuadKey3D makeQuadKey(std::array<int, 4> nodes) {
  std::sort(nodes.begin(), nodes.end());
  for (int index = 1; index < 4; ++index) {
    if (nodes[index] == nodes[index - 1]) {
      throw std::invalid_argument(
          "Hexahedron face contains duplicate corner node ids.");
    }
  }
  return {nodes};
}

void validatePoint(int point, int numPoints) {
  if (point < 0 || point >= numPoints) {
    throw std::out_of_range(
        "Hexahedron connectivity references an invalid point id.");
  }
}

void validateElement(const std::vector<MeshPoint3D>& points,
                     const HexElementNodes3D& element) {
  std::unordered_set<int> unique;
  for (int node : element) {
    validatePoint(node, static_cast<int>(points.size()));
    unique.insert(node);
    const MeshPoint3D& point = points[static_cast<std::size_t>(node)];
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z)) {
      throw std::invalid_argument(
          "Unstructured hexahedron point coordinates must be finite.");
    }
  }
  if (unique.size() != element.size()) {
    throw std::invalid_argument(
        "Hexahedron element contains duplicate corner node ids.");
  }
}

bool samePermutation(const FacePermutation3D& first,
                     const FacePermutation3D& second) {
  return first.swapUV == second.swapUV && first.flipU == second.flipU &&
         first.flipV == second.flipV;
}

int faceCornerIndex(int u, int v) {
  if (u == 0 && v == 0) return 0;
  if (u == 1 && v == 0) return 1;
  if (u == 1 && v == 1) return 2;
  if (u == 0 && v == 1) return 3;
  throw std::out_of_range("Quadrilateral corner coordinates must be 0 or 1.");
}

int findElementLocalFace(const MeshTopology3D& topology, int element,
                         int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    if (topology.elementToFace(localFace, element) == face) {
      return localFace;
    }
  }
  throw std::invalid_argument(
      "Could not infer the element-local hexahedron face.");
}

int boundaryFaceOwner(const MeshTopology3D& topology, int face) {
  const int first = topology.faceToElement(0, face);
  const int second = topology.faceToElement(1, face);
  if (first >= 0 && second < 0) return first;
  if (first < 0 && second >= 0) return second;
  throw std::invalid_argument(
      "Periodic pairing requires a physical boundary face.");
}

std::vector<int> boundaryFacesWithName(const MeshTopology3D& topology,
                                       const std::string& name) {
  std::vector<int> result;
  for (int face = 0; face < topology.numFaces; ++face) {
    if (topology.faceBoundaryNames[static_cast<std::size_t>(face)] == name) {
      boundaryFaceOwner(topology, face);
      result.push_back(face);
    }
  }
  return result;
}

Eigen::Vector3d point(const MeshTopology3D& topology, int node) {
  if (node < 0 || node >= topology.numGlobalNodes) {
    throw std::out_of_range("Face references an invalid topology node.");
  }
  return {topology.nodeX(node), topology.nodeY(node), topology.nodeZ(node)};
}

bool pointsNear(const Eigen::Vector3d& first, const Eigen::Vector3d& second,
                double tolerance) {
  const double scale = std::max(
      {1.0, first.cwiseAbs().maxCoeff(), second.cwiseAbs().maxCoeff()});
  return (first - second).cwiseAbs().maxCoeff() <= tolerance * scale;
}

struct PeriodicMatch3D {
  int face = -1;
  FacePermutation3D permutation;
};

PeriodicMatch3D matchPeriodicFace(
    const MeshTopology3D& topology, int primaryFace,
    const std::vector<int>& secondaryFaces,
    const std::unordered_set<int>& usedSecondaryFaces,
    const Eigen::Vector3d& translation, double tolerance) {
  const std::array<int, 4> uvU{{0, 1, 1, 0}};
  const std::array<int, 4> uvV{{0, 0, 1, 1}};
  PeriodicMatch3D match;
  int numMatches = 0;
  for (int secondaryFace : secondaryFaces) {
    if (secondaryFace == primaryFace ||
        usedSecondaryFaces.find(secondaryFace) !=
            usedSecondaryFaces.end()) {
      continue;
    }
    for (int swap = 0; swap < 2; ++swap) {
      for (int flipU = 0; flipU < 2; ++flipU) {
        for (int flipV = 0; flipV < 2; ++flipV) {
          const FacePermutation3D candidate{swap != 0, flipU != 0,
                                             flipV != 0};
          bool compatible = true;
          for (int corner = 0; corner < 4; ++corner) {
            const auto [secondaryU, secondaryV] =
                candidate.matchedSecondaryCoordinates(
                    uvU[static_cast<std::size_t>(corner)],
                    uvV[static_cast<std::size_t>(corner)], 2);
            const int secondaryCorner =
                faceCornerIndex(secondaryU, secondaryV);
            const int primaryNode = topology.faceToNode(corner, primaryFace);
            const int secondaryNode =
                topology.faceToNode(secondaryCorner, secondaryFace);
            compatible = compatible && pointsNear(
                point(topology, primaryNode) + translation,
                point(topology, secondaryNode), tolerance);
          }
          if (compatible) {
            match.face = secondaryFace;
            match.permutation = candidate;
            ++numMatches;
          }
        }
      }
    }
  }
  if (numMatches == 0) {
    throw std::invalid_argument(
        "Periodic hexahedron face could not be matched by translation.");
  }
  if (numMatches > 1) {
    throw std::invalid_argument(
        "Periodic hexahedron face has an ambiguous translation match.");
  }
  return match;
}

}  // namespace

std::array<int, 4> hexLocalFaceCornerNodes3D(
    const HexElementNodes3D& nodes, int localFace) {
  switch (localFace) {
    case OrthonormalLegendre3D::kLeftFace:
      return {{nodes[0], nodes[3], nodes[7], nodes[4]}};
    case OrthonormalLegendre3D::kRightFace:
      return {{nodes[1], nodes[2], nodes[6], nodes[5]}};
    case OrthonormalLegendre3D::kBottomFace:
      return {{nodes[0], nodes[1], nodes[5], nodes[4]}};
    case OrthonormalLegendre3D::kTopFace:
      return {{nodes[3], nodes[2], nodes[6], nodes[7]}};
    case OrthonormalLegendre3D::kBackFace:
      return {{nodes[0], nodes[1], nodes[2], nodes[3]}};
    case OrthonormalLegendre3D::kFrontFace:
      return {{nodes[4], nodes[5], nodes[6], nodes[7]}};
    default:
      throw std::out_of_range(
          "Hexahedron local face index must be in [0, 5].");
  }
}

FacePermutation3D inferFacePermutation3D(
    const std::array<int, 4>& primaryNodes,
    const std::array<int, 4>& secondaryNodes) {
  if (!(makeQuadKey(primaryNodes) == makeQuadKey(secondaryNodes))) {
    throw std::invalid_argument(
        "Cannot infer a face permutation from different corner sets.");
  }
  const std::array<int, 4> uvU{{0, 1, 1, 0}};
  const std::array<int, 4> uvV{{0, 0, 1, 1}};
  bool found = false;
  FacePermutation3D result;
  for (int swap = 0; swap < 2; ++swap) {
    for (int flipU = 0; flipU < 2; ++flipU) {
      for (int flipV = 0; flipV < 2; ++flipV) {
        const FacePermutation3D candidate{swap != 0, flipU != 0,
                                           flipV != 0};
        bool matches = true;
        for (int corner = 0; corner < 4; ++corner) {
          const auto [secondaryU, secondaryV] =
              candidate.matchedSecondaryCoordinates(
                  uvU[static_cast<std::size_t>(corner)],
                  uvV[static_cast<std::size_t>(corner)], 2);
          matches = matches &&
              primaryNodes[static_cast<std::size_t>(corner)] ==
                  secondaryNodes[static_cast<std::size_t>(
                      faceCornerIndex(secondaryU, secondaryV))];
        }
        if (matches) {
          if (found && !samePermutation(result, candidate)) {
            throw std::invalid_argument(
                "Hexahedron face permutation is ambiguous.");
          }
          result = candidate;
          found = true;
        }
      }
    }
  }
  if (!found) {
    throw std::invalid_argument(
        "Hexahedron faces do not have a valid square permutation.");
  }
  return result;
}

MeshTopology3D UnstructuredHexTopologyBuilder3D::build(
    const std::vector<MeshPoint3D>& points,
    const std::vector<HexElementNodes3D>& elements,
    const std::vector<HexBoundaryFace3D>& boundaryFaces,
    int numFaceNodes) {
  if (points.empty() || elements.empty()) {
    throw std::invalid_argument(
        "Unstructured hexahedron topology requires points and elements.");
  }
  if (numFaceNodes < 1) {
    throw std::invalid_argument("numFaceNodes must be positive.");
  }

  std::unordered_map<QuadKey3D, std::string, QuadKeyHash3D> boundaryByKey;
  for (const HexBoundaryFace3D& boundary : boundaryFaces) {
    if (boundary.boundaryName.empty()) {
      throw std::invalid_argument(
          "Unstructured hexahedron boundary name cannot be empty.");
    }
    for (int node : boundary.nodeIds) {
      validatePoint(node, static_cast<int>(points.size()));
    }
    if (!boundaryByKey.emplace(makeQuadKey(boundary.nodeIds),
                               boundary.boundaryName)
             .second) {
      throw std::invalid_argument(
          "Duplicate boundary quadrilateral in hexahedron topology input.");
    }
  }

  std::vector<FaceRecord3D> faces;
  std::unordered_map<QuadKey3D, int, QuadKeyHash3D> faceByKey;
  std::vector<std::array<int, OrthonormalLegendre3D::kNumFaces>>
      elementFaces(elements.size());
  for (auto& elementFace : elementFaces) elementFace.fill(-1);

  for (int element = 0; element < static_cast<int>(elements.size());
       ++element) {
    validateElement(points, elements[static_cast<std::size_t>(element)]);
    for (int localFace = 0;
         localFace < OrthonormalLegendre3D::kNumFaces; ++localFace) {
      const std::array<int, 4> nodes = hexLocalFaceCornerNodes3D(
          elements[static_cast<std::size_t>(element)], localFace);
      const QuadKey3D key = makeQuadKey(nodes);
      const auto existing = faceByKey.find(key);
      if (existing == faceByKey.end()) {
        const int face = static_cast<int>(faces.size());
        faces.push_back({nodes, element, -1, localFace, -1, "", {}});
        faceByKey.emplace(key, face);
        elementFaces[static_cast<std::size_t>(element)]
                    [static_cast<std::size_t>(localFace)] = face;
        continue;
      }
      FaceRecord3D& record = faces[static_cast<std::size_t>(existing->second)];
      if (record.secondaryElement >= 0) {
        throw std::invalid_argument(
            "Non-manifold quadrilateral face has more than two hexahedra.");
      }
      record.secondaryElement = element;
      record.secondaryLocalFace = localFace;
      record.secondaryPermutation =
          inferFacePermutation3D(record.primaryNodes, nodes);
      elementFaces[static_cast<std::size_t>(element)]
                  [static_cast<std::size_t>(localFace)] = existing->second;
    }
  }

  std::unordered_set<QuadKey3D, QuadKeyHash3D> usedBoundaryFaces;
  const bool requireCompleteBoundaryTags = !boundaryFaces.empty();
  for (FaceRecord3D& face : faces) {
    const QuadKey3D key = makeQuadKey(face.primaryNodes);
    const auto boundary = boundaryByKey.find(key);
    if (face.secondaryElement >= 0) {
      if (boundary != boundaryByKey.end()) {
        throw std::invalid_argument(
            "Boundary quadrilateral belongs to an interior face.");
      }
    } else if (boundary != boundaryByKey.end()) {
      face.boundaryName = boundary->second;
      usedBoundaryFaces.insert(key);
    } else if (requireCompleteBoundaryTags) {
      throw std::invalid_argument(
          "Physical hexahedron boundary face is missing a boundary tag.");
    }
  }
  if (usedBoundaryFaces.size() != boundaryByKey.size()) {
    throw std::invalid_argument(
        "Boundary input contains a quadrilateral unused by the mesh.");
  }

  MeshTopology3D topology;
  topology.numElements = static_cast<int>(elements.size());
  topology.numGlobalNodes = static_cast<int>(points.size());
  topology.numFaces = static_cast<int>(faces.size());
  topology.numFacesPerElement = OrthonormalLegendre3D::kNumFaces;
  topology.numFaceNodes = numFaceNodes;
  topology.nodeX.resize(topology.numGlobalNodes);
  topology.nodeY.resize(topology.numGlobalNodes);
  topology.nodeZ.resize(topology.numGlobalNodes);
  topology.elementToNode.resize(8, topology.numElements);
  topology.elementToFace.resize(topology.numFacesPerElement,
                                topology.numElements);
  topology.faceToNode.resize(4, topology.numFaces);
  topology.faceToElement = Eigen::MatrixXi::Constant(2, topology.numFaces, -1);
  topology.faceBoundaryNames.assign(topology.numFaces, "");
  topology.faceSecondaryPermutations.assign(topology.numFaces, {});

  for (int node = 0; node < topology.numGlobalNodes; ++node) {
    const MeshPoint3D& coordinate = points[static_cast<std::size_t>(node)];
    topology.nodeX(node) = coordinate.x;
    topology.nodeY(node) = coordinate.y;
    topology.nodeZ(node) = coordinate.z;
  }
  for (int element = 0; element < topology.numElements; ++element) {
    for (int corner = 0; corner < 8; ++corner) {
      topology.elementToNode(corner, element) =
          elements[static_cast<std::size_t>(element)]
                  [static_cast<std::size_t>(corner)];
    }
    for (int localFace = 0; localFace < topology.numFacesPerElement;
         ++localFace) {
      topology.elementToFace(localFace, element) =
          elementFaces[static_cast<std::size_t>(element)]
                      [static_cast<std::size_t>(localFace)];
    }
  }
  for (int face = 0; face < topology.numFaces; ++face) {
    const FaceRecord3D& record = faces[static_cast<std::size_t>(face)];
    for (int corner = 0; corner < 4; ++corner) {
      topology.faceToNode(corner, face) =
          record.primaryNodes[static_cast<std::size_t>(corner)];
    }
    topology.faceToElement(0, face) = record.primaryElement;
    topology.faceToElement(1, face) = record.secondaryElement;
    topology.faceBoundaryNames[static_cast<std::size_t>(face)] =
        record.boundaryName;
    topology.faceSecondaryPermutations[static_cast<std::size_t>(face)] =
        record.secondaryPermutation;
  }
  return topology;
}

void UnstructuredHexTopologyBuilder3D::addPeriodicFacePairsByTranslation(
    MeshTopology3D& topology, const PeriodicBoundaryPairSpec3D& spec) {
  if (spec.primaryBoundaryName.empty() ||
      spec.secondaryBoundaryName.empty()) {
    throw std::invalid_argument(
        "Periodic hexahedron boundary names cannot be empty.");
  }
  if (!spec.primaryToSecondaryTranslation.allFinite() ||
      !std::isfinite(spec.tolerance) || !(spec.tolerance > 0.0)) {
    throw std::invalid_argument(
        "Periodic hexahedron translation/tolerance is invalid.");
  }
  const std::vector<int> primaryFaces =
      boundaryFacesWithName(topology, spec.primaryBoundaryName);
  const std::vector<int> secondaryFaces =
      boundaryFacesWithName(topology, spec.secondaryBoundaryName);
  if (primaryFaces.empty() || primaryFaces.size() != secondaryFaces.size()) {
    throw std::invalid_argument(
        "Periodic hexahedron boundary sets must be nonempty and equal-sized.");
  }
  std::unordered_set<int> usedSecondaryFaces;
  for (int primaryFace : primaryFaces) {
    const PeriodicMatch3D match = matchPeriodicFace(
        topology, primaryFace, secondaryFaces, usedSecondaryFaces,
        spec.primaryToSecondaryTranslation, spec.tolerance);
    usedSecondaryFaces.insert(match.face);
    PeriodicFacePair3D pair;
    pair.primaryFace = primaryFace;
    pair.secondaryFace = match.face;
    pair.primaryElement = boundaryFaceOwner(topology, primaryFace);
    pair.secondaryElement = boundaryFaceOwner(topology, match.face);
    pair.primaryLocalFace =
        findElementLocalFace(topology, pair.primaryElement, primaryFace);
    pair.secondaryLocalFace =
        findElementLocalFace(topology, pair.secondaryElement, match.face);
    pair.secondaryPermutation = match.permutation;
    pair.translation = spec.primaryToSecondaryTranslation;
    topology.periodicFacePairs.push_back(pair);
  }
}

void UnstructuredHexTopologyBuilder3D::addPeriodicFacePairsByTranslation(
    MeshTopology3D& topology, const std::string& primaryBoundaryName,
    const std::string& secondaryBoundaryName,
    const Eigen::Vector3d& primaryToSecondaryTranslation,
    double tolerance) {
  addPeriodicFacePairsByTranslation(
      topology,
      PeriodicBoundaryPairSpec3D{primaryBoundaryName, secondaryBoundaryName,
                                 primaryToSecondaryTranslation, tolerance});
}

}  // namespace dgsem
