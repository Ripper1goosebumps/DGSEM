#include "dgsem/core/2d/quad/quad_topology_builder_2d.hpp"

#include "dgsem/core/2d/reference_element_2d.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace dgsem {
namespace {

struct EdgeKey {
  int first = -1;
  int second = -1;

  bool operator==(const EdgeKey& other) const noexcept {
    return first == other.first && second == other.second;
  }
};

struct EdgeKeyHash {
  std::size_t operator()(const EdgeKey& key) const noexcept {
    const std::size_t h1 = std::hash<int>{}(key.first);
    const std::size_t h2 = std::hash<int>{}(key.second);
    return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
  }
};

struct FaceRecord {
  int startNode = -1;
  int endNode = -1;
  int primaryElement = -1;
  int secondaryElement = -1;
  int primaryLocalFace = -1;
  int secondaryLocalFace = -1;
  std::string boundaryName;
};

struct BoundaryEdgeRecord {
  std::string name;
};

struct FaceEndpointCoordinates {
  Eigen::Vector2d start = Eigen::Vector2d::Zero();
  Eigen::Vector2d end = Eigen::Vector2d::Zero();
};

struct PeriodicFaceMatch {
  int face = -1;
  bool reversed = false;
};

EdgeKey makeEdgeKey(int a, int b) {
  if (a < 0 || b < 0 || a == b) {
    throw std::invalid_argument("Invalid edge node ids in quadrilateral topology.");
  }
  return {std::min(a, b), std::max(a, b)};
}

std::array<std::pair<int, int>, OrthonormalLegendre2D::kNumFaces> localFaceNodes(
    const QuadElementNodes2D& nodes) {
  return {{
      {nodes[0], nodes[3]},
      {nodes[1], nodes[2]},
      {nodes[0], nodes[1]},
      {nodes[3], nodes[2]},
  }};
}

void validateNodeId(int node, int numPoints) {
  if (node < 0 || node >= numPoints) {
    throw std::out_of_range("Quadrilateral element references an invalid point id.");
  }
}

void validateElementNodes(const std::vector<MeshPoint2D>& points,
                          const QuadElementNodes2D& nodes) {
  for (int node : nodes) {
    validateNodeId(node, static_cast<int>(points.size()));
  }

  for (int i = 0; i < 4; ++i) {
    for (int j = i + 1; j < 4; ++j) {
      if (nodes[i] == nodes[j]) {
        throw std::invalid_argument("Quadrilateral element contains duplicate point ids.");
      }
    }
  }
}

void validateBoundaryEdge(const QuadBoundaryEdge2D& edge, int numPoints) {
  validateNodeId(edge.startNode, numPoints);
  validateNodeId(edge.endNode, numPoints);
  if (edge.startNode == edge.endNode) {
    throw std::invalid_argument("Boundary edge cannot use the same point twice.");
  }
  if (edge.boundaryName.empty()) {
    throw std::invalid_argument("Boundary edge requires a non-empty boundary name.");
  }
}

void validatePeriodicBoundarySpec(const MeshTopology2D& topology,
                                  const PeriodicBoundaryPairSpec2D& spec) {
  if (topology.empty()) {
    throw std::invalid_argument("Cannot add periodic face pairs to an empty topology.");
  }
  if (spec.primaryBoundaryName.empty() || spec.secondaryBoundaryName.empty()) {
    throw std::invalid_argument("Periodic face pairing requires non-empty boundary names.");
  }
  if (spec.tolerance <= 0.0) {
    throw std::invalid_argument("Periodic face pair tolerance must be positive.");
  }
  if (topology.faceToNode.rows() < 2) {
    throw std::invalid_argument("Periodic face pairing requires face endpoint storage.");
  }
}

bool isPhysicalBoundaryFace(const MeshTopology2D& topology, int face) {
  const int firstElement = topology.faceToElement(0, face);
  const int secondElement = topology.faceToElement(1, face);
  return (firstElement >= 0 && secondElement < 0) ||
         (firstElement < 0 && secondElement >= 0);
}

int boundaryFaceOwner(const MeshTopology2D& topology, int face) {
  const int firstElement = topology.faceToElement(0, face);
  const int secondElement = topology.faceToElement(1, face);
  if (firstElement >= 0 && secondElement < 0) {
    return firstElement;
  }
  if (firstElement < 0 && secondElement >= 0) {
    return secondElement;
  }
  throw std::invalid_argument("Periodic face pairing requires physical boundary faces.");
}

int findElementLocalFace(const MeshTopology2D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement; ++localFace) {
    if (topology.elementToFace(localFace, element) == face) {
      return localFace;
    }
  }
  throw std::invalid_argument("Periodic face pairing could not infer local face.");
}

std::vector<int> boundaryFacesWithName(const MeshTopology2D& topology,
                                       const std::string& boundaryName) {
  if (static_cast<int>(topology.faceBoundaryNames.size()) != topology.numFaces) {
    throw std::invalid_argument("Periodic face pairing requires face-level boundary names.");
  }

  std::vector<int> faces;
  for (int face = 0; face < topology.numFaces; ++face) {
    if (topology.faceBoundaryNames[face] != boundaryName) {
      continue;
    }
    if (!isPhysicalBoundaryFace(topology, face)) {
      throw std::invalid_argument("Periodic boundary name appears on a non-boundary face.");
    }
    faces.push_back(face);
  }
  return faces;
}

void validateNodeForPeriodicPairing(const MeshTopology2D& topology, int node) {
  if (node < 0 || node >= topology.numGlobalNodes) {
    throw std::out_of_range("Periodic face pairing found an invalid face endpoint node.");
  }
}

FaceEndpointCoordinates faceEndpointCoordinates(const MeshTopology2D& topology, int face) {
  const int startNode = topology.faceToNode(0, face);
  const int endNode = topology.faceToNode(1, face);
  validateNodeForPeriodicPairing(topology, startNode);
  validateNodeForPeriodicPairing(topology, endNode);

  FaceEndpointCoordinates coordinates;
  coordinates.start << topology.nodeX(startNode), topology.nodeY(startNode);
  coordinates.end << topology.nodeX(endNode), topology.nodeY(endNode);
  return coordinates;
}

bool pointsAreNear(const Eigen::Vector2d& a, const Eigen::Vector2d& b, double tolerance) {
  return (a - b).cwiseAbs().maxCoeff() <= tolerance;
}

PeriodicFaceMatch matchSecondaryPeriodicFace(
    const MeshTopology2D& topology, int primaryFace, const std::vector<int>& secondaryFaces,
    const std::unordered_set<int>& usedSecondaryFaces,
    const Eigen::Vector2d& primaryToSecondaryTranslation, double tolerance) {
  const FaceEndpointCoordinates primary = faceEndpointCoordinates(topology, primaryFace);
  const Eigen::Vector2d translatedStart = primary.start + primaryToSecondaryTranslation;
  const Eigen::Vector2d translatedEnd = primary.end + primaryToSecondaryTranslation;

  PeriodicFaceMatch match;
  int numMatches = 0;
  for (int secondaryFace : secondaryFaces) {
    if (secondaryFace == primaryFace ||
        usedSecondaryFaces.find(secondaryFace) != usedSecondaryFaces.end()) {
      continue;
    }

    const FaceEndpointCoordinates secondary = faceEndpointCoordinates(topology, secondaryFace);
    const bool sameOrientation =
        pointsAreNear(translatedStart, secondary.start, tolerance) &&
        pointsAreNear(translatedEnd, secondary.end, tolerance);
    const bool reversedOrientation =
        pointsAreNear(translatedStart, secondary.end, tolerance) &&
        pointsAreNear(translatedEnd, secondary.start, tolerance);

    if (sameOrientation) {
      match.face = secondaryFace;
      match.reversed = false;
      ++numMatches;
    }
    if (reversedOrientation) {
      match.face = secondaryFace;
      match.reversed = true;
      ++numMatches;
    }
  }

  if (numMatches == 0) {
    throw std::invalid_argument("Periodic boundary face could not be matched by translation.");
  }
  if (numMatches > 1) {
    throw std::invalid_argument("Periodic boundary face has an ambiguous translation match.");
  }
  return match;
}

}  // namespace

MeshTopology2D UnstructuredQuadTopologyBuilder2D::build(
    const std::vector<MeshPoint2D>& points,
    const std::vector<QuadElementNodes2D>& elements,
    const std::vector<QuadBoundaryEdge2D>& boundaryEdges,
    int numFaceNodes) {
  if (points.empty()) {
    throw std::invalid_argument("UnstructuredQuadTopologyBuilder2D requires points.");
  }
  if (elements.empty()) {
    throw std::invalid_argument("UnstructuredQuadTopologyBuilder2D requires elements.");
  }
  if (numFaceNodes < 1) {
    throw std::invalid_argument("numFaceNodes must be >= 1.");
  }

  std::unordered_map<EdgeKey, BoundaryEdgeRecord, EdgeKeyHash> boundaryEdgesByKey;
  boundaryEdgesByKey.reserve(boundaryEdges.size());
  for (const QuadBoundaryEdge2D& edge : boundaryEdges) {
    validateBoundaryEdge(edge, static_cast<int>(points.size()));
    const EdgeKey key = makeEdgeKey(edge.startNode, edge.endNode);
    if (!boundaryEdgesByKey.emplace(key, BoundaryEdgeRecord{edge.boundaryName}).second) {
      throw std::invalid_argument("Duplicate boundary edge in quadrilateral topology input.");
    }
  }

  std::vector<FaceRecord> faces;
  std::unordered_map<EdgeKey, int, EdgeKeyHash> faceByEdge;
  faces.reserve(elements.size() * OrthonormalLegendre2D::kNumFaces);
  faceByEdge.reserve(elements.size() * OrthonormalLegendre2D::kNumFaces);

  std::vector<std::array<int, OrthonormalLegendre2D::kNumFaces>> elementFaces(elements.size());
  for (auto& faceIds : elementFaces) {
    faceIds.fill(-1);
  }

  for (int element = 0; element < static_cast<int>(elements.size()); ++element) {
    validateElementNodes(points, elements[element]);
    const auto localEdges = localFaceNodes(elements[element]);

    for (int localFace = 0; localFace < OrthonormalLegendre2D::kNumFaces; ++localFace) {
      const int startNode = localEdges[localFace].first;
      const int endNode = localEdges[localFace].second;
      const EdgeKey key = makeEdgeKey(startNode, endNode);
      const auto existingFace = faceByEdge.find(key);

      if (existingFace == faceByEdge.end()) {
        const int face = static_cast<int>(faces.size());
        FaceRecord record;
        record.startNode = startNode;
        record.endNode = endNode;
        record.primaryElement = element;
        record.primaryLocalFace = localFace;
        faces.push_back(record);
        faceByEdge.emplace(key, face);
        elementFaces[element][localFace] = face;
        continue;
      }

      FaceRecord& record = faces[existingFace->second];
      if (record.secondaryElement >= 0) {
        throw std::invalid_argument("Non-manifold quadrilateral edge has more than two elements.");
      }
      record.secondaryElement = element;
      record.secondaryLocalFace = localFace;
      elementFaces[element][localFace] = existingFace->second;
    }
  }

  std::unordered_set<EdgeKey, EdgeKeyHash> usedBoundaryEdges;
  usedBoundaryEdges.reserve(boundaryEdges.size());
  const bool requireAllBoundaryFacesTagged = !boundaryEdges.empty();

  for (FaceRecord& face : faces) {
    const EdgeKey key = makeEdgeKey(face.startNode, face.endNode);
    const auto boundaryEdge = boundaryEdgesByKey.find(key);
    if (boundaryEdge != boundaryEdgesByKey.end()) {
      if (face.secondaryElement >= 0) {
        throw std::invalid_argument("Boundary edge input belongs to an interior face.");
      }
      face.boundaryName = boundaryEdge->second.name;
      usedBoundaryEdges.insert(key);
    } else if (face.secondaryElement < 0 && requireAllBoundaryFacesTagged) {
      throw std::invalid_argument("Boundary face is missing from boundary edge input.");
    }
  }

  if (usedBoundaryEdges.size() != boundaryEdgesByKey.size()) {
    throw std::invalid_argument("Boundary edge input contains an edge not used by the mesh.");
  }

  MeshTopology2D topology;
  topology.numElements = static_cast<int>(elements.size());
  topology.numGlobalNodes = static_cast<int>(points.size());
  topology.numFaces = static_cast<int>(faces.size());
  topology.numFacesPerElement = OrthonormalLegendre2D::kNumFaces;
  topology.numFaceNodes = numFaceNodes;

  topology.nodeX.setZero(topology.numGlobalNodes);
  topology.nodeY.setZero(topology.numGlobalNodes);
  topology.elementToNode.setZero(4, topology.numElements);
  topology.faceToNode.setZero(2, topology.numFaces);
  topology.faceToElement = Eigen::MatrixXi::Constant(2, topology.numFaces, -1);
  topology.faceBoundaryNames.assign(topology.numFaces, "");
  topology.elementToFace =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);

  for (int node = 0; node < topology.numGlobalNodes; ++node) {
    topology.nodeX(node) = points[node].x;
    topology.nodeY(node) = points[node].y;
  }

  for (int element = 0; element < topology.numElements; ++element) {
    for (int localNode = 0; localNode < 4; ++localNode) {
      topology.elementToNode(localNode, element) = elements[element][localNode];
    }
    for (int localFace = 0; localFace < topology.numFacesPerElement; ++localFace) {
      topology.elementToFace(localFace, element) = elementFaces[element][localFace];
    }
  }

  for (int face = 0; face < topology.numFaces; ++face) {
    const FaceRecord& record = faces[face];
    topology.faceToNode.col(face) << record.startNode, record.endNode;
    topology.faceToElement(0, face) = record.primaryElement;
    topology.faceToElement(1, face) = record.secondaryElement;
    if (record.secondaryElement < 0) {
      topology.faceBoundaryNames[face] = record.boundaryName;
    }
  }

  return topology;
}

void UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
    MeshTopology2D& topology, const PeriodicBoundaryPairSpec2D& spec) {
  validatePeriodicBoundarySpec(topology, spec);

  const std::vector<int> primaryFaces =
      boundaryFacesWithName(topology, spec.primaryBoundaryName);
  const std::vector<int> secondaryFaces =
      boundaryFacesWithName(topology, spec.secondaryBoundaryName);
  if (primaryFaces.empty()) {
    throw std::invalid_argument("Primary periodic boundary name has no boundary faces.");
  }
  if (secondaryFaces.empty()) {
    throw std::invalid_argument("Secondary periodic boundary name has no boundary faces.");
  }
  if (primaryFaces.size() != secondaryFaces.size()) {
    throw std::invalid_argument("Periodic boundary names must contain the same number of faces.");
  }

  std::unordered_set<int> usedSecondaryFaces;
  usedSecondaryFaces.reserve(secondaryFaces.size());
  for (int primaryFace : primaryFaces) {
    const PeriodicFaceMatch match = matchSecondaryPeriodicFace(
        topology, primaryFace, secondaryFaces, usedSecondaryFaces,
        spec.primaryToSecondaryTranslation, spec.tolerance);
    usedSecondaryFaces.insert(match.face);

    PeriodicFacePair2D pair;
    pair.primaryFace = primaryFace;
    pair.secondaryFace = match.face;
    pair.primaryElement = boundaryFaceOwner(topology, primaryFace);
    pair.secondaryElement = boundaryFaceOwner(topology, match.face);
    pair.primaryLocalFace = findElementLocalFace(topology, pair.primaryElement, primaryFace);
    pair.secondaryLocalFace = findElementLocalFace(topology, pair.secondaryElement, match.face);
    pair.secondaryStartNode = match.reversed ? topology.numFaceNodes - 1 : 0;
    pair.secondaryNodeIncrement = match.reversed ? -1 : 1;
    pair.translation = spec.primaryToSecondaryTranslation;
    topology.periodicFacePairs.push_back(pair);
  }
}

void UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
    MeshTopology2D& topology, const std::string& primaryBoundaryName,
    const std::string& secondaryBoundaryName,
    const Eigen::Vector2d& primaryToSecondaryTranslation, double tolerance) {
  PeriodicBoundaryPairSpec2D spec;
  spec.primaryBoundaryName = primaryBoundaryName;
  spec.secondaryBoundaryName = secondaryBoundaryName;
  spec.primaryToSecondaryTranslation = primaryToSecondaryTranslation;
  spec.tolerance = tolerance;
  addPeriodicFacePairsByTranslation(topology, spec);
}

}  // namespace dgsem
