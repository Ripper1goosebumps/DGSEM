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
  int boundaryTag = 0;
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
  if (edge.boundaryTag == 0) {
    throw std::invalid_argument("Boundary edge requires a nonzero boundary tag.");
  }
}

bool hasSameOrientation(int a0, int a1, int b0, int b1) {
  return a0 == b0 && a1 == b1;
}

bool hasOppositeOrientation(int a0, int a1, int b0, int b1) {
  return a0 == b1 && a1 == b0;
}

void assignInternalFaceMatching(MeshTopology2D& topology, int element, int localFace,
                                int neighborElement, int neighborLocalFace,
                                bool reversed) {
  topology.faceNeighbors(localFace, element) = neighborElement;
  topology.faceNeighborFaces(localFace, element) = neighborLocalFace;
  topology.faceNodeOrientations(localFace, element) = reversed ? -1 : 1;

  for (int localNode = 0; localNode < topology.numFaceNodes; ++localNode) {
    const int matchingNode = reversed ? topology.numFaceNodes - 1 - localNode : localNode;
    topology.faceNodeMatchings(localFace * topology.numFaceNodes + localNode, element) =
        matchingNode;
  }
}

void assignMatchingFromEdges(MeshTopology2D& topology, int element, int localFace,
                             int localStart, int localEnd, int neighborElement,
                             int neighborLocalFace, int neighborStart, int neighborEnd) {
  if (hasSameOrientation(localStart, localEnd, neighborStart, neighborEnd)) {
    assignInternalFaceMatching(topology, element, localFace, neighborElement,
                               neighborLocalFace, false);
    return;
  }
  if (hasOppositeOrientation(localStart, localEnd, neighborStart, neighborEnd)) {
    assignInternalFaceMatching(topology, element, localFace, neighborElement,
                               neighborLocalFace, true);
    return;
  }
  throw std::logic_error("Internal face endpoints are inconsistent.");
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

  std::unordered_map<EdgeKey, int, EdgeKeyHash> boundaryTags;
  boundaryTags.reserve(boundaryEdges.size());
  for (const QuadBoundaryEdge2D& edge : boundaryEdges) {
    validateBoundaryEdge(edge, static_cast<int>(points.size()));
    const EdgeKey key = makeEdgeKey(edge.startNode, edge.endNode);
    if (!boundaryTags.emplace(key, edge.boundaryTag).second) {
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
    const auto boundaryTag = boundaryTags.find(key);
    if (boundaryTag != boundaryTags.end()) {
      if (face.secondaryElement >= 0) {
        throw std::invalid_argument("Boundary edge input belongs to an interior face.");
      }
      face.boundaryTag = boundaryTag->second;
      usedBoundaryEdges.insert(key);
    } else if (face.secondaryElement < 0 && requireAllBoundaryFacesTagged) {
      throw std::invalid_argument("Boundary face is missing from boundary edge input.");
    }
  }

  if (usedBoundaryEdges.size() != boundaryTags.size()) {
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
  topology.faceBoundaryTags = Eigen::VectorXi::Zero(topology.numFaces);
  topology.elementToFace =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);
  topology.faceNeighbors =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);
  topology.faceNeighborFaces =
      Eigen::MatrixXi::Constant(topology.numFacesPerElement, topology.numElements, -1);
  topology.faceNodeMatchings = Eigen::MatrixXi::Constant(
      topology.numFacesPerElement * topology.numFaceNodes, topology.numElements, -1);
  topology.faceNodeOrientations =
      Eigen::MatrixXi::Zero(topology.numFacesPerElement, topology.numElements);
  topology.boundaryTags =
      Eigen::MatrixXi::Zero(topology.numFacesPerElement, topology.numElements);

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
    topology.faceBoundaryTags(face) = record.boundaryTag;

    if (record.secondaryElement >= 0) {
      const auto primaryEdges = localFaceNodes(elements[record.primaryElement]);
      const auto secondaryEdges = localFaceNodes(elements[record.secondaryElement]);
      const auto primaryEdge = primaryEdges[record.primaryLocalFace];
      const auto secondaryEdge = secondaryEdges[record.secondaryLocalFace];

      assignMatchingFromEdges(topology, record.primaryElement, record.primaryLocalFace,
                              primaryEdge.first, primaryEdge.second,
                              record.secondaryElement, record.secondaryLocalFace,
                              secondaryEdge.first, secondaryEdge.second);
      assignMatchingFromEdges(topology, record.secondaryElement, record.secondaryLocalFace,
                              secondaryEdge.first, secondaryEdge.second,
                              record.primaryElement, record.primaryLocalFace,
                              primaryEdge.first, primaryEdge.second);
    } else {
      topology.boundaryTags(record.primaryLocalFace, record.primaryElement) =
          record.boundaryTag;
    }
  }

  return topology;
}

}  // namespace dgsem
