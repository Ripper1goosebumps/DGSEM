#include "dgsem/core/2d/mesh_cache_2d.hpp"

#include <stdexcept>

namespace dgsem {
namespace {

int findLocalFace(const MeshTopology2D& topology, int element, int face) {
  for (int localFace = 0; localFace < topology.numFacesPerElement; ++localFace) {
    if (topology.elementToFace(localFace, element) == face) {
      return localFace;
    }
  }
  throw std::invalid_argument("Mesh topology is missing an element-to-face entry.");
}

int matchedNodeStart(const MeshTopology2D& topology, int element, int localFace) {
  if (topology.numFaceNodes <= 0) {
    return 0;
  }
  const int row = localFace * topology.numFaceNodes;
  if (row < topology.faceNodeMatchings.rows() && element < topology.faceNodeMatchings.cols()) {
    const int matchedNode = topology.faceNodeMatchings(row, element);
    if (matchedNode >= 0) {
      return matchedNode;
    }
  }
  return topology.faceNodeOrientations(localFace, element) < 0 ? topology.numFaceNodes - 1 : 0;
}

int matchedNodeIncrement(const MeshTopology2D& topology, int element, int localFace) {
  if (topology.numFaceNodes <= 1) {
    return topology.faceNodeOrientations(localFace, element) < 0 ? -1 : 1;
  }

  const int row = localFace * topology.numFaceNodes;
  const bool matchingAvailable =
      row + 1 < topology.faceNodeMatchings.rows() && element < topology.faceNodeMatchings.cols();
  if (matchingAvailable) {
    const int first = topology.faceNodeMatchings(row, element);
    const int second = topology.faceNodeMatchings(row + 1, element);
    if (first >= 0 && second >= 0 && first != second) {
      return second - first;
    }
  }
  return topology.faceNodeOrientations(localFace, element) < 0 ? -1 : 1;
}

int boundaryTagForFace(const MeshTopology2D& topology, int face, int element, int localFace) {
  if (face >= 0 && face < topology.faceBoundaryTags.size()) {
    const int tag = topology.faceBoundaryTags(face);
    if (tag != 0) {
      return tag;
    }
  }
  return topology.boundaryTags(localFace, element);
}

}  // namespace

MeshComputationCache2D buildMeshComputationCache2D(const MeshTopology2D& topology) {
  MeshComputationCache2D cache;
  cache.interfaces.reserve(topology.numFaces);
  cache.boundaryFaces.reserve(topology.numFaces);

  for (int face = 0; face < topology.numFaces; ++face) {
    const int firstElement = topology.faceToElement(0, face);
    const int secondElement = topology.faceToElement(1, face);

    if (firstElement >= 0 && secondElement >= 0) {
      InterfaceCache2D interfaceCache;
      interfaceCache.face = face;
      interfaceCache.primaryElement = firstElement;
      interfaceCache.secondaryElement = secondElement;
      interfaceCache.primaryLocalFace = findLocalFace(topology, firstElement, face);
      interfaceCache.secondaryLocalFace = findLocalFace(topology, secondElement, face);
      interfaceCache.secondaryStartNode =
          matchedNodeStart(topology, firstElement, interfaceCache.primaryLocalFace);
      interfaceCache.secondaryNodeIncrement =
          matchedNodeIncrement(topology, firstElement, interfaceCache.primaryLocalFace);
      cache.interfaces.push_back(interfaceCache);
      continue;
    }

    const int boundaryElement = firstElement >= 0 ? firstElement : secondElement;
    if (boundaryElement >= 0) {
      BoundaryFaceCache2D boundaryCache;
      boundaryCache.face = face;
      boundaryCache.element = boundaryElement;
      boundaryCache.localFace = findLocalFace(topology, boundaryElement, face);
      boundaryCache.boundaryTag =
          boundaryTagForFace(topology, face, boundaryCache.element, boundaryCache.localFace);
      cache.boundaryFaces.push_back(boundaryCache);
    }
  }

  return cache;
}

}  // namespace dgsem
