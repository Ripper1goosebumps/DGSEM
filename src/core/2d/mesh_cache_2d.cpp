#include "dgsem/core/2d/mesh_cache_2d.hpp"

#include "dgsem/core/2d/reference_element_2d.hpp"

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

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

std::pair<int, int> localFaceEndpoints(const MeshTopology2D& topology, int element,
                                       int localFace) {
  if (element < 0 || element >= topology.numElements) {
    throw std::out_of_range("Mesh topology local face endpoint element is out of range.");
  }
  if (topology.elementToNode.rows() < 4 || element >= topology.elementToNode.cols()) {
    throw std::invalid_argument("Mesh topology element-to-node storage is incomplete.");
  }

  switch (localFace) {
    case OrthonormalLegendre2D::kLeftFace:
      return {topology.elementToNode(0, element), topology.elementToNode(3, element)};
    case OrthonormalLegendre2D::kRightFace:
      return {topology.elementToNode(1, element), topology.elementToNode(2, element)};
    case OrthonormalLegendre2D::kBottomFace:
      return {topology.elementToNode(0, element), topology.elementToNode(1, element)};
    case OrthonormalLegendre2D::kTopFace:
      return {topology.elementToNode(3, element), topology.elementToNode(2, element)};
    default:
      throw std::out_of_range("Unknown quadrilateral local face.");
  }
}

std::pair<int, int> secondaryNodeTraversal(const MeshTopology2D& topology,
                                           int primaryElement, int primaryLocalFace,
                                           int secondaryElement, int secondaryLocalFace) {
  const auto primary = localFaceEndpoints(topology, primaryElement, primaryLocalFace);
  const auto secondary = localFaceEndpoints(topology, secondaryElement, secondaryLocalFace);

  if (primary.first == secondary.first && primary.second == secondary.second) {
    return {0, 1};
  }
  if (primary.first == secondary.second && primary.second == secondary.first) {
    return {topology.numFaceNodes - 1, -1};
  }

  throw std::invalid_argument("Mesh topology internal face endpoints are inconsistent.");
}

void validateFaceIndex(const MeshTopology2D& topology, int face, const char* context) {
  if (face < 0 || face >= topology.numFaces) {
    throw std::out_of_range(std::string(context) + ": periodic face index out of range.");
  }
}

int singleElementOnFace(const MeshTopology2D& topology, int face, const char* context) {
  validateFaceIndex(topology, face, context);
  const int firstElement = topology.faceToElement(0, face);
  const int secondElement = topology.faceToElement(1, face);
  if (firstElement >= 0 && secondElement < 0) {
    return firstElement;
  }
  if (secondElement >= 0 && firstElement < 0) {
    return secondElement;
  }
  throw std::invalid_argument(std::string(context) +
                              ": periodic faces must be physical boundary faces.");
}

int resolvePeriodicElement(const MeshTopology2D& topology, int face, int requestedElement,
                           const char* context) {
  const int faceElement = singleElementOnFace(topology, face, context);
  if (requestedElement >= 0 && requestedElement != faceElement) {
    throw std::invalid_argument(std::string(context) +
                                ": requested periodic element does not own the face.");
  }
  return faceElement;
}

int resolvePeriodicLocalFace(const MeshTopology2D& topology, int element, int face,
                             int requestedLocalFace, const char* context) {
  const int localFace = findLocalFace(topology, element, face);
  if (requestedLocalFace >= 0 && requestedLocalFace != localFace) {
    throw std::invalid_argument(std::string(context) +
                                ": requested periodic local face does not match topology.");
  }
  return localFace;
}

void validatePeriodicNodeTraversal(const MeshTopology2D& topology,
                                   const PeriodicFacePair2D& pair) {
  if (pair.secondaryNodeIncrement == 0) {
    throw std::invalid_argument("Periodic face pair requires a nonzero node increment.");
  }
  if (topology.numFaceNodes <= 0) {
    return;
  }
  const int lastNode =
      pair.secondaryStartNode + (topology.numFaceNodes - 1) * pair.secondaryNodeIncrement;
  if (pair.secondaryStartNode < 0 || pair.secondaryStartNode >= topology.numFaceNodes ||
      lastNode < 0 || lastNode >= topology.numFaceNodes) {
    throw std::invalid_argument("Periodic face pair node traversal is out of range.");
  }
}

std::string boundaryNameForFace(const MeshTopology2D& topology, int face) {
  if (face >= 0 && face < static_cast<int>(topology.faceBoundaryNames.size()) &&
      !topology.faceBoundaryNames[face].empty()) {
    return topology.faceBoundaryNames[face];
  }
  throw std::invalid_argument("Physical boundary face is missing a boundary name.");
}

}  // namespace

MeshComputationCache2D buildMeshComputationCache2D(const MeshTopology2D& topology) {
  MeshComputationCache2D cache;
  cache.interfaces.reserve(topology.numFaces + topology.periodicFacePairs.size());
  cache.boundaryFaces.reserve(topology.numFaces);

  std::unordered_set<int> periodicFaces;
  periodicFaces.reserve(2 * topology.periodicFacePairs.size());

  for (const PeriodicFacePair2D& pair : topology.periodicFacePairs) {
    validatePeriodicNodeTraversal(topology, pair);
    const int primaryElement = resolvePeriodicElement(
        topology, pair.primaryFace, pair.primaryElement, "PeriodicFacePair2D(primary)");
    const int secondaryElement = resolvePeriodicElement(
        topology, pair.secondaryFace, pair.secondaryElement, "PeriodicFacePair2D(secondary)");
    const int primaryLocalFace = resolvePeriodicLocalFace(
        topology, primaryElement, pair.primaryFace, pair.primaryLocalFace,
        "PeriodicFacePair2D(primary)");
    const int secondaryLocalFace = resolvePeriodicLocalFace(
        topology, secondaryElement, pair.secondaryFace, pair.secondaryLocalFace,
        "PeriodicFacePair2D(secondary)");

    if (!periodicFaces.insert(pair.primaryFace).second ||
        !periodicFaces.insert(pair.secondaryFace).second) {
      throw std::invalid_argument("A boundary face appears in more than one periodic pair.");
    }

    InterfaceCache2D interfaceCache;
    interfaceCache.face = pair.primaryFace;
    interfaceCache.secondaryFace = pair.secondaryFace;
    interfaceCache.primaryElement = primaryElement;
    interfaceCache.secondaryElement = secondaryElement;
    interfaceCache.primaryLocalFace = primaryLocalFace;
    interfaceCache.secondaryLocalFace = secondaryLocalFace;
    interfaceCache.secondaryStartNode = pair.secondaryStartNode;
    interfaceCache.secondaryNodeIncrement = pair.secondaryNodeIncrement;
    interfaceCache.periodic = true;
    cache.interfaces.push_back(interfaceCache);
  }

  for (int face = 0; face < topology.numFaces; ++face) {
    const int firstElement = topology.faceToElement(0, face);
    const int secondElement = topology.faceToElement(1, face);

    if (firstElement >= 0 && secondElement >= 0) {
      InterfaceCache2D interfaceCache;
      interfaceCache.face = face;
      interfaceCache.secondaryFace = face;
      interfaceCache.primaryElement = firstElement;
      interfaceCache.secondaryElement = secondElement;
      interfaceCache.primaryLocalFace = findLocalFace(topology, firstElement, face);
      interfaceCache.secondaryLocalFace = findLocalFace(topology, secondElement, face);
      const auto traversal =
          secondaryNodeTraversal(topology, firstElement, interfaceCache.primaryLocalFace,
                                 secondElement, interfaceCache.secondaryLocalFace);
      interfaceCache.secondaryStartNode = traversal.first;
      interfaceCache.secondaryNodeIncrement = traversal.second;
      cache.interfaces.push_back(interfaceCache);
      continue;
    }

    if (periodicFaces.find(face) != periodicFaces.end()) {
      continue;
    }

    const int boundaryElement = firstElement >= 0 ? firstElement : secondElement;
    if (boundaryElement >= 0) {
      BoundaryFaceCache2D boundaryCache;
      boundaryCache.face = face;
      boundaryCache.element = boundaryElement;
      boundaryCache.localFace = findLocalFace(topology, boundaryElement, face);
      boundaryCache.boundaryName = boundaryNameForFace(topology, face);
      cache.boundaryFaces.push_back(boundaryCache);
    }
  }

  return cache;
}

}  // namespace dgsem
